#!/usr/bin/env python3
"""Run Baseline + RWFD (M1, M2, M3) ablation training and evaluation on DroneVehicle_mini."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = ROOT / 'scripts' / 'train_rgbir_obb.py'
VAL_SCRIPT = ROOT / 'scripts' / 'val_rgbir_obb.py'

DEFAULT_DATA = ROOT / 'ultralytics/cfg/datasets/dronevehicle-mini-rgbir-obb.yaml'
SLICE_YAMLS = {
    'test_all': DEFAULT_DATA,
    'dark_night': ROOT / 'datasets/DroneVehicle_mini/metadata/dronevehicle-mini-test-dark_night.yaml',
    'low_light': ROOT / 'datasets/DroneVehicle_mini/metadata/dronevehicle-mini-test-low_light.yaml',
    'daylight': ROOT / 'datasets/DroneVehicle_mini/metadata/dronevehicle-mini-test-daylight.yaml',
}

EXPERIMENTS = [
    ('exp0_baseline', 'Baseline (Concat+1x1)', 'ultralytics/cfg/models/v8/yolov8s-obb-rgbir-baseline.yaml'),
    ('exp1_m1', '+M1 (Asym Adapters)', 'ultralytics/cfg/models/v8/yolov8s-obb-rgbir-m1.yaml'),
    ('exp2_m2', '+M2 (RG-WAF)', 'ultralytics/cfg/models/v8/yolov8s-obb-rgbir-m2.yaml'),
    ('exp3_m3', '+M3 (HF-Up + AuxDistill)', 'ultralytics/cfg/models/v8/yolov8s-obb-rgbir-m3.yaml'),
    ('exp4_m1_m2', '+M1+M2', 'ultralytics/cfg/models/v8/yolov8s-obb-rgbir-m1-m2.yaml'),
    ('exp4a_m1_m2_m3a', '+M1+M2+M3-A (HF-Up only)', 'ultralytics/cfg/models/v8/yolov8s-obb-rgbir-m1-m2-m3a.yaml'),
    ('exp4b_m1_m2_m3b', '+M1+M2+M3-B (AuxDistill only)', 'ultralytics/cfg/models/v8/yolov8s-obb-rgbir-m1-m2-m3b.yaml'),
    ('exp5_rwfd_full', '+M1+M2+M3 (Full RWFD)', 'ultralytics/cfg/models/v8/yolov8s-obb-rgbir-rwfd.yaml'),
]


def find_best_weight(run_dir: Path) -> Path | None:
    weights_dir = run_dir / 'weights'
    for name in ('best.pt', 'hongwai_best.pt', 'last.pt'):
        cand = weights_dir / name
        if cand.exists():
            return cand
    return None


def make_env() -> dict[str, str]:
    env = os.environ.copy()
    env['OMP_NUM_THREADS'] = '1'
    env['OPENBLAS_NUM_THREADS'] = '1'
    env['MKL_NUM_THREADS'] = '1'
    env['OPENCV_FOR_THREADS_NUM'] = '1'
    return env


def run_cmd(cmd: list[str], log_file: Path) -> float:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f'[RUN] {" ".join(cmd)}', flush=True)
    with log_file.open('w', encoding='utf-8') as f:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=make_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            f.write(line)
        rc = proc.wait()
    elapsed = time.time() - t0
    if rc != 0:
        tail = log_file.read_text(encoding='utf-8', errors='replace').splitlines()[-40:]
        print(f'[ERROR] Command failed (rc={rc}) after {elapsed:.1f}s. Tail of {log_file}:', flush=True)
        print('\n'.join(tail), flush=True)
        raise subprocess.CalledProcessError(rc, cmd)
    print(f'[DONE] Completed in {elapsed:.1f}s -> {log_file}', flush=True)
    return elapsed


def count_model_params(model_yaml: Path) -> dict[str, float]:
    sys.path.insert(0, str(ROOT))
    from ultralytics.nn.tasks import OBBModel
    m = OBBModel(str(model_yaml), ch=3, nc=5, verbose=False)
    train_params = sum(p.numel() for p in m.parameters()) / 1e6
    if hasattr(m.model[0], 'strip_aux_modules'):
        m.model[0].strip_aux_modules()
    deploy_params = sum(p.numel() for p in m.parameters()) / 1e6
    return {'train_params_M': round(train_params, 3), 'deploy_params_M': round(deploy_params, 3)}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Train & evaluate Baseline + RWFD ablations on DroneVehicle_mini.')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--amp', type=str, default='True')
    p.add_argument('--deterministic', type=str, default='False')
    p.add_argument('--device', type=str, default='0')
    p.add_argument('--project', type=str, default=str(ROOT / 'runs/ablation_dv_mini'))
    p.add_argument('--only', type=str, default='', help='Comma-separated experiment keys to run (default: all).')
    p.add_argument('--skip-existing', action='store_true', help='Skip training if best weight and results.csv already exist.')
    return p.parse_args()


def main() -> None:
    args = parse_args()
    project = Path(args.project)
    project.mkdir(parents=True, exist_ok=True)
    only_set = {x.strip() for x in args.only.split(',') if x.strip()} if args.only else None

    summary: dict[str, dict] = {}
    summary_path = project / 'ablation_summary.json'
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding='utf-8'))
        except Exception:
            summary = {}

    for key, label, model_rel in EXPERIMENTS:
        if only_set and key not in only_set:
            continue

        run_dir = project / key
        results_csv = run_dir / 'results.csv'
        train_log = project / 'logs' / f'{key}_train.log'
        model_yaml = ROOT / model_rel

        print(f'\n==================== {key}: {label} ====================', flush=True)
        param_info = count_model_params(model_yaml)
        train_sec = summary.get(key, {}).get('train_seconds')
        existing_best = find_best_weight(run_dir)
        if args.skip_existing and existing_best is not None and results_csv.exists():
            print(f'[SKIP] Existing checkpoint found: {existing_best}', flush=True)
        else:
            train_cmd = [
                sys.executable, str(TRAIN_SCRIPT),
                '--model', str(model_yaml),
                '--data', str(DEFAULT_DATA),
                '--epochs', str(args.epochs),
                '--patience', '0',
                '--imgsz', str(args.imgsz),
                '--batch', str(args.batch),
                '--workers', str(args.workers),
                '--seed', str(args.seed),
                '--amp', str(args.amp),
                '--deterministic', str(args.deterministic),
                '--device', str(args.device),
                '--project', str(project),
                '--name', key,
                '--exist-ok',
                '--val',
                '--plots',
            ]
            train_sec = run_cmd(train_cmd, train_log)

        best_pt = find_best_weight(run_dir)
        if best_pt is None:
            raise FileNotFoundError(f'No checkpoint found in {run_dir / "weights"}')

        # Evaluate on test_all and all 3 illumination slices
        eval_results: dict[str, dict] = {}
        for slice_name, slice_yaml in SLICE_YAMLS.items():
            eval_name = f'{key}_eval_{slice_name}'
            eval_log = project / 'logs' / f'{eval_name}.log'
            val_cmd = [
                sys.executable, str(VAL_SCRIPT),
                '--model', str(best_pt),
                '--data', str(slice_yaml),
                '--split', 'test',
                '--imgsz', str(args.imgsz),
                '--batch', str(args.batch),
                '--workers', str(args.workers),
                '--device', str(args.device),
                '--project', str(project / 'eval'),
                '--name', eval_name,
                '--nms-time-limit', '30.0',
                '--exist-ok',
            ]
            run_cmd(val_cmd, eval_log)
            metrics_json = project / 'eval' / eval_name / 'metrics_summary.json'
            data = json.loads(metrics_json.read_text(encoding='utf-8'))
            eval_results[slice_name] = {
                'overall': data.get('overall', {}),
                'per_class_mAP50': data.get('per_class_mAP50', {}),
                'speed': data.get('speed', {}),
            }

        summary[key] = {
            'label': label,
            'model_yaml': model_rel,
            **param_info,
            'epochs': args.epochs,
            'batch': args.batch,
            'imgsz': args.imgsz,
            'amp': args.amp,
            'train_seconds': train_sec,
            'best_pt': str(best_pt),
            'eval': eval_results,
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
        m50 = eval_results['test_all']['overall'].get('mAP50') or 0.0
        m5095 = eval_results['test_all']['overall'].get('mAP50_95') or 0.0
        dn = eval_results['dark_night']['overall'].get('mAP50') or 0.0
        ll = eval_results['low_light']['overall'].get('mAP50') or 0.0
        dl = eval_results['daylight']['overall'].get('mAP50') or 0.0
        print(
            f'[SUMMARY] {key} ({label}): deploy={param_info["deploy_params_M"]:.2f}M | '
            f'test mAP50={m50*100:.2f}%, mAP50-95={m5095*100:.2f}% | '
            f'dark_night={dn*100:.2f}%, low_light={ll*100:.2f}%, daylight={dl*100:.2f}%',
            flush=True,
        )

    # Write Markdown summary table
    lines = [
        '# DroneVehicle_mini Ablation Results (Baseline vs. RWFD Modules)',
        '',
        '| Experiment | Config | Deploy Params (M) | mAP50 (All) | mAP50-95 (All) | P | R | Dark Night | Low Light | Daylight | car | truck | bus | van | freight car | Train (s) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    def fmt(v):
        return '-' if v is None else f'{v * 100:.2f}'
    for key, label, _ in EXPERIMENTS:
        if key not in summary:
            continue
        item = summary[key]
        ev = item['eval']
        ov = ev['test_all']['overall']
        pc = ev['test_all']['per_class_mAP50']
        dn = ev['dark_night']['overall'].get('mAP50')
        ll = ev['low_light']['overall'].get('mAP50')
        dl = ev['daylight']['overall'].get('mAP50')
        ts = '-' if item.get('train_seconds') is None else f'{item["train_seconds"]:.0f}'
        dp = f'{item.get("deploy_params_M", 0):.2f}'
        lines.append(
            f'| {key} | {label} | {dp} | {fmt(ov.get("mAP50"))} | {fmt(ov.get("mAP50_95"))} | '
            f'{fmt(ov.get("precision"))} | {fmt(ov.get("recall"))} | '
            f'{fmt(dn)} | {fmt(ll)} | {fmt(dl)} | '
            f'{fmt(pc.get("car"))} | {fmt(pc.get("truck"))} | {fmt(pc.get("bus"))} | '
            f'{fmt(pc.get("van"))} | {fmt(pc.get("freight car"))} | {ts} |'
        )
    md_path = project / 'ablation_summary.md'
    md_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'\nSaved summary table to {md_path}', flush=True)
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
