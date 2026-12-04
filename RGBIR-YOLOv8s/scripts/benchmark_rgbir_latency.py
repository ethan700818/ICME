#!/usr/bin/env python3
"""Measure synchronized batch-one RGB-IR OBB latency on real image pairs.

Inputs are fixed square FP32 tensors resident on the GPU before timing. A frame
means one RGB/IR pair. Separate passes measure forward and forward + rotated NMS.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def summarize(times_ms):
    values = np.asarray(times_ms, dtype=np.float64)
    if not values.size or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError('Latency samples must be finite, positive and nonempty')
    median = float(np.median(values))
    return dict(runs=len(values), median_ms=median, p95_ms=float(np.percentile(values, 95)),
                mean_ms=float(values.mean()), median_fps=1000.0 / median,
                serial_fps=1000.0 / float(values.mean()))


def measure(forward, inputs, warmup, runs, device, postprocess=None):
    """Measure completed requests; warm-up, input selection and logging are untimed."""
    rows = []
    with torch.inference_mode():
        for i in range(warmup):
            output = forward(inputs[i % len(inputs)])
            if postprocess is not None:
                postprocess(output)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        for i in range(runs):
            sample_index = i % len(inputs)
            sample = inputs[sample_index]
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            start = time.perf_counter_ns()
            output = forward(sample)
            if postprocess is not None:
                postprocess(output)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            elapsed_ms = (time.perf_counter_ns() - start) / 1e6
            rows.append(dict(iteration=i, sample_index=sample_index, latency_ms=elapsed_ms))
            if device.type == 'cuda' and (i + 1) % 250 == 0:
                print(f'  measured {i + 1}/{runs}', flush=True)
    return rows


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def gpu_snapshot():
    return subprocess.check_output([
        'nvidia-smi', '--query-gpu=name,driver_version,memory.total,power.limit,'
        'clocks.current.sm,temperature.gpu,pstate,utilization.gpu', '--format=csv'
    ], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', action='append', required=True, metavar='LABEL=CHECKPOINT')
    parser.add_argument('--source', required=True, type=Path, help='RGB image directory')
    parser.add_argument('--source-ir', required=True, type=Path, help='IR image directory')
    parser.add_argument('--output', required=True, type=Path, help='New result directory')
    parser.add_argument('--runtime-root', type=Path, help='Pinned historical ultralytics source root')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--runs', type=int, default=1000)
    parser.add_argument('--warmup', type=int, default=100)
    parser.add_argument('--samples', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=int, default=0)
    args = parser.parse_args()
    if min(args.runs, args.samples, args.imgsz) <= 0 or args.warmup < 0 or args.imgsz % 32:
        parser.error('runs/samples must be positive; imgsz must be a positive multiple of 32')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; no silent CPU fallback')
    checkpoints = []
    for value in args.model:
        label, path = value.split('=', 1)
        path = Path(path).resolve(strict=True)
        if not label or path.suffix != '.pt':
            parser.error('Each model must have a nonempty label and an existing .pt checkpoint')
        checkpoints.append((label, path))
    if len({label for label, _ in checkpoints}) != len(checkpoints):
        parser.error('Model labels must be unique')
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(ROOT))
    if args.runtime_root:
        sys.path.insert(0, str(args.runtime_root.resolve(strict=True)))

    import cv2
    import ultralytics
    from ultralytics.nn.modules import block, head
    from scripts.predict_rgbir_obb import letterbox_rgb_ir, load_ir, load_rgb, pair_images
    from ultralytics.nn.tasks import attempt_load_one_weight
    from ultralytics.utils import ops

    if args.runtime_root:
        expected_source = args.runtime_root.resolve() / 'ultralytics'
        for module in (ultralytics, block, head, ops):
            if not Path(module.__file__).resolve().is_relative_to(expected_source):
                raise RuntimeError(f'Mixed runtime source: {module.__file__}')

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    device = torch.device(f'cuda:{args.device}')
    torch.cuda.set_device(device)
    pairs, rgb_count, ir_count = pair_images(args.source, args.source_ir)
    selected = random.Random(args.seed).sample(pairs, min(args.samples, len(pairs)))
    if not selected:
        raise ValueError('No real paired images available')
    inputs, manifest = [], []
    for i, (rgb_path, ir_path) in enumerate(selected):
        rgb = load_rgb(rgb_path)
        ir = load_ir(ir_path, rgb.shape[:2])
        rgb, ir = letterbox_rgb_ir(rgb, ir, (args.imgsz, args.imgsz), auto=False, stride=32)
        rgb_tensor = torch.from_numpy(np.ascontiguousarray(rgb[..., ::-1].transpose(2, 0, 1)))
        ir_tensor = torch.from_numpy(np.ascontiguousarray(ir[None]))
        sample = (rgb_tensor.unsqueeze(0).to(device=device, dtype=torch.float32).div_(255),
                  ir_tensor.unsqueeze(0).to(device=device, dtype=torch.float32).div_(255))
        assert sample[0].shape == (1, 3, args.imgsz, args.imgsz)
        assert sample[1].shape == (1, 1, args.imgsz, args.imgsz)
        inputs.append(sample)
        manifest.append(dict(index=i, rgb=str(rgb_path), ir=str(ir_path),
                             rgb_sha256=sha256(rgb_path), ir_sha256=sha256(ir_path)))
    torch.cuda.synchronize(device)
    (args.output / 'inputs.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    source_root = Path(ultralytics.__file__).resolve().parent
    metadata = dict(
        started_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv,
        python=sys.version, platform=platform.platform(), numpy=np.__version__,
        opencv=cv2.__version__, torch=torch.__version__, cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(), ultralytics=ultralytics.__version__,
        ultralytics_source=str(source_root), script_sha256=sha256(__file__),
        input_helper_sha256=sha256(ROOT / 'scripts/predict_rgbir_obb.py'),
        source_hashes={name: sha256(source_root / name) for name in
                       ['nn/modules/block.py', 'nn/modules/head.py', 'nn/tasks.py', 'utils/ops.py']},
        gpu_before=gpu_snapshot(), device=str(device), batch=1, precision='FP32',
        tf32_matmul=False, tf32_cudnn=False, autocast=False, cudnn_benchmark=True,
        cudnn_deterministic=False, torch_cpu_threads=1, cv2_threads=1,
        frame_definition='one synchronized RGB/IR pair', rgb_shape=list(inputs[0][0].shape),
        ir_shape=list(inputs[0][1].shape), runs=args.runs, warmup_per_mode=args.warmup,
        seed=args.seed, available_rgb=rgb_count, available_ir=ir_count, samples=len(inputs),
        input_policy='seeded sample without replacement; GPU-resident before timing',
        timing='perf_counter_ns; CUDA synchronize before and after each request',
        excluded=['image decoding', 'resize/letterbox', 'normalization', 'host-to-device transfer',
                  'model loading', 'warmup', 'coordinate rescaling', 'drawing', 'file output'],
        nms=dict(conf=0.25, iou=0.7, max_det=300, max_nms=30000,
                 multi_label=False, agnostic=False, rotated=True, time_limit_seconds=30.0),
        fusion='Conv/BN fused in memory identically for all models',
        accuracy='This benchmark does not re-evaluate or establish AP values',
        models=[],
    )
    cpu_info = Path('/proc/cpuinfo').read_text()
    metadata['cpu'] = next(line.split(':', 1)[1].strip() for line in cpu_info.splitlines()
                           if line.startswith('model name'))
    commit_file = args.runtime_root / 'SOURCE_COMMIT' if args.runtime_root else None
    metadata['runtime_commit'] = commit_file.read_text().strip() if commit_file and commit_file.exists() else None
    (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    all_rows, summary = [], []
    for label, path in checkpoints:
        print(f'Benchmarking {label}: {path}', flush=True)
        model, checkpoint = attempt_load_one_weight(str(path), device=device, fuse=False)
        del checkpoint
        before_counts = dict(Counter(type(layer).__name__ for layer in model.modules()))
        params = sum(parameter.numel() for parameter in model.parameters())
        model = model.fuse().float().eval()
        if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
            raise RuntimeError('Model parameters must all be FP32')
        with torch.inference_mode():
            probe = model(inputs[0])
            decoded = probe[0] if isinstance(probe, (list, tuple)) else probe
            if decoded.ndim != 3 or decoded.shape[:2] != (1, 10) or not torch.isfinite(decoded).all():
                raise RuntimeError(f'Unexpected or nonfinite DroneVehicle OBB output: {decoded.shape}')
        model_info = dict(label=label, checkpoint=str(path), checkpoint_sha256=sha256(path),
                          params_before_fusion=params, modules_before_fusion=before_counts,
                          output_shape=list(decoded.shape))
        backbone = model.model[0]
        model_info['backbone'] = dict(
            class_name=type(backbone).__name__,
            use_cm_sscm=getattr(backbone, 'use_cm_sscm', None),
            use_dmkp=getattr(backbone, 'use_dmkp', None),
            fusion=type(getattr(backbone, 'fusion', None)).__name__,
            cm_sscm_count=len(getattr(backbone, 'cm_sscm', [])),
            refinement=type(backbone._modules.get('dmkp', backbone._modules.get('da_mkp'))).__name__,
        )
        del probe, decoded
        metadata['models'].append(model_info)
        statuses, detection_counts = [], []

        def postprocess(prediction):
            detections, status = ops.non_max_suppression(
                prediction, conf_thres=0.25, iou_thres=0.7, max_det=300, max_nms=30000,
                nc=len(model.names), multi_label=False, agnostic=False, rotated=True,
                time_limit=30.0, return_status=True)
            statuses.append(status.complete)
            detection_counts.append(len(detections[0]))

        for mode in ('forward', 'forward_nms'):
            print(f'  {mode}: warmup={args.warmup}, runs={args.runs}', flush=True)
            rows = measure(model, inputs, args.warmup, args.runs, device,
                           postprocess=postprocess if mode == 'forward_nms' else None)
            if statuses and not all(statuses):
                raise RuntimeError('Incomplete NMS: benchmark is invalid')
            for row in rows:
                row.update(model=label, mode=mode)
            all_rows.extend(rows)
            stats = summarize([row['latency_ms'] for row in rows])
            summary.append(dict(model=label, mode=mode, params=params, **stats))
            print(f'  {mode}: median={stats["median_ms"]:.4f} ms, '
                  f'p95={stats["p95_ms"]:.4f} ms, FPS={stats["median_fps"]:.2f}', flush=True)
        model_info['nms_complete'] = all(statuses)
        model_info['nms_calls_including_warmup'] = len(statuses)
        model_info['measured_detection_counts'] = detection_counts[args.warmup:]
        metadata['gpu_after_' + label] = gpu_snapshot()
        (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        with (args.output / 'raw_latency.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['model', 'mode', 'iteration', 'sample_index', 'latency_ms'])
            writer.writeheader()
            writer.writerows(all_rows)
        with (args.output / 'summary.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        del model
        torch.cuda.empty_cache()
    metadata['completed_utc'] = datetime.now(timezone.utc).isoformat()
    metadata['complete'] = True
    (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Completed. Results: {args.output}', flush=True)


if __name__ == '__main__':
    main()
