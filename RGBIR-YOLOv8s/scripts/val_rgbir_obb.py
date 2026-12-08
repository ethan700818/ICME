#!/usr/bin/env python3
"""Validate or test the Dual-Stream YOLOv8s RGB-IR OBB baseline model."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import yaml

try:
    from numpy._core.multiarray import scalar as numpy_scalar
except ImportError:
    from numpy.core.multiarray import scalar as numpy_scalar

from ultralytics import YOLO
from ultralytics.data.build import _resolve_data_path, resolve_ir_path
from ultralytics.data.utils import IMG_FORMATS
from ultralytics.nn.modules import (Bottleneck, C2f, Concat, Conv, DFL, FeatureSelect, HaarDWT2d, HaarIDWT2d,
                                    HFGuidedUpsample, IRGaussianPinwheelAdapter, LightweightLinearCrossAttention, OBB,
                                    ReliabilityGuidedWaveletFusion, ReliabilityWeightedMonoAuxDistill,
                                    RGBFrequencyEdgeAdapter, RGBIRDualBackbone, RGBIRDualBackboneBaseline,
                                    RGBIRDualBackboneRWFD, SPPF)
from ultralytics.nn.tasks import OBBModel
from ultralytics.utils import IterableSimpleNamespace
from ultralytics.utils.loss import RotatedBboxLoss, v8OBBLoss
from ultralytics.utils.tal import RotatedTaskAlignedAssigner

DEFAULT_MODEL = ROOT / 'ultralytics/cfg/models/v8/yolov8s-obb-rgbir-baseline.yaml'
DEFAULT_DATA = ROOT / 'ultralytics/cfg/datasets/dronevehicle-rgbir-obb.yaml'
WEIGHT_CANDIDATES = ('best.pt', 'hongwai_best.pt', 'last.pt')


def register_safe_globals() -> None:
    if hasattr(torch.serialization, 'add_safe_globals'):
        torch.serialization.add_safe_globals([
            OBBModel, Conv, RGBIRDualBackbone, RGBIRDualBackboneBaseline, RGBIRDualBackboneRWFD,
            HaarDWT2d, HaarIDWT2d, IRGaussianPinwheelAdapter, RGBFrequencyEdgeAdapter,
            LightweightLinearCrossAttention, ReliabilityGuidedWaveletFusion, HFGuidedUpsample,
            ReliabilityWeightedMonoAuxDistill,
            FeatureSelect, C2f, Bottleneck, SPPF, Concat, DFL, OBB, v8OBBLoss, RotatedBboxLoss, RotatedTaskAlignedAssigner, IterableSimpleNamespace,
            torch.nn.Conv2d, torch.nn.ModuleList, torch.nn.BCEWithLogitsLoss, torch.nn.Upsample, torch.nn.SiLU,
            torch.nn.MaxPool2d, torch.nn.Sequential, torch.nn.BatchNorm2d, torch.nn.AdaptiveAvgPool2d,
            torch.nn.Identity, torch.nn.Sigmoid, numpy_scalar, np.ndarray, np.dtype,
            type(np.dtype('float64')), type(np.dtype('float32')), type(np.dtype('int64')), type(np.dtype('int32')),
        ])



def normalize_device(device: str) -> str:
    requested = str(device)
    if requested not in {'', 'cpu'} and not torch.cuda.is_available():
        print(f'WARNING: requested device={requested}, but CUDA is unavailable; using device=cpu')
        return 'cpu'
    return requested


def resolve_model_path(model: str) -> str:
    path = Path(model)
    if path.is_dir():
        weights_dir = path / 'weights'
        for name in WEIGHT_CANDIDATES:
            candidate = weights_dir / name
            if candidate.exists():
                print('VAL_RESOLVED_MODEL:', candidate)
                return str(candidate)
        raise FileNotFoundError(f'no weight file found in {weights_dir}; tried {", ".join(WEIGHT_CANDIDATES)}')
    return model


def collect_image_files(path: str | list[str] | None) -> list[Path]:
    """Collect image files from a resolved directory, image, or text-list path."""
    paths = path if isinstance(path, list) else [path]
    files = []
    for item in paths:
        if not item:
            continue
        item_path = Path(item)
        if item_path.is_dir():
            files.extend(x for x in item_path.rglob('*') if x.is_file() and x.suffix[1:].lower() in IMG_FORMATS)
        elif item_path.is_file() and item_path.suffix.lower() == '.txt':
            for line in item_path.read_text(encoding='utf-8').splitlines():
                line = line.strip()
                if line:
                    candidate = Path(line)
                    files.append(candidate if candidate.is_absolute() else (item_path.parent / candidate).resolve())
        elif item_path.is_file() and item_path.suffix[1:].lower() in IMG_FORMATS:
            files.append(item_path)
    return sorted(files)


def print_resolved_split(data_path: str, split: str) -> None:
    """Print resolved RGB-IR paths, counts, and stem previews before validation."""
    yaml_path = Path(data_path).resolve()
    data = yaml.safe_load(yaml_path.read_text(encoding='utf-8'))
    data['yaml_file'] = str(yaml_path)
    rgb_path = _resolve_data_path(data, data.get(split))
    ir_path = resolve_ir_path(data, split, rgb_path)
    rgb_files = collect_image_files(rgb_path)
    ir_files = collect_image_files(ir_path)
    print('VAL_RESOLVED_SPLIT:', split)
    print('VAL_RESOLVED_RGB_PATH:', rgb_path)
    print('VAL_RESOLVED_IR_PATH:', ir_path)
    print('VAL_RGB_COUNT:', len(rgb_files))
    print('VAL_IR_COUNT:', len(ir_files))
    print('VAL_RGB_FIRST_STEMS:', [p.stem for p in rgb_files[:3]])
    print('VAL_IR_FIRST_STEMS:', [p.stem for p in ir_files[:3]])
    if not rgb_path or not ir_path or len(rgb_files) != len(ir_files):
        raise FileNotFoundError(
            f'{split}: resolved RGB path={rgb_path}, resolved IR path={ir_path}, RGB image count={len(rgb_files)}, '
            f'IR image count={len(ir_files)}')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Validate or test the Dual-Stream YOLOv8s RGB-IR OBB baseline model.')
    parser.add_argument('--model', required=True, help='Checkpoint path or training run directory.')
    parser.add_argument('--data', default=str(DEFAULT_DATA), help='Dataset YAML path.')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--device', default='0')
    parser.add_argument('--split', default='val', choices=('train', 'val', 'test'))
    parser.add_argument('--project', default=str(ROOT / 'runs/obb'))
    parser.add_argument('--name', default='dronevehicle_rgbir_val')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument(
        '--nms-time-limit',
        type=float,
        default=None,
        help='Optional total NMS seconds per batch; use a generous value for complete formal evaluation.',
    )
    parser.add_argument('--max-samples', type=int, default=0, help='Optional split subset for CPU smoke validation.')
    parser.add_argument('--exist-ok', action='store_true', help='Allow reusing an existing project/name directory.')
    return parser.parse_args()


def to_builtin(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(v) for v in value]
    if hasattr(value, 'tolist'):
        return to_builtin(value.tolist())
    if hasattr(value, 'item'):
        try:
            return value.item()
        except ValueError:
            return str(value)
    return value




def to_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    if hasattr(value, 'item'):
        value = value.item()
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def load_names(data_path: str, metrics: Any = None, model: YOLO | None = None) -> dict[int, str]:
    names = getattr(metrics, 'names', None) or getattr(model, 'names', None) or {}
    if not names:
        try:
            data = yaml.safe_load(Path(data_path).read_text(encoding='utf-8'))
            names = data.get('names', {})
        except (FileNotFoundError, TypeError, yaml.YAMLError):
            names = {}
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    return {i: str(v) for i, v in enumerate(names)}


def first_finite(*values: Any) -> float | None:
    for value in values:
        converted = to_float_or_none(value)
        if converted is not None:
            return converted
    return None


def collect_overall(metrics: Any) -> dict[str, float | None]:
    results_dict = getattr(metrics, 'results_dict', {}) or {}
    box = getattr(metrics, 'obb', None) or getattr(metrics, 'box', None)
    fitness_attr = getattr(metrics, 'fitness', None)
    fitness_value = fitness_attr() if callable(fitness_attr) else fitness_attr
    box_fitness = getattr(box, 'fitness', None)
    box_fitness_value = box_fitness() if callable(box_fitness) else box_fitness
    return {
        'precision': first_finite(results_dict.get('metrics/precision(B)'), getattr(box, 'mp', None)),
        'recall': first_finite(results_dict.get('metrics/recall(B)'), getattr(box, 'mr', None)),
        'mAP50': first_finite(results_dict.get('metrics/mAP50(B)'), getattr(box, 'map50', None)),
        'mAP50_95': first_finite(results_dict.get('metrics/mAP50-95(B)'), getattr(box, 'map', None)),
        'fitness': first_finite(results_dict.get('fitness'), fitness_value, box_fitness_value),
    }


def collect_per_class_map50(metrics: Any, names: dict[int, str]) -> tuple[dict[str, float | None], list[dict[str, Any]]]:
    per_class_by_id: dict[int, float | None] = {class_id: None for class_id in names}
    candidates = [
        getattr(metrics, 'obb', None),
        getattr(metrics, 'box', None),
        metrics,
        getattr(getattr(metrics, 'validator', None), 'metrics', None),
    ]
    for candidate in candidates:
        if candidate is None:
            continue
        ap50 = getattr(candidate, 'ap50', None)
        ap_class_index = getattr(candidate, 'ap_class_index', None)
        if ap50 is None or ap_class_index is None:
            continue
        ap50_values = to_builtin(ap50() if callable(ap50) else ap50)
        class_indices = to_builtin(ap_class_index() if callable(ap_class_index) else ap_class_index)
        if not isinstance(ap50_values, list) or not isinstance(class_indices, list):
            continue
        for class_id, value in zip(class_indices, ap50_values):
            try:
                per_class_by_id[int(class_id)] = to_float_or_none(value)
            except (TypeError, ValueError):
                continue
        break
    table = [
        {'class_id': class_id, 'class_name': class_name, 'mAP50': per_class_by_id.get(class_id)}
        for class_id, class_name in sorted(names.items())
    ]
    return {row['class_name']: row['mAP50'] for row in table}, table


def print_summary(overall: dict[str, float | None], per_class_table: list[dict[str, Any]]) -> None:
    print('\nPer-class mAP50:')
    print(f'{"class_id":<9} {"class_name":<14} {"mAP50":>8}')
    for row in per_class_table:
        value = row['mAP50']
        value_text = 'null' if value is None else f'{value:.4f}'
        print(f'{row["class_id"]:<9} {row["class_name"]:<14} {value_text:>8}')
    print('\nOverall:')
    print('precision:', 'null' if overall['precision'] is None else f'{overall["precision"]:.6f}')
    print('recall:', 'null' if overall['recall'] is None else f'{overall["recall"]:.6f}')
    print('mAP50:', 'null' if overall['mAP50'] is None else f'{overall["mAP50"]:.6f}')
    print('mAP50-95:', 'null' if overall['mAP50_95'] is None else f'{overall["mAP50_95"]:.6f}')
    print('fitness:', 'null' if overall['fitness'] is None else f'{overall["fitness"]:.6f}')


def make_subset_data(data_path: str, split: str, max_samples: int) -> str:
    if max_samples <= 0:
        return data_path
    src = Path(data_path)
    data = yaml.safe_load(src.read_text(encoding='utf-8'))
    ir_key = f'ir_{split}' if data.get(f'ir_{split}') else f'{split}_ir'
    for key in (split, ir_key):
        list_path = Path(data[key])
        if not list_path.is_absolute():
            root = Path(data.get('path', src.parent))
            list_path = root / list_path
        lines = [x for x in list_path.read_text(encoding='utf-8').splitlines() if x.strip()]
        subset_path = Path(tempfile.gettempdir()) / f'dronevehicle_rgbir_obb_{split}_{key}_{max_samples}.txt'
        subset_path.write_text('\n'.join(lines[:max_samples]) + '\n', encoding='utf-8')
        data[key] = str(subset_path)
    out = Path(tempfile.gettempdir()) / f'dronevehicle_rgbir_obb_{split}_{max_samples}.yaml'
    out.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding='utf-8')
    print('VAL_SUBSET_DATA:', out)
    return str(out)

def main() -> None:
    args = parse_args()
    register_safe_globals()
    print_resolved_split(args.data, args.split)
    data_arg = make_subset_data(args.data, args.split, args.max_samples)
    model_arg = resolve_model_path(args.model)
    model = YOLO(model_arg, task='obb')
    metrics = model.val(
        data=data_arg,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=normalize_device(args.device),
        task='obb',
        split=args.split,
        project=args.project,
        name=args.name,
        exist_ok=args.exist_ok,
        plots=False,
        nms_time_limit=args.nms_time_limit,
    )
    names = load_names(args.data, metrics=metrics, model=model)
    overall = collect_overall(metrics)
    per_class_map50, per_class_table = collect_per_class_map50(metrics, names)
    results = {
        'model': model_arg,
        'data': args.data,
        'split': args.split,
        'overall': overall,
        'per_class_mAP50': per_class_map50,
        'per_class_table': per_class_table,
    }
    if hasattr(metrics, 'results_dict'):
        results['results_dict'] = to_builtin(metrics.results_dict)
    speed = getattr(metrics, 'speed', None)
    if speed is not None:
        results['speed'] = to_builtin(speed)
    for attr in ('fitness', 'box', 'obb', 'class_result', 'maps', 'ap_class_index', 'names'):
        value = getattr(metrics, attr, None)
        if value is not None:
            try:
                results[f'raw_{attr}'] = to_builtin(value() if callable(value) and attr == 'class_result' else value)
            except (TypeError, ValueError):
                results[f'raw_{attr}'] = str(value)
    save_dir = Path(getattr(metrics, 'save_dir', Path(args.project) / args.name))
    save_dir.mkdir(parents=True, exist_ok=True)
    out = save_dir / 'metrics_summary.json'
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    print_summary(overall, per_class_table)
    print('VAL_SAVE_DIR:', save_dir)
    print('VAL_METRICS_JSON:', out)
    print('VAL_METRICS:', json.dumps(results, ensure_ascii=False, sort_keys=True, default=str))


if __name__ == '__main__':
    main()
