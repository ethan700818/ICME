#!/usr/bin/env python3
"""Train the Dual-Stream YOLOv8s RGB-IR OBB baseline model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

try:
    from numpy._core.multiarray import scalar as numpy_scalar
except ImportError:
    from numpy.core.multiarray import scalar as numpy_scalar

from ultralytics import YOLO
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
DRONEVEHICLE_SGD_ARGS = {
    'optimizer': 'SGD',
    'lr0': 0.01,
    'momentum': 0.937,
    'warmup_epochs': 3.0,
    'warmup_momentum': 0.8,
    'warmup_bias_lr': 0.0,
}


def str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {'1', 'true', 'yes', 'y', 'on'}:
        return True
    if normalized in {'0', 'false', 'no', 'n', 'off'}:
        return False
    raise argparse.ArgumentTypeError(f'expected a boolean value, got {value!r}')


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

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train the Dual-Stream YOLOv8s RGB-IR OBB baseline model.')
    parser.add_argument('--model', default=str(DEFAULT_MODEL), help='Model YAML or checkpoint path.')
    parser.add_argument('--data', default=str(DEFAULT_DATA), help='Dataset YAML path.')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=0)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--mosaic', type=float, default=0.5)
    parser.add_argument('--close-mosaic', type=int, default=10)
    parser.add_argument('--deterministic', type=str_to_bool, default=True)
    parser.add_argument('--device', default='0')
    parser.add_argument('--project', default=str(ROOT / 'runs/obb'))
    parser.add_argument('--name', default='dronevehicle_rgbir_neck_obb')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--amp', type=str_to_bool, default=False, help='Use automatic mixed precision.')
    parser.add_argument('--pretrained', action='store_true', help='Use pretrained weights when supported by Ultralytics.')
    parser.add_argument('--resume', action='store_true', help='Resume training from the model checkpoint.')
    parser.add_argument('--exist-ok', action='store_true', help='Allow reusing an existing project/name directory.')
    parser.add_argument('--fraction', type=float, default=1.0, help='Fraction of training data to use.')
    parser.add_argument('--val', action='store_true', help='Run validation during/after training.')
    parser.add_argument('--plots', action='store_true', help='Save training plots.')
    return parser.parse_args()


def build_train_args(args: argparse.Namespace) -> dict:
    """Build DroneVehicle training arguments with an explicit optimizer protocol."""
    train_args = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        seed=args.seed,
        device=normalize_device(args.device),
        task='obb',
        project=args.project,
        name=args.name,
        pretrained=args.pretrained,
        resume=args.resume,
        exist_ok=args.exist_ok,
        fraction=args.fraction,
        amp=args.amp,
        mosaic=args.mosaic,
        close_mosaic=args.close_mosaic,
        deterministic=args.deterministic,
        val=args.val,
        plots=args.plots,
        **DRONEVEHICLE_SGD_ARGS,
    )
    train_args['patience'] = args.patience
    return train_args


def main() -> None:
    args = parse_args()
    register_safe_globals()
    model = YOLO(args.model, task='obb')
    train_args = build_train_args(args)
    model.train(**train_args)
    save_dir = Path(model.trainer.save_dir)
    best = save_dir / 'weights' / 'best.pt'
    if not best.exists():
        best = save_dir / 'weights' / 'hongwai_best.pt'
    last = save_dir / 'weights' / 'last.pt'
    results_csv = save_dir / 'results.csv'
    print('TRAIN_SAVE_DIR:', save_dir)
    print('TRAIN_BEST:', best if best.exists() else 'missing')
    print('TRAIN_LAST:', last if last.exists() else 'missing')
    print('TRAIN_RESULTS_CSV:', results_csv if results_csv.exists() else 'missing')


if __name__ == '__main__':
    main()
