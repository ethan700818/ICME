#!/usr/bin/env python3
"""Render comparable DroneVehicle validation P5 fusion-activation overlays.

The four default checkpoints correspond to the baseline, CM-SSCM-only,
DMKP-only, and CM-SSCM+DMKP ablation arms.  Every column for a sample receives
the same letterboxed RGB/IR pair.  The activation is the channel mean of the
positive part of the P5 feature returned by ``RGBIRDualBackboneCMSSCMDMKP``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from scripts.predict_dronevehicle_rgbir_obb import (normalize_device, preprocess_batch, register_safe_globals,
                                                     unwrap_first_layer)
from ultralytics.nn.autobackend import AutoBackend
from ultralytics.nn.modules import RGBIRDualBackboneCMSSCMDMKP
from ultralytics.utils.checks import check_imgsz
from ultralytics.utils.torch_utils import select_device

DEFAULT_MODELS = {
    'Baseline': ROOT / 'runs/obb/dronevehicle_baseline_formal_seed42_20260807/weights/last.pt',
    'CM-SSCM': ROOT / 'runs/obb/dronevehicle_cm_sscm_formal_seed42_20260805/weights/last.pt',
    'DMKP': ROOT / 'runs/obb/dronevehicle_dmkp_formal_seed42_patience20_20260805/weights/last.pt',
    'CM-SSCM + DMKP': ROOT / 'runs/obb/dronevehicle_cmsscm_damkp_mosaic05_seed42_retry01_20260731/weights/last.pt',
}
VAL_RGB_LIST = ROOT / 'ultralytics/cfg/datasets/dronevehicle_rgbir_obb_val_vi.txt'
VAL_IR_LIST = ROOT / 'ultralytics/cfg/datasets/dronevehicle_rgbir_obb_val_ir.txt'
DEFAULT_SAMPLES = ('00001', '00002', '00003')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Visualize DroneVehicle validation P5 fusion activations.')
    parser.add_argument('--samples', default=','.join(DEFAULT_SAMPLES),
                        help='Comma-separated validation image stems; defaults to the first three paired samples.')
    parser.add_argument('--imgsz', type=int, default=640, help='Common RGB/IR inference size.')
    parser.add_argument('--device', default='0', help='CUDA device, or cpu.')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'runs/obb/dronevehicle_fusion_activation_val',
                        help='New directory for the PNG plate and JSON provenance.')
    parser.add_argument('--exist-ok', action='store_true', help='Allow writing into an existing output directory.')
    parser.add_argument('--baseline-model', type=Path, default=DEFAULT_MODELS['Baseline'])
    parser.add_argument('--cm-sscm-model', type=Path, default=DEFAULT_MODELS['CM-SSCM'])
    parser.add_argument('--dmkp-model', type=Path, default=DEFAULT_MODELS['DMKP'])
    parser.add_argument('--combined-model', type=Path, default=DEFAULT_MODELS['CM-SSCM + DMKP'])
    return parser.parse_args()


def read_pairs() -> dict[str, tuple[Path, Path]]:
    """Read and validate the repository's ordered DroneVehicle validation lists."""
    rgb_paths = [Path(line.strip()) for line in VAL_RGB_LIST.read_text(encoding='utf-8').splitlines() if line.strip()]
    ir_paths = [Path(line.strip()) for line in VAL_IR_LIST.read_text(encoding='utf-8').splitlines() if line.strip()]
    if len(rgb_paths) != len(ir_paths):
        raise ValueError(f'validation RGB/IR list count mismatch: {len(rgb_paths)} vs {len(ir_paths)}')
    pairs = {}
    for rgb_path, ir_path in zip(rgb_paths, ir_paths):
        if rgb_path.stem != ir_path.stem:
            raise ValueError(f'validation RGB/IR stem mismatch: {rgb_path.name} vs {ir_path.name}')
        if not rgb_path.is_file() or not ir_path.is_file():
            raise FileNotFoundError(f'missing validation pair: {rgb_path}, {ir_path}')
        if rgb_path.stem in pairs:
            raise ValueError(f'duplicate validation stem: {rgb_path.stem}')
        pairs[rgb_path.stem] = (rgb_path, ir_path)
    return pairs


def parse_samples(value: str, available: dict[str, tuple[Path, Path]]) -> list[str]:
    stems = [item.strip() for item in value.split(',') if item.strip()]
    if not stems:
        raise ValueError('--samples must contain at least one validation image stem')
    unknown = [stem for stem in stems if stem not in available]
    if unknown:
        raise ValueError(f'unknown validation stem(s): {", ".join(unknown)}')
    if len(set(stems)) != len(stems):
        raise ValueError('--samples must not contain duplicate stems')
    return stems


def prepare_output_dir(path: Path, exist_ok: bool) -> None:
    if path.exists() and not exist_ok:
        raise FileExistsError(f'output directory already exists: {path}; pass --exist-ok to reuse it')
    path.mkdir(parents=True, exist_ok=True)


def load_model(checkpoint: Path, device: torch.device) -> AutoBackend:
    if not checkpoint.is_file():
        raise FileNotFoundError(f'checkpoint does not exist: {checkpoint}')
    model = AutoBackend(str(checkpoint), device=device, fp16=False, fuse=True, verbose=False)
    backbone = unwrap_first_layer(model)
    if not isinstance(backbone, RGBIRDualBackboneCMSSCMDMKP):
        raise TypeError(f'{checkpoint}: expected RGBIRDualBackboneCMSSCMDMKP, got {type(backbone).__name__}')
    return model


def capture_p5(model: AutoBackend, rgb: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
    """Return the model's post-fusion P5 map, including DMKP when enabled."""
    backbone = unwrap_first_layer(model)
    captured = []

    def hook(_module, _inputs, output):
        captured.append(output)

    handle = backbone.register_forward_hook(hook)
    try:
        with torch.inference_mode():
            model((rgb, ir), augment=False)
    finally:
        handle.remove()
    if len(captured) != 1 or not isinstance(captured[0], (list, tuple)) or len(captured[0]) != 3:
        raise RuntimeError(f'expected one P3/P4/P5 backbone output, got {len(captured)} capture(s)')
    p5 = captured[0][2]
    if p5.ndim != 4 or p5.shape[0] != 1:
        raise RuntimeError(f'expected a single BCHW P5 map, got {tuple(p5.shape)}')
    return p5.detach()


def activation_from_p5(p5: torch.Tensor, output_hw: tuple[int, int]) -> np.ndarray:
    """Compute the positive-channel-mean activation and resize it to input geometry."""
    activation = torch.relu(p5.float()).mean(dim=1, keepdim=True)
    activation = F.interpolate(activation, size=output_hw, mode='bilinear', align_corners=False)
    return activation[0, 0].cpu().numpy()


def normalize_row(activations: list[np.ndarray]) -> tuple[list[np.ndarray], float]:
    """Apply one robust scale to all four model maps of a sample for display only."""
    scale = float(np.quantile(np.concatenate([item.ravel() for item in activations]), 0.99))
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    return [np.clip(item / scale, 0.0, 1.0) for item in activations], scale


def tensor_to_rgb(tensor: torch.Tensor) -> np.ndarray:
    return tensor[0].float().permute(1, 2, 0).cpu().numpy().clip(0.0, 1.0)


def tensor_to_gray(tensor: torch.Tensor) -> np.ndarray:
    return tensor[0, 0].float().cpu().numpy().clip(0.0, 1.0)


def render_plate(rows: list[dict], output_path: Path) -> None:
    labels = ['RGB', 'IR', 'Baseline', 'CM-SSCM', 'DMKP', 'CM-SSCM + DMKP']
    fig, axes = plt.subplots(len(rows), len(labels), figsize=(15, 2.55 * len(rows)), squeeze=False, layout='constrained')
    image_handle = None
    for row_index, row in enumerate(rows):
        axes[row_index, 0].imshow(row['rgb'])
        axes[row_index, 1].imshow(row['ir'], cmap='gray', vmin=0, vmax=1)
        for column, activation in enumerate(row['activations'], start=2):
            axes[row_index, column].imshow(row['rgb'])
            image_handle = axes[row_index, column].imshow(activation, cmap='turbo', vmin=0, vmax=1, alpha=0.56)
        for column, axis in enumerate(axes[row_index]):
            axis.set_axis_off()
            if row_index == 0:
                axis.set_title(labels[column], fontsize=10, fontweight='bold')
        axes[row_index, 0].set_ylabel(row['stem'], fontsize=10, fontweight='bold', rotation=0, labelpad=33, va='center')
    if image_handle is not None:
        colorbar = fig.colorbar(image_handle, ax=axes[:, 2:].ravel().tolist(), shrink=0.75, pad=0.01)
        colorbar.set_label('P5 positive-channel-mean activation (row-normalized)', fontsize=9)
    fig.suptitle('DroneVehicle validation: P5 RGB-IR fusion activation', fontsize=13, fontweight='bold')
    fig.savefig(output_path, dpi=300, facecolor='white')
    plt.close(fig)


def main() -> None:
    args = parse_args()
    register_safe_globals()
    prepare_output_dir(args.output_dir, args.exist_ok)
    pairs = read_pairs()
    stems = parse_samples(args.samples, pairs)
    device = select_device(normalize_device(args.device), verbose=False)
    checkpoints = {
        'Baseline': args.baseline_model,
        'CM-SSCM': args.cm_sscm_model,
        'DMKP': args.dmkp_model,
        'CM-SSCM + DMKP': args.combined_model,
    }
    models = {name: load_model(path, device) for name, path in checkpoints.items()}
    rows = []
    row_scales = {}
    for stem in stems:
        pair = pairs[stem]
        # All four models receive exactly this one letterboxed RGB/IR pair.
        first_model = next(iter(models.values()))
        imgsz = check_imgsz(args.imgsz, stride=first_model.stride, min_dim=2)
        rgb, ir, _ = preprocess_batch([pair], tuple(imgsz), first_model)
        raw_maps = [activation_from_p5(capture_p5(model, rgb, ir), tuple(rgb.shape[-2:])) for model in models.values()]
        normalized_maps, scale = normalize_row(raw_maps)
        rows.append({'stem': stem, 'rgb': tensor_to_rgb(rgb), 'ir': tensor_to_gray(ir), 'activations': normalized_maps})
        row_scales[stem] = scale
        print(f'CAPTURED_P5: {stem} input={tuple(rgb.shape)} row_scale_q99={scale:.8g}')

    image_path = args.output_dir / 'dronevehicle_val_p5_fusion_activations.png'
    render_plate(rows, image_path)
    provenance = {
        'split': 'val',
        'sample_stems': stems,
        'rgb_list': str(VAL_RGB_LIST),
        'ir_list': str(VAL_IR_LIST),
        'model_checkpoints': {name: str(path) for name, path in checkpoints.items()},
        'input_size': int(args.imgsz),
        'feature_location': 'RGBIRDualBackboneCMSSCMDMKP output index 2 (P5); includes DMKP only when enabled',
        'activation': 'resize(bilinear, ReLU(P5).mean(channel))',
        'display_normalization': 'per-sample shared q99 across all four raw activation maps; clipped to [0, 1]',
        'row_q99_scales': row_scales,
    }
    metadata_path = args.output_dir / 'dronevehicle_val_p5_fusion_activations.json'
    metadata_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('ACTIVATION_PLATE:', image_path)
    print('ACTIVATION_METADATA:', metadata_path)


if __name__ == '__main__':
    main()
