#!/usr/bin/env python3
"""Export target-valid, matched-head CAM overlays for DroneVehicle validation.

Each CAM is generated at the P3/P4/P5 neck feature directly consumed by the
selected OBB-head anchor.  Targets use pre-sigmoid class logits plus a
differentiable ProbIoU localization term; invalid or degenerate targets retain
the original RGB image and are explicitly recorded in the manifest.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
import cv2

from scripts import visualize_dronevehicle_gradcam_legacy as legacy
from ultralytics.utils.metrics import batch_probiou
from ultralytics.utils.ops import xyxyxyxy2xywhr
from ultralytics.utils.torch_utils import select_device
from scripts.predict_dronevehicle_rgbir_obb import normalize_device, preprocess_batch, register_safe_globals
from ultralytics.utils.checks import check_imgsz

ARMS = legacy.ARMS
ARM_LABELS = legacy.ARM_LABELS
SCALES = legacy.SCALES
select_primary_gt = legacy.select_primary_gt
output_path = legacy.output_path
selected_items = legacy.selected_items
load_model = legacy.load_model

ARM_DEFAULTS = {
    'baseline': ROOT / 'runs/obb/dronevehicle_baseline_formal_seed42_20260807/weights/hongwai_best.pt',
    'cm_sscm': ROOT / 'runs/obb/dronevehicle_cm_sscm_formal_seed42_20260805/weights/hongwai_best.pt',
    'dmkp': ROOT / 'runs/obb/dronevehicle_dmkp_formal_seed42_patience20_20260805/weights/hongwai_best.pt',
    'combined': ROOT / 'runs/obb/dronevehicle_cmsscm_damkp_mosaic05_seed42_retry01_20260731/weights/hongwai_best.pt',
}


@dataclass(frozen=True)
class TargetPrediction:
    class_id: int
    anchor_id: int
    score: float
    probiou: float
    valid: bool = True
    reason: str = ''


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Export matched-head DroneVehicle OBB CAM overlays.')
    parser.add_argument('--samples', default='', help='Optional comma-separated validation stems; default is all validation data.')
    parser.add_argument('--batch', type=int, default=1, help='RGB/IR pairs per CAM batch; use 1 in low-memory environments.')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--device', default='0')
    parser.add_argument('--output-dir', type=Path,
                        default=ROOT / 'runs/obb/dronevehicle_gradcam_matched_head_val_all')
    parser.add_argument('--exist-ok', action='store_true')
    parser.add_argument('--heatmap-weight', type=float, default=0.20)
    parser.add_argument('--min-score', type=float, default=0.25)
    parser.add_argument('--min-probiou', type=float, default=0.50)
    parser.add_argument('--box-target-weight', type=float, default=1.0)
    parser.add_argument('--cam-method', choices=('gradcam', 'layercam'), default='layercam',
                        help='layercam preserves detector-location gradients; gradcam is the strict global-average method.')
    for arm in ARMS:
        parser.add_argument(f'--{arm.replace("_", "-")}-model', type=Path, default=ARM_DEFAULTS[arm])
    args = parser.parse_args()
    if args.batch < 1:
        parser.error('--batch must be positive')
    if not 0.0 < args.heatmap_weight < 1.0:
        parser.error('--heatmap-weight must be between 0 and 1')
    if not 0.0 <= args.min_score <= 1.0:
        parser.error('--min-score must be between 0 and 1')
    if not 0.0 <= args.min_probiou <= 1.0:
        parser.error('--min-probiou must be between 0 and 1')
    if args.box_target_weight < 0.0:
        parser.error('--box-target-weight must be nonnegative')
    return args


def match_target_prediction(prediction: torch.Tensor, class_id: int, gt_box: torch.Tensor,
                            min_score: float = 0.0, min_probiou: float = 0.0) -> TargetPrediction:
    """Select a confident same-class anchor using joint class-score and ProbIoU quality."""
    if prediction.ndim != 3 or prediction.shape[0] != 1 or prediction.shape[1] < 7:
        raise ValueError(f'expected one [B, 4+nc+1, anchors] prediction, got {tuple(prediction.shape)}')
    if class_id < 0 or 4 + class_id >= prediction.shape[1] - 1:
        raise ValueError(f'class_id {class_id} is incompatible with prediction shape {tuple(prediction.shape)}')
    boxes = torch.cat((prediction[0, :4].transpose(0, 1), prediction[0, -1:].transpose(0, 1)), dim=1).detach()
    ious = batch_probiou(gt_box.detach().reshape(1, 5), boxes).reshape(-1)
    scores = prediction[0, 4 + class_id].detach()
    quality = scores * ious.clamp_min(0.0)
    eligible = (scores >= min_score) & (ious >= min_probiou)
    if bool(eligible.any()):
        anchor_id = int(quality.masked_fill(~eligible, -1.0).argmax().item())
        valid, reason = True, ''
    else:
        anchor_id = int(quality.argmax().item())
        valid, reason = False, 'no_confident_gt_match'
    return TargetPrediction(
        class_id=int(class_id),
        anchor_id=anchor_id,
        score=round(float(scores[anchor_id].item()), 6),
        probiou=float(ious[anchor_id].item()),
        valid=valid,
        reason=reason,
    )


def anchor_location(anchor_id: int, raw_features: list[torch.Tensor] | tuple[torch.Tensor, ...]
                    ) -> tuple[int, int, int]:
    """Map a concatenated YOLO anchor index to pyramid index and spatial row/column."""
    if anchor_id < 0:
        raise ValueError(f'anchor_id must be nonnegative, got {anchor_id}')
    offset = 0
    for scale_index, feature in enumerate(raw_features):
        height, width = feature.shape[-2:]
        count = height * width
        if anchor_id < offset + count:
            local = anchor_id - offset
            return scale_index, local // width, local % width
        offset += count
    raise ValueError(f'anchor_id {anchor_id} exceeds {offset} anchors')


def target_class_logit(raw_features: list[torch.Tensor] | tuple[torch.Tensor, ...], target: TargetPrediction,
                       reg_max: int = 16, batch_index: int = 0) -> tuple[torch.Tensor, str]:
    """Return the pre-sigmoid class logit for the selected raw OBB-head anchor."""
    scale_index, row, column = anchor_location(target.anchor_id, raw_features)
    channel = 4 * reg_max + target.class_id
    feature = raw_features[scale_index]
    if batch_index < 0 or batch_index >= feature.shape[0]:
        raise IndexError(f'batch_index {batch_index} is invalid for batch size {feature.shape[0]}')
    if channel >= feature.shape[1]:
        raise ValueError(f'class channel {channel} is invalid for raw feature shape {tuple(feature.shape)}')
    return feature[batch_index, channel, row, column], SCALES[scale_index]


def normalize_cam(cam: np.ndarray, upper_quantile: float = 0.99,
                  minimum_scale: float = 1e-12) -> tuple[np.ndarray, float, bool]:
    """Normalize one CAM independently while refusing to amplify degenerate numerical noise."""
    cam = np.nan_to_num(np.asarray(cam, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    cam = np.maximum(cam, 0.0)
    positive = cam[cam > 0.0]
    scale = float(np.quantile(positive, upper_quantile)) if positive.size else 0.0
    if not math.isfinite(scale) or scale <= minimum_scale:
        return np.zeros_like(cam), 0.0, False
    return np.clip(cam / scale, 0.0, 1.0), scale, True


def render_overlay(rgb_rgb: np.ndarray, cam: np.ndarray, scale: float, heatmap_weight: float) -> np.ndarray:
    """Overlay Jet with CAM-dependent alpha so zero response leaves the RGB image unchanged."""
    rgb_bgr = np.ascontiguousarray((rgb_rgb[..., ::-1] * 255).round().clip(0, 255).astype(np.uint8))
    normalized = np.clip(cam / scale, 0.0, 1.0) if scale > 0.0 else np.zeros_like(cam, dtype=np.float32)
    jet = cv2.applyColorMap(np.uint8(normalized * 255), cv2.COLORMAP_JET)
    alpha = (heatmap_weight * normalized)[..., None].astype(np.float32)
    blended = rgb_bgr.astype(np.float32) * (1.0 - alpha) + jet.astype(np.float32) * alpha
    return np.rint(blended).clip(0, 255).astype(np.uint8)


def cam_localization_metrics(normalized_cam: np.ndarray, gt_box: torch.Tensor) -> tuple[float, bool]:
    """Return CAM energy inside an OBB and whether the CAM peak lies inside that OBB."""
    cam = np.maximum(np.asarray(normalized_cam, dtype=np.float32), 0.0)
    box = gt_box.detach().cpu().float().numpy()
    rectangle = ((float(box[0]), float(box[1])), (float(box[2]), float(box[3])), math.degrees(float(box[4])))
    polygon = np.rint(cv2.boxPoints(rectangle)).astype(np.int32)
    mask = np.zeros(cam.shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, polygon, 1)
    total = float(cam.sum())
    energy_ratio = float(cam[mask.astype(bool)].sum() / total) if total > 0.0 else 0.0
    peak_row, peak_col = np.unravel_index(int(cam.argmax()), cam.shape)
    return energy_ratio, bool(mask[peak_row, peak_col]) if total > 0.0 else False


def compute_cam(feature: torch.Tensor, gradient: torch.Tensor, method: str) -> torch.Tensor:
    """Compute strict Grad-CAM or spatially local LayerCAM from one feature tensor."""
    if feature.shape != gradient.shape or feature.ndim != 4:
        raise ValueError(f'feature and gradient must have the same BCHW shape, got {feature.shape} and {gradient.shape}')
    if method == 'gradcam':
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        return torch.relu((weights * feature).sum(dim=1, keepdim=True))
    if method == 'layercam':
        return torch.relu((torch.relu(gradient) * feature).sum(dim=1, keepdim=True))
    raise ValueError(f'unsupported CAM method: {method}')


def model_module_flags(backbone: torch.nn.Module) -> tuple[bool, bool]:
    """Read current flags, falling back to module structure for historical pickled checkpoints."""
    cm_modules = getattr(backbone, 'cm_sscm', ())
    inferred_cm = bool(len(cm_modules)) if hasattr(cm_modules, '__len__') else False
    dmkp = backbone._modules.get('dmkp', backbone._modules.get('da_mkp'))
    inferred_dmkp = dmkp is not None and not isinstance(dmkp, torch.nn.Identity)
    return bool(getattr(backbone, 'use_cm_sscm', inferred_cm)), bool(getattr(backbone, 'use_dmkp', inferred_dmkp))


def match_global_target_prediction(prediction: torch.Tensor, min_score: float = 0.25) -> TargetPrediction:
    """Return the maximum class-score target for an image with no GT OBB."""
    if prediction.ndim != 3 or prediction.shape[0] != 1 or prediction.shape[1] < 7:
        raise ValueError(f'expected one [B, 4+nc+1, anchors] prediction, got {tuple(prediction.shape)}')
    class_scores = prediction[0, 4:-1]
    flat_index = int(class_scores.reshape(-1).argmax().item())
    class_id, anchor_id = divmod(flat_index, class_scores.shape[1])
    score = round(float(class_scores[class_id, anchor_id].detach().item()), 6)
    return TargetPrediction(class_id, anchor_id, score, float('nan'), score >= min_score,
                            '' if score >= min_score else 'no_confident_prediction')


def letterbox_labels(label_path: Path, original_hw: tuple[int, int], imgsz: tuple[int, int], auto: bool,
                     device: torch.device) -> torch.Tensor:
    """Load normalized OBB labels and apply the inference letterbox geometry."""
    rows = []
    for line in label_path.read_text(encoding='utf-8').splitlines():
        values = [float(value) for value in line.split()]
        if len(values) != 9:
            raise ValueError(f'{label_path}: expected 9 fields, got {len(values)}')
        rows.append(values)
    if not rows:
        return torch.empty((0, 6), dtype=torch.float32, device=device)
    labels = torch.tensor(rows, dtype=torch.float32, device=device)
    height, width = original_hw
    ratio = min(imgsz[0] / height, imgsz[1] / width)
    new_width, new_height = int(round(width * ratio)), int(round(height * ratio))
    pad_width, pad_height = imgsz[1] - new_width, imgsz[0] - new_height
    if auto:
        pad_width %= 32
        pad_height %= 32
    left, top = int(round(pad_width / 2 - 0.1)), int(round(pad_height / 2 - 0.1))
    corners = labels[:, 1:].reshape(-1, 4, 2)
    corners[..., 0] = corners[..., 0] * width * ratio + left
    corners[..., 1] = corners[..., 1] * height * ratio + top
    return torch.cat((labels[:, :1], xyxyxyxy2xywhr(corners)), dim=1)


def gradcam_matched_heads(model, rgb: torch.Tensor, ir: torch.Tensor, gt_labels: list[torch.Tensor],
                          min_score: float, min_probiou: float, box_target_weight: float, cam_method: str
                          ) -> tuple[list[np.ndarray], list[TargetPrediction], list[str], list[float]]:
    """Explain each target at the neck feature that directly feeds its OBB detection scale."""
    captured = []

    def hook(_module, inputs):
        features = tuple(inputs[0])
        for feature in features:
            feature.retain_grad()
        captured.append(features)

    head = model.model.model[-1]
    handle = head.register_forward_pre_hook(hook)
    try:
        model.model.zero_grad(set_to_none=True)
        raw = model((rgb, ir), augment=False)
        prediction = raw[0] if isinstance(raw, (tuple, list)) else raw
        if not isinstance(raw, (tuple, list)) or len(raw) < 2 or not isinstance(raw[1], (tuple, list)):
            raise RuntimeError('OBB Grad-CAM requires decoded predictions and raw head outputs')
        raw_features = raw[1][0]
        targets, objectives, scales = [], [], []
        for index, labels in enumerate(gt_labels):
            if len(labels):
                class_id, gt_box, _ = select_primary_gt(labels)
                target = match_target_prediction(
                    prediction[index:index + 1], class_id, gt_box,
                    min_score=min_score, min_probiou=min_probiou,
                )
            else:
                target = match_global_target_prediction(prediction[index:index + 1], min_score=min_score)
            targets.append(target)
            logit, scale = target_class_logit(raw_features, target, reg_max=head.reg_max, batch_index=index)
            scales.append(scale)
            if target.valid:
                objective = logit
                if len(labels) and box_target_weight:
                    predicted_box = torch.cat((prediction[index, :4, target.anchor_id],
                                               prediction[index, -1:, target.anchor_id]))
                    differentiable_probiou = batch_probiou(gt_box.reshape(1, 5), predicted_box.reshape(1, 5)).reshape(())
                    objective = objective + box_target_weight * differentiable_probiou
                objectives.append(objective)
        if objectives:
            torch.stack(objectives).sum().backward()
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError(f'expected one OBB-input P3/P4/P5 capture, got {len(captured)}')
    maps, positive_fractions = [], []
    for index, (target, scale) in enumerate(zip(targets, scales)):
        scale_index = SCALES.index(scale)
        feature = captured[0][scale_index]
        if not target.valid or feature.grad is None:
            maps.append(np.zeros(tuple(rgb.shape[-2:]), dtype=np.float32))
            positive_fractions.append(0.0)
            continue
        gradient = feature.grad[index:index + 1]
        if not torch.isfinite(gradient).all():
            raise RuntimeError(f'{scale}: non-finite Grad-CAM gradient')
        selected_feature = feature[index:index + 1]
        if cam_method == 'gradcam':
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            pre_relu = (weights * selected_feature).sum(dim=1, keepdim=True)
        else:
            pre_relu = (torch.relu(gradient) * selected_feature).sum(dim=1, keepdim=True)
        positive_fractions.append(float((pre_relu > 0).float().mean().item()))
        cam = F.interpolate(compute_cam(selected_feature, gradient, cam_method), size=tuple(rgb.shape[-2:]),
                            mode='bilinear', align_corners=False)
        maps.append(cam[0, 0].detach().cpu().numpy())
    return maps, targets, scales, positive_fractions


def main() -> None:
    args = parse_args()
    if args.output_dir.exists() and not args.exist_ok:
        raise FileExistsError(f'output directory exists: {args.output_dir}')
    items = selected_items(args.samples)
    register_safe_globals()
    device = select_device(normalize_device(args.device), verbose=False)
    checkpoints = {arm: getattr(args, f'{arm}_model') for arm in ARMS}
    models = {arm: load_model(checkpoint, device) for arm, checkpoint in checkpoints.items()}
    expected_flags = {'baseline': (False, False), 'cm_sscm': (True, False),
                      'dmkp': (False, True), 'combined': (True, True)}
    actual_flags = {}
    for arm, model in models.items():
        backbone = legacy.unwrap_first_layer(model)
        flags = model_module_flags(backbone)
        actual_flags[arm] = {'use_cm_sscm': flags[0], 'use_dmkp': flags[1]}
        if flags != expected_flags[arm]:
            raise ValueError(f'{arm} checkpoint module flags {flags} do not match expected {expected_flags[arm]}')
    for arm in ARMS:
        for scale in SCALES:
            output_path(args.output_dir, arm, scale, 'placeholder').parent.mkdir(parents=True, exist_ok=True)
    imgsz = tuple(check_imgsz(args.imgsz, stride=models['baseline'].stride, min_dim=2))
    rows = []
    try:
        for start in range(0, len(items), args.batch):
            chunk = items[start:start + args.batch]
            rgb, ir, originals = preprocess_batch([pair for _stem, pair in chunk], imgsz, models['baseline'])
            auto = bool(all(image.shape[:2] == originals[0].shape[:2] for image in originals) and models['baseline'].pt)
            labels = [letterbox_labels(rgb_path.with_suffix('.txt'), image.shape[:2], imgsz, auto, device)
                      for (_stem, (rgb_path, _ir_path)), image in zip(chunk, originals)]
            maps, targets, target_scales, positive_fractions = {}, {}, {}, {}
            for arm, model in models.items():
                maps[arm], targets[arm], target_scales[arm], positive_fractions[arm] = gradcam_matched_heads(
                    model, rgb, ir, labels, args.min_score, args.min_probiou, args.box_target_weight, args.cam_method)
            rgb_images = rgb.detach().float().permute(0, 2, 3, 1).cpu().numpy().clip(0.0, 1.0)
            for index, (stem, (rgb_path, ir_path)) in enumerate(chunk):
                if len(labels[index]):
                    gt_class, gt_box, gt_index = select_primary_gt(labels[index])
                    gt_box_text = ' '.join(f'{value:.6g}' for value in gt_box.detach().cpu().tolist())
                    target_source = 'gt_matched'
                else:
                    gt_class, gt_index, gt_box_text, target_source = -1, -1, '', 'empty_label_fallback'
                row = {
                    'stem': stem, 'rgb_path': str(rgb_path), 'ir_path': str(ir_path),
                    'target_source': target_source, 'primary_gt_index': gt_index, 'primary_gt_class_id': gt_class,
                    'primary_gt_xywhr': gt_box_text,
                }
                common_valid = True
                for arm in ARMS:
                    target = targets[arm][index]
                    target_scale = target_scales[arm][index]
                    normalized, q99, cam_valid = normalize_cam(maps[arm][index])
                    valid = bool(target.valid and cam_valid)
                    common_valid &= valid
                    if len(labels[index]) and valid:
                        energy_in_gt, peak_in_gt = cam_localization_metrics(normalized, gt_box)
                    else:
                        energy_in_gt, peak_in_gt = float('nan'), False
                    row.update({
                        f'{arm}_target_class_id': target.class_id, f'{arm}_target_anchor_id': target.anchor_id,
                        f'{arm}_target_score': f'{target.score:.6g}', f'{arm}_target_probiou': f'{target.probiou:.6g}',
                        f'{arm}_target_scale': target_scale, f'{arm}_target_valid': valid,
                        f'{arm}_invalid_reason': target.reason if not target.valid else ('degenerate_cam' if not cam_valid else ''),
                        f'{arm}_cam_q99': f'{q99:.12g}',
                        f'{arm}_pre_relu_positive_fraction': f'{positive_fractions[arm][index]:.6g}',
                        f'{arm}_energy_in_gt': f'{energy_in_gt:.6g}', f'{arm}_peak_in_gt': peak_in_gt,
                    })
                    path = output_path(args.output_dir, arm, target_scale, stem)
                    image = render_overlay(rgb_images[index], maps[arm][index], q99 if valid else 0.0,
                                           args.heatmap_weight)
                    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                        raise OSError(f'failed to save {path}')
                row['common_valid_target'] = common_valid
                rows.append(row)
            processed = start + len(chunk)
            if processed % 100 == 0 or processed == len(items):
                print(f'GRADCAM_PROGRESS: {processed}/{len(items)}')
        with (args.output_dir / 'manifest.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        metadata = {
            'split': 'val', 'expected_samples': len(items), 'saved_samples': len(rows),
            'expected_images': len(items) * len(ARMS), 'saved_images': len(rows) * len(ARMS), 'arms': ARM_LABELS,
            'scales': list(SCALES), 'model_checkpoints': {arm: str(path) for arm, path in checkpoints.items()},
            'model_module_flags': actual_flags,
            'feature_location': 'Matched P3/P4/P5 neck feature directly consumed by the OBB head.',
            'target_policy': 'Largest GT OBB; joint class-score and ProbIoU matched anchor with explicit validity gates.',
            'target_thresholds': {'min_score': args.min_score, 'min_probiou': args.min_probiou},
            'target_scalar': f'pre-sigmoid class logit + {args.box_target_weight:g} * differentiable ProbIoU',
            'cam_method': args.cam_method,
            'cam_formula': ('ReLU(sum_c(mean_hw(dY/dA_c) * A_c))' if args.cam_method == 'gradcam'
                            else 'ReLU(sum_c(ReLU(dY/dA_c,h,w) * A_c,h,w))'),
            'display_normalization': ('Independent per-model per-image q99 over positive CAM values; '
                                      'values <=1e-12 are rejected as degenerate.'),
            'colormap': 'OpenCV COLORMAP_JET', 'heatmap_weight': args.heatmap_weight,
            'overlay_policy': 'Spatial alpha = heatmap_weight * normalized CAM; zero CAM preserves RGB.',
            'labels_drawn_on_images': False, 'image_format': 'JPEG quality 92', 'manifest': 'manifest.csv',
        }
        (args.output_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    finally:
        for model in models.values():
            del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f'GRADCAM_COMPLETE: {len(rows)}/{len(items)}')


if __name__ == '__main__':
    main()
