#!/usr/bin/env python3
"""Run paired RGB-IR OBB inference with CM-SSCM + DMKP."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch

from numpy._core.multiarray import scalar as numpy_scalar

from ultralytics.engine.results import Results
from ultralytics.nn.autobackend import AutoBackend
from ultralytics.nn.modules import (Bottleneck, C2f, Concat, Conv, CrossModalSpatialSemanticComplementaryMapping,
                                    DFL, DirectionalMultiKernelPerception, FeatureSelect, OBB,
                                    RGBIRDualBackbone, RGBIRDualBackboneCMSSCMDMKP, SPPF)
from ultralytics.nn.tasks import OBBModel
from ultralytics.utils import IterableSimpleNamespace, ops
from ultralytics.utils.checks import check_imgsz
from ultralytics.utils.loss import RotatedBboxLoss, v8OBBLoss
from ultralytics.utils.tal import RotatedTaskAlignedAssigner
from ultralytics.utils.torch_utils import select_device

WEIGHT_CANDIDATES = ('best.pt', 'hongwai_best.pt', 'last.pt')
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def register_safe_globals() -> None:
    if hasattr(torch.serialization, 'add_safe_globals'):
        torch.serialization.add_safe_globals([
            OBBModel, Conv, RGBIRDualBackbone, RGBIRDualBackboneCMSSCMDMKP,
            CrossModalSpatialSemanticComplementaryMapping, DirectionalMultiKernelPerception,
            FeatureSelect, C2f, Bottleneck, SPPF,            Concat, DFL, OBB, v8OBBLoss, RotatedBboxLoss, RotatedTaskAlignedAssigner, IterableSimpleNamespace,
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
                print('PREDICT_RESOLVED_MODEL:', candidate)
                return str(candidate)
        raise FileNotFoundError(f'no weight file found in {weights_dir}; tried {", ".join(WEIGHT_CANDIDATES)}')
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run CM-SSCM + DMKP RGB-IR OBB inference.')
    parser.add_argument('--model', required=True, help='Checkpoint or model YAML path (must be explicit).')
    parser.add_argument('--source', required=True, help='RGB image file or directory.')
    parser.add_argument('--source-ir', required=True, help='Paired infrared image file or directory.')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--device', default='0')
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--iou', type=float, default=0.7)
    parser.add_argument('--project', default=str(ROOT / 'runs/obb'))
    parser.add_argument('--name', default='dronevehicle_rgbir_predict')
    parser.add_argument('--save', action='store_true', default=True)
    parser.add_argument('--save-conf', action='store_true', help='Save confidence scores in label txt files.')
    parser.add_argument('--max-samples', type=int, default=0, help='Optional maximum number of RGB-IR pairs to run.')
    parser.add_argument('--max-det', type=int, default=300)
    parser.add_argument('--line-width', type=int, default=None)
    parser.add_argument('--show-labels', action='store_true', default=True)
    parser.add_argument('--show-conf', action='store_true', default=True)
    parser.add_argument('--half', action='store_true', help='Use FP16 inference on CUDA.')
    return parser.parse_args()


def collect_images(path: Path) -> list[Path]:
    """Collect image files from a file or directory."""
    if not path.exists():
        raise FileNotFoundError(f'image source does not exist: {path}')
    if path.is_file():
        if path.suffix.lower() not in IMAGE_EXTS:
            raise FileNotFoundError(f'image source is not a supported image: {path}')
        return [path]
    if path.is_dir():
        return sorted(p for p in path.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    raise FileNotFoundError(f'image source is not a file or directory: {path}')


def index_by_stem(files: list[Path], name: str) -> dict[str, Path]:
    """Index image files by filename stem and reject ambiguous duplicate stems."""
    index = {}
    duplicates = []
    for file in files:
        if file.stem in index:
            duplicates.append(file.stem)
        index[file.stem] = file
    if duplicates:
        preview = ', '.join(sorted(set(duplicates))[:10])
        raise ValueError(f'duplicate {name} image stem(s): {preview}')
    return index


def pair_images(source: Path, source_ir: Path) -> tuple[list[tuple[Path, Path]], int, int]:
    """Pair RGB and IR images by filename stem."""
    rgb_files = collect_images(source)
    ir_files = collect_images(source_ir)
    rgb_by_stem = index_by_stem(rgb_files, 'RGB')
    ir_by_stem = index_by_stem(ir_files, 'IR')
    rgb_only = sorted(set(rgb_by_stem) - set(ir_by_stem))
    ir_only = sorted(set(ir_by_stem) - set(rgb_by_stem))
    if rgb_only or ir_only:
        messages = []
        if rgb_only:
            messages.append(f'missing IR pair for RGB stem(s): {", ".join(rgb_only[:10])}')
        if ir_only:
            messages.append(f'unpaired IR stem(s): {", ".join(ir_only[:10])}')
        raise FileNotFoundError('; '.join(messages))
    pairs = [(rgb_by_stem[stem], ir_by_stem[stem]) for stem in sorted(rgb_by_stem)]
    return pairs, len(rgb_files), len(ir_files)


def unwrap_first_layer(model: AutoBackend):
    """Return the first PyTorch model layer behind AutoBackend."""
    raw = getattr(model, 'model', model)
    if isinstance(raw, torch.nn.ModuleList) and len(raw):
        raw = raw[0]
    seq = getattr(raw, 'model', raw)
    return seq[0] if hasattr(seq, '__len__') and len(seq) else None


def load_rgb(path: Path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(f'RGB image not found or unreadable: {path}')
    return im


def load_ir(path: Path, target_shape: tuple[int, int]) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(f'IR image not found or unreadable: {path}')
    if im.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if im.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        im = cv2.cvtColor(im, code)
    elif im.ndim != 2:
        raise ValueError(f'unsupported IR image shape {im.shape} for {path}')
    if im.dtype != np.uint8:
        im = cv2.normalize(im, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if im.shape[:2] != tuple(target_shape):
        im = cv2.resize(im, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_LINEAR)
    return im


def letterbox_rgb_ir(rgb: np.ndarray, ir: np.ndarray, imgsz: tuple[int, int], auto: bool, stride: int):
    """Apply the same letterbox geometry to RGB and IR inputs."""
    shape = rgb.shape[:2]
    r = min(imgsz[0] / shape[0], imgsz[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = imgsz[1] - new_unpad[0], imgsz[0] - new_unpad[1]
    if auto:
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    dw /= 2
    dh /= 2
    if shape[::-1] != new_unpad:
        rgb = cv2.resize(rgb, new_unpad, interpolation=cv2.INTER_LINEAR)
        ir = cv2.resize(ir, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    rgb = cv2.copyMakeBorder(rgb, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    ir = cv2.copyMakeBorder(ir, top, bottom, left, right, cv2.BORDER_CONSTANT, value=114)
    return rgb, ir


def preprocess_batch(pairs: list[tuple[Path, Path]], imgsz: tuple[int, int], model: AutoBackend):
    rgb0s, rgb_tensors, ir_tensors = [], [], []
    source_shapes = []
    for rgb_path, ir_path in pairs:
        rgb0 = load_rgb(rgb_path)
        load_ir(ir_path, rgb0.shape[:2])
        rgb0s.append(rgb0)
        source_shapes.append(rgb0.shape)
    same_shapes = all(shape == source_shapes[0] for shape in source_shapes) if source_shapes else True
    auto = same_shapes and model.pt
    stride_attr = getattr(model, 'stride', 32)
    stride = int(stride_attr.max() if hasattr(stride_attr, 'max') else stride_attr)
    for (rgb_path, ir_path), rgb0 in zip(pairs, rgb0s):
        ir0 = load_ir(ir_path, rgb0.shape[:2])
        rgb, ir = letterbox_rgb_ir(rgb0, ir0, imgsz, auto=auto, stride=stride)
        rgb = rgb[..., ::-1].transpose((2, 0, 1))
        ir = ir[None]
        rgb_tensors.append(rgb)
        ir_tensors.append(ir)
    rgb_tensor = torch.from_numpy(np.ascontiguousarray(np.stack(rgb_tensors)))
    ir_tensor = torch.from_numpy(np.ascontiguousarray(np.stack(ir_tensors)))
    rgb_tensor = rgb_tensor.to(model.device)
    ir_tensor = ir_tensor.to(model.device)
    rgb_tensor = rgb_tensor.half() if model.fp16 else rgb_tensor.float()
    ir_tensor = ir_tensor.half() if model.fp16 else ir_tensor.float()
    rgb_tensor /= 255
    ir_tensor /= 255
    return rgb_tensor, ir_tensor, rgb0s


def result_label_lines(result: Results, save_conf: bool) -> list[str]:
    boxes = result.obb
    lines = []
    if boxes:
        for d in boxes:
            c, conf = int(d.cls), float(d.conf)
            line = (c, *d.xyxyxyxyn.view(-1).tolist())
            if save_conf:
                line += (conf,)
            lines.append(('%g ' * len(line)).rstrip() % line)
    return lines


def save_label_file(result: Results, txt_path: Path, save_conf: bool) -> None:
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    lines = result_label_lines(result, save_conf)
    txt_path.write_text(('\n'.join(lines) + '\n') if lines else '', encoding='utf-8')


def output_paths(rgb_path: Path, source: Path, save_dir: Path) -> tuple[Path, Path]:
    if source.is_dir():
        try:
            rel = rgb_path.resolve().relative_to(source.resolve())
        except ValueError:
            rel = Path(rgb_path.name)
    else:
        rel = Path(rgb_path.name)
    image_path = save_dir / rel
    txt_path = save_dir / 'labels' / rel.with_suffix('.txt')
    image_path.parent.mkdir(parents=True, exist_ok=True)
    return image_path, txt_path


def sync_time(device: torch.device) -> float:
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return time.perf_counter()


def main() -> None:
    args = parse_args()
    register_safe_globals()
    source = Path(args.source)
    source_ir = Path(args.source_ir)
    pairs, rgb_count, ir_count = pair_images(source, source_ir)
    paired_count = len(pairs)
    if args.max_samples > 0:
        pairs = pairs[:args.max_samples]
    print('PREDICT_RGB_SOURCE:', source, 'count=', rgb_count)
    print('PREDICT_IR_SOURCE:', source_ir, 'count=', ir_count)
    print('PREDICT_PAIRED_IMAGES:', paired_count)
    print('PREDICT_RUN_IMAGES:', len(pairs))
    model_arg = resolve_model_path(args.model)
    device = select_device(normalize_device(args.device), verbose=True)
    model = AutoBackend(model_arg, device=device, fp16=args.half, fuse=True, verbose=True)
    imgsz = check_imgsz(args.imgsz, stride=model.stride, min_dim=2)
    first_layer = unwrap_first_layer(model)
    if not isinstance(first_layer, RGBIRDualBackboneCMSSCMDMKP):
        raise RuntimeError(
            f'model first layer is {type(first_layer).__name__}; expected RGBIRDualBackboneCMSSCMDMKP'
        )
    print('PREDICT_RGBIR_FIRST_LAYER:', type(first_layer).__name__)
    save_dir = Path(args.project) / args.name
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / 'labels').mkdir(parents=True, exist_ok=True)

    tuple_forward_count = 0

    def tuple_forward_hook(_module, inputs):
        nonlocal tuple_forward_count
        x = inputs[0] if inputs else None
        if isinstance(x, (tuple, list)) and len(x) == 2:
            tuple_forward_count += 1

    hook = first_layer.register_forward_pre_hook(tuple_forward_hook)

    preprocess_time = 0.0
    inference_time = 0.0
    postprocess_time = 0.0
    saved_images = 0
    saved_labels = 0
    detections = 0
    results = []
    batch_size = max(args.batch, 1)
    try:
        with torch.inference_mode():
            dummy_rgb = torch.zeros(1, 3, imgsz[0], imgsz[1], device=device)
            dummy_ir = torch.zeros(1, 1, imgsz[0], imgsz[1], device=device)
            dummy_rgb = dummy_rgb.half() if model.fp16 else dummy_rgb.float()
            dummy_ir = dummy_ir.half() if model.fp16 else dummy_ir.float()
            model((dummy_rgb, dummy_ir))
            tuple_forward_count = 0
            for start in range(0, len(pairs), batch_size):
                batch_pairs = pairs[start:start + batch_size]
                t0 = sync_time(device)
                im, im_ir, orig_imgs = preprocess_batch(batch_pairs, tuple(imgsz), model)
                preprocess_time += sync_time(device) - t0

                t0 = sync_time(device)
                preds = model((im, im_ir), augment=False)
                inference_time += sync_time(device) - t0

                t0 = sync_time(device)
                preds = ops.non_max_suppression(preds,
                                                args.conf,
                                                args.iou,
                                                agnostic=False,
                                                max_det=args.max_det,
                                                nc=len(model.names),
                                                rotated=True)
                batch_results = []
                for i, pred in enumerate(preds):
                    rgb_path = batch_pairs[i][0]
                    orig_img = orig_imgs[i]
                    if pred.shape[0]:
                        pred[:, :5] = ops.scale_rboxes(im.shape[2:], pred[:, :5], orig_img.shape)
                    result = Results(orig_img=orig_img, path=str(rgb_path), names=model.names, obb=pred)
                    batch_results.append(result)
                postprocess_time += sync_time(device) - t0

                processed = start + len(batch_pairs)
                per_image_speed = {
                    'preprocess': preprocess_time * 1E3 / max(processed, 1),
                    'inference': inference_time * 1E3 / max(processed, 1),
                    'postprocess': postprocess_time * 1E3 / max(processed, 1),
                }
                for result, (rgb_path, _ir_path) in zip(batch_results, batch_pairs):
                    result.speed = per_image_speed
                    image_path, txt_path = output_paths(rgb_path, source, save_dir)
                    if args.save:
                        plotted = result.plot(line_width=args.line_width,
                                              labels=args.show_labels,
                                              conf=args.show_conf)
                        if cv2.imwrite(str(image_path), plotted):
                            saved_images += 1
                    save_label_file(result, txt_path, args.save_conf)
                    saved_labels += 1
                    detections += len(result)
                    result.save_dir = str(save_dir)
                    results.append(result)
    finally:
        hook.remove()

    n = max(len(pairs), 1)
    print('PREDICT_RGBIR_FORWARD:', 'tuple(img,img_ir)')
    print('PREDICT_RGBIR_FIRST_LAYER_TUPLE_CALLS:', tuple_forward_count)
    print('PREDICT_RESULTS:', len(results))
    print('PREDICT_DETECTIONS:', detections)
    print('PREDICT_SAVED_IMAGES:', saved_images)
    print('PREDICT_SAVED_LABELS:', saved_labels)
    print('PREDICT_SAVE_DIR:', save_dir)
    print('PREDICT_LABEL_DIR:', save_dir / 'labels')
    print('Speed: %.1fms preprocess, %.1fms inference, %.1fms postprocess per image' %
          (preprocess_time * 1E3 / n, inference_time * 1E3 / n, postprocess_time * 1E3 / n))


if __name__ == '__main__':
    main()
