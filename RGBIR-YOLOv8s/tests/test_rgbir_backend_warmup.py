"""Exercise the CUDA warmup path used after RGB/IR training finishes."""
from pathlib import Path

import pytest
import torch
import yaml

from ultralytics.nn.autobackend import AutoBackend
from ultralytics.nn.tasks import OBBModel


ROOT = Path(__file__).resolve().parents[1]
MODEL_YAML = ROOT / 'ultralytics/cfg/models/v8/yolov8n-obb-rgbir-cmsscm-dmkp.yaml'
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA warmup path')


@requires_cuda
@pytest.mark.parametrize('fp16', [False, True])
def test_cuda_warmup_uses_both_modalities_and_preserves_precision(fp16):
    ir_channels = 1
    cfg = yaml.safe_load(MODEL_YAML.read_text())
    cfg['nc'] = 9
    cfg['backbone'][0][3].append(ir_channels)
    model = OBBModel(cfg, ch=3, verbose=False).eval()
    backend = AutoBackend(model, device=torch.device('cuda:0'), fp16=fp16, fuse=False, verbose=False)
    seen = []
    hook = backend.model.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    try:
        with torch.inference_mode():
            backend.warmup(imgsz=(1, 3, 64, 64))
    finally:
        hook.remove()
    assert len(seen) == 1
    rgb, infrared = seen[0]
    assert tuple(rgb.shape) == (1, 3, 64, 64)
    assert tuple(infrared.shape) == (1, ir_channels, 64, 64)
    assert rgb.device == infrared.device == torch.device('cuda:0')
    assert rgb.dtype == infrared.dtype == (torch.float16 if fp16 else torch.float32)


@requires_cuda
def test_cuda_warmup_keeps_single_modality_models_on_tensor_input():
    cfg = dict(nc=9, backbone=[[-1, 1, 'Conv', [16, 3, 2]]], head=[[[-1], 1, 'OBB', [9, 1]]])
    model = OBBModel(cfg, ch=3, verbose=False).eval()
    backend = AutoBackend(model, device=torch.device('cuda:0'), fuse=False, verbose=False)
    seen = []
    hook = backend.model.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    try:
        with torch.inference_mode():
            backend.warmup(imgsz=(1, 3, 64, 64))
    finally:
        hook.remove()
    assert len(seen) == 1 and isinstance(seen[0], torch.Tensor)
    assert tuple(seen[0].shape) == (1, 3, 64, 64)
