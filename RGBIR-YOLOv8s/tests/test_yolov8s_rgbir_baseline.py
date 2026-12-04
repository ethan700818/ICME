"""Unit tests for the clean Dual-Stream YOLOv8s RGB-IR baseline (OBB and HBB)."""

from pathlib import Path
import torch

from ultralytics.nn.modules import RGBIRDualBackboneBaseline
from ultralytics.nn.tasks import DetectionModel, OBBModel

ROOT = Path(__file__).resolve().parents[1]
OBB_YAML = ROOT / 'ultralytics/cfg/models/v8/yolov8s-obb-rgbir-baseline.yaml'
HBB_YAML = ROOT / 'ultralytics/cfg/models/v8/yolov8s-rgbir-baseline.yaml'


def test_yolov8s_obb_rgbir_baseline_forward():
    model = OBBModel(str(OBB_YAML), ch=3, nc=5, verbose=False).eval()
    backbone = model.model[0]
    assert isinstance(backbone, RGBIRDualBackboneBaseline)
    assert backbone.out_channels == [128, 256, 512]

    with torch.no_grad():
        out = model((torch.randn(1, 3, 128, 128), torch.randn(1, 1, 128, 128)))
    assert out[0].shape[0] == 1
    assert torch.isfinite(out[0]).all()


def test_yolov8s_hbb_rgbir_baseline_forward():
    model = DetectionModel(str(HBB_YAML), ch=3, nc=6, verbose=False).eval()
    backbone = model.model[0]
    assert isinstance(backbone, RGBIRDualBackboneBaseline)
    assert backbone.out_channels == [128, 256, 512]

    with torch.no_grad():
        out = model((torch.randn(1, 3, 128, 128), torch.randn(1, 1, 128, 128)))
    assert out[0].shape[0] == 1
    assert torch.isfinite(out[0]).all()
