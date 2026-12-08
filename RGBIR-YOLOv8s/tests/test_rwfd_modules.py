"""Comprehensive unit tests for RWFD-YOLOv8s (M1 + M2 + M3) OBB & HBB models."""

from __future__ import annotations

from pathlib import Path
import sys

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics.nn.modules import (
    HaarDWT2d,
    HaarIDWT2d,
    HFGuidedUpsample,
    IRGaussianPinwheelAdapter,
    ReliabilityGuidedWaveletFusion,
    RGBFrequencyEdgeAdapter,
    RGBIRDualBackboneBaseline,
    RGBIRDualBackboneRWFD,
)
from ultralytics.nn.tasks import DetectionModel, OBBModel
from ultralytics.utils import IterableSimpleNamespace

BASELINE_OBB_YAML = ROOT / 'ultralytics/cfg/models/v8/yolov8s-obb-rgbir-baseline.yaml'
RWFD_OBB_YAML = ROOT / 'ultralytics/cfg/models/v8/yolov8s-obb-rgbir-rwfd.yaml'
RWFD_HBB_YAML = ROOT / 'ultralytics/cfg/models/v8/yolov8s-rgbir-rwfd.yaml'


def test_haar_dwt_idwt_exact_reconstruction_even_and_odd():
    dwt, idwt = HaarDWT2d(), HaarIDWT2d()
    for hw in ((16, 16), (13, 15), (20, 16)):
        x = torch.randn(2, 8, *hw)
        ll, hf = dwt(x)
        recon = idwt(ll, hf, target_size=hw)
        assert recon.shape == x.shape
        assert torch.allclose(recon, x, atol=1e-5), f'DWT/IDWT mismatch for {hw}'


def test_m1_adapters_preserve_shape_and_pretrained_keys():
    x = torch.randn(2, 64, 32, 32, requires_grad=True)
    ir_out = IRGaussianPinwheelAdapter(64)(x)
    rgb_out = RGBFrequencyEdgeAdapter(64)(x)
    assert ir_out.shape == x.shape and rgb_out.shape == x.shape
    (ir_out.sum() + rgb_out.sum()).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Verify all standard YOLOv8 backbone keys in Baseline exist identically in RWFD
    base_bb = RGBIRDualBackboneBaseline(3, channels=(32, 64, 128, 256, 512), repeats=(1, 2, 2, 1))
    rwfd_bb = RGBIRDualBackboneRWFD(3, channels=(32, 64, 128, 256, 512), repeats=(1, 2, 2, 1))
    base_core_keys = {
        k for k in base_bb.state_dict()
        if k.startswith(('rgb_stem', 'rgb_p3', 'rgb_p4', 'rgb_p5', 'ir_stem', 'ir_p3', 'ir_p4', 'ir_p5'))
    }
    rwfd_keys = set(rwfd_bb.state_dict())
    assert base_core_keys <= rwfd_keys, 'M1 broke pretrained backbone key compatibility!'


def test_m2_rgwaf_reliability_alignment_and_gradients():
    for use_global in (False, True):
        for hw in ((16, 16), (13, 15)):
            m2 = ReliabilityGuidedWaveletFusion(32, use_global_lf=use_global)
            rgb = torch.randn(2, 32, *hw, requires_grad=True)
            ir = torch.randn(2, 32, *hw, requires_grad=True)
            fused, hf_fused, (w_rgb, w_ir) = m2(rgb, ir)
            assert fused.shape == rgb.shape
            assert hf_fused.shape[1] == 96
            assert torch.allclose(w_rgb + w_ir, torch.ones_like(w_rgb), atol=1e-5)
            (fused.sum() + hf_fused.sum()).backward()
            assert rgb.grad is not None and torch.isfinite(rgb.grad).all()
            assert ir.grad is not None and torch.isfinite(ir.grad).all()


def test_m3_hf_guided_upsample():
    up = HFGuidedUpsample(c_in=256, c_hf=128)
    x_low = torch.randn(2, 256, 10, 10, requires_grad=True)
    hf = torch.randn(2, 384, 10, 10, requires_grad=True)
    out = up([x_low, hf])
    assert out.shape == (2, 256, 20, 20)
    out.sum().backward()
    assert x_low.grad is not None and hf.grad is not None
    assert torch.isfinite(x_low.grad).all() and torch.isfinite(hf.grad).all()


def test_full_rwfd_obb_and_hbb_forward_backward_and_strip():
    for cls, yml, nc in ((OBBModel, RWFD_OBB_YAML, 5), (DetectionModel, RWFD_HBB_YAML, 6)):
        model = cls(str(yml), ch=3, nc=nc, verbose=False)
        backbone = model.model[0]
        assert isinstance(backbone, RGBIRDualBackboneRWFD)
        assert backbone.aux_distill is not None

        # Multi-resolution eval check (including rectangular and odd P5=13x13)
        model.eval()
        for hw in ((128, 128), (128, 160), (416, 416)):
            with torch.no_grad():
                out = model((torch.randn(1, 3, *hw), torch.randn(1, 1, *hw)))
            assert torch.isfinite(out[0]).all()
            assert backbone.pop_aux_loss() is None, 'Aux loss must be bypassed in eval()'

        # Training mode: verify aux loss fires and backpropagates cleanly
        model.train()
        model.args = IterableSimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
        rgb = torch.randn(2, 3, 128, 128)
        ir = torch.randn(2, 1, 128, 128)
        if cls is OBBModel:
            # 1 synthetic rotated target: [cx, cy, w, h, angle]
            bboxes = torch.tensor([[0.5, 0.5, 0.2, 0.1, 0.3]], dtype=torch.float32)
        else:
            bboxes = torch.tensor([[0.5, 0.5, 0.2, 0.1]], dtype=torch.float32)
        batch = {
            'img': rgb,
            'img_ir': ir,
            'cls': torch.tensor([[0.0]], dtype=torch.float32),
            'bboxes': bboxes,
            'batch_idx': torch.tensor([0.0], dtype=torch.float32),
        }
        loss, loss_items = model.loss(batch)
        assert loss.ndim == 0 and torch.isfinite(loss)
        assert len(loss_items) == 3
        loss.backward()
        assert backbone.pop_aux_loss() is None, 'Aux loss cache must be cleared after loss()'

        # Verify strip_aux_modules() yields identical eval predictions with fewer params
        model.eval()
        probe = (torch.randn(1, 3, 128, 128), torch.randn(1, 1, 128, 128))
        with torch.no_grad():
            before_strip = model(probe)[0].clone()
        p_train = sum(p.numel() for p in model.parameters())
        backbone.strip_aux_modules()
        p_deploy = sum(p.numel() for p in model.parameters())
        assert p_deploy < p_train
        with torch.no_grad():
            after_strip = model(probe)[0]
        assert torch.allclose(before_strip, after_strip, atol=1e-6)


def test_ablation_yaml_toggles():
    cfg = yaml.safe_load(RWFD_OBB_YAML.read_text(encoding='utf-8'))
    # Disable M1, M2, and M3-B via YAML args
    cfg['backbone'][0][3] = [[64, 128, 256, 512, 1024], [3, 6, 6, 3], 1, False, False, False, False, False, False, 4.0, 0.0]
    m = OBBModel(cfg, ch=3, nc=5, verbose=False).eval()
    with torch.no_grad():
        out = m((torch.randn(1, 3, 128, 128), torch.randn(1, 1, 128, 128)))
    assert torch.isfinite(out[0]).all()


if __name__ == '__main__':
    test_haar_dwt_idwt_exact_reconstruction_even_and_odd()
    test_m1_adapters_preserve_shape_and_pretrained_keys()
    test_m2_rgwaf_reliability_alignment_and_gradients()
    test_m3_hf_guided_upsample()
    test_full_rwfd_obb_and_hbb_forward_backward_and_strip()
    test_ablation_yaml_toggles()
    print('ALL RWFD MODULE TESTS PASSED!')
