"""Focused tests for the released CM-SSCM + DMKP model."""

from collections import Counter
from pathlib import Path

import torch
import pytest
import yaml

from ultralytics.nn.modules import CrossModalSpatialSemanticComplementaryMapping, DirectionalMultiKernelPerception
from ultralytics.nn.tasks import OBBModel


ROOT = Path(__file__).resolve().parents[1]
MODEL_YAML = ROOT / 'ultralytics/cfg/models/v8/yolov8n-obb-rgbir-cmsscm-dmkp.yaml'


def test_cm_sscm_uses_both_modalities_and_preserves_shape():
    torch.manual_seed(7)
    layer = CrossModalSpatialSemanticComplementaryMapping(16).eval()
    rgb = torch.randn(2, 16, 12, 12)
    infrared = torch.randn(2, 16, 12, 12)

    output = layer(rgb, infrared)

    assert output.shape == rgb.shape
    assert torch.isfinite(output).all()
    assert not torch.allclose(output, layer(rgb, infrared + 1.0))


def test_dmkp_preserves_shape_and_has_all_directional_branches():
    layer = DirectionalMultiKernelPerception(16).eval()
    x = torch.randn(2, 16, 12, 12)

    output = layer(x)
    kernels = {
        child.kernel_size
        for child in layer.modules()
        if isinstance(child, torch.nn.Conv2d) and child.groups == 16
    }

    assert output.shape == x.shape
    assert torch.isfinite(output).all()
    assert {(3, 3), (5, 5), (7, 7), (1, 5), (5, 1), (1, 7), (7, 1)} <= kernels


def test_final_model_builds_for_dronevehicle_and_vedai_and_accepts_paired_inputs():
    for nc in (5, 9):
        model = OBBModel(str(MODEL_YAML), ch=3, nc=nc, verbose=False)
        counts = Counter(type(layer).__name__ for layer in model.modules())
        assert counts['RGBIRDualBackboneCMSSCMDMKP'] == 1
        assert counts['CrossModalSpatialSemanticComplementaryMapping'] == 3
        assert counts['DirectionalMultiKernelPerception'] == 1
        assert counts['OBB'] == 1

        model.eval()
        with torch.no_grad():
            output = model((torch.randn(1, 3, 64, 64), torch.randn(1, 1, 64, 64)))
        assert output[0].shape[0] == 1
        assert torch.isfinite(output[0]).all()


@pytest.mark.parametrize('ratios', [
    (0.25, 0.25, 0.25),
    (0.5, 0.5, 0.5),
    (0.75, 0.75, 0.75),
    (0.75, 0.75, 0.25),
    (0.25, 0.75, 0.75),
    (0.75, 0.25, 0.75),
])
def test_model_yaml_configures_actual_cm_sscm_branch_widths(ratios):
    cfg = yaml.safe_load(MODEL_YAML.read_text())
    cfg['backbone'][0][3].extend([1, list(ratios)])
    model = OBBModel(cfg, ch=3, nc=9, verbose=False).eval()
    backbone = model.model[0]

    assert tuple(backbone.semantic_ratios) == ratios
    for layer, channels, ratio in zip(backbone.cm_sscm, (64, 128, 256), ratios):
        expected = round(channels * ratio)
        assert layer.semantic_channels == expected
        assert layer.spatial_channels == channels - expected
        assert layer.rgb_semantic[0].conv.in_channels == expected
        assert layer.ir_spatial.conv.in_channels == channels - expected

    rgb = torch.randn(2, 3, 64, 64)
    infrared = torch.randn(2, 1, 64, 64)
    outputs = backbone((rgb, infrared))
    sum(output.square().mean() for output in outputs).backward()
    assert [tuple(output.shape) for output in outputs] == [
        (2, 64, 8, 8), (2, 128, 4, 4), (2, 256, 2, 2)]
    for layer in backbone.cm_sscm:
        for branch in (layer.rgb_semantic[0].conv, layer.ir_spatial.conv):
            assert branch.weight.grad is not None
            assert torch.isfinite(branch.weight.grad).all()


@pytest.mark.parametrize('ratios', [(0.5, 0.5), (0.5, 0.5, 0.5, 0.5)])
def test_backbone_rejects_incomplete_scale_ratio_configuration(ratios):
    from ultralytics.nn.modules import RGBIRDualBackboneCMSSCMDMKP

    with pytest.raises(ValueError, match='three'):
        RGBIRDualBackboneCMSSCMDMKP(3, semantic_ratios=ratios)
