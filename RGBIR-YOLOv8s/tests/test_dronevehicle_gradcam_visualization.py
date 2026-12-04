from __future__ import annotations

import numpy as np
import torch

from scripts import visualize_dronevehicle_gradcam as gradcam


def test_select_primary_gt_prefers_largest_oriented_box():
    labels = torch.tensor([
        [0.0, 10.0, 10.0, 4.0, 4.0, 0.0],
        [4.0, 20.0, 20.0, 12.0, 6.0, 0.0],
    ])

    class_id, box, index = gradcam.select_primary_gt(labels)

    assert class_id == 4
    assert index == 1
    assert torch.equal(box, labels[1, 1:])


def test_match_target_uses_same_class_highest_probiou_prediction():
    prediction = torch.tensor([
        [10.0, 40.0, 20.0],  # x
        [10.0, 40.0, 20.0],  # y
        [8.0, 8.0, 8.0],     # w
        [8.0, 8.0, 8.0],     # h
        [0.1, 0.1, 0.1],     # class 0
        [0.2, 0.9, 0.8],     # class 1
        [0.0, 0.0, 0.0],     # angle
    ]).unsqueeze(0)
    gt_box = torch.tensor([40.0, 40.0, 8.0, 8.0, 0.0])

    target = gradcam.match_target_prediction(prediction, class_id=1, gt_box=gt_box)

    assert target.anchor_id == 1
    assert target.class_id == 1
    assert target.score == 0.9
    assert target.probiou > 0.99


def test_output_path_has_independent_arm_and_scale_subdirectories(tmp_path):
    path = gradcam.output_path(tmp_path, 'combined', 'p4', '00001')

    assert path == tmp_path / 'combined' / 'p4' / '00001.jpg'


def test_match_target_ignores_near_zero_score_even_when_probiou_is_highest():
    prediction = torch.tensor([
        [40.0, 42.0],  # x
        [40.0, 40.0],  # y
        [8.0, 8.0],    # w
        [8.0, 8.0],    # h
        [0.1, 0.1],    # class 0
        [1e-6, 0.8],   # class 1
        [0.0, 0.0],    # angle
    ]).unsqueeze(0)
    gt_box = torch.tensor([40.0, 40.0, 8.0, 8.0, 0.0])

    target = gradcam.match_target_prediction(
        prediction,
        class_id=1,
        gt_box=gt_box,
        min_score=0.25,
        min_probiou=0.5,
    )

    assert target.valid
    assert target.anchor_id == 1
    assert target.score == 0.8


def test_target_logit_uses_anchor_source_scale_and_pre_sigmoid_class_channel():
    raw_features = [
        torch.zeros(1, 69, 2, 3),
        torch.zeros(1, 69, 1, 2),
        torch.zeros(1, 69, 1, 1),
    ]
    raw_features[1][0, 66, 0, 1] = 7.5  # 4 * reg_max + class_id, local P4 anchor 1
    target = gradcam.TargetPrediction(
        class_id=2,
        anchor_id=7,  # six P3 anchors followed by P4 local anchor 1
        score=0.9,
        probiou=0.8,
        valid=True,
    )

    logit, scale = gradcam.target_class_logit(raw_features, target, reg_max=16)

    assert scale == 'p4'
    assert logit.item() == 7.5


def test_zero_cam_overlay_preserves_the_original_rgb_image():
    rgb = np.full((4, 5, 3), (0.2, 0.4, 0.6), dtype=np.float32)
    cam = np.zeros((4, 5), dtype=np.float32)
    expected_bgr = np.full((4, 5, 3), (153, 102, 51), dtype=np.uint8)

    rendered = gradcam.render_overlay(rgb, cam, scale=1.0, heatmap_weight=0.30)

    assert np.array_equal(rendered, expected_bgr)


def test_degenerate_cam_is_not_amplified_by_percentile_normalization():
    cam = np.full((8, 8), 1e-18, dtype=np.float32)

    normalized, scale, valid = gradcam.normalize_cam(cam)

    assert not valid
    assert scale == 0.0
    assert np.count_nonzero(normalized) == 0


def test_sparse_positive_cam_uses_positive_values_for_normalization():
    cam = np.zeros((20, 20), dtype=np.float32)
    cam[10, 10] = 2.0

    normalized, scale, valid = gradcam.normalize_cam(cam)

    assert valid
    assert scale == 2.0
    assert normalized[10, 10] == 1.0


def test_cam_localization_metrics_reward_energy_inside_oriented_gt_box():
    cam = np.zeros((20, 20), dtype=np.float32)
    cam[8:12, 8:12] = 1.0
    gt_box = torch.tensor([10.0, 10.0, 6.0, 6.0, 0.0])

    energy_ratio, peak_inside = gradcam.cam_localization_metrics(cam, gt_box)

    assert energy_ratio == 1.0
    assert peak_inside


def test_historical_checkpoint_flags_are_inferred_from_present_modules():
    class HistoricalBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.cm_sscm = torch.nn.ModuleList([torch.nn.Identity()])
            self.dmkp = torch.nn.Conv2d(4, 4, 1)

    flags = gradcam.model_module_flags(HistoricalBackbone())

    assert flags == (True, True)


def test_layercam_keeps_anchor_specific_spatial_gradient_local():
    feature = torch.zeros(1, 2, 3, 3)
    feature[0, :, 0, 0] = 10.0  # stronger unrelated class evidence
    feature[0, :, 1, 1] = 2.0   # selected detector location
    gradient = torch.zeros_like(feature)
    gradient[0, :, 1, 1] = 1.0

    cam = gradcam.compute_cam(feature, gradient, method='layercam')

    assert cam.shape == (1, 1, 3, 3)
    assert cam[0, 0, 1, 1].item() > 0.0
    assert cam[0, 0, 0, 0].item() == 0.0
