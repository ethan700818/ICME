from __future__ import annotations

import numpy as np
import pytest

from scripts import visualize_dronevehicle_fusion_activations as visualization


def test_normalize_row_uses_one_shared_robust_scale():
    normalized, scale = visualization.normalize_row([
        np.array([[0.0, 1.0]], dtype=np.float32),
        np.array([[2.0, 3.0]], dtype=np.float32),
    ])

    assert scale == pytest.approx(2.97)
    assert normalized[0][0, 1] == pytest.approx(1.0 / 2.97)
    assert normalized[1][0, 1] == 1.0


def test_parse_samples_rejects_unknown_and_duplicate_stems():
    available = {'00001': (None, None), '00002': (None, None)}

    assert visualization.parse_samples('00002, 00001', available) == ['00002', '00001']
    with pytest.raises(ValueError, match='unknown'):
        visualization.parse_samples('00003', available)
    with pytest.raises(ValueError, match='duplicate'):
        visualization.parse_samples('00001,00001', available)
