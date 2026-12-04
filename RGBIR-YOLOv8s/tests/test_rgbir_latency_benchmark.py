"""Checks for the latency protocol and reported speed statistics."""

import math

import pytest
import torch

from scripts.benchmark_rgbir_latency import measure, summarize


def test_summary_uses_inverse_median_latency_and_preserves_tail():
    stats = summarize([1.0, 2.0, 100.0])
    assert stats['median_ms'] == 2.0
    assert stats['median_fps'] == 500.0
    assert stats['mean_ms'] == pytest.approx(103.0 / 3)
    assert stats['serial_fps'] == pytest.approx(3000.0 / 103.0)
    assert stats['p95_ms'] == pytest.approx(90.2)
    assert stats['runs'] == 3


@pytest.mark.parametrize('values', [[], [0.0], [-1.0], [math.nan], [math.inf]])
def test_summary_rejects_invalid_measurements(values):
    with pytest.raises(ValueError):
        summarize(values)


def test_measure_excludes_warmup_and_includes_each_postprocess():
    calls, posts = [], []

    def forward(value):
        calls.append(value)
        return value + 10

    rows = measure(forward, [1, 2], warmup=3, runs=4,
                   device=torch.device('cpu'), postprocess=posts.append)

    assert calls == [1, 2, 1, 1, 2, 1, 2]
    assert posts == [11, 12, 11, 11, 12, 11, 12]
    assert len(rows) == 4
    assert all(row['latency_ms'] > 0 for row in rows)
    assert [row['sample_index'] for row in rows] == [0, 1, 0, 1]
