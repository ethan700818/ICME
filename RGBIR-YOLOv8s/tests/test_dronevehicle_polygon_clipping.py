"""Regression checks for retaining valid polygons at DroneVehicle crop boundaries."""

from __future__ import annotations

import math

from scripts.render_dronevehicle_polygon_ground_truth import clip_polygon_to_rect


def polygon_area(points):
    return abs(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]))) / 2


def test_clip_polygon_to_rect_preserves_non_degenerate_boundary_polygon():
    """A polygon that previously collapsed after vertex-wise clipping remains drawable."""
    source = [(666.0, -16.0), (594.0, 130.0), (642.0, 147.0), (697.0, -4.0)]

    clipped = clip_polygon_to_rect(source, 0.0, 0.0, 639.0, 511.0)

    assert len(clipped) >= 3
    assert all(0.0 <= x <= 639.0 and 0.0 <= y <= 511.0 for x, y in clipped)
    assert polygon_area(clipped) > 0.0
    assert all(math.dist(a, b) > 1e-6 for a, b in zip(clipped, clipped[1:] + clipped[:1]))
