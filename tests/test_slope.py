import logging

import meshio
import numpy as np
import pytest

from dem.dem_exporter import DEMExporter
from slope.slope_creator import SlopeBuilder


def flat_terrain(z=0.0, size=100.0, cells=10):
    """(0,0)~(size,size) 범위의 높이 z 평탄 지형"""
    n = cells + 1
    xs, ys = np.meshgrid(np.linspace(0, size, n), np.linspace(size, 0, n))
    pts = np.column_stack((xs.ravel(), ys.ravel(), np.full(n * n, z)))
    return meshio.Mesh(pts, [("triangle", DEMExporter.grid_faces(n, n))])


def track_edge(x=50.0, z=5.0, y_from=10.0, y_to=130.0, step=10.0):
    """+y 방향으로 진행하는 선로 가장자리. y > 100 부분은 지형 밖."""
    return [(x, float(y), z) for y in np.arange(y_from, y_to + 1e-9, step)]


def test_fill_slope_inside_terrain_hits_ground():
    edges = track_edge(y_to=90.0)
    slope = SlopeBuilder(flat_terrain()).add_slope(edges, None, slope_ratio=1.5, side="left")
    daylight = slope.points[len(edges):]
    # 성토 5m, 1:1.5 → 좌측(-x)으로 7.5m 나가서 지반(z=0)과 만남
    np.testing.assert_allclose(daylight[:, 0], 50 - 7.5, atol=1e-6)
    np.testing.assert_allclose(daylight[:, 2], 0.0, atol=1e-6)


def test_points_outside_terrain_reuse_neighbor_offset(caplog):
    edges = track_edge()  # y=110~130은 지형 밖
    caplog.set_level(logging.WARNING)
    slope = SlopeBuilder(flat_terrain()).add_slope(edges, None, slope_ratio=1.5, side="left")
    daylight = slope.points[len(edges):]
    # 지형 밖 점도 수평 50m 평판이 아니라 이웃과 같은 사면(7.5m 바깥, 지반 높이)으로 이어져야 함
    np.testing.assert_allclose(daylight[:, 0], 50 - 7.5, atol=1e-6)
    np.testing.assert_allclose(daylight[:, 2], 0.0, atol=1e-6)
    np.testing.assert_allclose(daylight[:, 1], [y for _, y, _ in edges], atol=1e-6)
    assert not caplog.records


def test_cut_slope_goes_up_to_ground():
    edges = track_edge(z=-4.0, y_to=90.0)  # 지반보다 4m 낮음 → 절토
    slope = SlopeBuilder(flat_terrain()).add_slope(edges, None, slope_ratio=1.5, side="right")
    daylight = slope.points[len(edges):]
    np.testing.assert_allclose(daylight[:, 0], 50 + 6.0, atol=1e-6)  # 우측(+x)으로 4*1.5
    np.testing.assert_allclose(daylight[:, 2], 0.0, atol=1e-6)


def test_no_hit_at_all_falls_back_to_flat_50m(caplog):
    edges = track_edge(x=500.0, y_from=500.0, y_to=530.0)  # 지형과 완전히 떨어짐
    caplog.set_level(logging.WARNING)
    slope = SlopeBuilder(flat_terrain()).add_slope(edges, None, slope_ratio=1.5, side="left")
    daylight = slope.points[len(edges):]
    np.testing.assert_allclose(daylight[:, 0], 450.0)
    np.testing.assert_allclose(daylight[:, 2], 5.0)
    assert any("모두 지형과 만나지 않아" in r.message for r in caplog.records)
