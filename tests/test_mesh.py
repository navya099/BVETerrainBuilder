import numpy as np
import meshio
import pytest
import shapely
from shapely import Polygon, box

from dem.dem_exporter import DEMExporter
from terrain.terrain_modifyer import TerrainModifier


def _legacy_grid_faces(rows, cols):
    faces = []
    for i in range(rows - 1):
        for j in range(cols - 1):
            v1 = i * cols + j
            v2, v3 = v1 + 1, v1 + cols
            v4 = v3 + 1
            faces.append([v1, v2, v3])
            faces.append([v2, v4, v3])
    return np.array(faces)


@pytest.mark.parametrize("rows, cols", [(2, 2), (3, 5), (7, 4)])
def test_grid_faces_matches_legacy_loop(rows, cols):
    np.testing.assert_array_equal(DEMExporter.grid_faces(rows, cols), _legacy_grid_faces(rows, cols))


def _grid_mesh(rows=20, cols=20, cell=30.0):
    rng = np.random.default_rng(0)
    xs, ys = np.meshgrid(np.arange(cols) * cell + 200000, -np.arange(rows) * cell + 500000)
    pts = np.column_stack((xs.ravel(), ys.ravel(), rng.random(rows * cols) * 10))
    mesh = meshio.Mesh(pts, [("triangle", DEMExporter.grid_faces(rows, cols))])
    extent = box(200000, 500000 - (rows - 1) * cell, 200000 + (cols - 1) * cell, 500000)
    return mesh, extent


def _signed_areas(mesh):
    t = mesh.points[mesh.cells[0].data]
    return ((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1])
            - (t[:, 1, 1] - t[:, 0, 1]) * (t[:, 2, 0] - t[:, 0, 0])) / 2


def test_clip_removes_exactly_the_polygon_area():
    mesh, extent = _grid_mesh()
    # 격자와 비스듬히 걸쳐 오목한 차집합이 생기는 폴리곤
    poly = Polygon([(200100.5, 499900.3), (200400.7, 499650.2), (200460.1, 499700.9), (200160.2, 499960.4)])
    out = TerrainModifier(mesh).clip(poly)

    areas = _signed_areas(out)
    assert np.all(areas > 0), "모든 삼각형은 CCW 방향이어야 함"
    expected = extent.area - poly.intersection(extent).area
    assert areas.sum() == pytest.approx(expected, rel=1e-9)

    tris = shapely.polygons(out.points[out.cells[0].data][:, :, :2])
    overlap = shapely.area(shapely.intersection(tris, poly)).sum()
    assert overlap == pytest.approx(0.0, abs=1e-6)


def test_clip_keeps_original_heights_outside_polygon():
    mesh, extent = _grid_mesh()
    poly = box(200200, 499700, 200300, 499800)
    out = TerrainModifier(mesh).clip(poly)
    original = {tuple(np.round(p, 6)) for p in mesh.points}
    far = [p for p in out.points if not poly.buffer(30).contains(shapely.Point(p[:2]))]
    assert far and all(tuple(np.round(p, 6)) in original for p in far)


def test_clip_fully_covered_returns_empty_mesh():
    mesh, extent = _grid_mesh(rows=3, cols=3)
    out = TerrainModifier(mesh).clip(extent.buffer(10))
    assert len(out.cells[0].data) == 0


@pytest.mark.parametrize("offset", [0.0, 100.0, -12.5])
def test_terrain_builder_applies_elevation_offset(offset, tmp_path, monkeypatch):
    pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    import config
    from terrain.terrain_builder import TerrainBuilder

    monkeypatch.setattr(config, "DEM_DIR", str(tmp_path))
    band = np.array([[[10, 20, 30], [40, 50, -5]]], dtype=np.int16)

    class FakeDEM:
        def extract_segment(self, seg):
            return band, from_origin(127.0, 37.5, 0.0003, 0.0003)

    mesh = TerrainBuilder(FakeDEM(), (0, 0, 1, 1), elevation_offset=offset).build(1)
    np.testing.assert_allclose(mesh.points[:, 2], band[0].ravel() + offset)


def test_snap_to_edges_closes_gap_along_slope_daylight():
    from terrain.terrain_modifyer import snap_to_edges
    mesh, _ = _grid_mesh()
    # 사면 끝 선: 격자를 비스듬히 가로지르는 3D 꺾은선 (높이는 지형과 무관)
    edge = np.array([[200100.5, 499900.3, 20.0], [200400.7, 499650.2, 30.0], [200460.1, 499700.9, 25.0]])
    poly = Polygon([*edge[:, :2], (200160.2, 499960.4)])
    out = snap_to_edges(TerrainModifier(mesh).clip(poly), [edge])
    line = shapely.LineString(edge[:, :2])
    pts = out.points
    on = shapely.distance(shapely.points(pts[:, :2]), line) < 1e-6
    assert on.sum() > 10
    cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(edge[:, :2], axis=0), axis=1))]
    expect = np.interp(shapely.line_locate_point(line, shapely.points(pts[on, :2])), cum, edge[:, 2])
    np.testing.assert_allclose(pts[on, 2], expect)
    # 선에서 떨어진 정점은 그대로
    far = shapely.distance(shapely.points(pts[:, :2]), line) > 1.0
    original = {tuple(np.round(p, 6)) for p in mesh.points}
    clipped = TerrainModifier(mesh).clip(poly).points
    assert np.allclose(pts[far], clipped[far]) and len(original)
