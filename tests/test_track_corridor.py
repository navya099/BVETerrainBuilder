"""MyAlignment 코리더 기반 트랙/사면 생성 테스트"""
import meshio
import numpy as np
import pytest

pytest.importorskip("myalignment")

from corridor.track_corridor import BRIDGE, EARTHWORK, TUNNEL, TrackCorridor, classify_ranges  # noqa: E402


def _ranges(start, end, bridges=(), tunnels=()):
    st = {'bridge': [("교", s, e) for s, e in bridges], 'tunnel': [("굴", s, e) for s, e in tunnels]}
    return [(r.kind, r.start, r.end) for r in classify_ranges(start, end, st)]


def test_classify_ranges_splits_earthwork_and_structures():
    assert _ranges(0, 275, bridges=[(50, 110)], tunnels=[(140, 200)]) == [
        (EARTHWORK, 0, 50), (BRIDGE, 50, 110), (EARTHWORK, 110, 140), (TUNNEL, 140, 200), (EARTHWORK, 200, 275)]


def test_classify_ranges_clips_structures_to_range():
    assert _ranges(100, 300, bridges=[(0, 150), (280, 900)]) == [
        (BRIDGE, 100, 150), (EARTHWORK, 150, 280), (BRIDGE, 280, 300)]
    assert _ranges(0, 100) == [(EARTHWORK, 0, 100)]
    assert _ranges(0, 100, tunnels=[(-50, 500)]) == [(TUNNEL, 0, 100)]


def test_classify_ranges_absorbs_tiny_gaps():
    # 교량 끝 110 과 터널 시작 110.3 사이 0.3 m 틈 → 토공 구간 없음
    assert _ranges(0, 300, bridges=[(50, 110)], tunnels=[(110.3, 200)]) == [
        (EARTHWORK, 0, 50), (BRIDGE, 50, 110), (TUNNEL, 110, 200), (EARTHWORK, 200, 300)]


def flat_terrain(z=0.0, size=400.0, step=20.0):
    xs = np.arange(-size, size + 1, step)
    gx, gy = np.meshgrid(xs, xs)
    pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)])
    n = len(xs)
    faces = [[i * n + j, i * n + j + 1, (i + 1) * n + j] for i in range(n - 1) for j in range(n - 1)]
    faces += [[i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j] for i in range(n - 1) for j in range(n - 1)]
    return meshio.Mesh(pts, [("triangle", np.array(faces))])


def _straight(z, n=9, x0=-100.0):
    stations = [i * 25.0 for i in range(n)]
    return stations, [(x0 + s, 0.0, z) for s in stations]


@pytest.mark.parametrize("track_z, expected_dz", [(10.0, -10.0), (-10.0, 10.0)])  # 성토 / 절토
def test_slope_reaches_flat_ground_at_slope_ratio(track_z, expected_dz):
    stations, coords = _straight(track_z)
    corridor = TrackCorridor("T", stations, coords, {}, 4.0, 1.5, flat_terrain(), tin_radius=150)
    track, lefts, rights = corridor.build()
    assert len(lefts) == len(rights) == 1
    for slope, sign in ((lefts[0], 1), (rights[0], -1)):  # +x 진행 → 좌측 = +y
        n = len(slope.points) // 2
        edge, day = slope.points[:n], slope.points[n:]
        np.testing.assert_allclose(edge[:, 1], sign * 2.0, atol=1e-6)
        np.testing.assert_allclose(day[:, 2] - edge[:, 2], expected_dz, atol=1e-6)
        np.testing.assert_allclose(np.abs(day[:, 1] - edge[:, 1]), 15.0, atol=1e-6)  # 1:1.5 × 10 m
    # 트랙: 좌/우 가장자리 = 중심 ±2 m, 점 순서 = 좌 n + 우 n
    n = len(track.points) // 2
    np.testing.assert_allclose(track.points[:n, 1], 2.0)
    np.testing.assert_allclose(track.points[n:, 1], -2.0)
    assert len(track.cells[0].data) == 2 * (n - 1)


def test_structure_region_has_no_slope_and_boundaries_are_exact():
    stations, coords = _straight(10.0)  # 0 ~ 200
    corridor = TrackCorridor("T", stations, coords, {'bridge': [("교", 60, 140)]}, 4.0, 1.5,
                             flat_terrain(), tin_radius=150)
    track, lefts, _ = corridor.build()
    assert len(lefts) == 2  # 0~60, 140~200
    ends = sorted(round(float(m.points[i, 0]) + 100, 3) for m in lefts for i in (0, len(m.points) // 2 - 1))
    assert ends == [0.0, 60.0, 140.0, 200.0]  # 사면이 교량 경계 측점에서 정확히 끝남
    n = len(track.points) // 2
    assert sorted(set(np.round(track.points[:n, 0] + 100, 3))) == sorted(
        set([i * 25.0 for i in range(9)] + [60.0, 140.0]))


def test_slope_outside_terrain_follows_neighbour():
    # 지형이 x <= 60 까지만 있음 → 끝 측점들은 지형 밖 → 이웃 사면 오프셋 사용
    terrain = flat_terrain(size=400.0)
    keep = terrain.points[:, 0] <= 60
    idx = -np.ones(len(terrain.points), dtype=int)
    idx[keep] = np.arange(keep.sum())
    faces = terrain.cells[0].data
    faces = idx[faces[np.all(keep[faces], axis=1)]]
    terrain = meshio.Mesh(terrain.points[keep], [("triangle", faces)])
    stations, coords = _straight(10.0)  # x = -100 ~ 100
    _, lefts, _ = TrackCorridor("T", stations, coords, {}, 4.0, 1.5, terrain, tin_radius=150).build()
    n = len(lefts[0].points) // 2
    off = lefts[0].points[n:] - lefts[0].points[:n]
    np.testing.assert_allclose(off[:, 2], -10.0, atol=1e-6)
    np.testing.assert_allclose(off[:, 1], 15.0, atol=1e-6)
