"""MyAlignment 코리더 기반 트랙/사면 생성 테스트"""
import meshio
import numpy as np
import pytest

pytest.importorskip("myalignment")

from corridor.cross_section import CrossSectionSpec, benched_profile  # noqa: E402
from corridor.track_corridor import (BRIDGE, EARTHWORK, TUNNEL, TrackCorridor, classify_ranges,  # noqa: E402
                                     slope_edge_and_daylight, slope_grid_mesh, track_columns)

PLAIN = CrossSectionSpec(cut_ratio=1.5, fill_ratio=1.5, bench_width=0.0, formation_slope=0.0)  # 수평 노반, 소단 없는 1:1.5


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
    corridor = TrackCorridor("T", stations, coords, {}, 4.0, PLAIN, flat_terrain(), tin_radius=150)
    track, lefts, rights = corridor.build()
    assert len(lefts) == len(rights) == 1
    for slope, sign in ((lefts[0], 1), (rights[0], -1)):  # +x 진행 → 좌측 = +y
        n = len(slope.points) // 2
        edge, day = slope.points[:n], slope.points[n:]
        np.testing.assert_allclose(edge[:, 1], sign * 2.0, atol=1e-6)
        np.testing.assert_allclose(day[:, 2] - edge[:, 2], expected_dz, atol=1e-6)
        np.testing.assert_allclose(np.abs(day[:, 1] - edge[:, 1]), 15.0, atol=1e-6)  # 1:1.5 × 10 m
    # 트랙: 좌/우 가장자리 = 중심 ±2 m, 점 순서 = 좌 n + 중심 n + 우 n
    left, center, right = track_columns(track)
    np.testing.assert_allclose(left[:, 1], 2.0)
    np.testing.assert_allclose(center[:, 1], 0.0)
    np.testing.assert_allclose(right[:, 1], -2.0)
    np.testing.assert_allclose(track.points[:, 2], track_z)  # 노반 기울기 0 → 수평
    assert len(track.cells[0].data) == 4 * (len(left) - 1)


def test_structure_region_has_no_slope_and_boundaries_are_exact():
    stations, coords = _straight(10.0)  # 0 ~ 200
    corridor = TrackCorridor("T", stations, coords, {'bridge': [("교", 60, 140)]}, 4.0, PLAIN,
                             flat_terrain(), tin_radius=150)
    track, lefts, _ = corridor.build()
    assert len(lefts) == 2  # 0~60, 140~200
    ends = sorted(round(float(m.points[i, 0]) + 100, 3) for m in lefts for i in (0, len(m.points) // 2 - 1))
    assert ends == [0.0, 60.0, 140.0, 200.0]  # 사면이 교량 경계 측점에서 정확히 끝남
    n = len(track.points) // 2
    assert sorted(set(np.round(track.points[:n, 0] + 100, 3))) == sorted(
        set([i * 25.0 for i in range(9)] + [60.0, 140.0]))


def _track_face_stations(track):
    """트랙 면이 덮는 측점 구간 중앙 (x + 100 = 측점)"""
    tri = track.points[track.cells[0].data]
    return np.round(tri[:, :, 0].mean(axis=1) + 100, 3)


def test_structure_region_has_no_track_faces():
    stations, coords = _straight(10.0)  # 0 ~ 200
    track, _, _ = TrackCorridor("T", stations, coords, {'bridge': [("교", 60, 140)]}, 4.0, PLAIN,
                                flat_terrain(), tin_radius=150).build()
    mid = _track_face_stations(track)
    assert len(mid) and not ((mid > 60) & (mid < 140)).any()  # 교량 구간 면 없음
    assert (mid < 60).any() and (mid > 140).any()
    # 점은 전 구간 그대로 (외곽선 계산용)
    left, _, _ = track_columns(track)
    assert left[:, 0].min() + 100 == pytest.approx(0.0) and left[:, 0].max() + 100 == pytest.approx(200.0)


def test_track_structure_list_cuts_track_separately():
    # 코리더(사면) 구조물은 80~120, 트랙 없는 구간은 70~130 (갱문 길이만큼 넓음)
    stations, coords = _straight(10.0)
    track, lefts, _ = TrackCorridor("T", stations, coords, {'tunnel': [("터", 80, 120)]}, 4.0, PLAIN,
                                    flat_terrain(), tin_radius=150,
                                    track_structure_list={'tunnel': [("터", 70, 130)]}).build()
    mid = _track_face_stations(track)
    assert not ((mid > 70) & (mid < 130)).any()
    left, _, _ = track_columns(track)
    xs = set(np.round(left[:, 0] + 100, 3))
    assert {70.0, 80.0, 120.0, 130.0} <= xs  # 트랙 끊는 위치에도 단면
    ends = sorted(round(float(m.points[i, 0]) + 100, 3) for m in lefts for i in (0, len(m.points) // 2 - 1))
    assert ends == [0.0, 80.0, 120.0, 200.0]  # 사면은 코리더 구조물 기준


def _saddle_terrain(size=200.0, step=20.0):
    """휜 지형(z = xy/400) + 한 방향 대각선 격자 (점만으로 Delaunay 하면 대각선이 달라지는 경우)"""
    m = flat_terrain(size=size, step=step)
    m.points[:, 2] = 5.0 + m.points[:, 0] * m.points[:, 1] / 400.0 + (m.points[:, 0] / 40.0) ** 2
    return m


def test_slope_daylight_lies_on_terrain_mesh_faces():
    import matplotlib.tri as mtri
    terrain = _saddle_terrain()
    stations, coords = _straight(-3.0, n=7, x0=-75.0)
    _, lefts, rights = TrackCorridor("T", stations, coords, {}, 4.0, PLAIN, terrain, tin_radius=150).build()
    interp = mtri.LinearTriInterpolator(
        mtri.Triangulation(terrain.points[:, 0], terrain.points[:, 1], terrain.cells[0].data), terrain.points[:, 2])
    for mesh in lefts + rights:
        day = slope_edge_and_daylight(mesh)[1]
        np.testing.assert_allclose(day[:, 2], np.ma.filled(interp(day[:, 0], day[:, 1]), np.nan), atol=1e-6)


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
    _, lefts, _ = TrackCorridor("T", stations, coords, {}, 4.0, PLAIN, terrain, tin_radius=150).build()
    n = len(lefts[0].points) // 2
    off = lefts[0].points[n:] - lefts[0].points[:n]
    np.testing.assert_allclose(off[:, 2], -10.0, atol=1e-6)
    np.testing.assert_allclose(off[:, 1], 15.0, atol=1e-6)


# ── 표준횡단: 절토/성토, 소단, 측구 ─────────────────────────────

def _flat(z):
    return [((-1000.0, z), (1000.0, z))]


def _profile(spec, ground_z):
    pts, hit, cut = benched_profile(spec, _flat(ground_z))
    return [(round(d, 6), round(z, 6)) for d, z, _ in pts], hit, cut


def test_benched_profile_fill_and_cut_use_own_ratio_and_benches():
    spec = CrossSectionSpec()  # 절토 1.5, 성토 1.8, 소단 1 m / 5 m
    # 성토 12 m: 5 m마다 소단 2개
    assert _profile(spec, -12.0) == ([(0, 0), (9, -5), (10, -5), (19, -10), (20, -10), (23.6, -12)], True, False)
    # 절토 7 m: 소단 1개
    assert _profile(spec, 7.0) == ([(0, 0), (7.5, 5), (8.5, 5), (11.5, 7)], True, True)
    # 소단 높이 이하 → 소단 없음
    assert _profile(spec, -3.0) == ([(0, 0), (5.4, -3)], True, False)
    # 소단 폭 0 → 한 사면
    assert _profile(CrossSectionSpec(bench_width=0.0), -12.0) == ([(0, 0), (21.6, -12)],
                                                                  True, False)


def test_benched_profile_daylight_on_bench():
    # 지반이 정확히 소단 높이 → 첫 사면 끝에서 만남
    assert _profile(CrossSectionSpec(), 5.0) == ([(0, 0), (7.5, 5)], True, True)


SIMPLE_DITCH = CrossSectionSpec(ditch=True, ditch_inner_wall=0, ditch_outer_wall=0, ditch_outer_rise=0,
                                ditch_berm_width=0)


def test_benched_profile_simple_ditch_only_in_cut():
    assert _profile(SIMPLE_DITCH, 3.0) == ([(0, 0), (0, -0.5), (0.6, -0.5), (0.6, 0), (5.1, 3)], True, True)
    assert _profile(SIMPLE_DITCH, -3.0) == ([(0, 0), (5.4, -3)], True, False)  # 성토는 측구 없음


def test_benched_profile_detail_a_ditch():
    # 표준횡단도 상세 "A": 안쪽 벽 0.2, 수로 0.6×0.5, 바깥 벽 0.3 이고 노반보다 0.7 높음
    spec = CrossSectionSpec(ditch=True, ditch_berm_width=0.0)
    pts, hit, cut = _profile(spec, 3.0)
    assert hit and cut
    assert pts == [(0, 0), (0.2, 0), (0.2, -0.5), (0.8, -0.5), (0.8, 0.7), (1.1, 0.7), (4.55, 3)]


def test_benched_profile_ditch_berm_before_cut_slope():
    # 표준횡단도: 바깥 벽 윗면 ~ 절토 사면 시작 1.0 m, 측구 쪽으로 -5% (바깥으로 0.05 m 오르막)
    pts, hit, cut = _profile(CrossSectionSpec(ditch=True), 3.0)
    assert hit and cut
    assert pts[5:] == [(1.1, 0.7), (2.1, 0.75), (5.475, 3)]
    # 평탄부 도중에 지반(0.72)과 만나면 거기서 끝
    pts, _, _ = _profile(CrossSectionSpec(ditch=True), 0.72)
    assert pts[5:] == [(1.1, 0.7), (1.5, 0.72)]
    # 어깨 0.5 m (-3%) 뒤에 측구
    pts, _, _ = _profile(CrossSectionSpec(ditch=True, ditch_offset=0.5), 3.0)
    assert pts[:3] == [(0, 0), (0.5, -0.015), (0.7, -0.015)]
    assert pts[5:7] == [(1.3, 0.685), (1.6, 0.685)]


def test_benched_profile_ditch_outer_wall_lowered_to_ground():
    # 지반(0.3)이 바깥 벽 윗면(0.7)보다 낮으면 바깥 벽을 지반 높이까지 낮추고 거기서 끝남
    pts, hit, cut = _profile(CrossSectionSpec(ditch=True), 0.3)
    assert hit and cut
    assert pts[-3:] == [(0.8, -0.5), (0.8, 0.3), (1.1, 0.3)]


def test_benched_profile_ditch_omitted_when_ground_below_inner_top():
    # 노반 끝은 절토(지반 0.2)지만 측구 바깥 벽 위치에서 지반이 안쪽 벽 윗면보다 낮음(-0.2)
    # → 그 측점은 측구를 생략하고 노반 끝에서 바로 절토 사면
    ground = [((-10.0, 0.2), (0.5, 0.2)), ((0.5, 0.2), (1.1, -0.2)), ((1.1, -0.2), (50.0, -0.2))]
    pts, hit, cut = benched_profile(CrossSectionSpec(ditch=True), ground)
    pts = [(round(d, 6), round(z, 6)) for d, z, _ in pts]
    assert hit and cut
    assert pts == [(0, 0), (0.3, 0.2)]  # 1:1.5 로 0.2 m 올라가 지반(0.2)과 만남


def test_benched_profile_without_ground_is_marked_missed():
    pts, hit, cut = benched_profile(CrossSectionSpec(), [])
    assert not hit and not cut
    assert [(d, z) for d, z, _ in pts] == [(0.0, 0.0), (9.0, -5.0)]


def test_corridor_builds_benched_slope_grid():
    stations, coords = _straight(12.0)  # 성토 12 m
    _, lefts, rights = TrackCorridor("T", stations, coords, {}, 4.0, CrossSectionSpec(formation_slope=0.0),
                                     flat_terrain(), tin_radius=150).build()
    col = lefts[0].point_data["slope_col"]
    assert col.max() == 5  # 노반 끝 + 꺾은점 5개
    n = len(stations)
    pts = lefts[0].points.reshape(6, n, 3)  # 열 × 측점
    np.testing.assert_allclose(pts[:, 0, 1] - 2.0, [0, 9, 10, 19, 20, 23.6], atol=1e-6)
    np.testing.assert_allclose(pts[:, 0, 2], [12, 7, 7, 2, 2, 0], atol=1e-6)
    edge, day = slope_edge_and_daylight(rights[0])
    np.testing.assert_allclose(day[:, 1], -2.0 - 23.6, atol=1e-6)
    np.testing.assert_allclose(day[:, 2], 0.0, atol=1e-6)


def test_slope_grid_mesh_pads_sections_with_fewer_points():
    a = [np.array([0, 0, 0.0]), np.array([0, 9, -5.0]), np.array([0, 10, -5.0]), np.array([0, 13.6, -7.0])]
    b = [np.array([25, 0, 0.0]), np.array([25, 5.4, -3.0])]
    mesh = slope_grid_mesh([a, b])
    edge, day = slope_edge_and_daylight(mesh)
    np.testing.assert_allclose(day, [[0, 13.6, -7], [25, 5.4, -3]])
    np.testing.assert_allclose(edge, [[0, 0, 0], [25, 0, 0]])
    tri = mesh.points[mesh.cells[0].data]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    assert len(tri) == 4 and np.all(area > 1e-9)  # 반복점으로 생기는 퇴화 삼각형은 제외


def test_cross_section_spec_validation():
    CrossSectionSpec().validate()
    for bad in (dict(cut_ratio=0), dict(fill_ratio=-1), dict(bench_width=-0.1), dict(bench_height=0),
                dict(ditch=True, ditch_depth=0), dict(ditch=True, ditch_outer_wall=-0.1),
                dict(formation_slope=25)):
        with pytest.raises(ValueError):
            CrossSectionSpec(**bad).validate()
    CrossSectionSpec(ditch=False, ditch_depth=0).validate()  # 측구를 안 쓰면 치수는 검사 안 함


def test_formation_slope_lowers_edges_and_slope_starts_there():
    stations, coords = _straight(10.0)
    spec = CrossSectionSpec(cut_ratio=1.5, fill_ratio=1.5, bench_width=0.0, formation_slope=-3.0)
    track, lefts, _ = TrackCorridor("T", stations, coords, {}, 4.0, spec, flat_terrain(), tin_radius=150).build()
    left, center, right = track_columns(track)
    np.testing.assert_allclose(center[:, 2], 10.0)
    np.testing.assert_allclose(left[:, 2], 10.0 - 0.06, atol=1e-9)  # 반폭 2 m × 3%
    np.testing.assert_allclose(right[:, 2], 10.0 - 0.06, atol=1e-9)
    edge, day = slope_edge_and_daylight(lefts[0])
    np.testing.assert_allclose(edge, left)
    np.testing.assert_allclose(day[:, 1] - edge[:, 1], 1.5 * 9.94, atol=1e-6)
