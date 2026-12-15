"""옆 트랙과 겹치는 사면 정리 테스트"""
import meshio
import numpy as np

from slope.slope_overlap import track_footprint, trim_slopes_against_tracks
from corridor.track_corridor import _strip_mesh, slope_edge_and_daylight, slope_grid_mesh


def _track(y, z, width=8.0, length=100.0):
    xs = np.arange(0, length + 1, 25.0)
    left = [(x, y + width / 2, z) for x in xs]
    right = [(x, y - width / 2, z) for x in xs]
    return _strip_mesh(left, right), (left, right)


def _slope(edge, dy, dz):
    """선로 가장자리에서 y 방향으로 dy, 높이 dz 만큼 나간 사면"""
    edge = np.asarray(edge, dtype=np.float64)
    day = edge + np.array([0.0, dy, dz])
    n = len(edge)
    faces = [f for i in range(n - 1) for f in ([i, i + n, i + 1], [i + n, i + 1 + n, i + 1])]
    return meshio.Mesh(np.vstack([edge, day]), [("triangle", np.array(faces))])


def test_cut_slope_over_parallel_track_is_trimmed_to_its_edge():
    # 자선 y=0, 병행선 y=-4.3 (우측). 폭 8m → 자선 우측 가장자리 y=-4 는 병행선 안
    main_mesh, (main_l, main_r) = _track(0.0, 100.0)
    side_mesh, (side_l, side_r) = _track(-4.3, 100.0)
    # 자선 우측 절토 사면: 바깥(-y)으로 15m, 10m 올라감 → 병행선 위를 덮음
    right = _slope(main_r, -15.0, 10.0)
    fps = [track_footprint(main_mesh), track_footprint(side_mesh)]
    (out,), trimmed = trim_slopes_against_tracks([right], [0], fps)
    n = len(main_r)
    assert trimmed == n
    np.testing.assert_allclose(out.points[n:], out.points[:n])  # 병행선 안에서 시작 → 0 폭
    assert len(out.cells[0].data) == 0


def test_slope_crossing_gap_stops_at_neighbour_edge():
    # 중심간격 12m, 폭 8m → 사이 4m 틈. 사면은 틈을 건너 옆 트랙 가장자리(y=-8)에서 멈춤
    main_mesh, (main_l, main_r) = _track(0.0, 100.0)
    side_mesh, _ = _track(-12.0, 100.0)
    right = _slope(main_r, -15.0, 10.0)
    (out,), _ = trim_slopes_against_tracks([right], [0], [track_footprint(main_mesh), track_footprint(side_mesh)])
    n = len(main_r)
    np.testing.assert_allclose(out.points[n:, 1], -8.0)
    np.testing.assert_allclose(out.points[n:, 2], 100.0)  # 노반 높이로 수평
    assert len(out.cells[0].data) == 2 * (n - 1)


def test_grade_separated_track_keeps_slope():
    # 옆 트랙이 10m 아래(입체교차) → 사면 유지
    main_mesh, (_, main_r) = _track(0.0, 100.0)
    low_mesh, _ = _track(-12.0, 90.0)
    right = _slope(main_r, -15.0, -10.0)
    (out,), trimmed = trim_slopes_against_tracks([right], [0], [track_footprint(main_mesh), track_footprint(low_mesh)])
    assert trimmed == 0 and out is right


def test_slope_away_from_other_track_is_untouched():
    main_mesh, (main_l, _) = _track(0.0, 100.0)
    side_mesh, _ = _track(-4.3, 100.0)
    left = _slope(main_l, 15.0, 10.0)  # 반대쪽(+y)
    (out,), trimmed = trim_slopes_against_tracks([left], [0], [track_footprint(main_mesh), track_footprint(side_mesh)])
    assert trimmed == 0 and out is left


def test_benched_slope_trimmed_section_becomes_flat():
    # 소단·측구가 있는 다열 사면도 줄인 측점은 단면 전체가 옆 트랙 가장자리까지의 수평선이 됨
    main_mesh, (_, main_r) = _track(0.0, 100.0)
    side_mesh, _ = _track(-12.0, 100.0)
    shape = np.array([[0, 0, 0], [0, 0, -0.5], [0, -0.6, -0.5], [0, -0.6, 0], [0, -8.1, 5], [0, -9.1, 5],
                      [0, -13.6, 8]], dtype=np.float64)
    right = slope_grid_mesh([[np.asarray(e) + d for d in shape] for e in main_r])
    (out,), trimmed = trim_slopes_against_tracks([right], [0], [track_footprint(main_mesh), track_footprint(side_mesh)])
    n = len(main_r)
    assert trimmed == n
    edge, day = slope_edge_and_daylight(out)
    np.testing.assert_allclose(day[:, 1], -8.0)
    np.testing.assert_allclose(day[:, 2], 100.0)
    np.testing.assert_allclose(edge, np.asarray(main_r))
    np.testing.assert_allclose(out.points[:, 2], 100.0)  # 측구·소단 점도 모두 노반 높이
