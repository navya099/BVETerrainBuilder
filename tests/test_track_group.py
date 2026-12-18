"""복선 노반 묶음 (corridor/track_group.py)"""
from types import SimpleNamespace

import numpy as np
import pytest

from corridor.track_group import (TrackGroups, lateral_offsets, padded_side_profile, side_profile,
                                  ungrouped_runs)


def _track(points):
    rails = [SimpleNamespace(station=s, coord=SimpleNamespace(x=x, y=y, z=z)) for s, x, y, z in points]
    return SimpleNamespace(raildata=rails, name="t")


def _straight(offset_fn, n=41, z=100.0):
    """북쪽(+y)으로 가는 직선. offset_fn(측점) = 오른쪽(+x) 횡거"""
    return [(25.0 * i, offset_fn(25.0 * i), 25.0 * i, z) for i in range(n)]


def test_side_profile_crown_between_tracks():
    pts = side_profile((4.8,), half_width=4.0, slope=-0.03)
    assert [(round(d, 3), round(z, 4)) for d, z, _ in pts] == [(0, 0), (2.4, 0.072), (4.8, 0), (8.8, -0.12)]
    single = side_profile((), half_width=4.0, slope=-0.03)
    assert [(d, round(z, 4)) for d, z, _ in single] == [(0, 0), (4.0, -0.12)]


def test_padded_profile_collapses_missing_tracks():
    pts = padded_side_profile((), 4.0, -0.03, count=1)
    assert len(pts) == 4 and pts[1] == pts[2] == (0.0, 0.0) and pts[-1][0] == 4.0


def test_lateral_offsets_sign_and_extent():
    main = np.array(_straight(lambda s: 0.0))[:, 1:]
    right = np.array(_straight(lambda s: 4.8, n=21))[:, 1:]          # 0~500 m 만
    left = np.array(_straight(lambda s: -5.0))[:, 1:]
    high = np.array(_straight(lambda s: 4.8, z=110.0))[:, 1:]         # 입체교차
    r = lateral_offsets(main, right)
    assert np.allclose(r[:21], 4.8) and np.isnan(r[22:]).all()
    assert np.allclose(lateral_offsets(main, left), -5.0)
    assert np.isnan(lateral_offsets(main, high)).all()


def test_groups_split_where_tracks_diverge():
    main = _track(_straight(lambda s: 0.0))
    # 0~400 m 간격 4.8, 그 뒤로 벌어져 1000 m 에서 40 m
    other = _track(_straight(lambda s: 4.8 if s <= 400 else 4.8 + (s - 400) * 0.06))
    g = TrackGroups([main, other], track_width=8.0, gap=4.0)
    assert g.offsets_at(200.0) == ((), (pytest.approx(4.8),))
    assert g.offsets_at(1000.0) == ((), ())
    mask = g.grouped(1, [25.0 * i for i in range(41)])
    limit_station = 400 + (12.0 - 4.8) / 0.06  # 간격 12 m (트랙 폭 8 + 틈 4) 까지 묶음
    assert mask[np.array([25.0 * i for i in range(41)]) <= limit_station - 1].all()
    assert not mask[np.array([25.0 * i for i in range(41)]) > limit_station + 1].any()
    assert g.max_counts(0, 1000) == (0, 1)
    tracks, lat = g.partner([100.0, 1000.0])
    assert list(tracks) == [1, 1] and lat[0] == pytest.approx(4.8) and lat[1] == pytest.approx(40.8)


def test_ungrouped_runs_overlap_one_point():
    run = [(25.0 * i, 0, 0, 0) for i in range(10)]
    mask = np.array([True] * 4 + [False] * 6)
    parts = ungrouped_runs(run, mask)
    assert len(parts) == 1 and parts[0][0][0] == 75.0 and parts[0][-1][0] == 225.0
    assert ungrouped_runs(run, np.ones(10, dtype=bool)) == []
    assert ungrouped_runs(run, np.zeros(10, dtype=bool)) == [run]


def test_yard_tracks_chain_by_neighbor_height():
    """정거장 측선: 본선에서 멀어지며 조금씩 낮아져도 바로 안쪽 선로와 간격·높이가 가까우면 계속 묶임"""
    main = _track(_straight(lambda s: 0.0))
    # 선로마다 5 m 간격으로 바깥, 1.5 m 씩 낮아짐 → 셋째 선로는 본선보다 4.5 m 낮음
    yard = [_track(_straight(lambda s, j=j: 5.0 * j, z=100.0 - 1.5 * j)) for j in (1, 2, 3)]
    high = _track(_straight(lambda s: -5.0, z=110.0))  # 입체교차: 묶지 않음
    g = TrackGroups([main, *yard, high], track_width=8.0, gap=4.0)
    left, right = g.offsets_at(500.0)
    assert left == () and right == pytest.approx((5.0, 10.0, 15.0))
    assert g.heights_at(500.0)[1] == pytest.approx((-1.5, -3.0, -4.5))
    assert all(g.grouped(k, [500.0])[0] for k in (1, 2, 3)) and not g.grouped(4, [500.0])[0]
    # 짝 찾기(교량·터널)는 본선과 같은 높이 선로만
    tracks, lat = g.partner([500.0])
    assert tracks[0] == 1 and lat[0] == pytest.approx(5.0)


def test_side_profile_follows_track_heights():
    pts = side_profile((5.0,), half_width=4.0, slope=-0.03, heights=(-2.0,))
    assert [(round(d, 3), round(z, 4)) for d, z, _ in pts] == [(0, 0), (2.5, -0.925), (5.0, -2.0), (9.0, -2.12)]


def test_short_grouped_run_of_diverging_siding_is_dropped():
    """분기 근처에서 잠깐(100 m 미만)만 묶였다가 따로 노반으로 벌어지는 유치선은 처음부터 따로"""
    main = _track(_straight(lambda s: 0.0))
    # 500 m 에서 11 m 로 시작해 1 m 당 0.05 m 씩 벌어짐 → 520 m 에서 12 m 넘음 (묶임 50 m 미만)
    siding = _track([p for p in _straight(lambda s: 11.0 + (s - 500) * 0.05) if p[0] >= 500])
    g = TrackGroups([main, siding], track_width=8.0, gap=4.0)
    assert not g.grouped(1, [500.0, 525.0, 600.0]).any()
    assert g.offsets_at(500.0) == ((), ())
    # 오래 붙어 있는 선로는 그대로 묶임
    long = _track(_straight(lambda s: 5.0 if s <= 400 else 5.0 + (s - 400) * 0.06))
    assert TrackGroups([main, long], track_width=8.0, gap=4.0).grouped(1, [100.0, 400.0]).all()


def test_yard_ranges_group_tracks_across_platform():
    """구내 측점 범위 안: 승강장이 끼어 13 m·20 m 벌어진 같은 높이 선로도 노반 하나. 범위 밖·높이 다르면 따로"""
    main = _track(_straight(lambda s: 0.0))
    a = _track(_straight(lambda s: 13.0))                      # 승강장 건너 13 m
    b = _track(_straight(lambda s: 33.0))                      # 다시 20 m
    low = _track(_straight(lambda s: -14.0, z=99.5))           # 높이 0.5 m 다름
    g = TrackGroups([main, a, b, low], track_width=8.0, gap=4.0, yard_ranges=[(200.0, 600.0)])
    assert g.offsets_at(400.0) == ((), (pytest.approx(13.0), pytest.approx(33.0)))
    assert g.offsets_at(800.0) == ((), ())
    assert g.grouped(1, [400.0, 800.0]).tolist() == [True, False]
    assert not g.grouped(3, [400.0]).any()
    assert TrackGroups([main, a, b], track_width=8.0, gap=4.0).offsets_at(400.0) == ((), ())


def test_parse_ranges():
    from alignment.track_input import parse_ranges
    assert parse_ranges("23000~23800, 0-1500") == [(0.0, 1500.0), (23000.0, 23800.0)]
    assert parse_ranges("") == []
    for bad in ("100", "500-100", "a-b"):
        with pytest.raises(ValueError):
            parse_ranges(bad)
