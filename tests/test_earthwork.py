"""토공 구간을 구조물 경계까지 늘리는 보간 테스트"""
import numpy as np

from util.util import earthwork_sample_params, get_earthwork_sections, interpolate_points

STATIONS = [i * 25.0 for i in range(12)]  # 0 ~ 275


def _sections(structures):
    coords = [(s, 0.0, 0.0) for s in STATIONS]
    return get_earthwork_sections(coords, STATIONS, structures)


def test_short_earthwork_between_bridge_and_tunnel_reaches_both_ends():
    # 교량 50~110, 터널 140~200 → 토공 110~140 사이에 측점은 125 하나뿐
    st = {'bridge': [("교", 50, 110)], 'tunnel': [("굴", 140, 200)]}
    mid = [s for s in _sections(st) if s["indices"] == [5]][0]
    params = earthwork_sample_params(STATIONS, mid["indices"], st)
    pts = interpolate_points([(s, 0.0, s / 10) for s in STATIONS], params)
    np.testing.assert_allclose([p[0] for p in pts], [110, 125, 140])
    np.testing.assert_allclose([p[2] for p in pts], [11, 12.5, 14])  # z도 선형 보간


def test_segment_edges_are_not_extended():
    # 구조물에 닿지 않는 구간 끝(세그먼트 시작/끝)은 그대로
    st = {'bridge': [("교", 100, 160)], 'tunnel': []}
    first, last = _sections(st)
    p_first = earthwork_sample_params(STATIONS, first["indices"], st)
    assert p_first[0] == (0, 0, 0.0)
    assert p_first[-1] == (3, 4, 1.0)  # 교량 시작 100이 측점과 같음 → 측점 100 위치를 끝점으로 추가
    p_last = earthwork_sample_params(STATIONS, last["indices"], st)
    assert p_last[0] == (6, 7, 0.4)  # 교량 끝 160 = 150 + 0.4 × 25
    assert p_last[-1] == (11, 11, 0.0)


def test_boundary_on_station_uses_structure_point():
    # 교량 끝이 측점(100)과 일치 → 그 측점 자체를 경계점으로 사용
    st = {'bridge': [("교", 50, 100)], 'tunnel': []}
    last = _sections(st)[-1]
    assert earthwork_sample_params(STATIONS, last["indices"], st)[0] == (4, 5, 0.0)


def test_boundary_very_close_to_station_is_skipped():
    # 교량 끝 124.8 → 측점 125와 0.2 m 차이 → 퇴화 삼각형 방지를 위해 추가하지 않음
    st = {'bridge': [("교", 50, 124.8)], 'tunnel': []}
    last = _sections(st)[-1]
    assert earthwork_sample_params(STATIONS, last["indices"], st)[0] == (5, 5, 0.0)
