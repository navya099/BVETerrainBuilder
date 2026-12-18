"""선로 입력 정리: 로컬 좌표 변환, 운반용 레일, 복선 가상 상대선 (alignment/track_input.py)"""
import math

import numpy as np
import pytest

from alignment.rail_info_loader import RailInfoLoader
from alignment.track_input import (GeoReference, carrier_rail_candidates, looks_local, parse_exclude,
                                   virtual_rail_number, virtual_track)


def _straight(n=9, step=25.0):
    """+Y 방향 직선 (BVE 로컬 좌표처럼 (0,0)에서 시작)"""
    return [(i * step, 0.0, i * step, 100.0) for i in range(n)]


def test_georeference_rotates_and_moves_local_coords():
    coords = _straight(3)
    # 동쪽(0°)으로 가도록: 로컬 +Y(90°) → 0°
    tr = GeoReference(x=1000.0, y=2000.0, azimuth=0.0, z=150.0).fit(coords, start_bearing=math.pi / 2)
    out = tr.apply_coords(coords)
    assert out[0] == pytest.approx((0.0, 1000.0, 2000.0, 150.0))
    assert out[2] == pytest.approx((50.0, 1050.0, 2000.0, 150.0))


def test_georeference_bearing_from_points_and_keeps_height():
    coords = [(10.0, 10.0, 5.0), (10.0, 20.0, 6.0)]  # 3열 형식, 방위는 두 점 방향(+Y)
    tr = GeoReference(x=0.0, y=0.0, azimuth=180.0).fit(coords)
    out = tr.apply_coords(coords)
    assert out[1] == pytest.approx((-10.0, 0.0, 6.0))  # 서쪽, 높이 그대로


def test_georeference_transforms_rail_info_lines():
    tr = GeoReference(x=100.0, y=0.0, azimuth=0.0).fit(_straight(2), start_bearing=math.pi / 2)
    lines = tr.apply_rail_lines(["25.0,1,4.8,25.0,101.0,1,1", "헤더,줄"])
    parts = lines[0].split(',')
    assert parts[:2] == ["25.0", "1"] and parts[5:] == ["1", "1"]
    # 로컬 오른쪽(+X) 4.8 m는 동쪽 진행일 때 남쪽(-Y)
    assert [float(p) for p in parts[2:5]] == pytest.approx([125.0, -4.8, 101.0])
    assert lines[1] == "헤더,줄"


@pytest.mark.parametrize("field", ["x", "azimuth"])
def test_georeference_validate(field):
    kw = dict(x=1.0, y=2.0, azimuth=3.0)
    kw[field] = float("nan")
    with pytest.raises(ValueError):
        GeoReference(**kw).validate()


def test_looks_local():
    assert looks_local(_straight())
    assert not looks_local([(0.0, 196077.0, 386927.0, 100.0)])
    assert not looks_local([])


def test_parse_exclude():
    assert parse_exclude(" 110, 200 201,") == {110, 200, 201}
    assert parse_exclude("") == set()
    for bad in ("a", "0", "-3"):
        with pytest.raises(ValueError):
            parse_exclude(bad)


def _rail_lines(rails):
    """rails: {번호: (오른쪽 오프셋, 높이차)} → 직선 노선의 rail_info 행"""
    lines = []
    for i in range(8):
        s = i * 25.0
        lines.append(f"{s},0,0.0,{s},100.0,1,1")
        for r, (off, dz) in rails.items():
            lines.append(f"{s},{r},{off},{s},{100.0 + dz},1,1")
    return lines


def test_carrier_rails_are_detected():
    lines = _rail_lines({1: (4.8, 0.02), 200: (12.0, -5.0), 201: (-14.0, -4.0), 2: (-300.0, -10.0)})
    assert carrier_rail_candidates(lines) == [200, 201]
    assert carrier_rail_candidates(lines, exclude={200}) == [201]


def test_rail_info_loader_excludes_rails():
    lines = _rail_lines({1: (4.8, 0.0), 200: (12.0, -5.0)})
    names = [al.name for al in RailInfoLoader(exclude={200}).parse(lines)]
    assert names == ["선로1"]


def _offsets(al, coords):
    """가상 선로 점의 선로0 기준 오른쪽 오프셋 (직선 +Y 노선)"""
    return [r.coord.x - 0.0 for r in al.raildata]


def test_virtual_track_full_length_on_right():
    coords = _straight()
    tracks = virtual_track(coords, 4.3, +1)
    assert len(tracks) == 1 and tracks[0].name == "선로1"
    al = tracks[0]
    assert [r.station for r in al.raildata] == [c[0] for c in coords]
    assert _offsets(al, coords) == pytest.approx([4.3] * len(coords))
    assert all(r.coord.z == 100.0 for r in al.raildata)
    assert virtual_track(coords, 4.3, -1)[0].raildata[0].coord.x == pytest.approx(-4.3)


def test_virtual_track_skips_where_rail_info_has_the_track():
    coords = _straight(13)
    # rail_info 선로1이 50~150 m에만 있음 (간격 4.5 m, 허용 1.5 m 안)
    lines = [f"{s},1,4.5,{s},100.0,1,1" for s in (50.0, 75.0, 100.0, 125.0)]
    existing = RailInfoLoader().parse(lines)
    tracks = virtual_track(coords, 4.3, +1, existing, rail_no=virtual_rail_number(existing))
    spans = [(al.raildata[0].station, al.raildata[-1].station) for al in tracks]
    # 끝에서 한 측점씩 겹쳐 실제 선로와 이어짐
    assert spans == [(0.0, 50.0), (125.0, 300.0)]
    assert [al.name for al in tracks] == ["선로2-1", "선로2-2"]


def test_virtual_track_not_made_where_real_partner_diverges():
    coords = _straight(13)
    # 선로1이 0~100 m는 4.5 m, 그 뒤로 오른쪽으로 점점 벌어짐 (상·하선 분리)
    lines = [f"{c[0]},1,{4.5 + max(0.0, c[0] - 100.0) * 0.2},{c[2]},100.0,1,1" for c in coords]
    existing = RailInfoLoader().parse(lines)
    assert virtual_track(coords, 4.5, +1, existing) == []
    # 왼쪽으로 벌어지는 선로는 오른쪽 상대선이 아님
    lines = [f"{c[0]},1,{4.5 - max(0.0, c[0] - 100.0) * 0.2},{c[2]},100.0,1,1" for c in coords]
    tracks = virtual_track(coords, 4.5, +1, RailInfoLoader().parse(lines))
    assert [(al.raildata[0].station, al.raildata[-1].station) for al in tracks] == [(100.0, 300.0)]


def test_virtual_track_none_when_fully_covered():
    coords = _straight(5)
    existing = RailInfoLoader().parse([f"{c[0]},1,4.8,{c[2]},100.0,1,1" for c in coords])
    assert virtual_track(coords, 4.8, +1, existing) == []


def test_virtual_track_follows_curve_normal():
    # 반경 500 m 원호 (좌회전)
    R, n = 500.0, 21
    ang = np.linspace(0, 0.5, n)
    coords = [(R * a, R * math.sin(a), R * (1 - math.cos(a)), 0.0) for a in ang]
    al = virtual_track(coords, 5.0, +1)[0]
    # 오른쪽(바깥쪽)이면 원 중심(0, R)에서 R + 5
    d = [math.hypot(r.coord.x, r.coord.y - R) for r in al.raildata[1:-1]]
    assert d == pytest.approx([R + 5.0] * (n - 2), abs=0.01)


def _yard_rail_lines():
    """북쪽(+y) 직선 2000 m. 선로1(상선 +4.3)은 전 구간, 측선 2·3은 800~1200 m 에만 (3번은 1.0 m 낮음)
    선로4는 1500~1550 m 짧은 건넘선, 선로9는 운반용(제외)"""
    lines = []
    for i in range(81):
        s = 25.0 * i
        lines.append(f"{s},0,0.0,{s},100.0,1,1")
        lines.append(f"{s},1,4.3,{s},100.0,1,1")
        lines.append(f"{s},2,-12.0,{s},100.0,{1 if 800 <= s <= 1200 else 0},1")
        lines.append(f"{s},3,-25.0,{s},99.0,{1 if 800 <= s <= 1200 else 0},1")
        lines.append(f"{s},4,8.0,{s},100.0,{1 if 1500 <= s <= 1550 else 0},1")
        lines.append(f"{s},9,-6.0,{s},100.0,1,1")
    return lines


def test_detect_yard_ranges_from_rail_info():
    from alignment.track_input import detect_yard_ranges, format_ranges, parse_ranges
    lines = _yard_rail_lines()
    ranges = detect_yard_ranges(lines, exclude={9})
    assert ranges == [(750.0, 1250.0)]  # 측선 2(같은 높이) + 상선, 앞뒤 50 m. 건넘선(50 m)은 버림
    assert parse_ranges(format_ranges(ranges)) == ranges
    # 운반용 레일을 빼지 않으면 상선과 함께 전 구간이 구내로 보임 → 제외 선로가 중요
    assert detect_yard_ranges(lines) == [(0.0, 2000.0)]
