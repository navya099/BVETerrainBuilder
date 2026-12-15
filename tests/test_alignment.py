import math

import pytest

from alignment.calculoatr import AlignmentCalculator
from alignment.parser import AlignmentParser


def _straight_coords(n=10, angle_deg=0.0, interval=25.0, with_station=False):
    a = math.radians(angle_deg)
    coords = []
    for i in range(n):
        x = 200000.0 + i * interval * math.cos(a)
        y = 500000.0 + i * interval * math.sin(a)
        z = 50.0 + i * 0.5  # 상승 구배
        coords.append((i * interval, x, y, z) if with_station else (x, y, z))
    return coords


def test_direction_uses_plan_xy_not_elevation():
    al = AlignmentCalculator().create_mainline(_straight_coords(angle_deg=90.0))
    for rail in al.raildata:
        assert rail.direction.todegree() == pytest.approx(90.0)


def test_last_rail_has_direction():
    al = AlignmentCalculator().create_mainline(_straight_coords())
    last = al.raildata[-1].direction
    assert (last.x, last.y) != (0, 0)


@pytest.mark.parametrize("rail_x, expected_dy", [(4.0, -4.0), (-4.0, 4.0)])
def test_otherline_offset_right_and_left(rail_x, expected_dy):
    calc = AlignmentCalculator()
    main = calc.create_mainline(_straight_coords(angle_deg=0.0))
    lines = [
        ",;선로1\n",
        f"25,.rail 1;{rail_x};0.5;0\n",
        f"50,.rail 1;{rail_x};0.5;0\n",
    ]
    others = AlignmentParser().process_lines_to_alginment_data(lines)
    tracks = [main, *others]
    calc.calculate_otherline_coordinates(tracks)

    other = tracks[1]
    for rail in other.raildata:
        base = next(r for r in main.raildata if r.station == rail.station)
        assert rail.coord.x == pytest.approx(base.coord.x)
        assert rail.coord.y == pytest.approx(base.coord.y + expected_dy)
        assert rail.coord.z == pytest.approx(base.coord.z + 0.5)


def test_otherline_matches_fractional_main_stations():
    """자선이 정밀 소수점 측점(4열 좌표)이어도 25m 단위 배선 측점과 매칭되어야 함"""
    calc = AlignmentCalculator()
    coords = [(sta + 0.1424, x, y, z) for sta, x, y, z in _straight_coords(with_station=True)]
    main = calc.create_mainline(coords)
    others = AlignmentParser().process_lines_to_alginment_data([",;선로1\n", "50,.rail 1;3.0;0;0\n"])
    calc.calculate_otherline_coordinates([main, *others])
    rail = others[0].raildata[0]
    assert (rail.coord.x, rail.coord.y) != (0, 0)


def test_parser_returns_flat_alignment_list():
    lines = [
        ",;선로1\n", "0,.rail 1;4.3;0;0\n",
        ",;선로2\n", "0,.rail 2;-4.3;0;0\n", "25,.railtype 2;1\n",
    ]
    result = AlignmentParser().process_lines_to_alginment_data(lines)
    assert [a.name for a in result] == ["선로1", "선로2"]
    assert len(result[1].raildata) == 1  # .railtype은 rail로 파싱되지 않음


def _arc_coords(radius=600.0, n=41):
    """반경 600m 좌곡선 (25m 간격)"""
    coords = []
    for i in range(n):
        a = i * 25.0 / radius
        coords.append((200000.0 + radius * math.sin(a), 500000.0 + radius * (1 - math.cos(a)), 50.0))
    return coords


def test_rails_between_sparse_commands_are_interpolated():
    """.rail 명령이 0, 500 에만 있어도 사이 25m마다 점이 생기고 곡선을 따라가야 함"""
    calc = AlignmentCalculator()
    main = calc.create_mainline(_arc_coords())
    others = AlignmentParser().process_lines_to_alginment_data(
        [",;선로1\n", "0,.rail 1;-4.0;0;0\n", "500,.rail 1;-8.0;0;0\n"])
    calc.calculate_otherline_coordinates([main, *others])

    rails = others[0].raildata
    assert [r.station for r in rails] == [i * 25.0 for i in range(21)]
    by_sta = {r.station: r for r in main.raildata}
    for r in rails:
        m = by_sta[r.station]
        offset = math.hypot(r.coord.x - m.coord.x, r.coord.y - m.coord.y)
        assert offset == pytest.approx(4.0 + 4.0 * r.station / 500, abs=0.3)  # x 선형 보간


def test_interpolation_stops_at_railend_and_index_change():
    lines = [",;선로1\n",
             "0,.rail 1;4;0;0\n", "100,.railend 1;4;0\n",   # 끝난 뒤
             "300,.rail 1;4;0;0\n", "400,.rail 2;4;0;0\n",  # 번호 변경
             "500,.rail 2;4;0;0\n"]
    rails = [r for al in AlignmentParser().process_lines_to_alginment_data(lines) for r in al.raildata]
    assert [r.is_end for r in rails] == [False, True, False, False, False]
    stations = [r.station for r in AlignmentCalculator.densify_rails(rails)]
    assert stations == [0, 25, 50, 75, 100, 300, 400, 425, 450, 475, 500]


def test_block_with_several_rail_indices_is_split():
    """한 배선 블록에 선로번호가 섞여 있으면 번호별 선형으로 나눠야 함 (지그재그 트랙 방지)"""
    lines = [",;호남하선\n",
             "0,.rail 37;15.2;0;0\n", "0,.rail 38;19.5;0;0\n",
             "25,.rail 37;15.2;0;0\n", "25,.rail 38;19.5;0;0\n",
             ",;선로2\n", "0,.rail 2;-4.3;0;0\n"]
    result = AlignmentParser().process_lines_to_alginment_data(lines)
    assert [a.name for a in result] == ["호남하선(37)", "호남하선(38)", "선로2"]
    assert [r.rail_x for r in result[0].raildata] == [15.2, 15.2]
    assert [r.rail_x for r in result[1].raildata] == [19.5, 19.5]
