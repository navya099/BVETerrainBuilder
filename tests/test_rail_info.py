"""BVEParser 산출물(rail_info.txt, bve_alignment.txt) 입력 테스트"""
import pytest

from alignment.rail_info_loader import RailInfoLoader
from coord.coord_io import CoordinateLoader


def _rows(rail, stations, visible=1, drawn=1, x0=1000.0):
    return [f"{s},{rail},{x0 + rail},{2000.0 + s},{50.0},{visible},{drawn}" for s in stations]


def test_route_script_is_rejected():
    """기존 OpenBVE 배선 스크립트는 더 이상 지원하지 않음 → 안내 오류"""
    for lines in ([",;선로1", "0,.rail 1;4.3;0;0"], ["0,.Rail 1;4.3;0;0"]):
        with pytest.raises(ValueError, match="rail_info.txt"):
            RailInfoLoader().parse(lines)


def test_rail_info_groups_by_rail_and_adds_end_point():
    lines = (_rows(0, [0, 25, 50, 75])            # 자선 → 무시
             + _rows(3, [0, 25, 50])              # 0~50 그려짐
             + _rows(3, [75, 100], visible=0))    # 75 = 끝점
    als = RailInfoLoader().parse(lines)
    assert [a.name for a in als] == ["선로3"]
    rails = als[0].raildata
    assert [r.station for r in rails] == [0, 25, 50, 75]
    assert (rails[0].coord.x, rails[0].coord.y, rails[0].coord.z) == (1003.0, 2000.0, 50.0)
    assert (rails[0].direction.x, rails[0].direction.y) == (0.0, 25.0)


def test_rail_info_splits_restarted_rail_and_skips_invisible():
    lines = (_rows(5, [0, 25]) + _rows(5, [50, 75], visible=0)
             + _rows(5, [100, 125, 150]) + _rows(5, [175], visible=0)
             + _rows(100, [0, 25, 50, 75], drawn=0))   # 빈 오브젝트 레일 → 노반 없음
    als = RailInfoLoader().parse(lines)
    assert [a.name for a in als] == ["선로5-1", "선로5-2"]
    assert [r.station for r in als[0].raildata] == [0, 25, 50]
    assert [r.station for r in als[1].raildata] == [100, 125, 150, 175]


def test_rail_info_ignores_single_block_and_unsorted_input():
    lines = _rows(7, [50, 0, 25]) + _rows(8, [0])  # 8번: 점 1개 → 선 못 만듦
    als = RailInfoLoader().parse(list(reversed(lines)))
    assert [a.name for a in als] == ["선로7"]
    assert [r.station for r in als[0].raildata] == [0, 25, 50]


def test_coordinate_loader_reads_bve_alignment(tmp_path, caplog):
    import logging
    caplog.set_level(logging.WARNING)
    f = tmp_path / "bve_alignment.txt"
    f.write_text("측점,X,Y,Z,Bearing,Radius,Cant,Pitch,height\n"
                 "0.0,196077.8672,386927.7737,107.609,1.74,0.0,0.0,0.0,1.0\n"
                 "25.0,196073.48,386952.38,107.609,1.74,-600.0,0.0,0.002,0.0\n", encoding="utf-8")
    assert CoordinateLoader().load(str(f)) == [(0.0, 196077.8672, 386927.7737, 107.609),
                                               (25.0, 196073.48, 386952.38, 107.609)]
    assert not caplog.records  # 헤더 행은 경고 없이 건너뜀


def test_rail_on_top_of_main_line_is_dropped_but_turnout_kept():
    stations = [0, 25, 50, 75]
    main = [f"{s},0,1000.0,{2000.0 + s},50.0,1,1" for s in stations]
    deco = [f"{s},100,1000.1,{2000.0 + s},50.0,1,1" for s in stations[:3]] + ["75,100,1000.1,2075.0,50.0,0,1"]
    turnout = [f"{s},2,{1000.0 + s / 10},{2000.0 + s},50.0,1,1" for s in stations]  # 0에서 갈라짐
    copy = [f"{s},3,{1000.0 + s / 10},{2000.0 + s},50.0,1,1" for s in stations]     # 2번과 같은 위치
    als = RailInfoLoader().parse(main + deco + turnout + copy)
    assert [a.name for a in als] == ["선로2"]
