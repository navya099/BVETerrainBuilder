import math

import pytest

from alignment.calculoatr import AlignmentCalculator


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
