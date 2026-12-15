from util.vector2 import Vector2
from util.vector3 import Vector3


class Rail:
    """선로의 한 측점 (OpenBVE 블록 시작점)"""
    def __init__(self, station: float, railindex: int, coord: Vector3 = None):
        self.station = station
        self.railindex = railindex
        self.coord = coord if coord is not None else Vector3(x=0, y=0, z=0)
        self.direction = Vector2(x=0, y=0)
