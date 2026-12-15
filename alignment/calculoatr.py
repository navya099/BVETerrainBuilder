from util.vector3 import Vector3
from .alignment import Alignment
from .rail import Rail


class AlignmentCalculator:
    def create_mainline(self, coords):
        """x, y, z 또는 sta, x, y, z 좌표 리스트로부터 자선 선형 생성"""
        raildata = []
        for i, coord_item in enumerate(coords):
            # 4열이면 파일의 실제 측점(소수점 포함)을 그대로, 3열이면 25m 간격으로 매김
            station = coord_item[0] if len(coord_item) >= 4 else i * 25
            x, y, z = coord_item[-3], coord_item[-2], coord_item[-1]
            raildata.append(Rail(station=station, railindex=0, coord=Vector3(x, y, z)))
        return Alignment.from_raildata('자선', raildata)
