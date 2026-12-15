from util.math_utils import calculate_destination_coordinates
from .alignment import Alignment
from .rail import Rail
from util.vector2 import Vector2
from util.vector3 import Vector3
import logging
import math
import numpy as np

class AlignmentCalculator:
    def __init__(self):
        self.alignments: list[Alignment] = []

    def create_mainline(self, coords):
        """x, y, z 또는 sta, x, y, z 가변 좌표 리스트로부터 정확한 선형 생성"""
        name = '자선'
        raildata = []

        for i, coord_item in enumerate(coords):
            # 1. 가변 개수 판별 및 station 값 결정
            if len(coord_item) >= 4:
                # [Case A] 4개 이상일 때: 파일 맨 앞의 실제 정밀 station 값을 그대로 사용 (23.1424, 142.55 등)
                current_station = coord_item[0]
            else:
                # [Case B] X, Y, Z 3개만 있을 때: 기존처럼 25m 간격 가상 체인 자동 매칭
                current_station = i * 25

            # 2. 튜플 개수와 상관없이 항상 '뒤에서부터' X, Y, Z 3D 좌표 추출
            # 뒤에서 3번째=X, 뒤에서 2번째=Y, 맨 뒤=Z
            x_val = coord_item[-3]
            y_val = coord_item[-2]
            z_val = coord_item[-1]

            # 3. 객체 빌드 및 리스트 적재
            rail = Rail(station=current_station, railindex=0, rail_x=0.0, rail_y=0.0, object_index=0)
            rail.coord = Vector3(x_val, y_val, z_val)
            raildata.append(rail)

        al = Alignment.from_raildata(name, raildata)
        return al

    def calculate_otherline_coordinates(self, alignments: list[Alignment]):
        # 자선 찾기
        main_alignment = next((a for a in alignments if a.name == '자선'), None)
        if not main_alignment:
            logging.warning('자선이 존재하지 않습니다.')
            return alignments

        # 자선 측점 배열 (가장 가까운 측점 탐색용)
        main_rails = main_alignment.raildata
        main_stations = np.array([rail.station for rail in main_rails], dtype=np.float64)
        if main_stations.size == 0:
            return alignments

        for al in alignments:
            if al.name == '자선' or getattr(al, 'has_world_coords', False):
                continue  # 자선, 좌표가 이미 있는 선로(rail_info.txt) 스킵
            al.raildata = self.densify_rails(al.raildata)
            for rail in al.raildata:
                mainrail = self._find_nearest_rail(main_rails, main_stations, rail.station)
                if mainrail is None:
                    continue
                # 평면좌표: 진행방향 기준 좌측(+90°) / 우측(-90°)으로 rail_x 만큼 이동
                # calculate_destination_coordinates는 라디안을 받으므로 라디안으로 계산
                # (기존 코드는 degree 값을 넘겨 좌표가 엉뚱한 방향으로 계산되는 버그가 있었음)
                angle = mainrail.direction.toradian() + (math.pi / 2 if rail.rail_x < 0 else -math.pi / 2)
                newcoord = calculate_destination_coordinates(
                    Vector2(mainrail.coord.x, mainrail.coord.y),
                    bearing=angle,
                    distance=abs(rail.rail_x)
                )
                new_z = mainrail.coord.z + rail.rail_y
                rail.coord = Vector3(newcoord[0], newcoord[1], new_z)
            al.compute_directions_for_alignment()
        return alignments

    @staticmethod
    def densify_rails(raildata, step=25.0):
        """같은 선로번호의 연속된 .rail 사이를 step 간격으로 채움

        BVE는 두 .rail 명령 사이의 선로 위치(x, y)를 선형 보간합니다.
        기존에는 .rail 명령이 있는 측점에만 점이 생겨, 명령이 띄엄띄엄 있으면
        곡선 구간에서 병행 선로가 직선(현)으로 이어졌습니다.
        .railend 뒤나 선로번호가 바뀌는 곳은 이어지지 않으므로 채우지 않습니다.
        """
        out = []
        for i, r0 in enumerate(raildata):
            out.append(r0)
            if i + 1 >= len(raildata):
                break
            r1 = raildata[i + 1]
            gap = r1.station - r0.station
            if r0.is_end or r0.railindex != r1.railindex or gap <= step:
                continue
            n = int(math.ceil(gap / step - 1e-9))
            for k in range(1, n):
                t = k * step / gap
                out.append(Rail(station=r0.station + k * step, railindex=r0.railindex,
                                rail_x=r0.rail_x + (r1.rail_x - r0.rail_x) * t,
                                rail_y=r0.rail_y + (r1.rail_y - r0.rail_y) * t,
                                object_index=r0.object_index))
        return out

    @staticmethod
    def _find_nearest_rail(main_rails, main_stations, station, tolerance=12.5):
        """station과 가장 가까운 자선 측점을 반환 (허용오차 밖이면 None).

        자선 좌표가 정밀 소수점 측점(예: 23.1424)인 경우에도 25m 단위로 내림된
        배선 측점과 매칭될 수 있도록 dict 정확일치 대신 최근접 탐색을 사용합니다.
        """
        idx = int(np.argmin(np.abs(main_stations - station)))
        if abs(main_stations[idx] - station) > tolerance:
            return None
        return main_rails[idx]
