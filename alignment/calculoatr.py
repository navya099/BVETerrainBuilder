from util.math_utils import calculate_destination_coordinates
from .alignment import Alignment
from .rail import Rail
from util.vector2 import Vector2
from util.vector3 import Vector3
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
            print('자선이 존재하지 않습니다.')
            return alignments

        # station -> mainrail dict 생성
        mainrail_map = {rail.station: rail for rail in main_alignment.raildata}

        for al in alignments:
            if al.name == '자선':
                continue  # 자선 스킵
            for rail in al.raildata:
                mainrail = mainrail_map.get(rail.station)
                if not mainrail:
                    continue
                # 좌표 변환
                #평면좌표
                angle = mainrail.direction.todegree() + (90 if rail.rail_x < 0 else -90)
                newcoord = calculate_destination_coordinates(
                    Vector2(mainrail.coord.x, mainrail.coord.y),
                    bearing=angle,
                    distance=abs(rail.rail_x)
                )
                new_z = mainrail.coord.z + rail.rail_y
                rail.coord = Vector3(newcoord[0], newcoord[1], new_z)
