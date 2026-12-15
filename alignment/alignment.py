import numpy as np

from .rail import Rail
from .curve import Curve
from util.vector2 import Vector2

class Alignment:
    def __init__(self, name: str):
        self.name = name
        self.raildata: list[Rail] = []
        self.curvedata: list[Curve] = []
        # rail_info.txt 처럼 선로 좌표가 이미 절대좌표로 주어지면 True (오프셋 계산 생략)
        self.has_world_coords = False

    def compute_directions_for_alignment(self):
        """각 측점의 평면(X, Y) 진행 방향 벡터를 계산합니다.

        마지막 측점은 다음 점이 없으므로 직전 구간의 방향을 그대로 사용합니다.
        """
        n = len(self.raildata)
        for i in range(n - 1):
            curr = self.raildata[i]
            nxt = self.raildata[i + 1]
            # 평면 방향이므로 Y 좌표를 사용해야 함 (기존 코드는 Z(표고)를 사용하는 버그가 있었음)
            curr.direction = Vector2(
                x=nxt.coord.x - curr.coord.x,
                y=nxt.coord.y - curr.coord.y
            )
        if n >= 2:
            self.raildata[-1].direction = self.raildata[-2].direction.copy()

    @classmethod
    def from_raildata(cls, name, raildata):
        al = cls(name)
        al.raildata = raildata
        al.compute_directions_for_alignment()
        return al

    # ──────────────────────────────────────────────────────────
    # 🌟 [추가] 반복 작성을 없애줄 강력한 선형 조회 메서드들
    # ──────────────────────────────────────────────────────────

    def get_coord_by_station(self, station: float):
        """
        [거리 ➔ 좌표 조회] 특정 station(m)에 해당하는 3D 좌표를 반환합니다.
        딱 맞는 값이 없으면 가장 가까운 station의 좌표를 찾습니다.
        """
        if not self.raildata:
            return None

        # 1. 모든 rail 객체의 station 리스트와 타겟 간의 절대 오차 계산
        stations = np.array([rail.station for rail in self.raildata])
        closest_idx = np.argmin(np.abs(stations - station))

        # 2. 가장 가까운 rail의 coord 객체 (x, y, z) 반환
        return self.raildata[closest_idx].coord

    def get_station_by_coord(self, x: float, y: float, option=0):
        """
        [좌표 ➔ 거리 조회] 임의의 평면 좌표(X, Y)로부터 선로 선형 상의 정밀 거리를 역산합니다.

        Parameters:
        -----------
        x, y : float
            조회할 타겟 평면 좌표 (선로 위가 아닌 주변 지형 좌표일 수 있음)
        option : int
            0 = 정확히 계산된 선형 상의 정밀 소수점 station 반환 (AutoCAD, Civil3D, Bentley 연동용)
                예: 23.1424, 142.55115...
            1 = alignment 내부에 저장된 가장 가까운 실제 측점 데이터 반환 (반드시 25m 배수)
                예: 25, 150...
        """
        if not self.raildata:
            return None

        # 1. 모든 측점의 X, Y 좌표 배열 추출
        coords = np.array([(rail.coord.x, rail.coord.y) for rail in self.raildata])
        target = np.array([x, y])

        # 2. 일단 가장 가까운 '측점 점(Vertex)'의 인덱스를 찾습니다.
        distances = np.linalg.norm(coords - target, axis=1)
        closest_idx = np.argmin(distances)

        # 3. [핵심] 찾은 점의 전/후 측점(선분)을 탐색하여 선형 상의 '정확한 소수점 위치'를 수학적으로 계산합니다.
        # 인덱스 경계 처리를 하여 적절한 이웃 점을 선택합니다.
        if closest_idx == 0:
            p1_idx, p2_idx = 0, 1
        elif closest_idx == len(self.raildata) - 1:
            p1_idx, p2_idx = len(self.raildata) - 2, len(self.raildata) - 1
        else:
            # 앞의 점과의 거리와 뒤의 점과의 거리를 비교하여 더 가까운 선분을 선택
            d_prev = distances[closest_idx - 1]
            d_next = distances[closest_idx + 1]
            if d_prev < d_next:
                p1_idx, p2_idx = closest_idx - 1, closest_idx
            else:
                p1_idx, p2_idx = closest_idx, closest_idx + 1

        p1 = coords[p1_idx]
        p2 = coords[p2_idx]

        # 선분 벡터 (p1 -> p2)와 타겟 벡터 (p1 -> target) 계산
        v_seg = p2 - p1
        v_target = target - p1

        # 벡터 투영 비율 (t) 계산: 선분 상에 타겟 점이 수직으로 떨어지는 위치 비율 (0.0 ~ 1.0)
        seg_length_sq = np.sum(v_seg ** 2)
        if seg_length_sq > 0:
            t = np.dot(v_target, v_seg) / seg_length_sq
            t = np.clip(t, 0.0, 1.0)  # 선분 바깥으로 나가지 않도록 제한
        else:
            t = 0.0

        # 두 측점 사이의 내삽(Interpolation)을 통해 수학적으로 정확한 소수점 station 산출
        s1 = self.raildata[p1_idx].station
        s2 = self.raildata[p2_idx].station
        exact_station = s1 + t * (s2 - s1)

        # 4. 모드에 따른 최종 결과 분기 처리
        if option == 0:
            # 1️⃣ [정확한 station 반환] AutoCAD, Civil3D 같은 정밀 엔지니어링 툴 대응용 소수점 데이터
            return exact_station

        elif option == 1:
            # 2️⃣ [근접 측점 데이터 반환] 이미 25단위로 이쁘게 들어있는 기존 raildata 내의 측점 값 리턴
            return self.raildata[closest_idx].station

    def get_station_range(self):
        """선형의 시작 station과 끝 station을 튜플로 반환합니다. (UI나 구간 정보 표시용)"""
        if not self.raildata:
            return (0.0, 0.0)
        return (self.raildata[0].station, self.raildata[-1].station)

    def get_total_length(self) -> float:
        """이 선로 선형의 전체 총 연장(m)을 반환합니다."""
        start, end = self.get_station_range()
        return end - start