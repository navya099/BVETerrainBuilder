import config
from shapely import Point

class CoordinateProcessor:
    """좌표처리 클래스"""
    def __init__(self):
        self.coords = None

    def sample(self, read_coords):
        """좌표 샘플링"""
        xy_list = self.sampling_coords(read_coords, config.SEGMENT_SPACING_M, config.BASE_INTERVAL_M)
        xyz_list = self.sampling_coords_with_z(read_coords, config.SEGMENT_SPACING_M, config.BASE_INTERVAL_M)
        return xy_list, xyz_list

    def sampling_coords(self, coords: list, distance_m: int, base_interval_m: int = 25):
        """
        coords: [(x,y,z), ...] 또는 [(sta,x,y,z), ...] 가변 대응
        distance_m: 샘플링 간격 (미터)
        base_interval_m: 원본 좌표 간격 (기본값 25m)
        """
        step = max(1, distance_m // base_interval_m)  # 인덱스 간격 계산

        # i % step == 0 인 항목만 필터링하면서,
        # 튜플의 마지막 요소(z)와 그 앞의 요소(x, y)를 뒤에서부터 역산하여 매칭합니다.
        return [
            (item[-3], item[-2])
            for i, item in enumerate(coords)
            if i % step == 0 and len(item) >= 3
        ]

    def sampling_coords_with_z(self, coords: list, distance_m: int, base_interval_m: int = 25):
        step = max(1, distance_m // base_interval_m)
        # 맨 뒤의 3개 요소(x, y, z)만 튜플로 묶어서 반환
        return [
            (item[-3], item[-2], item[-1])
            for i, item in enumerate(coords)
            if i % step == 0 and len(item) >= 3
        ]

    def create_segments(self, xy_list, buffer_m: int):
        """구간 분할 설정"""
        segments = []
        for idx, (x, y) in enumerate(xy_list, start=1):

            point = Point(x, y)  # 샘플링된 점 자체를 중심점으로 사용
            buffered = point.buffer(buffer_m)  # 좌우 1km 버퍼
            segments.append(buffered.bounds)

        return segments

    @staticmethod
    def split_by_station_gap(coords, max_gap):
        """(sta, x, y, z) 목록을 측점 간격이 max_gap보다 큰 곳에서 끊어 연속 구간 리스트로 반환"""
        runs = []
        for item in coords:
            if runs and item[0] - runs[-1][-1][0] <= max_gap:
                runs[-1].append(item)
            else:
                runs.append([item])
        return runs

    @staticmethod
    def filter_coords_by_segment(coords, segment_bounds):
        """구간 bounding box 안에 포함되는 좌표만 추출"""
        if not coords:
            return []
        minx, miny, maxx, maxy = segment_bounds
        if len(coords[0]) == 3:
            return [(x, y, z) for (x, y, z) in coords if minx <= x <= maxx and miny <= y <= maxy]
        elif len(coords[0]) == 4:
            return [(sta, x, y, z) for (sta, x, y, z) in coords if minx <= x <= maxx and miny <= y <= maxy]
        raise ValueError(f"지원하지 않는 좌표 형식입니다 (요소 수 {len(coords[0])})")