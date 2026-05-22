import numpy as np


class MeshUVMapper:
    def __init__(self, mesh):
        self.mesh = mesh

    def generate_planar_uv(self, target_bbox=None):
        """
        target_bbox: (x_min, x_max, y_min, y_max) 튜플.
                     지정 시 해당 바운딩 박스를 기준으로 UV를 전개 (사면 정매칭용)
        """
        points = self.mesh.points
        x_vals = points[:, 0]
        y_vals = points[:, 1]

        # 1. 기준 바운딩 박스 설정 (지형의 원본 범위를 강제로 주입받음)
        if target_bbox is not None:
            x_min, x_max, y_min, y_max = target_bbox
        else:
            x_min, x_max = np.min(x_vals), np.max(x_vals)
            y_min, y_max = np.min(y_vals), np.max(y_vals)

        x_denom = x_max - x_min if x_max != x_min else 1.0
        y_denom = y_max - y_min if y_max != y_min else 1.0

        # 2. UV 좌표 연산
        u = (x_vals - x_min) / x_denom
        # 앞서 성공한 상하 반전 해결 수식 적용
        v = (y_vals - y_min) / y_denom

        # (N, 2) 구조의 UV 배열 생성
        uv_coords = np.column_stack((u, v))

        self.mesh.point_data["uv"] = uv_coords

        # 다른 메쉬들이 재활용할 수 있도록 현재 사용된 bbox를 반환
        return self.mesh, (x_min, x_max, y_min, y_max)

    def generate_tiling_uv(self, tile_size_meters=5.0):
        """
        [신규 노선 사면용] 사면 메쉬 자체의 가로/세로 길이에 맞춰
        재질이 tile_size_meters(예: 5m) 간격으로 반복 적용되도록 UV 생성
        """
        points = self.mesh.points
        x_vals = points[:, 0]
        y_vals = points[:, 1]

        # 1.0 스케일이 아니라 실제 미터 스케일을 타일 크기로 나누어
        # 0.0 ~ 5.4, 0.0 ~ 12.8 같은 큰 상숫값의 UV를 유도 (자동 타일링 원리)
        u = (x_vals - np.min(x_vals)) / tile_size_meters
        v = (y_vals - np.min(y_vals)) / tile_size_meters

        uv_coords = np.column_stack((u, v))
        self.mesh.point_data["uv"] = uv_coords

        return self.mesh