import numpy as np


class MeshUVMapper:
    def __init__(self, mesh):
        self.mesh = mesh

    def generate_planar_uv(self):
        """
        변환 전 원본 메쉬의 X, Y 범위를 기준으로 1:1 Planar UV 맵 전개
        """
        points = self.mesh.points
        x_vals = points[:, 0]
        y_vals = points[:, 1]

        x_min, x_max = np.min(x_vals), np.max(x_vals)
        y_min, y_max = np.min(y_vals), np.max(y_vals)

        x_denom = x_max - x_min if x_max != x_min else 1.0
        y_denom = y_max - y_min if y_max != y_min else 1.0

        # UV 좌표 정규화 (0.0 ~ 1.0)
        u = (x_vals - x_min) / x_denom

        # ⚠️ 이미지 좌표계(Top-Left가 0,0)와 3D 그래픽스 좌표계(Bottom-Left가 0,0)의
        
        v = ((y_vals - y_min) / y_denom)

        # (N, 2) 구조의 UV 배열 생성
        uv_coords = np.column_stack((u, v))

        # 메쉬 객체에 UV 데이터 저장 (meshio 구조 기준 예시)
        # 만약 사용하시는 메쉬 라이브러리가 다르면 해당 속성에 맞게 대입해주세요.
        self.mesh.point_data["uv"] = uv_coords
        return self.mesh