import numpy as np


class MeshModifier:
    def __init__(self, mesh):
        self.mesh = mesh

    def translate(self, offset):
        """메쉬를 offset(x,y,z)만큼 평행이동"""
        self.mesh.points = self.mesh.points - np.array(offset, dtype=np.float64)
        return self.mesh

    def rotate_z(self, angle_rad):
        """
        Z축을 중심으로 메쉬를 angle_rad(라디안)만큼 회전변환 (XY평면 회전)
        """
        if angle_rad == 0.0:
            return self.mesh

        c, s = np.cos(angle_rad), np.sin(angle_rad)
        # Z축 기준 회전 행렬 정의
        rot_matrix = np.array([
            [c, -s, 0],
            [s, c, 0],
            [0, 0, 1]
        ], dtype=np.float64)

        # mesh.points는 (N, 3) 구조이므로 행렬 곱을 위해 T(전치) 연산 활용
        self.mesh.points = (rot_matrix @ self.mesh.points.T).T
        return self.mesh