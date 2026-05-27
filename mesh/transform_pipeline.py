import logging
import numpy as np

from mesh.mesh_modifier import MeshModifier


class MeshTransformPipeline:
    """
    세그먼트 메쉬 좌표 변환 파이프라인.
    평행이동 → Z축 회전(선형 방향) → X축 회전(종단 구배) 순서 보장.
    """

    def __init__(self, xyz_list, read_coords):
        self.xyz_list = xyz_list
        self.read_coords = read_coords

    def apply(self, idx, terrain, slope_lefts, slope_rights, track_meshes):
        """
        모든 메쉬에 변환 파이프라인 적용.
        반환: (terrain, slope_lefts, slope_rights, track_meshes)
        """
        current_center = np.array(self.xyz_list[idx - 1], dtype=np.float64)
        all_meshes = [terrain] + track_meshes + slope_lefts + slope_rights

        # Step 1: 평행이동
        all_meshes = [MeshModifier(m).translate(current_center) for m in all_meshes]

        # Step 2: Z축 회전 (선형 방향 정렬)
        rotation_angle = self._calc_rotation_angle(idx, current_center)
        logging.info(f"Segment {idx} Z축 회전각: {np.degrees(rotation_angle):.2f}도")
        all_meshes = [MeshModifier(m).rotate_z(rotation_angle) for m in all_meshes]

        # Step 3: X축 회전 (종단 구배 수평화)
        pitch_angle = self._calc_pitch_angle(idx, current_center, rotation_angle)
        logging.info(f"Segment {idx} X축 피치각: {np.degrees(pitch_angle):.4f}도")
        all_meshes = [MeshModifier(m).rotate_x(pitch_angle) for m in all_meshes]

        # 메쉬 언팩
        n_track = len(track_meshes)
        n_left  = len(slope_lefts)
        terrain_out     = all_meshes[0]
        track_out       = all_meshes[1: 1 + n_track]
        slope_left_out  = all_meshes[1 + n_track: 1 + n_track + n_left]
        slope_right_out = all_meshes[1 + n_track + n_left:]

        return terrain_out, slope_left_out, slope_right_out, track_out

    # ── 내부 헬퍼 ────────────────────────────────────────────────

    def _calc_rotation_angle(self, idx, current_center):
        """선로 접선 방향 → Y축 정렬을 위한 Z축 회전각 계산"""
        raw_pts, _ = self._parse_read_coords()

        if raw_pts is not None:
            distances   = np.linalg.norm(raw_pts - current_center[:2], axis=1)
            closest_idx = np.argmin(distances)
            if closest_idx < len(raw_pts) - 1:
                p1, p2 = raw_pts[closest_idx], raw_pts[closest_idx + 1]
            else:
                p1, p2 = raw_pts[closest_idx - 1], raw_pts[closest_idx]
        else:
            logging.warning(f"Segment {idx}: read_coords 없음 → 거시 선형으로 대체")
            p1 = np.array(self.xyz_list[idx - 1][:2])
            p2 = np.array(self.xyz_list[idx][:2])

        current_angle = np.arctan2(p2[1] - p1[1], p2[0] - p1[0])
        return np.pi / 2 - current_angle  # 목표: Y축 방향(90도)

    def _calc_pitch_angle(self, idx, current_center, rotation_angle):
        """종단 구배 수평화를 위한 X축 회전각 계산"""
        _, raw_xyz = self._parse_read_coords()
        if raw_xyz is None:
            return 0.0

        distances   = np.linalg.norm(raw_xyz[:, :2] - current_center[:2], axis=1)
        closest_idx = np.argmin(distances)

        if closest_idx >= len(raw_xyz) - 1:
            return 0.0

        c, s = np.cos(rotation_angle), np.sin(rotation_angle)
        rot_z = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

        p1_r = rot_z @ (raw_xyz[closest_idx]     - current_center)
        p2_r = rot_z @ (raw_xyz[closest_idx + 1] - current_center)

        slope_angle = np.arctan2(p2_r[2] - p1_r[2], p2_r[1] - p1_r[1])
        return -slope_angle

    def _parse_read_coords(self):
        """read_coords → (xy_array, xyz_array) 또는 (None, None)"""
        if not self.read_coords:
            return None, None

        xy, xyz = [], []
        for pt in self.read_coords:
            if len(pt) == 4:
                _, x, y, z = pt
            elif len(pt) == 3:
                x, y, z = pt
            else:
                raise ValueError(f"read_coords 포맷 오류: {pt}")
            xy.append((x, y))
            xyz.append((x, y, z))

        return np.array(xy, dtype=np.float64), np.array(xyz, dtype=np.float64)
