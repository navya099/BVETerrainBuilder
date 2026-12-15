import logging

import meshio
import numpy as np

from shapely import Polygon

class SlopeBuilder:
    def __init__(self, mesh):
        self.mesh = mesh
        # 메쉬의 삼각형 정점 데이터 미리 추출 및 캐싱 (성능 최적화)
        self.triangles = self._prepare_triangles(mesh)

    def _prepare_triangles(self, mesh):
        # meshio에서 삼각형 face 정보와 points를 가져옴
        points = mesh.points
        for cell in mesh.cells:
            if cell.type == "triangle":
                faces = cell.data
                # Nx3x3 배열로 모든 삼각형의 (p0, p1, p2) 좌표를 한 번에 빌드
                return points[faces]
        raise ValueError("메쉬에 삼각형(triangle) 셀이 존재하지 않습니다.")

    def add_slope(self, track_edges, dem, slope_ratio, side="left"):
        slope_side = []
        n = len(track_edges)

        for i in range(n):
            x, y, z = track_edges[i]
            nx, ny = self._compute_normal_vector(track_edges, i, side)

            # [하드코어 핵심 1] 3D 사면 직선(Ray)의 방향 벡터 정의
            # 성토(+)와 절토(-) 두 방향 모두로 뻗어나가는 3D 직선을 구성하여 판정 오류 원천 차단
            hypotenuse = np.sqrt(slope_ratio ** 2 + 1.0)
            dx = nx * (slope_ratio / hypotenuse)
            dy = ny * (slope_ratio / hypotenuse)

            # 지형과 만나는 진짜 3D 교점 찾기 (성토 방향, 절토 방향 둘 다 탐색)
            # TM 좌표(수십만 m)는 float32로 표현하면 수 cm 오차가 생기므로 float64 사용
            ray_origin = np.array([x, y, z], dtype=np.float64)

            # 1. 위쪽(절토) 방향 레이 검사
            ray_dir_cut = np.array([dx, dy, 1.0 / hypotenuse], dtype=np.float64)
            found, hit_point = self._ray_mesh_intersect(ray_origin, ray_dir_cut)

            # 2. 아래쪽(성토) 방향 레이 검사 (위쪽에서 못 찾았을 경우)
            if not found:
                ray_dir_fill = np.array([dx, dy, -1.0 / hypotenuse], dtype=np.float64)
                found, hit_point = self._ray_mesh_intersect(ray_origin, ray_dir_fill)

            slope_side.append(hit_point if found else None)

        slope_side = self._fill_missed_points(track_edges, slope_side, side)
        return self._build_mesh(track_edges, slope_side)

    @staticmethod
    def _fill_missed_points(track_edges, slope_side, side):
        """지형과 만나지 못한 사면 끝점을 채움

        세그먼트 끝에서는 선로 점이 지형 메쉬 가장자리 바로 바깥에 놓여 레이가 지형을 못 만납니다.
        (충남선 전 구간 실측: 미교차 0.7%, 모두 지형 메쉬 가장자리에서 발생)
        이때 같은 쪽에서 가장 가까운 정상 사면 점의 오프셋(폭/높이)을 그대로 적용해
        사면이 자연스럽게 이어지도록 합니다. (기존: 선로 높이 그대로 수평 50m 평판이 생김)
        """
        hit_idx = [i for i, p in enumerate(slope_side) if p is not None]
        missed = len(slope_side) - len(hit_idx)
        if missed == 0:
            return slope_side
        if not hit_idx:
            # 한 점도 지형과 만나지 않으면 기존처럼 수평 50m (지형 메쉬 범위를 완전히 벗어난 경우)
            logging.warning(f"사면({side}) {missed}개 점이 모두 지형과 만나지 않아 수평 50m로 대체합니다.")
            result = []
            for i, (x, y, z) in enumerate(track_edges):
                nx, ny = SlopeBuilder._compute_normal_vector(track_edges, i, side)
                result.append((x + nx * 50, y + ny * 50, z))
            return result

        logging.debug(f"사면({side}) {missed}개 점이 지형 밖이라 이웃 사면 점으로 보간")
        hits = np.array(hit_idx)
        result = list(slope_side)
        for i, p in enumerate(slope_side):
            if p is not None:
                continue
            j = int(hits[np.argmin(np.abs(hits - i))])  # 가장 가까운 정상 사면 점
            offset = np.asarray(slope_side[j], dtype=np.float64) - np.asarray(track_edges[j], dtype=np.float64)
            result[i] = np.asarray(track_edges[i], dtype=np.float64) + offset
        return result

    def _ray_mesh_intersect(self, orig, direction):
        """ 모든 지형 삼각형과 직선의 교점을 조사하여 가장 가까운 교점을 반환 (O(N) 최적화 루프) """
        EPSILON = 1e-7

        # 벡터화 연산을 위해 정점 분리
        p0 = self.triangles[:, 0, :]
        p1 = self.triangles[:, 1, :]
        p2 = self.triangles[:, 2, :]

        # Möller-Trumbore 알고리즘 배치(Batch) 연산
        edge1 = p1 - p0
        edge2 = p2 - p0

        # h = direction x edge2
        h = np.cross(direction, edge2)
        # det = edge1 . h
        det = np.einsum('ij,ij->i', edge1, h)

        # 평행한 삼각형 필터링 기법 (det가 0에 가까우면 제외)
        parallel_mask = np.abs(det) > EPSILON
        if not np.any(parallel_mask):
            return False, None

        # 역행렬식 계산
        with np.errstate(divide='ignore', invalid='ignore'):
            inv_det = np.where(parallel_mask, 1.0 / np.where(parallel_mask, det, 1.0), 0.0)
        s = orig - p0

        # u = inv_det * (s . h)
        u = inv_det * np.einsum('ij,ij->i', s, h)

        # q = s x edge1
        q = np.cross(s, edge1)
        # v = inv_det * (direction . q)
        v = inv_det * np.einsum('j,ij->i', direction, q)

        # t = inv_det * (edge2 . q)
        t = inv_det * np.einsum('ij,ij->i', edge2, q)

        # 삼각형 내부 조건 조건 마스킹 (u >= 0, v >= 0, u+v <= 1, t > 0)
        hit_mask = parallel_mask & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t > EPSILON)

        if np.any(hit_mask):
            valid_t = t[hit_mask]
            min_t_idx = np.argmin(valid_t)
            min_t = valid_t[min_t_idx]

            # 최종 3D 교점 좌표 산출
            hit_point = orig + direction * min_t
            return True, hit_point

        return False, None

    @staticmethod
    def _compute_normal_vector(track_edges, i, side):
        x, y = track_edges[i][:2]
        if i < len(track_edges) - 1:
            dx = track_edges[i + 1][0] - x
            dy = track_edges[i + 1][1] - y
        else:
            dx = x - track_edges[i - 1][0]
            dy = y - track_edges[i - 1][1]

        length = np.sqrt(dx ** 2 + dy ** 2)
        return (-dy / length, dx / length) if side == "left" else (dy / length, -dx / length)

    def _build_mesh(self, track_edges, slope_side):
        n = len(track_edges)
        vertices = np.array([tuple(p) for p in track_edges] + [tuple(p) for p in slope_side], dtype=np.float64)
        faces = []
        for i in range(n - 1):
            ti, ti_next = i, i + 1
            si, si_next = i + n, i + 1 + n
            faces.append([ti, si, ti_next])
            faces.append([si, si_next, ti_next])
        return meshio.Mesh(points=vertices, cells=[("triangle", np.array(faces))])

    def extract_daylight_points(self, slope_l, slope_r):
        """사면의 끝점을 추출하여 폴리곤 경계 생성"""
        # 1. 각 사면의 끝점(Daylight Points)들 추출
        n_half_l = len(slope_l.points) // 2
        n_half_r = len(slope_r.points) // 2
        l_daylight = slope_l.points[n_half_l:]
        r_daylight = slope_r.points[n_half_r:]

        return l_daylight, r_daylight

    def create_polygon(self, l_daylight, r_daylight):
        # 왼쪽 끝점과 오른쪽 끝점을 역순으로 이어 붙여 닫힌 루프 생성
        poly_coords = np.concatenate([l_daylight[:, :2], r_daylight[::-1, :2]])
        poly = Polygon(poly_coords)
        # 사면 끝점이 꼬이면(옆 트랙에 맞춰 줄인 사면 등) 자기교차 폴리곤이 되므로 보정
        return poly if poly.is_valid else poly.buffer(0)