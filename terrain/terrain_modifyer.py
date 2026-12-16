import meshio
import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.ops import triangulate
import logging
from util.util import interpolate_z


def _triangulate_polygon(poly):
    """폴리곤 내부만 채우는 삼각형 리스트 반환.

    shapely.ops.triangulate는 볼록껍질(convex hull) 전체를 삼각화하므로, 삼각형에서
    클리핑 폴리곤을 뺀 결과가 오목(concave)하면 잘려나간 영역 일부가 다시 채워집니다.
    shapely 2.1+의 constrained_delaunay_triangles를 사용해 폴리곤 경계를 지킵니다.
    """
    if hasattr(shapely, "constrained_delaunay_triangles"):
        return list(shapely.constrained_delaunay_triangles(poly).geoms)
    # 구버전 shapely 대응: 일반 Delaunay 후 폴리곤 밖 삼각형 제거
    return [t for t in triangulate(poly) if poly.contains(t.representative_point())]


class TerrainModifier:
    """지형 편집 클래스"""
    def __init__(self, terrain_mesh):
        self.terrain_mesh = terrain_mesh

    def clip(self, clipping_poly):
        """지형을 경계로 clip(2d평면 경계 클리핑)

        성능 개선: 클리핑 폴리곤과 전혀 겹치지 않는 삼각형(대부분)은 shapely
        difference/triangulate를 거치지 않고 그대로 유지합니다. 경계에 걸친
        삼각형만 기존과 동일하게 차집합 후 재삼각화합니다.
        출력 삼각형은 기존 결과(GEOS triangulate)와 같이 모두 반시계(CCW) 방향으로 통일합니다.
        """
        vertices = self.terrain_mesh.points
        faces = self.terrain_mesh.cells[0].data

        final_vertices = []
        final_faces = []
        v_map = {}

        def get_v_idx(pt):
            pt_tuple = (round(pt[0], 8), round(pt[1], 8), round(pt[2], 8))
            if pt_tuple not in v_map:
                v_map[pt_tuple] = len(final_vertices)
                final_vertices.append(list(pt))
            return v_map[pt_tuple]

        if len(faces) == 0:
            return self._empty_mesh()

        # ── 1. 모든 삼각형과 클리핑 폴리곤의 교차 여부를 벡터 연산으로 한 번에 판정 ──
        tri_all = vertices[faces]  # (N, 3, 3)
        x0, y0 = tri_all[:, 0, 0], tri_all[:, 0, 1]
        x1, y1 = tri_all[:, 1, 0], tri_all[:, 1, 1]
        x2, y2 = tri_all[:, 2, 0], tri_all[:, 2, 1]
        signed_area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        tri_polys = shapely.polygons(tri_all[:, :, :2])
        shapely.prepare(clipping_poly)
        touches_clip = shapely.intersects(tri_polys, clipping_poly)

        for face_i, face in enumerate(faces):
            # ── 2-a. 겹치지 않는 삼각형: 원본 그대로 유지 (방향만 CCW로 통일) ──
            if not touches_clip[face_i]:
                if abs(signed_area2[face_i]) * 0.5 < 0.001:
                    continue
                f_indices = [get_v_idx(vertices[v]) for v in face]
                if signed_area2[face_i] < 0:
                    f_indices = [f_indices[0], f_indices[2], f_indices[1]]
                final_faces.append(f_indices)
                continue

            # ── 2-b. 경계에 걸친 삼각형: 차집합 후 재삼각화 ──
            tri_coords = tri_all[face_i]
            tri_poly = tri_polys[face_i]

            try:
                clipped_area = tri_poly.difference(clipping_poly)
            except Exception as e:
                logging.debug(f"삼각형 차집합 실패, 스킵: {e}")
                continue

            if clipped_area.is_empty:
                continue

            # Polygon 또는 MultiPolygon 처리
            if clipped_area.geom_type == 'Polygon':
                geoms = [clipped_area]
            elif clipped_area.geom_type == 'MultiPolygon':
                geoms = clipped_area.geoms
            else:
                # LineString, GeometryCollection 등은 스킵
                logging.debug(f"Unexpected geom_type: {clipped_area.geom_type}, skip")
                continue

            for poly in geoms:
                if poly.area < 0.001:
                    continue

                # 폴리곤 내부 삼각화 (오목한 차집합도 경계를 넘지 않도록 제약 Delaunay 사용)
                for t in _triangulate_polygon(poly):
                    coords_2d = np.array(t.exterior.coords)[:-1]
                    if len(coords_2d) != 3:
                        continue

                    # Z값 보간
                    f_indices = []
                    for pt_2d in coords_2d:
                        z = interpolate_z(tri_coords, pt_2d)
                        f_indices.append(get_v_idx((pt_2d[0], pt_2d[1], z)))

                    # CCW 방향 통일
                    a2 = ((coords_2d[1, 0] - coords_2d[0, 0]) * (coords_2d[2, 1] - coords_2d[0, 1])
                          - (coords_2d[1, 1] - coords_2d[0, 1]) * (coords_2d[2, 0] - coords_2d[0, 0]))
                    if a2 < 0:
                        f_indices = [f_indices[0], f_indices[2], f_indices[1]]
                    final_faces.append(f_indices)

        if not final_faces:
            return self._empty_mesh()
        return meshio.Mesh(points=np.array(final_vertices, dtype=np.float64),
                           cells=[("triangle", np.array(final_faces))])

    @staticmethod
    def _empty_mesh():
        return meshio.Mesh(points=np.empty((0, 3), dtype=np.float64),
                           cells=[("triangle", np.empty((0, 3), dtype=np.int64))])

    def weld(self, slope_mesh, threshold=0.1):
        """
        사면 메쉬의 끝점(Daylight)을 지형의 절단면 정점에 강제로 붙입니다.
        terrain_points: 클리핑이 완료된 지형의 정점들
        slope_mesh: add_slope로 생성된 meshio 객체
        threshold: 스냅을 허용할 최대 거리 (단위: m, 보통 10cm 내외)
        """
        slope_points = slope_mesh.points.copy()
        terrain_points = self.terrain_mesh.points
        # 1. 지형 정점들로 KD-Tree 구축 (고속 근접점 검색용)
        tree = cKDTree(terrain_points[:, :2])  # x, y 좌표만 비교

        # 2. 사면 메쉬에서 Daylight 정점들만 타겟팅
        # (보통 add_slope 로직상 정점 리스트의 뒷부분 절반이 Daylight입니다)
        n_half = len(slope_points) // 2
        daylight_indices = range(n_half, len(slope_points))

        for i in daylight_indices:
            pt = slope_points[i]
            # 3. 가장 가까운 지형 정점 찾기
            dist, idx = tree.query(pt[:2])

            if dist < threshold:
                # 4. 강제 용접 (지형의 x, y, z를 그대로 사면 정점에 이식)
                slope_points[i] = terrain_points[idx]

        return meshio.Mesh(points=slope_points, cells=slope_mesh.cells)


def snap_to_edges(terrain_mesh, edges, tol=1e-3):
    """잘린 지형 경계 정점의 높이를 사면 끝 선(3D 꺾은선) 높이로 맞춤

    지형은 사면 끝 선을 따라 평면으로 잘리지만, 사면 끝 선은 단면 사이를 곧은 3D 선으로 잇고
    지형 면은 그 사이에서 굽어 있어서 둘 사이에 틈이 생깁니다. 평면상 사면 끝 선 위(tol 이내)에 있는
    지형 정점의 높이를 그 선의 높이로 바꾸면 지형 경계가 사면 끝 선과 3D 로 겹쳐 틈이 없어집니다.

    edges: [(n, 3) 점열] 사면 끝 선 목록
    """
    pts = np.asarray(terrain_mesh.points, dtype=np.float64)
    if not len(pts) or not edges:
        return terrain_mesh
    out = pts.copy()
    geoms = shapely.points(pts[:, :2])
    tree = shapely.STRtree(geoms)
    moved = 0
    for edge in edges:
        edge = np.asarray(edge, dtype=np.float64)
        if len(edge) < 2:
            continue
        line = shapely.LineString(edge[:, :2])
        if line.length <= 0:
            continue
        cand = tree.query(line, predicate="dwithin", distance=tol)
        if not len(cand):
            continue
        along = shapely.line_locate_point(line, geoms[cand])
        cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(edge[:, :2], axis=0), axis=1))]
        out[cand, 2] = np.interp(along, cum, edge[:, 2])
        moved += len(cand)
    logging.debug(f"지형 경계 정점 {moved}개를 사면 끝 선 높이로 맞춤")
    return meshio.Mesh(points=out, cells=terrain_mesh.cells, point_data=dict(terrain_mesh.point_data))
