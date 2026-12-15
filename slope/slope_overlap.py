"""사면끼리/사면과 다른 트랙이 겹치는 부분 정리

병행 선로는 트랙마다 따로 사면을 만들기 때문에, 선로 사이 쪽 사면이 옆 트랙 위로
솟아오르거나(절토) 옆 트랙 아래로 파고듭니다(성토). 같은 높이의 옆 트랙과 만나는 사면 점은
옆 트랙 가장자리까지만 수평으로 이어 노반이 하나로 이어지도록 자릅니다.
높이가 크게 다른 트랙(입체교차 등)은 실제 사면이 필요하므로 그대로 둡니다.
"""
import logging

import meshio
import numpy as np
import shapely
from shapely import LineString, Point, Polygon

import config


def track_footprint(track_mesh):
    """트랙 메쉬(좌측 n점 + 우측 n점)의 평면 외곽 폴리곤과 중심선 좌표"""
    pts = np.asarray(track_mesh.points, dtype=np.float64)
    n = len(pts) // 2
    left, right = pts[:n], pts[n:]
    poly = Polygon(np.vstack([left[:, :2], right[::-1, :2]]))
    if not poly.is_valid:
        poly = poly.buffer(0)
    return poly, (left + right) / 2


def _slope_mesh(edge, daylight):
    """사면 메쉬 재생성 (면적 0인 삼각형 제외)"""
    n = len(edge)
    vertices = np.vstack([edge, daylight]).astype(np.float64)
    faces = []
    for i in range(n - 1):
        for f in ([i, i + n, i + 1], [i + n, i + 1 + n, i + 1]):
            a, b, c = vertices[f]
            if np.linalg.norm(np.cross(b - a, c - a)) > 1e-6:
                faces.append(f)
    return meshio.Mesh(points=vertices, cells=[("triangle", np.array(faces, dtype=np.int64).reshape(-1, 3))])


def trim_slopes_against_tracks(slopes, owners, footprints, level_tol=None):
    """다른 트랙과 겹치는 사면 끝점을 그 트랙 가장자리까지로 줄임

    slopes: 사면 메쉬 목록 (점 = 선로 가장자리 n개 + 사면 끝 n개)
    owners: 각 사면이 속한 트랙 번호 (footprints 인덱스)
    footprints: track_footprint() 결과 목록
    반환: (새 사면 목록, 줄인 점 수)
    """
    level_tol = config.SLOPE_TRACK_LEVEL_TOL_M if level_tol is None else level_tol
    for poly, _ in footprints:
        shapely.prepare(poly)

    result, trimmed = [], 0
    for slope, owner in zip(slopes, owners):
        pts = np.asarray(slope.points, dtype=np.float64)
        n = len(pts) // 2
        edge, daylight = pts[:n].copy(), pts[n:].copy()
        changed = False
        for i in range(n):
            e, d = edge[i], daylight[i]
            vec = d[:2] - e[:2]
            length = float(np.hypot(*vec))
            if length < 1e-6:
                continue
            ray = LineString([e[:2], d[:2]])
            best = None
            for j, (poly, center) in enumerate(footprints):
                if j == owner or not poly.intersects(ray):
                    continue
                hit = ray.intersection(poly)
                t = shapely.distance(Point(e[:2]), hit)  # 옆 트랙에 들어가는 거리 (안에서 시작하면 0)
                entry = e[:2] + vec / length * t
                z_other = center[np.argmin(np.linalg.norm(center[:, :2] - entry, axis=1)), 2]
                if abs(z_other - e[2]) > level_tol:
                    continue  # 입체교차 등 높이가 다른 트랙
                if best is None or t < best:
                    best = t
            if best is not None:
                daylight[i] = (*(e[:2] + vec / length * best), e[2])
                changed = True
                trimmed += 1
        result.append(_slope_mesh(edge, daylight) if changed else slope)
    if trimmed:
        logging.info(f"옆 트랙과 겹친 사면 점 {trimmed}개를 트랙 가장자리까지로 줄임")
    return result, trimmed
