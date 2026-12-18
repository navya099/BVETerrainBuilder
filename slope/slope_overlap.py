"""사면끼리/사면과 다른 트랙이 겹치는 부분 정리

병행 선로는 트랙마다 따로 사면을 만들기 때문에, 선로 사이 쪽 사면이 옆 트랙 위로
솟아오르거나(절토) 옆 트랙 아래로 파고듭니다(성토). 같은 높이의 옆 트랙과 만나는 사면 점은
옆 트랙 가장자리까지만 수평으로 이어 노반이 하나로 이어지도록 자릅니다.
높이가 크게 다른 트랙(입체교차 등)은 실제 사면이 필요하므로 그대로 둡니다.
"""
import logging

import numpy as np
import shapely
from shapely import LineString, Point, Polygon, STRtree

import config
from corridor.track_corridor import slope_grid_mesh, track_columns

# 마주 보는 두 트랙의 수평 연결: 상대 트랙 쪽 측점과 이 거리(+ 틈 폭) 안이면 같은 곳으로 봄
_MUTUAL_MATCH_M = 15.0


def track_footprint(track_mesh):
    """트랙 메쉬의 평면 외곽 폴리곤과 중심선 좌표"""
    left, center, right = track_columns(track_mesh)
    poly = Polygon(np.vstack([left[:, :2], right[::-1, :2]]))
    if not poly.is_valid:
        poly = poly.buffer(0)
    return poly, center


def _slope_columns(slope):
    """사면 메쉬를 열(노반 끝 … 사면 끝)별 점열로 분해"""
    pts = np.asarray(slope.points, dtype=np.float64)
    col = slope.point_data.get("slope_col") if slope.point_data else None
    if col is None:
        n = len(pts) // 2
        return [pts[:n].copy(), pts[n:].copy()]
    col = np.asarray(col)
    return [pts[col == c].copy() for c in range(int(col.max()) + 1)]


def trim_slopes_against_tracks(slopes, owners, footprints, level_tol=None):
    """다른 트랙과 겹치는 사면 끝점을 그 트랙 가장자리까지로 줄임

    slopes: 사면 메쉬 목록 (첫 열 = 선로 가장자리 n개, 마지막 열 = 사면 끝 n개)
    줄인 측점은 단면 전체(소단·측구 포함)를 노반 높이의 수평선으로 바꿉니다.
    owners: 각 사면이 속한 트랙 번호 (footprints 인덱스)
    footprints: track_footprint() 결과 목록
    반환: (새 사면 목록, 줄인 점 수)
    """
    level_tol = config.SLOPE_TRACK_LEVEL_TOL_M if level_tol is None else level_tol
    for poly, _ in footprints:
        shapely.prepare(poly)

    # 1) 줄일 측점: (사면, 측점) → (옆 트랙 번호, 들어가는 거리)
    hits = []
    for slope, owner in zip(slopes, owners):
        columns = _slope_columns(slope)
        edge, daylight = columns[0], columns[-1]
        rows = {}
        for i in range(len(edge)):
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
                if best is None or t < best[1]:
                    best = (j, t)
            if best is not None:
                rows[i] = best
        hits.append((columns, rows))

    # 2) 두 트랙이 서로를 향해 수평으로 이으면 같은 높이의 면이 두 장 겹침(깜빡임)
    #    → 번호가 큰 트랙 쪽 측점은 노반 끝에서 바로 멈춤(폭 0), 사이는 번호가 작은 트랙 사면이 덮음
    entries = {}
    for (columns, rows), owner in zip(hits, owners):
        for i, (j, t) in rows.items():
            entries.setdefault((owner, j), []).append(columns[0][i, :2])
    entries = {k: np.array(v) for k, v in entries.items()}

    result, trimmed, collapsed = [], 0, 0
    for slope, owner, (columns, rows) in zip(slopes, owners, hits):
        if not rows:
            result.append(slope)
            continue
        edge, daylight = columns[0], columns[-1]
        for i, (j, t) in rows.items():
            e, d = edge[i], daylight[i]
            vec = d[:2] - e[:2]
            end = np.array([*(e[:2] + vec / np.hypot(*vec) * t), e[2]])
            back = entries.get((j, owner))
            if owner > j and back is not None and \
                    np.min(np.linalg.norm(back - e[:2], axis=1)) <= _MUTUAL_MATCH_M + t:
                end = e.copy()
                collapsed += 1
            for c in columns[1:]:
                c[i] = end
            trimmed += 1
        result.append(slope_grid_mesh([[c[i] for c in columns] for i in range(len(edge))]))
    if trimmed:
        logging.info(f"옆 트랙과 겹친 사면 점 {trimmed}개를 트랙 가장자리까지로 줄임"
                     + (f" (서로 마주 보는 {collapsed}개는 한쪽만 남김)" if collapsed else ""))
    return result, trimmed


def _surface_height(tree, tris, xy):
    """평면 점 xy (n,2) 에서 삼각형 면(tris (m,3,3))의 높이. 면 밖이면 nan"""
    z = np.full(len(xy), np.nan)
    if not len(tris):
        return z
    pi, ti = tree.query(shapely.points(xy), predicate="intersects")
    if not len(pi):
        return z
    a, b, c = tris[ti, 0], tris[ti, 1], tris[ti, 2]
    v0, v1, v2 = b[:, :2] - a[:, :2], c[:, :2] - a[:, :2], xy[pi] - a[:, :2]
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    ok = np.abs(den) > 1e-12
    den = np.where(ok, den, 1.0)
    u = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
    v = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
    zz = a[:, 2] + u * (b[:, 2] - a[:, 2]) + v * (c[:, 2] - a[:, 2])
    z[pi[ok]] = zz[ok]
    return z


def trim_slopes_against_slopes(slopes, owners, step=0.5):
    """다른 트랙 사면과 엇갈리는 사면을 두 사면이 만나는 선에서 자름

    병행 선로 사이에서 두 트랙의 사면이 서로 겹치면(성토는 골, 절토는 마루를 이루며 만남)
    각 사면 단면을 노반 끝에서 바깥으로 따라가다 상대 사면 면과 높이가 같아지는 첫 점에서 멈춥니다.
    두 사면 모두 원래 모양 기준으로 자르므로 만나는 선이 같아 틈이 생기지 않습니다.
    반환: (새 사면 목록, 자른 측점 수)
    """
    surfaces = []
    for slope in slopes:
        pts = np.asarray(slope.points, dtype=np.float64)
        faces = slope.cells[0].data if slope.cells else np.zeros((0, 3), dtype=int)
        tris = pts[faces] if len(faces) else np.zeros((0, 3, 3))
        if len(tris):
            u, v = tris[:, 1, :2] - tris[:, 0, :2], tris[:, 2, :2] - tris[:, 0, :2]
            area = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
            tris = tris[area > 1e-9]
        polys = shapely.polygons(tris[:, :, :2]) if len(tris) else []
        box = (pts[:, :2].min(axis=0), pts[:, :2].max(axis=0)) if len(pts) else None
        surfaces.append((tris, STRtree(polys) if len(tris) else None, box))

    result, total = [], 0
    for a, (slope, owner) in enumerate(zip(slopes, owners)):
        others = [b for b, (tris, tree, box) in enumerate(surfaces)
                  if owners[b] != owner and tree is not None and surfaces[a][2] is not None
                  and (box[0] <= surfaces[a][2][1]).all() and (surfaces[a][2][0] <= box[1]).all()]
        if not others:
            result.append(slope)
            continue
        columns = _slope_columns(slope)
        k, n = len(columns), len(columns[0])
        changed = 0
        for i in range(n):
            prof = np.array([c[i] for c in columns])
            seg = np.linalg.norm(np.diff(prof[:, :2], axis=0), axis=1)
            if seg.sum() < 1e-6:
                continue
            # 단면을 step 간격으로 나눈 점 (열 번호 + 비율)
            samples = [(j, f) for j in range(k - 1) for f in np.linspace(0.0, 1.0, max(2, int(np.ceil(seg[j] / step)) + 1))[:-1]]
            samples.append((k - 2, 1.0))
            jj = np.array([s_[0] for s_ in samples])
            ff = np.array([s_[1] for s_ in samples])
            xyz = prof[jj] + (prof[jj + 1] - prof[jj]) * ff[:, None]
            cut = None
            for b in others:
                zb = _surface_height(surfaces[b][1], surfaces[b][0], xyz[:, :2])
                dz = xyz[:, 2] - zb
                valid = np.isfinite(dz)
                for m in range(1, len(dz)):
                    if valid[m - 1] and valid[m] and dz[m - 1] * dz[m] <= 0 and dz[m - 1] != dz[m]:
                        r = dz[m - 1] / (dz[m - 1] - dz[m])
                        pos = (jj[m - 1] + ff[m - 1]) + r * ((jj[m] + ff[m]) - (jj[m - 1] + ff[m - 1]))
                        if cut is None or pos < cut:
                            cut = pos
                        break
            if cut is None:
                continue
            j = min(int(np.floor(cut)), k - 2)
            point = prof[j] + (prof[j + 1] - prof[j]) * (cut - j)
            for c in columns[j + 1:]:
                c[i] = point
            changed += 1
        total += changed
        result.append(slope_grid_mesh([[c[i] for c in columns] for i in range(n)]) if changed else slope)
    if total:
        logging.info(f"다른 사면과 엇갈린 사면 단면 {total}개를 두 사면이 만나는 선에서 자름")
    return result, total
