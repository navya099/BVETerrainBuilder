"""교대 주변 원추형 사면

본선 토공은 교대 뒤 꼭대기 선(교대 setback 지점)에서 끝납니다. 그 끝 단면을 앞으로 감싸는 사면을 만듭니다.
- 좌/우 노반 끝 꼭짓점을 축으로 사면 단면을 옆(횡단) 방향에서 교량 방향까지 90° 돌린 1/4 원뿔
- 두 꼭짓점 사이(노반 폭)는 교량 방향으로 곧게 내려가는 면 (교대 앞면 아래를 덮음)
- 방향마다 그 방향의 지반 단면으로 절토/성토, 소단을 다시 계산하므로 지형과 정확히 만남
  (옆 방향 단면 = 토공 사면의 끝 단면과 같은 계산이라 이음이 맞음)

결과는 토공 사면과 같은 격자 메쉬(slope_col: 0 = 꼭대기, 마지막 = 사면 끝)와,
지형에서 잘라낼 평면 폴리곤(꼭대기 선 + 사면 끝 선)입니다.
"""
import numpy as np
from shapely import Polygon

from corridor.cross_section import benched_profile
from corridor.track_corridor import slope_grid_mesh

_RAY_STEP_M = 2.0     # 방향별 지반 단면 샘플 간격
_RAY_LENGTH_M = 300.0


def _ray_ground(ground_fn, origin, direction, top_z):
    """origin 에서 direction 으로 지반 단면 → 꼭대기 기준 로컬 선분 [((d, z), (d, z)), ...]"""
    d = np.arange(0.0, _RAY_LENGTH_M + _RAY_STEP_M, _RAY_STEP_M)
    xy = origin[None, :] + d[:, None] * direction[None, :]
    z = np.asarray(ground_fn(xy), dtype=np.float64) - top_z
    segs = []
    for i in range(len(d) - 1):
        if np.isfinite(z[i]) and np.isfinite(z[i + 1]):
            segs.append(((float(d[i]), float(z[i])), (float(d[i + 1]), float(z[i + 1]))))
    return segs


def cone_rays(left_edge, right_edge, forward, arc_steps=6, strip_step=2.0):
    """(원점 xy, 수평 방향, 꼭대기 높이) 목록: 왼쪽 옆 → 왼쪽 1/4 원 → 노반 폭 → 오른쪽 1/4 원 → 오른쪽 옆

    left_edge/right_edge: 토공 끝 단면의 좌/우 노반 끝 (x, y, z), forward: 교량 쪽 수평 단위벡터
    """
    left_edge = np.asarray(left_edge, dtype=np.float64)
    right_edge = np.asarray(right_edge, dtype=np.float64)
    forward = np.asarray(forward, dtype=np.float64)
    forward = forward / np.linalg.norm(forward)
    # 바깥쪽 = 반대편 노반 끝에서 멀어지는 수평 방향 (교량이 시점/종점 어느 쪽이든 맞음)
    out_left = left_edge[:2] - right_edge[:2]
    out_left = out_left - forward * (out_left @ forward)
    out_left /= np.linalg.norm(out_left)
    rays = []
    for th in np.linspace(0.0, np.pi / 2, arc_steps + 1):
        rays.append((left_edge[:2], np.cos(th) * out_left + np.sin(th) * forward, left_edge[2]))
    width = np.linalg.norm(right_edge[:2] - left_edge[:2])
    n = max(1, int(np.ceil(width / strip_step)))
    for u in np.linspace(0.0, 1.0, n + 1)[1:-1]:
        p = left_edge + (right_edge - left_edge) * u
        rays.append((p[:2], forward, p[2]))
    for th in np.linspace(np.pi / 2, 0.0, arc_steps + 1):
        rays.append((right_edge[:2], np.cos(th) * -out_left + np.sin(th) * forward, right_edge[2]))
    return rays


def abutment_cone(spec, left_edge, right_edge, forward, ground_fn, arc_steps=6, strip_step=2.0):
    """원추형 사면 (meshio 격자 메쉬, 지형 클리핑 폴리곤). 만들 수 없으면 (None, None)"""
    sections = []
    for origin, direction, top in cone_rays(left_edge, right_edge, forward, arc_steps, strip_step):
        ground = _ray_ground(ground_fn, origin, direction, top)
        if not ground:
            continue
        profile, _hit, _cut = benched_profile(spec, ground)
        sections.append([(origin[0] + d * direction[0], origin[1] + d * direction[1], top + z)
                         for d, z, _code in profile])
    if len(sections) < 2:
        return None, None
    mesh = slope_grid_mesh(sections)
    crest = np.array([s[0][:2] for s in sections])
    daylight = np.array([s[-1][:2] for s in sections])
    poly = Polygon(np.concatenate([crest, daylight[::-1]]))
    if not poly.is_valid:
        poly = poly.buffer(0)
    return mesh, poly


def slope_end_edges(mesh):
    """사면 격자 메쉬의 첫/끝 측점 노반 끝 점 (2, 3)"""
    pts = np.asarray(mesh.points, dtype=np.float64)
    col = np.asarray(mesh.point_data["slope_col"])
    edge = pts[col == 0]
    return np.array([edge[0], edge[-1]])


def cones_at_abutments(spec, slope_lefts, slope_rights, crests, ground_fn, tol=3.0):
    """토공 사면 끝이 교대 꼭대기 선(crests: [(측점, xy, 교량 쪽 방향)])에 닿는 곳마다 원추형 사면

    반환: [(mesh, polygon)]
    """
    out = []
    if not crests:
        return out
    crest_xy = np.array([c[1] for c in crests])
    for left, right in zip(slope_lefts, slope_rights):
        if len(left.points) == 0 or len(right.points) == 0 or "slope_col" not in left.point_data:
            continue
        le, re = slope_end_edges(left), slope_end_edges(right)
        for j in (0, 1):
            mid = (le[j, :2] + re[j, :2]) / 2
            dist = np.hypot(*(crest_xy - mid).T)
            k = int(np.argmin(dist))
            if dist[k] > tol:
                continue
            mesh, poly = abutment_cone(spec, le[j], re[j], crests[k][2], ground_fn)
            if mesh is not None:
                out.append((mesh, poly))
    return out
