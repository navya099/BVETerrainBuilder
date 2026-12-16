"""교대 주변 원추형 사면

본선 토공은 교대 뒤 꼭대기 선(교대 setback 지점)에서 끝납니다. 그 끝 단면을 앞으로 감싸는 사면을 만듭니다.
- 좌/우 노반 끝 꼭짓점을 축으로 사면 단면을 옆(횡단) 방향에서 교량 방향까지 90° 돌린 1/4 원뿔
- 두 꼭짓점 사이(노반 폭)는 교량 방향으로 곧게 내려가는 면 (교대 앞면 아래를 덮음)
- 교대 뒤(꼭대기 선 ~ 교대) 지반이 노반보다 높은 쪽(절토)은 그 구간을 노반 높이까지 굴착:
  노반 끝을 따라 교대까지 옆 절토 단면, 1/4 원은 교대 쪽 모서리에서. 노반 폭은 수평으로 간 뒤 절토
- 방향마다 그 방향의 지반 단면으로 절토/성토, 소단을 다시 계산하므로 지형과 정확히 만남
  (옆 방향 단면 = 토공 사면의 끝 단면과 같은 계산이라 이음이 맞음)

결과는 토공 사면과 같은 격자 메쉬(slope_col: 0 = 꼭대기, 마지막 = 사면 끝)와,
지형에서 잘라낼 평면 폴리곤(꼭대기 선 + 사면 끝 선)입니다.
"""
import numpy as np
from shapely import Polygon

from corridor.cross_section import backfill_profile, benched_profile
from corridor.track_corridor import slope_grid_mesh

_RAY_STEP_M = 2.0     # 방향별 지반 단면 샘플 간격
_RAY_LENGTH_M = 300.0
_STRIP_BELOW_TRACK_M = 0.05  # 교대 뒤 굴착 바닥(노반 폭)을 트랙 면 가장 낮은 곳보다 낮출 거리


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


def cone_rays(left_edge, right_edge, forward, arc_steps=6, strip_step=2.0, setback=0.0,
              cut_left=False, cut_right=False):
    """(원점 xy, 수평 방향, 꼭대기 높이, 수평 되메움 길이) 목록:
    왼쪽 옆 → 왼쪽 1/4 원 → 노반 폭 → 오른쪽 1/4 원 → 오른쪽 옆

    left_edge/right_edge: 토공 끝 단면(꼭대기 선)의 좌/우 노반 끝 (x, y, z), forward: 교량 쪽 수평 단위벡터
    setback: 꼭대기 선 ~ 교대 거리. 절토 쪽(cut_left/right)은 꼭대기 선부터 교대까지 노반 끝을 따라 옆 단면을
      두고 1/4 원을 교대 쪽 모서리로 옮김 (교대 뒤를 노반 높이까지 굴착). 성토 쪽은 꼭대기 선 모서리에서 1/4 원.
    노반 폭 단면은 지반이 높으면 setback 만큼 수평으로 간 뒤 절토, 낮으면 바로 성토 (abutment_cone).
    """
    left_edge = np.asarray(left_edge, dtype=np.float64)
    right_edge = np.asarray(right_edge, dtype=np.float64)
    forward = np.asarray(forward, dtype=np.float64)
    forward = forward / np.linalg.norm(forward)
    # 바깥쪽 = 반대편 노반 끝에서 멀어지는 수평 방향 (교량이 시점/종점 어느 쪽이든 맞음)
    out_left = left_edge[:2] - right_edge[:2]
    out_left = out_left - forward * (out_left @ forward)
    out_left /= np.linalg.norm(out_left)
    setback = max(0.0, float(setback))
    n_side = max(1, int(np.ceil(setback / strip_step)))

    def side(edge, out, cut, reverse):
        """한쪽: 옆 단면(절토만) + 1/4 원. reverse 면 오른쪽 순서(1/4 원 → 옆)"""
        rays = []
        if cut and setback > 0:
            for y in np.linspace(0.0, setback, n_side + 1):
                rays.append((edge[:2] + forward * y, out, edge[2], 0.0))
            corner = edge[:2] + forward * setback
            ths = np.linspace(0.0, np.pi / 2, arc_steps + 1)[1:]
        else:
            corner = edge[:2]
            ths = np.linspace(0.0, np.pi / 2, arc_steps + 1)
        rays += [(corner, np.cos(th) * out + np.sin(th) * forward, edge[2], 0.0) for th in ths]
        return rays[::-1] if reverse else rays

    rays = side(left_edge, out_left, cut_left, False)
    width = np.linalg.norm(right_edge[:2] - left_edge[:2])
    n = max(1, int(np.ceil(width / strip_step)))
    for u in np.linspace(0.0, 1.0, n + 1)[1:-1]:
        p = left_edge + (right_edge - left_edge) * u
        rays.append((p[:2], forward, p[2], setback))
    rays += side(right_edge, -out_left, cut_right, True)
    return rays


def _is_cut_side(ground_fn, edge, out, forward, setback, step=2.0):
    """꼭대기 선 ~ 교대 사이 노반 끝 바깥 지반이 노반보다 높은지"""
    if setback <= 0:
        return False
    ys = np.linspace(0.0, setback, max(2, int(np.ceil(setback / step)) + 1))
    pts = [edge[:2] + forward * y + out * d for y in ys for d in (0.5, 1.5)]
    z = np.asarray(ground_fn(np.array(pts)), dtype=np.float64)
    z = z[np.isfinite(z)]
    return bool(len(z)) and bool((z > edge[2]).any())


def abutment_cone(spec, left_edge, right_edge, forward, ground_fn, arc_steps=6, strip_step=2.0, setback=0.0):
    """원추형 사면 (meshio 격자 메쉬, 지형 클리핑 폴리곤). 만들 수 없으면 (None, None)

    setback > 0 이면 교대 뒤(꼭대기 선 ~ 교대) 지반이 노반보다 높은 쪽은 노반 높이까지 굴착하고
    그 바깥에서 절토 사면을 냄 (cone_rays 참고)
    """
    left_edge = np.asarray(left_edge, dtype=np.float64)
    right_edge = np.asarray(right_edge, dtype=np.float64)
    fwd = np.asarray(forward, dtype=np.float64)
    fwd = fwd / np.linalg.norm(fwd)
    out_left = left_edge[:2] - right_edge[:2]
    out_left = out_left - fwd * (out_left @ fwd)
    out_left /= np.linalg.norm(out_left)
    cut_left = _is_cut_side(ground_fn, left_edge, out_left, fwd, setback, strip_step)
    cut_right = _is_cut_side(ground_fn, right_edge, -out_left, fwd, setback, strip_step)
    # 노반 폭 수평 되메움은 트랙 면(가운데가 낮을 수 있음) 아래로 숨김
    half = np.linalg.norm(right_edge[:2] - left_edge[:2]) / 2
    strip_drop = max(0.0, half * spec.formation_slope / 100.0) + _STRIP_BELOW_TRACK_M
    sections = []
    for origin, direction, top, flat in cone_rays(left_edge, right_edge, fwd, arc_steps, strip_step, setback,
                                                  cut_left, cut_right):
        ground = _ray_ground(ground_fn, origin, direction, top)
        if not ground:
            continue
        if flat > 0 and ground[0][0][1] > 0:
            # 지반이 높음: 교대 뒤를 수평으로 굴착 (바닥은 트랙 면 아래로 숨김)
            top -= strip_drop
            ground = _ray_ground(ground_fn, origin, direction, top)
            local, _flat = backfill_profile(spec, ground, flat)
        else:
            profile, _hit, _cut = benched_profile(spec, ground)
            local = [(d, z) for d, z, _code in profile]
        sections.append([(origin[0] + d * direction[0], origin[1] + d * direction[1], top + z)
                         for d, z in local])
    if len(sections) < 2:
        return None, None
    mesh = slope_grid_mesh(sections)
    crest = np.array([s[0][:2] for s in sections])
    daylight = np.array([s[-1][:2] for s in sections])
    poly = Polygon(np.concatenate([crest, daylight[::-1]]))
    if not poly.is_valid:
        poly = poly.buffer(0)
    if setback > 0 and (cut_left or cut_right):
        # 굴착한 교대 뒤 노반 폭(트랙 아래)도 지형에서 잘라냄. 위는 트랙 면이 덮음
        dig = Polygon([left_edge[:2], left_edge[:2] + fwd * setback, right_edge[:2] + fwd * setback,
                       right_edge[:2]])
        poly = poly.union(dig.buffer(0))
    return mesh, poly


def slope_end_edges(mesh):
    """사면 격자 메쉬의 첫/끝 측점 노반 끝 점 (2, 3)"""
    pts = np.asarray(mesh.points, dtype=np.float64)
    col = np.asarray(mesh.point_data["slope_col"])
    edge = pts[col == 0]
    return np.array([edge[0], edge[-1]])


def cones_at_abutments(spec, slope_lefts, slope_rights, crests, ground_fn, tol=3.0, setback=0.0):
    """토공 사면 끝이 교대 꼭대기 선(crests: [(측점, xy, 교량 쪽 방향)])에 닿는 곳마다 원추형 사면
    setback: 꼭대기 선 ~ 교대 거리 (교대 뒤 절토 굴착용)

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
            mesh, poly = abutment_cone(spec, le[j], re[j], crests[k][2], ground_fn, setback=setback)
            if mesh is not None:
                out.append((mesh, poly))
    return out
