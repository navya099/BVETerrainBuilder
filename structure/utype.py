"""U형 구조물(U-TYPE): 지하 ↔ 지상 진출입 구간의 개착 U형 옹벽 구조물

형상은 코드로 만듭니다.
- 바닥·하부 헌치부: 선택한 터널 형식의 라이닝 안쪽 단면 중 레일면 위 haunch_top 이하 부분
  (궤도 바닥, 측면 통로, 벽과 바닥이 만나는 헌치). 복선 세트는 터널과 같이 상대 선로 쪽으로 반전·넓힘
- 벽체: 헌치 위끝 안쪽 면에서 연직으로 세운 두께 t 벽. 벽 꼭대기 = 벽 바깥 지반고 + 지상 돌출 높이
  (측점·좌우마다, 이웃 측점과 평균해 매끄럽게, 최소 헌치 위끝 + _MIN_WALL_M)
- 바깥 면은 바닥 아래(_FOOT_M)까지 내려 지형 잘린 끝이 벽에 가려지게 하고, 벽 바깥 면 안쪽 지형은 잘라냄
- 양 끝은 벽·측면 통로 단면을 막음
- 터널 끝과 맞붙은 끝(JOIN_TOL_M)은 그 터널 끝에 갱문을 만들지 않고, 터널 라이닝 안쪽 단면과 U형 안쪽 단면이
  다른 부분을 연직 전면 벽으로 막음 (터널 위 지형과 U형 벽 사이, 복선 터널 → 단선 U형 두 개 사이 등)
- 개착 박스는 같은 단면에 천장 슬래브를 얹은 것 (section_profiles 의 roof)

단면 좌표는 템플릿 기준(x 오른쪽, y = 레일면 기준 높이)입니다.
"""
import logging
from dataclasses import dataclass

import numpy as np
import shapely
from shapely import Polygon

import config
from structure.bridge import TrackPath, _place
from structure.csv_object import MeshPart
from structure.tunnel_lining import (SectionPart, _cut, _uv_scale, lining_pieces, simplify, sweep,
                                     sweep_segments, tunnel_section)

HAUNCH_TOP_M = 1.0   # 하부 헌치부 절단 높이 (레일면 기준): 측면 통로 + 벽 아래 헌치
_MIN_WALL_M = 0.3    # 벽 꼭대기는 헌치 위끝보다 이만큼 이상 높게
_FOOT_M = 0.5        # 벽 바깥 면을 단면 바닥보다 이만큼 더 내림 (지형 잘린 끝 가림)
_STEP_M = 5.0        # 벽 꼭대기 높이(지반고) 측점 간격
_SMOOTH_M = 20.0     # 벽 꼭대기 높이 이동 평균 길이
JOIN_TOL_M = 5.0     # U형 끝이 터널 끝과 이 거리 안이면 맞붙은 것 (갱문 없이 전면 벽)
_PROBE_M = 0.5       # 맞붙은 측점에서 터널 쪽으로 이만큼 들어간 곳 단면을 터널 단면으로 씀


@dataclass
class _Tri:
    """_plane_section 에 넘길 삼각형 메쉬 (vertices, faces)"""
    vertices: np.ndarray
    faces: np.ndarray


@dataclass(frozen=True)
class UTypeSpec:
    """U형 구조물 설정"""
    enabled: bool = True
    wall_thickness: float = 0.6  # 벽체 두께 (m)
    protrusion: float = 1.0      # 벽 꼭대기의 지상 돌출 높이 (m)

    def validate(self):
        for name, lo in (("wall_thickness", 0.05), ("protrusion", 0.0)):
            v = getattr(self, name)
            if not np.isfinite(v) or v < lo:
                raise ValueError(f"U형 구조물 {name} 값이 올바르지 않습니다: {v}")
        return self

    def describe(self):
        if not self.enabled:
            return "U형 구조물 생성 안 함"
        return f"U형 구조물 벽 두께 {self.wall_thickness:g} m, 지상 돌출 {self.protrusion:g} m"


# ── 단면 ────────────────────────────────────────────────────
def _clip_y(segs, top):
    """선분 중 y <= top 부분만 (방향 유지)"""
    out = []
    for p, q in segs:
        if p[1] <= top and q[1] <= top:
            out.append((p, q))
        elif (p[1] - top) * (q[1] - top) < 0:
            r = p + (q - p) * ((top - p[1]) / (q[1] - p[1]))
            out.append((p, r) if p[1] < top else (r, q))
    return np.array(out, dtype=np.float64).reshape(-1, 2, 2)


def _crossings(segs, y):
    """높이 y 수평선과 만나는 선분 위 x 값들"""
    p, q = segs[:, 0], segs[:, 1]
    lo, hi = np.minimum(p[:, 1], q[:, 1]), np.maximum(p[:, 1], q[:, 1])
    hit = (lo <= y) & (y <= hi) & (hi - lo > 1e-9)
    t = (y - p[hit, 1]) / (q[hit, 1] - p[hit, 1])
    return p[hit, 0] + (q[hit, 0] - p[hit, 0]) * t


@dataclass(frozen=True)
class UTypeSection:
    """U형 단면: 하부 헌치부 부재 + 벽 안쪽 면 위치"""
    parts: list           # [SectionPart] 하부 헌치부 (y <= top)
    x_left: float         # 헌치 위끝 왼쪽 안쪽 면
    x_right: float
    top: float            # 헌치 위끝 높이
    bottom: float         # 단면 바닥 (벽 바깥 면 아래끝 = bottom - _FOOT_M)
    texture: str | None
    color: tuple
    uv_per_m: float

    def outline(self, side, step=0.05):
        """한쪽(-1 왼쪽, 1 오른쪽) 헌치부 안쪽 윤곽 [(x, y)] — 위(top)에서 바닥까지 가장 바깥 교점"""
        segs = np.concatenate([p.segments for p in self.parts])
        pts = []
        for y in np.arange(self.top, self.bottom - 1e-9, -step):
            xs = _crossings(segs, y)
            if len(xs):
                pts.append((float(xs.min() if side < 0 else xs.max()), float(y)))
        return pts


def lining_section(start_template, lining=None):
    """터널 형식 → 터널 안쪽 단면 [SectionPart] (라이닝 블록이 있으면 블록 가운데, 없으면 갱문 단면)"""
    if lining is None:
        return tunnel_section(start_template, formation_half_width=0.0)
    out = []
    for part in lining.parts:
        c = _cut(part, lining.block_length / 2)
        if len(c):
            out.append(SectionPart(simplify(c), part.texture, part.color, _uv_scale(part)))
    return out


def haunch_section(section, top=HAUNCH_TOP_M):
    """터널 안쪽 단면 → 하부 헌치부 U형 단면"""
    parts = []
    for sp in section:
        c = _clip_y(sp.segments, top)
        if len(c):
            parts.append(SectionPart(c, sp.texture, sp.color, sp.uv_per_m))
    if not parts:
        raise ValueError("터널 단면에 하부 헌치부가 없습니다.")
    xs = _crossings(np.concatenate([sp.segments for sp in section]), top)
    if len(xs) < 2:
        raise ValueError(f"터널 단면이 높이 {top:g} m 에서 벽을 만나지 않습니다.")
    ref = max(parts, key=lambda p: len(p.segments) if p.texture else 0)
    bottom = min(float(p.segments[:, :, 1].min()) for p in parts)
    return UTypeSection(parts, float(xs.min()), float(xs.max()), float(top), bottom,
                        ref.texture, ref.color, ref.uv_per_m)


def wall_segments(sec, thickness, top_left, top_right, foot_left=None, foot_right=None, roof=None):
    """측점별 벽 단면 선분 (n, k, 2, 2): 안쪽 면 → 꼭대기 → 바깥 면 (면은 보이는 쪽)

    top_left/right: 측점별 벽 꼭대기 높이 (n,). foot_left/right: 벽 바깥 면 아래끝 (n,, 기본 단면 바닥 - _FOOT_M).
    roof = (천장 높이, 슬래브 두께) 면 개착 박스: 벽은 천장까지, 천장 아래 면·슬래브 윗면 추가"""
    top_left = np.asarray(top_left, dtype=np.float64)
    top_right = np.asarray(top_right, dtype=np.float64)
    xl, xr, h, t = sec.x_left, sec.x_right, sec.top, thickness
    n = len(top_left)
    foot_left = np.full(n, sec.bottom - _FOOT_M) if foot_left is None else np.asarray(foot_left, dtype=np.float64)
    foot_right = np.full(n, sec.bottom - _FOOT_M) if foot_right is None else np.asarray(foot_right, dtype=np.float64)
    out = []
    for tl, tr, fl, fr in zip(top_left, top_right, foot_left, foot_right):
        if roof is not None:
            ceil, slab = roof
            up = ceil + slab
            segs = [((xl - t, up), (xl - t, fl)), ((xr + t, up), (xl - t, up)), ((xr + t, fr), (xr + t, up)),
                    ((xl, ceil), (xr, ceil)), ((xl, h), (xl, ceil)), ((xr, ceil), (xr, h))]
        else:
            segs = [((xl, h), (xl, tl)), ((xl, tl), (xl - t, tl)), ((xl - t, tl), (xl - t, fl)),
                    ((xr + t, fr), (xr + t, tr)), ((xr + t, tr), (xr, tr)), ((xr, tr), (xr, h))]
        out.append(segs)
    return np.array(out, dtype=np.float64)


def end_cap_polygons(sec, thickness, top_left, top_right, foot_left=None, foot_right=None):
    """끝 단면 막음 [(쪽, Polygon)] — 벽 + 헌치부(측면 통로) 단면 (템플릿 x, 레일면 기준 y)"""
    out = []
    base = sec.bottom - _FOOT_M
    feet = {-1: base if foot_left is None else foot_left, 1: base if foot_right is None else foot_right}
    for side, top in ((-1, top_left), (1, top_right)):
        foot = feet[side]
        x_wall = sec.x_left if side < 0 else sec.x_right
        x_out = x_wall + side * thickness
        inner = sec.outline(side)
        if not inner:
            continue
        ring = [(x_out, foot), (x_out, top), (x_wall, top)] + inner + [(inner[-1][0], base)]
        poly = shapely.make_valid(Polygon(ring)).buffer(0)
        if not poly.is_empty:
            out.append((side, shapely.simplify(poly, 0.01)))
    return out


# ── 배치 ────────────────────────────────────────────────────
@dataclass
class _Plan:
    name: str
    start: float
    end: float
    track: int
    path: TrackPath
    section: UTypeSection
    transform: object          # transform(local, stations) → (local, flip) 또는 None
    stations: np.ndarray       # 벽 꼭대기 높이 측점
    tops: np.ndarray           # (n, 2) 왼쪽/오른쪽 벽 꼭대기 (템플릿 좌우 기준)
    feet: np.ndarray           # (n, 2) 왼쪽/오른쪽 벽 바깥 면 아래끝 (지반이 단면 바닥보다 낮으면 지반 아래까지)
    footprint: Polygon         # 벽 바깥 면 안쪽 평면 (지형 잘라낼 곳)


class UTypeBuilder:
    """U형 구조물 목록 → 세그먼트별 조각 → 세계좌표 메쉬, 지형 잘라낼 평면

    items: [(이름, 시점, 종점, 선로 인덱스)]
    choose(track, s, e) → (UTypeSection, transform 또는 None, TrackPath): 선로·구간별 단면과 반전·넓힘
    ground_fn: 세계좌표 (n,2) → 지반고 (nan = 없음)
    """

    def __init__(self, spec, items, choose, ground_fn, height=config.RAIL_TO_FORMATION_M, tunnels=(),
                 lining_near=None, main_path=None):
        self.spec = spec
        self.height = height
        self.ground_fn = ground_fn
        self.main_path = main_path
        # lining_near(측점) → 그 측점에서 끝나거나 시작하는 터널 라이닝 MeshPart (전면 벽 단면용)
        self.lining_near = lining_near
        self.plans = []
        for name, s, e, track in items:
            s, e = float(s), float(e)
            if e - s <= 0.5:
                continue
            section, transform, path = choose(track, s, e)
            self.plans.append(self._plan(name, s, e, track, path, section, transform))
        self.pieces = [piece + (i,) for i, p in enumerate(self.plans)
                       for piece in lining_pieces(p.name, p.start, p.end)]
        # 터널과 맞붙은 측점: {측점: (터널 쪽 방향 -1 = 앞(측점 작은 쪽) / 1 = 뒤, 전면 벽을 만드는 계획 번호)}
        self.junctions = {}
        for i, p in enumerate(self.plans):
            for end, station in (("start", p.start), ("end", p.end)):
                st = _tunnel_end_near(tunnels, station, "end" if end == "start" else "start")
                if st is not None and st not in self.junctions:
                    self.junctions[st] = (-1 if end == "start" else 1, i)

    def _local(self, plan_transform, x, stations):
        """템플릿 x (n,) → 변환된 국소좌표 x"""
        local = np.column_stack([x, np.zeros(len(x)), np.zeros(len(x))])
        if plan_transform is not None:
            local, _ = plan_transform(local, stations)
        return local[:, 0]

    def _plan(self, name, s, e, track, path, sec, transform):
        n = max(2, int(np.ceil((e - s) / _STEP_M)) + 1)
        st = np.linspace(s, e, n)
        origin, tangent = path.frames(st)
        t = self.spec.wall_thickness
        outer = {}
        for side, x in ((-1, sec.x_left - t), (1, sec.x_right + t)):
            lx = self._local(transform, np.full(n, x), st)
            outer[side] = _place(np.column_stack([lx, np.zeros(n), np.zeros(n)]), origin, tangent, self.height)
        rail = origin[:, 2] + self.height
        tops, feet = [], []
        for side in (-1, 1):
            g = np.asarray(self.ground_fn(outer[side][:, :2]), dtype=np.float64) - rail
            tops.append(_smooth(st, g + self.spec.protrusion, sec.top + _MIN_WALL_M))
            feet.append(np.minimum(sec.bottom - _FOOT_M, np.where(np.isfinite(g), g - _FOOT_M, np.inf)))
        footprint = shapely.make_valid(Polygon(np.vstack([outer[-1][:, :2], outer[1][::-1, :2]]))).buffer(0)
        plan = _Plan(name, s, e, track, path, sec, transform, st, np.column_stack(tops), np.column_stack(feet),
                     footprint)
        depth = np.nanmax(np.column_stack(tops)) - sec.top
        logging.info(f"U형 구조물 {name} ({s:.0f}~{e:.0f}, 선로 인덱스 {track}): 벽 꼭대기 레일면 위 "
                     f"{np.nanmin(plan.tops):.1f}~{np.nanmax(plan.tops):.1f} m (헌치 위 최대 {depth:.1f} m)")
        return plan

    # ── 세그먼트 소유 ──
    def assign_segments(self, boxes, centers):
        """조각을 조각 중앙을 포함하는 세그먼트 중 중심이 가장 가까운 곳에 배정"""
        boxes = np.asarray(boxes, dtype=np.float64)
        centers = np.asarray(centers, dtype=np.float64)[:, :2]
        owners = {}
        for piece in self.pieces:
            plan = self.plans[piece[3]]
            x, y, _ = plan.path.frames([(piece[1] + piece[2]) / 2])[0][0]
            inside = (boxes[:, 0] <= x) & (x <= boxes[:, 2]) & (boxes[:, 1] <= y) & (y <= boxes[:, 3])
            cand = np.flatnonzero(inside) if inside.any() else np.arange(len(boxes))
            best = cand[np.argmin(np.hypot(centers[cand, 0] - x, centers[cand, 1] - y))]
            owners.setdefault(int(best) + 1, []).append(piece)
        return owners

    def footprints(self, box):
        """세그먼트 범위(shapely box)와 겹치는 U형 구조물 평면 (지형 잘라낼 곳)"""
        return [p.footprint for p in self.plans if p.footprint.intersects(box)]

    # ── 메쉬 ──
    def build(self, piece):
        """조각 (이름, 시작, 끝, 계획 번호) → MeshPart 목록"""
        _, s, e, i = piece
        plan = self.plans[i]
        sec = plan.section
        parts = sweep(sec.parts, plan.path, s, e, self.height, transform=plan.transform)
        st = plan.stations[(plan.stations > s + 1e-6) & (plan.stations < e - 1e-6)]
        st = np.r_[s, st, e]
        tl = np.interp(st, plan.stations, plan.tops[:, 0])
        tr = np.interp(st, plan.stations, plan.tops[:, 1])
        fl = np.interp(st, plan.stations, plan.feet[:, 0])
        fr = np.interp(st, plan.stations, plan.feet[:, 1])
        walls = wall_segments(sec, self.spec.wall_thickness, tl, tr, fl, fr)
        parts.append(sweep_segments(walls, st, plan.path, self.height, sec.texture, sec.color, sec.uv_per_m,
                                    plan.transform))
        for station, k in ((plan.start, 0), (plan.end, -1)):
            if abs(station - (s if k == 0 else e)) < 1e-6:
                parts += self._caps(plan, station, tl[k], tr[k], fl[k], fr[k])
                for j, (side, owner) in self.junctions.items():
                    if owner == i and abs(j - station) <= JOIN_TOL_M:
                        parts += self.junction_walls(j, side)
        return parts

    def _interior(self, plan, station, origin, right):
        """U형 안쪽 단면 (기준 측점 평면 횡거, 표고) 폴리곤: 벽 안쪽 면 사이, 단면 바닥 ~ 벽 꼭대기"""
        sec = plan.section
        x = self._local(plan.transform, np.array([sec.x_left, sec.x_right]), np.full(2, station))
        pos, tan = plan.path.frames([station])
        pts = _place(np.column_stack([x, np.zeros(2), np.zeros(2)]), pos[0], tan[0], self.height)
        lat = (pts[:, :2] - origin[:2]) @ right
        rail = pos[0, 2] + self.height
        tops = [np.interp(station, plan.stations, plan.tops[:, k]) for k in (0, 1)]
        ring = [(lat[0], rail + sec.bottom), (lat[1], rail + sec.bottom), (lat[1], rail + tops[1]),
                (lat[0], rail + tops[0])]
        return shapely.make_valid(Polygon(ring)).buffer(0)

    def junction_walls(self, station, side):
        """터널과 맞붙은 측점의 전면 벽: 터널 안쪽 단면 - U형 안쪽 단면들, U형 안쪽 단면들 - 터널 안쪽 단면"""
        from structure.portal import _clear_section, _plane_section, _wall_mesh
        lining = self.lining_near(station) if self.lining_near is not None else []
        if not lining:
            return []
        path = self.main_path or self.plans[0].path
        origin, tangent = path.frames([station])
        origin, tangent = origin[0], tangent[0]
        right = np.array([tangent[1], -tangent[0]])
        tunnel = _clear_section(_plane_section(lining, origin + np.r_[tangent, 0] * side * _PROBE_M, tangent))
        ends = [p for p in self.plans if min(abs(p.start - station), abs(p.end - station)) <= JOIN_TOL_M]
        inner = shapely.union_all([self._interior(p, p.start if abs(p.start - station) <= JOIN_TOL_M else p.end,
                                                  origin, right) for p in ends])
        if tunnel is None or inner.is_empty:
            return []
        textured = [q for q in lining if q.texture] or lining
        template = max(textured, key=lambda q: len(q.faces))
        walls = [_wall_mesh(tunnel.difference(inner), origin, tangent, template),
                 _wall_mesh(inner.difference(tunnel), origin, tangent, template)]
        walls = [w for w in walls if w is not None]
        if walls:
            logging.info(f"U형 구조물 전면 벽 ({station:.0f}): 터널 단면 {tunnel.area:.1f} m², "
                         f"U형 단면 {inner.area:.1f} m² → 벽 {sum(len(w.faces) for w in walls)}면")
        return walls

    def open_ends(self, piece):
        """조각이 만드는 계획 끝 중 터널과 맞붙지 않은 끝: [(측점, 토공 쪽 방향 -1 = 앞 / 1 = 뒤)]"""
        _, s, e, i = piece
        plan = self.plans[i]
        out = []
        for station, here, way in ((plan.start, s, -1), (plan.end, e, 1)):
            if abs(station - here) < 1e-6 and not any(abs(j - station) <= JOIN_TOL_M for j in self.junctions):
                out.append((station, way))
        return out

    def end_walls(self, piece, meshes, step=0.25, reach=80.0, min_area=0.05):
        """터널과 맞붙지 않은 U형 끝의 날개벽 (끝 측점 연직 평면, 양면)

        끝 너머 토공(깎기)의 횡단(노반·사면 meshes 를 그 평면으로 자른 선)과 지반 사이 빈 곳을 막음.
        깎기 사면은 노반 끝에서 시작해 U형 벽 바깥보다 넓으므로, 막지 않으면 끝 단면에 틈이 보임.
        meshes: 세계좌표 (points (n,3), faces (m,3)) 목록 — 노반·사면
        """
        from structure.portal import _plane_section
        plan = self.plans[piece[3]]
        sec = plan.section
        parts = [_Tri(np.asarray(p, dtype=np.float64), np.asarray(f)) for p, f in meshes if len(f)]
        out = []
        for station, way in self.open_ends(piece):
            origin, tangent = plan.path.frames([station])
            origin, tangent = origin[0], tangent[0]
            right = np.array([tangent[1], -tangent[0]])
            probe = origin + np.r_[tangent, 0] * way * _PROBE_M
            lines = _plane_section(parts, probe, tangent)
            if not lines:
                continue
            u = np.arange(-reach, reach + step / 2, step)
            low = np.full(len(u), np.inf)
            for (u0, z0), (u1, z1) in lines:
                if abs(u1 - u0) < 1e-9:
                    continue
                k = (u >= min(u0, u1)) & (u <= max(u0, u1))
                low[k] = np.minimum(low[k], z0 + (z1 - z0) * (u[k] - u0) / (u1 - u0))
            xy = probe[:2] + u[:, None] * right
            ground = np.asarray(self.ground_fn(xy), dtype=np.float64)
            ok = np.isfinite(low) & np.isfinite(ground) & (ground - low > 0.02)
            polys = []
            for run in np.split(np.arange(len(u)), np.flatnonzero(np.diff(ok.astype(int))) + 1):
                if ok[run[0]] and len(run) > 1:
                    ring = np.r_[np.column_stack([u[run], low[run]]), np.column_stack([u[run], ground[run]])[::-1]]
                    polys.append(shapely.make_valid(Polygon(ring)).buffer(0))
            if not polys:
                continue
            wall = shapely.union_all(polys).simplify(0.02).difference(self._outer(plan, station, origin, right))
            pieces = [g for g in getattr(wall, "geoms", [wall]) if isinstance(g, Polygon) and g.area > min_area]
            if not pieces:
                continue
            tris = [np.asarray(t.exterior.coords)[:3] for g in pieces
                    for t in shapely.constrained_delaunay_triangles(g).geoms]
            flat = np.vstack(tris)
            verts = np.column_stack([origin[0] + flat[:, 0] * right[0], origin[1] + flat[:, 0] * right[1],
                                     flat[:, 1]])
            faces = np.arange(len(verts)).reshape(-1, 3)
            uv = flat * sec.uv_per_m if sec.texture else None
            out.append(MeshPart(verts, faces, np.ones(len(faces), dtype=bool), uv, sec.color, sec.texture))
            logging.info(f"U형 구조물 {plan.name} 끝 날개벽 ({station:.0f}): {sum(g.area for g in pieces):.1f} m²")
        return out

    def _outer(self, plan, station, origin, right):
        """U형 바깥 단면 (끝 측점 평면 횡거, 표고): 벽 바깥 면 사이, 벽 아래끝 ~ 벽 꼭대기"""
        inner = self._interior(plan, station, origin, right)
        x0, _, x1, _ = inner.bounds
        t = self.spec.wall_thickness
        rail = plan.path.frames([station])[0][0, 2] + self.height
        top = max(np.interp(station, plan.stations, plan.tops[:, k]) for k in (0, 1))
        foot = min(np.interp(station, plan.stations, plan.feet[:, k]) for k in (0, 1))
        return shapely.box(x0 - t, rail + foot, x1 + t, rail + top)

    def _caps(self, plan, station, top_left, top_right, foot_left, foot_right):
        """끝 단면 막음 (양면)"""
        sec = plan.section
        origin, tangent = plan.path.frames([station])
        origin, tangent = origin[0], tangent[0]
        right = np.array([tangent[1], -tangent[0]])
        out = []
        for _, poly in end_cap_polygons(sec, self.spec.wall_thickness, top_left, top_right, foot_left, foot_right):
            tris = [np.asarray(t.exterior.coords)[:3] for t in shapely.constrained_delaunay_triangles(poly).geoms]
            if not tris:
                continue
            flat = np.vstack(tris)
            x = self._local(plan.transform, flat[:, 0], np.full(len(flat), station))
            verts = np.column_stack([origin[0] + x * right[0], origin[1] + x * right[1],
                                     origin[2] + self.height + flat[:, 1]])
            faces = np.arange(len(verts)).reshape(-1, 3)
            uv = np.column_stack([flat[:, 0], flat[:, 1]]) * sec.uv_per_m if sec.texture else None
            out.append(MeshPart(verts, faces, np.ones(len(faces), dtype=bool), uv, sec.color, sec.texture))
        return out


def _tunnel_end_near(tunnels, station, which):
    """터널 목록 중 시점(which="start") 또는 종점이 station 과 JOIN_TOL_M 안인 측점 (없으면 None)"""
    k = 1 if which == "start" else 2
    near = [float(t[k]) for t in tunnels if abs(float(t[k]) - station) <= JOIN_TOL_M]
    return min(near, key=lambda v: abs(v - station)) if near else None


def tunnel_joins(structure_list):
    """U형 구조물과 맞붙은 터널 끝 측점 (그 터널 끝에는 갱문을 만들지 않음)"""
    out = set()
    tunnels = structure_list.get("tunnel", []) if structure_list else []
    for _, s, e, *_ in structure_list.get("utype", []) if structure_list else []:
        for st in (_tunnel_end_near(tunnels, float(s), "end"), _tunnel_end_near(tunnels, float(e), "start")):
            if st is not None:
                out.add(st)
    return sorted(out)


def _smooth(stations, values, floor):
    """nan 은 이웃 값으로 채우고 _SMOOTH_M 이동 평균, 최소 floor"""
    v = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(v)
    if not ok.any():
        return np.full(len(v), floor)
    v = np.interp(stations, stations[ok], v[ok])
    if len(v) > 2:
        half = _SMOOTH_M / 2
        cs = np.r_[0.0, np.cumsum(v)]
        lo = np.searchsorted(stations, stations - half, side="left")
        hi = np.searchsorted(stations, stations + half, side="right")
        v = (cs[hi] - cs[lo]) / (hi - lo)
    return np.maximum(v, floor)


# ── 생성 ────────────────────────────────────────────────────
def _mirror(local, stations):
    out = local.copy()
    out[:, 0] = -out[:, 0]
    return out, True


def _section_specs(portal):
    """터널 형식 설정 → (복선 설정 또는 None, 단선 설정): U형 단면을 가져올 터널 세트 (갱문을 꺼도 형식은 씀)"""
    from dataclasses import replace

    from structure.portal import PortalSpec
    if portal is not None and portal.enabled:
        spec = portal
    elif portal is not None and portal.kind != "single":
        spec = PortalSpec.from_set(portal.kind)
    else:
        spec = PortalSpec(start_template=config.DEFAULT_PORTAL_START_TEMPLATE,
                          end_template=config.DEFAULT_PORTAL_END_TEMPLATE)
    spec = replace(spec, lining=True)
    if spec.kind == "single" or spec.single_bore:
        return None, replace(spec, single_bore=True)
    single = PortalSpec.from_set(spec.single_set) if spec.single_set else spec
    return spec, replace(single, lining=True, single_bore=True)


def _load_section(spec):
    from structure.portal import _load_set
    start, _, lining = _load_set(spec)
    files = start.texture_files() + (lining.texture_files() if lining is not None else [])
    return haunch_section(lining_section(start, lining)), files


def create_utype_builder(spec, portal, alignment, structure_list, tracks=None, groups=None, ground_fn=None,
                         rail_index=None, lining_near=None):
    """설정·구조물표(utype: [(이름, 시점, 종점, 선로 번호)])로 UTypeBuilder 생성 (없으면 None)

    단면은 터널 형식(portal)의 라이닝: 본선은 상대 선로가 노반 묶음 안이면 복선 단면(반전·넓힘), 아니면 단선
    (상대 선로가 왼쪽이면 반전). 다른 선로는 단선, 본선이 왼쪽에 있으면 반전.
    rail_index: {선로 번호: tracks 인덱스} (없으면 선로 번호 = 인덱스)
    lining_near(측점) → 터널과 맞붙은 측점의 터널 라이닝 MeshPart (전면 벽용, 없으면 전면 벽 없음)"""
    entries = structure_list.get("utype", []) if structure_list else []
    if spec is None or not spec.enabled or not entries:
        return None
    spec.validate()
    from structure.bridge import make_pairing
    from structure.portal import paired_lateral, paired_transform
    rails = [r for r in alignment.raildata if r]
    main = TrackPath([r.station for r in rails], [(r.coord.x, r.coord.y, r.coord.z) for r in rails])
    double_spec, single_spec = _section_specs(portal)
    double = _load_section(double_spec) if double_spec is not None else None
    single = _load_section(single_spec)
    textures = set(single[1]) | (set(double[1]) if double else set())
    pairing = make_pairing(main, tracks, groups) if tracks is not None and groups is not None else None
    paths = {0: main}

    def path_of(k):
        if k not in paths:
            rs = [r for r in tracks[k].raildata if r]
            paths[k] = TrackPath([r.station for r in rs], [(r.coord.x, r.coord.y, r.coord.z) for r in rs])
        return paths[k]

    def choose(k, s, e):
        mid = (s + e) / 2
        if k == 0:
            if double is not None and np.isfinite(paired_lateral(pairing, double_spec, [mid])[0]):
                return double[0], paired_transform(pairing, double_spec, s, e), main
            return single[0], paired_transform(pairing, single_spec, s, e), main
        path = path_of(k)
        pos, tan = path.frames([mid])
        mp, _ = main.frames([mid])
        lat = float((mp[0, :2] - pos[0, :2]) @ np.array([tan[0, 1], -tan[0, 0]]))
        return single[0], (_mirror if lat < 0 else None), path

    items = []
    for name, s, e, rail in entries:
        rail = int(rail or 0)
        k = rail if rail_index is None else rail_index.get(rail)
        if k is None or (tracks is not None and k >= len(tracks)) or (tracks is None and k != 0):
            logging.warning(f"U형 구조물 {name}: 선로 {rail} 번이 없어 건너뜀")
            continue
        items.append((name, s, e, k))
    if not items:
        return None
    builder = UTypeBuilder(spec, items, choose, ground_fn or (lambda xy: np.full(len(xy), np.nan)),
                           tunnels=structure_list.get("tunnel", []), lining_near=lining_near, main_path=main)
    builder.textures = sorted(textures)
    logging.info(f"U형 구조물: {len(builder.plans)}개, 조각 {len(builder.pieces)}개 ({spec.describe()})")
    return builder
