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
- 본선 구조물 안에서 상대 선로가 벌어지면 복선 ↔ 단선 단면을 자동으로 바꾸고(구간 분할), 단선 구간에는
  상대 선로에 단선 구조물을 따로 만듦. 단면이 바뀌는 측점은 끝 막음 대신 앞뒤 단면 차이를 단차 벽으로 막음

단면 좌표는 템플릿 기준(x 오른쪽, y = 레일면 기준 높이)입니다.
"""
import logging
from dataclasses import dataclass, replace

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
_COVER_M = 0.2       # 직선 벽 꼭대기가 지반보다 낮은 곳은 지반 + 이만큼까지 올림 (잘린 지형 끝 가림)
_BEAM_M = 0.7        # 복선 박스 가운데 기둥 위 천장 보 깊이 (참고 템플릿)
_MIN_SWITCH_M = 20.0  # 복선 ↔ 단선 단면 자동 전환: 이보다 짧은 구간은 앞 구간에 붙임
_WIDE_GAP_M = 25.0    # 다선 박스: 본선에서 이 간격 이하로 이어지는 같은 높이(±2 m) 선로를 박스 안 선로로 봄
_WIDE_MIN_TRACKS = 3  # 박스 안 선로가 이 개수 이상인 측점이 있으면 다선(외곽 포락) 박스
_WIDE_PILLAR_GAP_M = 4.0  # 다선 박스 기둥: 이웃 선로 간격이 이 이상이면 가운데에 기둥 열
_WIDE_STEP_M = 1.5    # 다선 박스: 이웃 측점 사이 폭이 이보다 크게 바뀌면(선로 시작·끝) 직각 끝벽으로 꺾음
_WIDE_STEP_EPS = 0.01  # 끝벽 두께 방향 측점 간격
_BEAM_JOIN_M = 1.0    # 다선 박스 천장 보: 이웃 기둥 횡거 차가 이 안이면 같은 열로 이음
_PARTNER_MAX_M = 30.0  # 단선 구간 상대 선로 U형·박스 자동 생성: 시작 측점에서 본선과 이 거리 안 (높이 차 ±2 m)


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
    box_wall: float = 1.0        # 개착 박스 벽체 두께 (m)
    box_slab: float = 1.0        # 개착 박스 천장 슬래브 두께 (m)
    box_ceiling: float = 7.5     # 개착 박스 내공 높이 (레일면 기준, m). 노선마다 다름, 0 = 터널 형식 단면 꼭대기
                                 # 구조물표 `개착박스` 시트 6번째 열에 적으면 그 박스만 그 값
    box_haunch_w: float = 0.4    # 박스 천장 모서리 헌치 가로 (m), 0 = 없음
    box_haunch_h: float = 0.4    # 박스 천장 모서리 헌치 세로 (m), 0 = 없음
    pillar_width: float = 0.4    # 복선 박스 가운데 기둥 폭 (m), 0 = 기둥 없음
    pillar_length: float = 1.5   # 기둥 하나의 길이 (진행 방향, m)
    pillar_spacing: float = 3.0  # 기둥 중심 간격 (m)
    u_linear: bool = True        # U형 벽 꼭대기: True = 양 끝 높이 사이 직선(도면식), False = 지반 + 돌출

    def validate(self):
        for name, lo in (("wall_thickness", 0.05), ("protrusion", 0.0), ("box_wall", 0.05), ("box_slab", 0.1),
                         ("box_ceiling", 0.0), ("box_haunch_w", 0.0), ("box_haunch_h", 0.0),
                         ("pillar_width", 0.0), ("pillar_length", 0.1), ("pillar_spacing", 0.1)):
            v = getattr(self, name)
            if not np.isfinite(v) or v < lo:
                raise ValueError(f"U형 구조물 {name} 값이 올바르지 않습니다: {v}")
        if self.pillar_width > 0 and self.pillar_length > self.pillar_spacing:
            raise ValueError("개착 박스 기둥 길이가 기둥 간격보다 깁니다.")
        return self

    def describe(self):
        if not self.enabled:
            return "U형 구조물 생성 안 함"
        ceiling = f"{self.box_ceiling:g} m" if self.box_ceiling > 0 else "터널 단면 높이"
        haunch = (f"헌치 {self.box_haunch_w:g}x{self.box_haunch_h:g} m"
                  if self.box_haunch_w > 0 and self.box_haunch_h > 0 else "헌치 없음")
        pillar = (f"복선 가운데 기둥 {self.pillar_width:g} m (길이 {self.pillar_length:g} m, "
                  f"간격 {self.pillar_spacing:g} m)" if self.pillar_width > 0 else "기둥 없음")
        top = "직선(도면식)" if self.u_linear else "지반 + 돌출"
        return (f"U형 구조물 벽 두께 {self.wall_thickness:g} m, 지상 돌출 {self.protrusion:g} m, 벽 높이 {top}, "
                f"개착 박스 벽 {self.box_wall:g} m, 슬래브 {self.box_slab:g} m, 내공 {ceiling}, {haunch}, {pillar}")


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
    crown: float = float("nan")  # 원래 터널 안쪽 단면 꼭대기 높이 (개착 박스 내공 기본값)
    double: bool = False         # 복선 단면 (개착 박스 가운데 기둥)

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
    crown = max(float(sp.segments[:, :, 1].max()) for sp in section)
    return UTypeSection(parts, float(xs.min()), float(xs.max()), float(top), bottom,
                        ref.texture, ref.color, ref.uv_per_m, crown)


def wall_segments(sec, thickness, top_left, top_right, foot_left=None, foot_right=None, roof=None):
    """측점별 벽 단면 선분 (n, k, 2, 2): 안쪽 면 → 꼭대기 → 바깥 면 (면은 보이는 쪽)

    top_left/right: 측점별 벽 꼭대기 높이 (n,). foot_left/right: 벽 바깥 면 아래끝 (n,, 기본 단면 바닥 - _FOOT_M).
    roof = (천장 높이, 슬래브 두께[, 헌치 가로, 헌치 세로]) 면 개착 박스: 벽은 천장까지, 천장 아래 면·슬래브 윗면 추가
    (헌치가 있으면 천장 양 모서리를 비스듬히 깎음)"""
    top_left = np.asarray(top_left, dtype=np.float64)
    top_right = np.asarray(top_right, dtype=np.float64)
    xl, xr, h, t = sec.x_left, sec.x_right, sec.top, thickness
    n = len(top_left)
    foot_left = np.full(n, sec.bottom - _FOOT_M) if foot_left is None else np.asarray(foot_left, dtype=np.float64)
    foot_right = np.full(n, sec.bottom - _FOOT_M) if foot_right is None else np.asarray(foot_right, dtype=np.float64)
    out = []
    for tl, tr, fl, fr in zip(top_left, top_right, foot_left, foot_right):
        if roof is not None:
            ceil, slab, hw, hh = (tuple(roof) + (0.0, 0.0))[:4]
            up = ceil + slab
            segs = [((xl - t, up), (xl - t, fl)), ((xr + t, up), (xl - t, up)), ((xr + t, fr), (xr + t, up))]
            if hw > 0 and hh > 0:
                segs += [((xl + hw, ceil), (xr - hw, ceil)), ((xl, h), (xl, ceil - hh)), ((xr, ceil - hh), (xr, h)),
                         ((xl, ceil - hh), (xl + hw, ceil)), ((xr - hw, ceil), (xr, ceil - hh))]
            else:
                segs += [((xl, ceil), (xr, ceil)), ((xl, h), (xl, ceil)), ((xr, ceil), (xr, h))]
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


def _ceiling_ring(sec, ceiling, haunch=(0.0, 0.0)):
    """박스 천장 윤곽 (왼쪽 벽 위 → 오른쪽 벽 위), 헌치가 있으면 모서리 깎음"""
    hw, hh = haunch
    if hw > 0 and hh > 0:
        return [(sec.x_left, ceiling - hh), (sec.x_left + hw, ceiling), (sec.x_right - hw, ceiling),
                (sec.x_right, ceiling - hh)]
    return [(sec.x_left, ceiling), (sec.x_right, ceiling)]


def box_cap_polygon(sec, thickness, ceiling, slab, foot=None, haunch=(0.0, 0.0)):
    """개착 박스 끝 단면 막음 Polygon: 벽 바깥 면·슬래브 윗면 사각형 - 안쪽 빈 공간 (템플릿 x, 레일면 기준 y)"""
    foot = sec.bottom - _FOOT_M if foot is None else foot
    left, right = sec.outline(-1), sec.outline(1)
    if not left or not right:
        return None
    ring = _ceiling_ring(sec, ceiling, haunch)
    hole = Polygon(ring[:len(ring) // 2][::-1] + left + right[::-1] + ring[len(ring) // 2:][::-1])
    outer = shapely.box(sec.x_left - thickness, foot, sec.x_right + thickness, ceiling + slab)
    poly = outer.difference(shapely.make_valid(hole).buffer(0))
    return None if poly.is_empty else shapely.simplify(poly, 0.01)


# ── 배치 ────────────────────────────────────────────────────
U_KIND, BOX_KIND = "U형", "개착박스"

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
    footprint: Polygon         # 벽 바깥 면 안쪽 평면 (U형: 지형 잘라낼 곳, 박스: 다른 선로가 안에 있는지)
    kind: str = U_KIND         # U_KIND 또는 BOX_KIND
    ground: np.ndarray = None  # (n, 2) 벽 바깥 면 지반고 (레일면 기준, nan = 없음)
    ceiling: float = float("nan")  # 개착 박스 내공 높이 (레일면 기준)
    group: int = -1            # 같은 구조물표 행에서 나뉜 계획 (복선 ↔ 단선 자동 전환), -1 = 나뉘지 않음
    members: np.ndarray = None  # 다선 박스: (n, m) 측점별 박스 안 선로 횡거 (본선 기준 오른쪽 +, nan = 없음)
    layout: object = None      # 다선 박스 WideLayout


class UTypeBuilder:
    """U형 구조물 목록 → 세그먼트별 조각 → 세계좌표 메쉬, 지형 잘라낼 평면

    items: [(이름, 시점, 종점, 선로 인덱스[, 종류 U_KIND/BOX_KIND[, 박스 내공 높이 또는 None
             [, 묶음 번호(같은 행에서 나뉜 구간) [, 단면 "double"/"single"]]]])]
    choose(track, s, e[, 단면]) → (UTypeSection, transform 또는 None, TrackPath): 선로·구간별 단면과 반전·넓힘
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
        for name, s, e, track, *rest in items:
            s, e = float(s), float(e)
            if e - s <= 0.5:
                continue
            kind = rest[0] if rest else U_KIND
            ceiling = rest[1] if len(rest) > 1 else None
            group = rest[2] if len(rest) > 2 and rest[2] is not None else -1
            mode = rest[3] if len(rest) > 3 else None
            section, transform, path = choose(track, s, e, mode) if mode else choose(track, s, e)
            plan = self._plan(name, s, e, track, path, section, transform, kind, ceiling)
            plan.group = group
            if isinstance(mode, WideLayout):
                plan.members = mode.members_at(plan.stations)
                plan.layout = mode
            self.plans.append(plan)
        self.pieces = [piece + (i,) for i, p in enumerate(self.plans)
                       for piece in lining_pieces(p.name, p.start, p.end)]
        # 터널과 맞붙은 측점: {측점: (터널 쪽 방향 -1 = 앞(측점 작은 쪽) / 1 = 뒤, 전면 벽을 만드는 계획 번호)}
        self.junctions = {}
        for i, p in enumerate(self.plans):
            for end, station in (("start", p.start), ("end", p.end)):
                st = _tunnel_end_near(tunnels, station, "end" if end == "start" else "start")
                if st is not None and st not in self.junctions:
                    self.junctions[st] = (-1 if end == "start" else 1, i)
        # 개착 박스와 맞붙은 U형 끝: [(U형 계획 번호, 측점, 박스 계획 번호)] — U형 안쪽 중 박스 안쪽 밖을 벽으로
        self.box_joins = []
        for i, p in enumerate(self.plans):
            if p.kind != U_KIND:
                continue
            for station in (p.start, p.end):
                for j, q in enumerate(self.plans):
                    if q.kind == BOX_KIND and q.track == p.track and \
                            min(abs(q.start - station), abs(q.end - station)) <= JOIN_TOL_M:
                        self.box_joins.append((i, station, j))
        # 복선 ↔ 단선 단면이 바뀌는 측점: [(측점, 앞 계획 번호들, 뒤 계획 번호들)] — 끝 막음 대신 단차 벽
        self.switches = []
        for g in sorted({p.group for p in self.plans if p.group >= 0}):
            members = [i for i, p in enumerate(self.plans) if p.group == g]
            for station in sorted({self.plans[i].end for i in members} & {self.plans[i].start for i in members}):
                before = [i for i in members if abs(self.plans[i].end - station) <= 1e-6]
                after = [i for i in members if abs(self.plans[i].start - station) <= 1e-6]
                self.switches.append((station, before, after))
        # 같은 선로·같은 종류 구조물 행이 맞붙은 곳 (다선 정거장 박스 → 복선 박스 등): 끝 막음 대신 단차 벽
        for i, p in enumerate(self.plans):
            for j, q in enumerate(self.plans):
                if i != j and p.track == q.track and p.kind == q.kind and abs(p.end - q.start) <= 0.5 and \
                        not any(i in w[1] and j in w[2] for w in self.switches):
                    self.switches.append((p.end, [i], [j]))
        # 나뉜 U형의 직선 벽 꼭대기는 원래 행 전체(시점 ~ 종점)로 구함: 계획마다 고치기 전에 양 끝 높이를 먼저 정함
        self._group_lines = {}
        for g in sorted({p.group for p in self.plans if p.group >= 0 and p.kind == U_KIND}):
            members = [i for i, p in enumerate(self.plans) if p.group == g]
            track = min(self.plans[i].track for i in members)
            main = sorted((i for i in members if self.plans[i].track == track), key=lambda i: self.plans[i].start)
            first, last = main[0], main[-1]
            self._group_lines[g] = (self.plans[first].start, self.plans[last].end,
                                    self._end_top(first, self.plans[first].start, 0),
                                    self._end_top(last, self.plans[last].end, -1))
        for i, p in enumerate(self.plans):
            if p.kind == U_KIND:
                self._finish_u(i)

    def _local(self, plan_transform, x, stations):
        """템플릿 x (n,) → 변환된 국소좌표 x"""
        local = np.column_stack([x, np.zeros(len(x)), np.zeros(len(x))])
        if plan_transform is not None:
            local, _ = plan_transform(local, stations)
        return local[:, 0]

    @property
    def haunch(self):
        """박스 천장 헌치 (가로, 세로), 둘 중 하나라도 0 이면 없음"""
        hw, hh = self.spec.box_haunch_w, self.spec.box_haunch_h
        return (hw, hh) if hw > 0 and hh > 0 else (0.0, 0.0)

    def thickness(self, plan_or_kind):
        """벽 두께: U형 = wall_thickness, 개착 박스 = box_wall"""
        kind = getattr(plan_or_kind, "kind", plan_or_kind)
        return self.spec.box_wall if kind == BOX_KIND else self.spec.wall_thickness

    def _plan(self, name, s, e, track, path, sec, transform, kind=U_KIND, ceiling=None):
        n = max(2, int(np.ceil((e - s) / _STEP_M)) + 1)
        st = np.linspace(s, e, n)
        origin, tangent = path.frames(st)
        t = self.thickness(kind)
        outer = {}
        for side, x in ((-1, sec.x_left - t), (1, sec.x_right + t)):
            lx = self._local(transform, np.full(n, x), st)
            outer[side] = _place(np.column_stack([lx, np.zeros(n), np.zeros(n)]), origin, tangent, self.height)
        rail = origin[:, 2] + self.height
        if kind == BOX_KIND:
            return self._box_plan(name, s, e, track, path, sec, transform, st, outer, rail, ceiling)
        tops, feet, ground = [], [], []
        for side in (-1, 1):
            g = np.asarray(self.ground_fn(outer[side][:, :2]), dtype=np.float64) - rail
            ground.append(g)
            tops.append(_smooth(st, g + self.spec.protrusion, sec.top + _MIN_WALL_M))
            feet.append(np.minimum(sec.bottom - _FOOT_M, np.where(np.isfinite(g), g - _FOOT_M, np.inf)))
        footprint = shapely.make_valid(Polygon(np.vstack([outer[-1][:, :2], outer[1][::-1, :2]]))).buffer(0)
        return _Plan(name, s, e, track, path, sec, transform, st, np.column_stack(tops), np.column_stack(feet),
                     footprint, ground=np.column_stack(ground))

    def _finish_u(self, i):
        """U형 벽 꼭대기 확정 (모든 계획을 만든 뒤: 맞붙은 박스 높이를 알아야 함)

        u_linear: 양 끝 높이 사이 직선 — 도면처럼 선로가 올라오면서 벽 높이가 고르게 줄어듦.
        끝 높이 = 맞붙은 개착 박스 슬래브 윗면, 아니면 그 끝 지반 + 돌출(이동 평균).
        DEM 지반이 직선보다 높은 곳만 지반 + _COVER_M 까지 올려 잘린 지형 끝이 보이지 않게 함."""
        plan = self.plans[i]
        sec = plan.section
        if self.spec.u_linear:
            if plan.group in self._group_lines:
                s0, s1, h0, h1 = self._group_lines[plan.group]
            else:
                s0, s1 = plan.start, plan.end
                h0, h1 = self._end_top(i, plan.start, 0), self._end_top(i, plan.end, -1)
            f = np.clip((plan.stations - s0) / (s1 - s0), 0.0, 1.0)[:, None]
            line = h0 + (h1 - h0) * f
            line = np.maximum(line, sec.top + _MIN_WALL_M)
            g = np.where(np.isfinite(plan.ground), plan.ground + _COVER_M, -np.inf)
            raised = (g > line).any(axis=1)
            plan.tops = np.maximum(line, g)
            if raised.any():
                logging.info(f"U형 구조물 {plan.name}: 직선 벽 꼭대기보다 지반이 높은 {int(raised.sum())}곳"
                             f"(전체 {len(raised)}곳)은 지반 + {_COVER_M:g} m 까지 올림")
        depth = np.nanmax(plan.tops) - sec.top
        mode = "직선" if self.spec.u_linear else "지반 + 돌출"
        logging.info(f"U형 구조물 {plan.name} ({plan.start:.0f}~{plan.end:.0f}, 선로 인덱스 {plan.track}): "
                     f"벽 꼭대기({mode}) 레일면 위 {plan.tops[0].mean():.1f} → {plan.tops[-1].mean():.1f} m, "
                     f"{np.nanmin(plan.tops):.1f}~{np.nanmax(plan.tops):.1f} m (헌치 위 최대 {depth:.1f} m)")

    def _end_top(self, i, station, k):
        """U형 끝 벽 꼭대기 높이 (좌, 우): 맞붙은 개착 박스 슬래브 윗면, 아니면 그 끝 지반 + 돌출"""
        box = [self.plans[j] for u, at, j in self.box_joins if u == i and abs(at - station) <= 1e-6]
        return np.full(2, box[0].tops[0, 0]) if box else self.plans[i].tops[k].copy()

    def _box_plan(self, name, s, e, track, path, sec, transform, st, outer, rail, ceiling=None):
        """개착 박스: 벽·슬래브 높이 일정 (내공 = 구조물표 값 > 설정 > 터널 단면 꼭대기), 지형은 자르지 않음"""
        if ceiling is None or not np.isfinite(ceiling) or ceiling <= 0:
            ceiling = self.spec.box_ceiling if self.spec.box_ceiling > 0 else sec.crown
        if not np.isfinite(ceiling) or ceiling <= sec.top:
            raise ValueError(f"개착 박스 {name}: 내공 높이 {ceiling} m 가 하부 헌치부({sec.top:g} m)보다 낮습니다.")
        n = len(st)
        top = ceiling + self.spec.box_slab
        footprint = shapely.make_valid(Polygon(np.vstack([outer[-1][:, :2], outer[1][::-1, :2]]))).buffer(0)
        plan = _Plan(name, s, e, track, path, sec, transform, st, np.full((n, 2), top),
                     np.full((n, 2), sec.bottom - _FOOT_M), footprint, kind=BOX_KIND, ceiling=ceiling)
        cover = np.r_[[np.asarray(self.ground_fn(outer[k][:, :2]), dtype=np.float64) for k in (-1, 1)]] - rail - top
        msg = (f"개착 박스 {name} ({s:.0f}~{e:.0f}, 선로 인덱스 {track}): 내공 {ceiling:.2f} m, "
               f"슬래브 윗면 레일면 위 {top:.2f} m")
        if np.isfinite(cover).any():
            msg += f", 토피 {np.nanmin(cover):.1f}~{np.nanmax(cover):.1f} m"
        logging.info(msg)
        if np.isfinite(cover).any() and np.nanmin(cover) < 0:
            logging.warning(f"개착 박스 {name}: 슬래브가 지반 위로 나오는 곳이 있습니다 (토피 {np.nanmin(cover):.1f} m). "
                            "지형은 박스 위를 덮으므로 표고 보정·구간을 확인하세요.")
        return plan

    def track_ranges(self, k, path=None):
        """선로 k 코리더에 넣을 구간 [(이름, 시점, 종점, 종류)]

        그 선로의 계획 전부 + 본선 계획 중 선로 k 가 벽 바깥 면 안(평면)에 있는 구간 (복선 U형·박스의 상대 선로 등).
        본선 구조물과 떨어진 선로(위를 지나는 다른 노선 등)는 넣지 않음."""
        cache = self.__dict__.setdefault("_range_cache", {})
        if k not in cache:
            cache[k] = self._track_ranges(k, path)
        return list(cache[k])

    def _track_ranges(self, k, path):
        out = [(p.name, p.start, p.end, p.kind) for p in self.plans if p.track == k]
        if k == 0 or path is None:
            return out
        for p in self.plans:
            if p.track != 0:
                continue
            lo, hi = max(p.start, path.s[0]), min(p.end, path.s[-1])
            if hi - lo < 1.0:
                continue
            st = np.linspace(lo, hi, max(2, int(np.ceil((hi - lo) / _STEP_M)) + 1))
            pos, _ = path.frames(st)
            # 높이도 확인: 본선 레일면 ± 2 m 안 (위를 지나는 선로 제외)
            mp, _ = p.path.frames(st)
            inside = shapely.contains_xy(p.footprint.buffer(0.5), pos[:, 0], pos[:, 1]) & \
                (np.abs(pos[:, 2] - mp[:, 2]) <= 2.0)
            for run in np.split(np.arange(len(st)), np.flatnonzero(np.diff(inside.astype(int))) + 1):
                if inside[run[0]] and st[run[-1]] - st[run[0]] >= 1.0:
                    out.append((p.name, float(st[run[0]]), float(st[run[-1]]), p.kind))
        return out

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
        return [p.footprint for p in self.plans if p.kind == U_KIND and p.footprint.intersects(box)]

    # ── 메쉬 ──
    def build(self, piece):
        """조각 (이름, 시작, 끝, 계획 번호) → MeshPart 목록"""
        _, s, e, i = piece
        plan = self.plans[i]
        sec = plan.section
        if plan.layout is not None:
            # 다선 박스: 폭이 꺾이는 측점(직각 끝벽)을 그대로 쓰도록 측점을 맞춤
            st = plan.layout.stations_in(s, e)
            parts = [sweep_segments(np.broadcast_to(sp.segments, (len(st),) + sp.segments.shape), st, plan.path,
                                    self.height, sp.texture, sp.color, sp.uv_per_m, plan.transform)
                     for sp in sec.parts]
        else:
            parts = sweep(sec.parts, plan.path, s, e, self.height, transform=plan.transform)
            st = plan.stations[(plan.stations > s + 1e-6) & (plan.stations < e - 1e-6)]
            st = np.r_[s, st, e]
        tl = np.interp(st, plan.stations, plan.tops[:, 0])
        tr = np.interp(st, plan.stations, plan.tops[:, 1])
        fl = np.interp(st, plan.stations, plan.feet[:, 0])
        fr = np.interp(st, plan.stations, plan.feet[:, 1])
        roof = (plan.ceiling, self.spec.box_slab) + self.haunch if plan.kind == BOX_KIND else None
        walls = wall_segments(sec, self.thickness(plan), tl, tr, fl, fr, roof=roof)
        parts.append(sweep_segments(walls, st, plan.path, self.height, sec.texture, sec.color, sec.uv_per_m,
                                    plan.transform))
        if plan.kind == BOX_KIND and (sec.double or plan.members is not None) and self.spec.pillar_width > 0:
            parts += self.pillars(plan, s, e)
        for station, k in ((plan.start, 0), (plan.end, -1)):
            if abs(station - (s if k == 0 else e)) < 1e-6:
                switch = [w for w in self.switches if abs(w[0] - station) <= 0.5 and i in w[1] + w[2]]
                if switch:
                    if i == switch[0][1][0]:
                        parts += self.switch_walls(*switch[0])
                    continue
                parts += self._caps(plan, station, tl[k], tr[k], fl[k], fr[k])
                for j, (side, owner) in self.junctions.items():
                    if owner == i and abs(j - station) <= JOIN_TOL_M:
                        parts += self.junction_walls(j, side)
                for u, at, b in self.box_joins:
                    if u == i and abs(at - station) <= 1e-6:
                        parts += self.box_join_walls(u, at, b)
        return parts

    def pillars(self, plan, s, e):
        """복선 박스 가운데 기둥 (두 선로 사이, 벽 안쪽 면 가운데) + 기둥 위 천장 보 (깊이 _BEAM_M)

        기둥 중심 = 계획 시점 + 간격 × (k + 0.5). 조각 [s, e) 안에 중심이 있는 기둥만 (조각 사이 중복 없음)."""
        spec, sec = self.spec, plan.section
        w, half = spec.pillar_width, spec.pillar_width / 2
        wide = plan.members is not None

        def centre(stations):
            st = np.asarray(stations, dtype=np.float64)
            xl = self._local(plan.transform, np.full(len(st), sec.x_left), st)
            xr = self._local(plan.transform, np.full(len(st), sec.x_right), st)
            return (xl + xr) / 2

        bottom, top = sec.bottom, plan.ceiling
        y_top = top - _BEAM_M
        out = []
        k0 = int(np.ceil((s - plan.start) / spec.pillar_spacing - 0.5))
        cs = plan.start + spec.pillar_spacing * (np.arange(k0, k0 + int((e - s) / spec.pillar_spacing) + 2) + 0.5)
        cs = cs[(cs >= s) & (cs < e) & (cs + spec.pillar_length / 2 <= plan.end)]
        verts, faces, uvs = [], [], []
        for c in cs:
            a, b = c - spec.pillar_length / 2, c + spec.pillar_length / 2
            origin, tangent = plan.path.frames([a, b])
            lines = [centre([a, b])] if not wide else [np.full(2, m) for m in self._pillar_lines(plan, c)]
            for mid in lines:
                corner = {}
                for j in (0, 1):
                    for sx in (-1, 1):
                        for y in (bottom, y_top):
                            corner[(j, sx, y)] = _place(np.array([[mid[j] + sx * half, y, 0.0]]), origin[j],
                                                        tangent[j], self.height)[0]
                quads = [[(0, -1), (1, -1)], [(0, 1), (1, 1)], [(0, -1), (0, 1)], [(1, -1), (1, 1)]]
                for (p0, p1) in quads:
                    n = len(verts)
                    for (j, sx) in (p0, p1):
                        for y in (bottom, y_top):
                            verts.append(corner[(j, sx, y)])
                    horiz = spec.pillar_length if p0[0] != p1[0] else w
                    uvs += [(0, bottom), (0, y_top), (horiz, bottom), (horiz, y_top)]
                    faces += [(n, n + 2, n + 3), (n, n + 3, n + 1)]
        if verts:
            uv = np.array(uvs) * sec.uv_per_m if sec.texture else None
            out.append(MeshPart(np.array(verts), np.array(faces), np.ones(len(faces), dtype=bool), uv,
                                sec.color, sec.texture))
        if wide:
            beams = self._wide_beams(plan, cs)
            if beams is not None:
                out.append(beams)
            return out
        # 천장 보: 기둥 위를 따라 이어짐 (아래 면 + 양 옆 면)
        st = plan.stations[(plan.stations > s + 1e-6) & (plan.stations < e - 1e-6)]
        st = np.r_[s, st, e]
        c = centre(st)
        y0, y1 = top - _BEAM_M, top
        segs = np.stack([np.array([((m - half, y1), (m - half, y0)), ((m - half, y0), (m + half, y0)),
                                   ((m + half, y0), (m + half, y1))]) for m in c])
        out.append(sweep_segments(segs, st, plan.path, self.height, sec.texture, sec.color, sec.uv_per_m))
        return out

    def _wide_beams(self, plan, cs):
        """다선 박스 천장 보: 기둥 c 에서 다음 기둥(c + 간격)까지, 같은 열(횡거 차 _BEAM_JOIN_M 안)끼리 이음"""
        spec, sec = self.spec, plan.section
        half = spec.pillar_width / 2
        y0, y1 = plan.ceiling - _BEAM_M, plan.ceiling
        verts, faces, uvs = [], [], []
        for c in cs:
            nxt = c + spec.pillar_spacing
            if nxt + spec.pillar_length / 2 > plan.end:
                continue
            here, there = self._pillar_lines(plan, c), self._pillar_lines(plan, nxt)
            for m in here:
                near = [m2 for m2 in there if abs(m2 - m) <= _BEAM_JOIN_M]
                if not near:
                    continue
                m2 = min(near, key=lambda v: abs(v - m))
                segs = np.stack([np.array([((x - half, y1), (x - half, y0)), ((x - half, y0), (x + half, y0)),
                                           ((x + half, y0), (x + half, y1))]) for x in (m, m2)])
                part = sweep_segments(segs, np.array([c, nxt]), plan.path, self.height, sec.texture, sec.color,
                                      sec.uv_per_m)
                faces.append(part.faces + sum(len(v) for v in verts))
                verts.append(part.vertices)
                if part.uv is not None:
                    uvs.append(part.uv)
        if not verts:
            return None
        uv = np.vstack(uvs) if uvs and len(uvs) == len(verts) else None
        faces = np.vstack(faces)
        return MeshPart(np.vstack(verts), faces, np.ones(len(faces), dtype=bool), uv, sec.color, sec.texture)

    def _pillar_lines(self, plan, c):
        """다선 박스 측점 c 의 기둥 열 횡거 (본선 기준): 이웃한 박스 안 선로 사이 가운데 (간격 _WIDE_PILLAR_GAP_M 이상)"""
        i = int(np.clip(np.searchsorted(plan.stations, c), 0, len(plan.stations) - 1))
        lat = np.sort(plan.members[i][np.isfinite(plan.members[i])])
        gaps = np.diff(lat)
        return [float((lat[k] + lat[k + 1]) / 2) for k in np.flatnonzero(gaps >= _WIDE_PILLAR_GAP_M)]

    def switch_walls(self, station, before, after):
        """복선 ↔ 단선 단면이 바뀌는 측점의 단차 벽 (연직, 양면)

        앞·뒤 안쪽 단면(합집합)이 다른 부분 + 바깥 면 안쪽이 다른 부분. 단선 두 개 사이 흙 쪽으로 열린 곳도 막음"""
        path = self.plans[before[0]].path
        origin, tangent = path.frames([station])
        origin, tangent = origin[0], tangent[0]
        right = np.array([tangent[1], -tangent[0]])

        def union(idx, fn):
            return shapely.union_all([fn(self.plans[j], station, origin, right) for j in idx])
        inner = union(before, self._interior).symmetric_difference(union(after, self._interior))
        outer = union(before, self._outer).symmetric_difference(union(after, self._outer))
        wall = shapely.union_all([inner, outer])
        part = self._flat_wall(wall, origin, right, self.plans[before[0]].section)
        if part is None:
            return []
        names = "·".join(sorted({self.plans[j].name for j in before + after}))
        logging.info(f"{self.plans[before[0]].kind} {names} 단면 단차 벽 ({station:.0f}): {wall.area:.1f} m²")
        return [part]

    def box_join_walls(self, u, station, b):
        """U형 끝과 맞붙은 개착 박스: U형 안쪽 단면 중 박스 안쪽 밖(슬래브·박스 위 흙막이)을 연직 벽으로"""
        plan, box = self.plans[u], self.plans[b]
        origin, tangent = plan.path.frames([station])
        origin, tangent = origin[0], tangent[0]
        right = np.array([tangent[1], -tangent[0]])
        at = box.start if abs(box.start - station) <= abs(box.end - station) else box.end
        wall = self._interior(plan, station, origin, right).difference(self._interior(box, at, origin, right))
        part = self._flat_wall(wall, origin, right, plan.section)
        if part is None:
            return []
        logging.info(f"U형 구조물 {plan.name} ↔ 개착 박스 {box.name} 전면 벽 ({station:.0f}): {wall.area:.1f} m²")
        return [part]

    @staticmethod
    def _flat_wall(poly, origin, right, sec, min_area=0.05):
        """(횡거, 표고) 평면 폴리곤 → origin 위치 연직 벽 MeshPart (양면, U형 단면 텍스처)"""
        pieces = [g for g in getattr(poly, "geoms", [poly]) if isinstance(g, Polygon) and g.area > min_area]
        if not pieces:
            return None
        tris = [np.asarray(t.exterior.coords)[:3] for g in pieces
                for t in shapely.constrained_delaunay_triangles(g).geoms]
        if not tris:
            return None
        flat = np.vstack(tris)
        verts = np.column_stack([origin[0] + flat[:, 0] * right[0], origin[1] + flat[:, 0] * right[1], flat[:, 1]])
        faces = np.arange(len(verts)).reshape(-1, 3)
        uv = flat * sec.uv_per_m if sec.texture else None
        return MeshPart(verts, faces, np.ones(len(faces), dtype=bool), uv, sec.color, sec.texture)

    def _interior(self, plan, station, origin, right):
        """U형 안쪽 단면 (기준 측점 평면 횡거, 표고) 폴리곤: 벽 안쪽 면 사이, 단면 바닥 ~ 벽 꼭대기"""
        sec = plan.section
        x = self._local(plan.transform, np.array([sec.x_left, sec.x_right]), np.full(2, station))
        pos, tan = plan.path.frames([station])
        pts = _place(np.column_stack([x, np.zeros(2), np.zeros(2)]), pos[0], tan[0], self.height)
        lat = (pts[:, :2] - origin[:2]) @ right
        rail = pos[0, 2] + self.height
        tops = [np.interp(station, plan.stations, plan.tops[:, k]) for k in (0, 1)]
        if plan.kind == BOX_KIND:
            # 천장 윤곽(헌치 포함)을 같은 방법으로 옮김
            ceil = _ceiling_ring(sec, plan.ceiling, self.haunch)
            cx = self._local(plan.transform, np.array([p[0] for p in ceil]), np.full(len(ceil), station))
            cp = _place(np.column_stack([cx, np.zeros(len(ceil)), np.zeros(len(ceil))]), pos[0], tan[0], self.height)
            clat = (cp[:, :2] - origin[:2]) @ right
            ring = [(lat[0], rail + sec.bottom), (lat[1], rail + sec.bottom)] + \
                [(la, rail + y) for la, (_, y) in zip(clat[::-1], ceil[::-1])]
            return shapely.make_valid(Polygon(ring)).buffer(0)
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
            kinds = "·".join(sorted({p.kind for p in ends}))
            logging.info(f"{kinds} 전면 벽 ({station:.0f}): 터널 단면 {tunnel.area:.1f} m², "
                         f"{kinds} 단면 {inner.area:.1f} m² → 벽 {sum(len(w.faces) for w in walls)}면")
        return walls

    def open_ends(self, piece):
        """조각이 만드는 계획 끝 중 터널과 맞붙지 않은 끝: [(측점, 토공 쪽 방향 -1 = 앞 / 1 = 뒤)]"""
        _, s, e, i = piece
        plan = self.plans[i]
        out = []
        for station, here, way in ((plan.start, s, -1), (plan.end, e, 1)):
            joined = any(abs(j - station) <= JOIN_TOL_M for j in self.junctions) or \
                any(abs(w[0] - station) <= 0.5 and piece[3] in w[1] + w[2] for w in self.switches) or \
                any(q is not plan and q.track == plan.track and q.kind != plan.kind
                    and min(abs(q.start - station), abs(q.end - station)) <= JOIN_TOL_M for q in self.plans)
            if abs(station - here) < 1e-6 and not joined:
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
            part = self._flat_wall(shapely.union_all(pieces), origin, right, sec, min_area)
            if part is None:
                continue
            out.append(part)
            logging.info(f"{plan.kind} {plan.name} 끝 날개벽 ({station:.0f}): {sum(g.area for g in pieces):.1f} m²")
        return out

    def _outer(self, plan, station, origin, right):
        """U형 바깥 단면 (끝 측점 평면 횡거, 표고): 벽 바깥 면 사이, 벽 아래끝 ~ 벽 꼭대기"""
        inner = self._interior(plan, station, origin, right)
        x0, _, x1, _ = inner.bounds
        t = self.thickness(plan)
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
        if plan.kind == BOX_KIND:
            poly = box_cap_polygon(sec, self.thickness(plan), plan.ceiling, self.spec.box_slab,
                                   min(foot_left, foot_right), self.haunch)
            polys = [] if poly is None else [g for g in getattr(poly, "geoms", [poly]) if isinstance(g, Polygon)]
        else:
            polys = [poly for _, poly in end_cap_polygons(sec, self.spec.wall_thickness, top_left, top_right,
                                                          foot_left, foot_right)]
        for poly in polys:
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
    """U형 구조물·개착 박스와 맞붙은 터널 끝 측점 (그 터널 끝에는 갱문을 만들지 않음)"""
    out = set()
    tunnels = structure_list.get("tunnel", []) if structure_list else []
    entries = (structure_list.get("utype", []) + structure_list.get("box", [])) if structure_list else []
    for _, s, e, *_ in entries:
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


class WideLayout:
    """다선(외곽 포락) 박스: 측점별 박스 안 선로 횡거 → 벽이 가장 바깥 선로를 따라가는 단면 변환

    복선 단면(본선 x = 0, 상대 선로 x = D)에서 x <= 0 은 가장 왼쪽 선로로, x >= D 는 가장 오른쪽 선로로 옮기고
    사이(선로 사이 바닥)는 늘림. 통로·헌치·벽은 바깥 선로 옆에 그대로 남음."""

    def __init__(self, stations, members, spacing):
        self.stations = np.asarray(stations, dtype=np.float64)
        self.members = np.asarray(members, dtype=np.float64)  # (n, m) 횡거, 본선(0) 포함
        self.spacing = float(spacing)
        self.left = np.nanmin(self.members, axis=1)
        self.right = np.nanmax(self.members, axis=1)
        self.steps = 0
        # 폭이 크게 바뀌는 측점 사이에 넓은 쪽 값을 가진 점 두 개를 넣어, 측점 하나에서 직각으로 꺾이게 함
        s_aug, l_aug, r_aug = [self.stations[0]], [self.left[0]], [self.right[0]]
        for i in range(len(self.stations) - 1):
            a, b = self.stations[i], self.stations[i + 1]
            dl, dr = abs(self.left[i + 1] - self.left[i]), abs(self.right[i + 1] - self.right[i])
            if (dl > _WIDE_STEP_M or dr > _WIDE_STEP_M) and b - a > 4 * _WIDE_STEP_EPS:
                self.steps += 1
                for x in (a + _WIDE_STEP_EPS, b - _WIDE_STEP_EPS):
                    f = (x - a) / (b - a)
                    s_aug.append(x)
                    l_aug.append(min(self.left[i], self.left[i + 1]) if dl > _WIDE_STEP_M
                                 else self.left[i] + (self.left[i + 1] - self.left[i]) * f)
                    r_aug.append(max(self.right[i], self.right[i + 1]) if dr > _WIDE_STEP_M
                                 else self.right[i] + (self.right[i + 1] - self.right[i]) * f)
            s_aug.append(b)
            l_aug.append(self.left[i + 1])
            r_aug.append(self.right[i + 1])
        self.s_aug, self.l_aug, self.r_aug = np.array(s_aug), np.array(l_aug), np.array(r_aug)

    def stations_in(self, s, e):
        """조각 s~e 를 늘릴 측점: 끝 + 그 사이 모든 꺾임 점"""
        inner = self.s_aug[(self.s_aug > s + 1e-6) & (self.s_aug < e - 1e-6)]
        return np.r_[s, inner, e]

    def members_at(self, stations):
        i = np.clip(np.searchsorted(self.stations, stations), 0, len(self.stations) - 1)
        return self.members[i]

    def transform(self, local, stations):
        l = np.interp(stations, self.s_aug, self.l_aug)
        r = np.interp(stations, self.s_aug, self.r_aug)
        d = self.spacing
        x = local[:, 0]
        out = local.copy()
        out[:, 0] = np.where(x <= 0, x + l, np.where(x >= d, x + r - d, l + (r - l) * x / d))
        return out, False


def _wide_layouts(items, tracks, main, path_of, spacing):
    """본선 행 번호 → WideLayout (같은 높이 선로가 본선에서 _WIDE_GAP_M 간격으로 이어져 _WIDE_MIN_TRACKS 개 이상인 행)"""
    from corridor.track_group import lateral_offsets
    out = {}
    if tracks is None or len(tracks) < _WIDE_MIN_TRACKS:
        return out
    for g, (name, s, e, k, kind, *_) in enumerate(items):
        if k != 0:
            continue
        st = np.linspace(s, e, max(2, int(np.ceil((e - s) / _STEP_M)) + 1))
        pos, _ = main.frames(st)
        lats = [np.zeros(len(st))]
        for j in range(1, len(tracks)):
            try:
                path = path_of(j)
            except ValueError:
                continue
            if path.s[-1] < s or path.s[0] > e:
                continue
            lat = lateral_offsets(pos, path.p, level_tol=2.0)
            if np.isfinite(lat).any():
                lats.append(lat)
        lat = np.column_stack(lats)
        member = np.zeros(lat.shape, dtype=bool)
        member[:, 0] = True
        for i in range(len(st)):
            order = np.argsort(np.nan_to_num(lat[i], nan=np.inf))
            vals = lat[i][order]
            ok = np.isfinite(vals)
            vals, order = vals[ok], order[ok]
            c = int(np.flatnonzero(order == 0)[0])
            for step in (1, -1):
                j = c
                while 0 <= j + step < len(vals) and abs(vals[j + step] - vals[j]) <= _WIDE_GAP_M:
                    j += step
                    member[i, order[j]] = True
        count = member.sum(axis=1)
        many = count >= _WIDE_MIN_TRACKS
        if not any(v and st[b] - st[a] >= _MIN_SWITCH_M for v, a, b in _runs(many, st, 0.0)):
            continue  # 끝 측점 몇 곳만 여러 선로 (맞붙은 정거장 박스 끝 등)
        members = np.where(member, lat, np.nan)
        members = members[:, member.any(axis=0)]
        # 선로 끝점은 횡거가 비므로(nan) 앞뒤 한 칸(_STEP_M)을 이웃 값으로 넓혀 끝이 박스 밖으로 빠지지 않게 함
        for _ in range(1):
            grow = members.copy()
            grow[1:] = np.where(np.isnan(grow[1:]), members[:-1], grow[1:])
            grow[:-1] = np.where(np.isnan(grow[:-1]), members[1:], grow[:-1])
            members = grow
        layout = WideLayout(st, members, spacing)
        out[g] = layout
        logging.info(f"{kind} {name}: 다선 박스 (박스 안 선로 최대 {int(count.max())}개, "
                     f"본선 기준 폭 {np.min(layout.left):.1f} ~ +{np.max(layout.right):.1f} m, "
                     f"직각 끝벽 {layout.steps}곳)")
    return out


def _runs(values, stations, min_len):
    """측점별 값 → [(값, 시작 번호, 끝 번호)] 연속 구간, min_len 보다 짧은 구간은 앞(첫 구간이면 뒤) 구간에 붙임"""
    values = list(values)
    while True:
        runs = []
        for i, v in enumerate(values):
            if runs and runs[-1][0] == v:
                runs[-1][2] = i
            else:
                runs.append([v, i, i])
        short = [k for k, (_, a, b) in enumerate(runs)
                 if len(runs) > 1 and stations[min(b + 1, len(stations) - 1)] - stations[a] < min_len]
        if not short:
            return [tuple(r) for r in runs]
        k = min(short, key=lambda k: stations[min(runs[k][2] + 1, len(stations) - 1)] - stations[runs[k][1]])
        fill = runs[k - 1][0] if k > 0 else runs[k + 1][0]
        for i in range(runs[k][1], runs[k][2] + 1):
            values[i] = fill


def _split_by_partner(items, pairing, double_spec, single_sec, spec, main, path_of):
    """본선 구조물을 상대 선로 간격에 따라 복선 / 단선 구간으로 나누고, 단선 구간에는 상대 선로 구조물 추가

    복선: 상대 선로가 노반 묶음 안이고 두 단선 구조물(바깥 면 폭)이 겹치는 간격. 그 밖은 단선.
    단선 구간에서 상대 선로가 시작할 때 본선에서 _PARTNER_MAX_M 안이면 그 선로에 단선 구조물을 따로 만듦
    (시작 측점 높이 차 ±2 m. 그 뒤로는 같은 선로인 동안 벌어지거나 높이가 달라져도 본선 구조물 끝까지)
    (구조물표에 그 선로 행이 이미 있으면 만들지 않음)."""
    from structure.portal import paired_lateral
    out = []
    explicit = [(k, s, e) for _, s, e, k, *_ in items if k != 0]
    for g, (name, s, e, k, kind, ceiling) in enumerate(items):
        if k != 0:
            out.append((name, s, e, k, kind, ceiling))
            continue
        t = spec.box_wall if kind == BOX_KIND else spec.wall_thickness
        width = single_sec.x_right - single_sec.x_left + 2 * t
        n = max(2, int(np.ceil((e - s) / _STEP_M)) + 1)
        st = np.linspace(s, e, n)
        lat = paired_lateral(pairing, double_spec, st)
        is_double = np.isfinite(lat) & (np.abs(lat) <= width)
        runs = _runs(np.where(is_double, "double", "single"), st, _MIN_SWITCH_M)
        if len(runs) == 1 and runs[0][0] == "double":
            out.append((name, s, e, k, kind, ceiling, None, "double"))
            continue
        bounds = [s] + [float(st[r[1]]) for r in runs[1:]] + [e]
        desc = []
        for (mode, _, _), a, b in zip(runs, bounds[:-1], bounds[1:]):
            out.append((name, a, b, k, kind, ceiling, g, mode))
            desc.append(f"{'복선' if mode == 'double' else '단선'} {a:.0f}~{b:.0f}")
            if mode != "single":
                continue
            sub = np.linspace(a, b, max(2, int(np.ceil((b - a) / _STEP_M)) + 1))
            tr, raw = pairing.at(sub)
            mp, _ = main.frames(sub)
            ok = (tr > 0) & np.isfinite(raw)
            dz = np.full(len(sub), np.inf)
            for kk in np.unique(tr[ok]):
                path = path_of(int(kk))
                m = ok & (tr == kk) & (sub >= path.s[0]) & (sub <= path.s[-1])
                if m.any():
                    dz[m] = np.abs(path.frames(sub[m])[0][:, 2] - mp[m, 2])
            ok &= np.isfinite(dz)
            for tk, i0, i1 in _runs(np.where(ok, tr, -1), sub, _MIN_SWITCH_M):
                pa, pb = float(sub[i0]), float(sub[i1])
                # 시작할 때 본선 가까이 있던 선로만 (그 뒤 벌어져도 본선 구조물 끝까지 따라감)
                if tk <= 0 or abs(raw[i0]) > _PARTNER_MAX_M or dz[i0] > 2.0:
                    continue
                # 높이 차 2 m 를 넘으면 상대 선로 찾기에서 빠지므로(없음), 다른 선로가 나타나기 전까지 그 선로 끝까지 이어 감
                end = path_of(int(tk)).s[-1]
                while i1 + 1 < len(sub) and tr[i1 + 1] in (tk, -1) and sub[i1 + 1] <= end + 1e-6:
                    i1 += 1
                pb = float(sub[i1])
                if pb - pa < _MIN_SWITCH_M:
                    continue
                if any(q == tk and qs < pb and qe > pa for q, qs, qe in explicit):
                    continue
                out.append((f"{name}-선로{int(tk)}", pa, pb, int(tk), kind, ceiling, g, "single"))
                desc.append(f"선로 인덱스 {int(tk)} 단선 {pa:.0f}~{pb:.0f}")
        if len(desc) > 1:
            logging.info(f"{kind} {name}: 상대 선로 간격에 따라 단면 자동 전환 — {', '.join(desc)}")
    return out


def _section_specs(portal):
    """터널 형식 설정 → (복선 설정 또는 None, 단선 설정): U형 단면을 가져올 터널 세트 (갱문을 꺼도 형식은 씀)"""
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
    entries = [tuple(u[:4]) + (U_KIND,) for u in (structure_list.get("utype", []) if structure_list else [])]
    entries += [tuple(u[:4]) + (BOX_KIND, u[4] if len(u) > 4 else None)
                for u in (structure_list.get("box", []) if structure_list else [])]
    if spec is None or not spec.enabled or not entries:
        return None
    spec.validate()
    from structure.bridge import make_pairing
    from structure.portal import paired_lateral, paired_transform
    rails = [r for r in alignment.raildata if r]
    main = TrackPath([r.station for r in rails], [(r.coord.x, r.coord.y, r.coord.z) for r in rails])
    double_spec, single_spec = _section_specs(portal)
    double = _load_section(double_spec) if double_spec is not None else None
    if double is not None:
        double = (replace(double[0], double=True), double[1])
    single = _load_section(single_spec)
    textures = set(single[1]) | (set(double[1]) if double else set())
    pairing = make_pairing(main, tracks, groups) if tracks is not None and groups is not None else None
    paths = {0: main}

    def path_of(k):
        if k not in paths:
            rs = [r for r in tracks[k].raildata if r]
            paths[k] = TrackPath([r.station for r in rs], [(r.coord.x, r.coord.y, r.coord.z) for r in rs])
        return paths[k]

    def choose(k, s, e, mode=None):
        mid = (s + e) / 2
        if isinstance(mode, WideLayout):
            return double[0], mode.transform, main
        if k == 0:
            use_double = double is not None and np.isfinite(paired_lateral(pairing, double_spec, [mid])[0]) \
                if mode is None else mode == "double"
            if use_double:
                return double[0], paired_transform(pairing, double_spec, s, e), main
            return single[0], paired_transform(pairing, single_spec, s, e), main
        path = path_of(k)
        pos, tan = path.frames([mid])
        mp, _ = main.frames([mid])
        lat = float((mp[0, :2] - pos[0, :2]) @ np.array([tan[0, 1], -tan[0, 0]]))
        return single[0], (_mirror if lat < 0 else None), path

    items = []
    for name, s, e, rail, kind, *ceiling in entries:
        rail = int(rail or 0)
        k = rail if rail_index is None else rail_index.get(rail)
        if k is None or (tracks is not None and k >= len(tracks)) or (tracks is None and k != 0):
            logging.warning(f"{kind} {name}: 선로 {rail} 번이 없어 건너뜀")
            continue
        items.append((name, s, e, k, kind, ceiling[0] if ceiling else None))
    if not items:
        return None
    wide = _wide_layouts(items, tracks, main, path_of, double_spec.track_spacing) if double is not None else {}
    if wide:
        rest = [it for g, it in enumerate(items) if g not in wide]
        items = [it + (None, wide[g]) for g, it in enumerate(items) if g in wide]
    else:
        rest = items
    if double is not None and pairing is not None:
        rest = _split_by_partner(rest, pairing, double_spec, single[0], spec, main, path_of)
    items = items + rest if wide else rest
    builder = UTypeBuilder(spec, items, choose, ground_fn or (lambda xy: np.full(len(xy), np.nan)),
                           tunnels=structure_list.get("tunnel", []), lining_near=lining_near, main_path=main)
    builder.textures = sorted(textures)
    builder.path_of = path_of if tracks is not None else (lambda k: main if k == 0 else None)
    n_box = sum(p.kind == BOX_KIND for p in builder.plans)
    logging.info(f"U형 구조물: {len(builder.plans) - n_box}개, 개착 박스 {n_box}개, 조각 {len(builder.pieces)}개 "
                 f"({spec.describe()})")
    return builder
