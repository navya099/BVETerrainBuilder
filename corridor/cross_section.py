"""토공 표준횡단: 노반 기울기, 절토/성토 사면, 소단, 측구

BenchedSlope 는 MyAlignment 서브어셈블리로, 노반 끝(힌지)에서 지형과 만날 때까지
사면(1:n, 소단 설치 높이마다) → 소단(수평) → 사면 … 을 이어 갑니다.
- 힌지 위치의 지반이 노반보다 높으면 절토(위로), 낮으면 성토(아래로)
- 절토 구간에서 측구를 켜면 노반 끝 바깥에 U형 측구를 두고, 바깥 벽 윗면에서 절토 사면을 시작
  (표준횡단도 상세 "A": 노반 끝–측구 어깨, 안쪽 벽, 수로, 바깥 벽. 안쪽/바깥 벽 높이가 다를 수 있음)
  바깥 벽과 절토 사면 사이에는 측구 쪽으로 기운 평탄부(표준횡단도: 1.0 m, -5%)를 둘 수 있음
  측구 바깥 벽이 원지반선을 넘으면 바깥 벽을 원지반 높이까지 낮춤
  원지반이 안쪽(노반 쪽) 벽 윗면보다도 낮으면 그 측점은 측구를 생략하고 노반 끝에서 바로 사면
- 지형과 만나지 못하면(지형 밖) 소단 설치 높이 한 단만큼의 사면을 두고 is_parametric=False 로 표시
- 지형 메쉬에는 보이는 윗면만 필요하므로 측구 콘크리트 기초·뒤채움은 그리지 않음
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from myalignment.assembly.codes import LinkCode, PointCode
from myalignment.assembly.link import AssemblyLink
from myalignment.assembly.point import AssemblyPoint
from myalignment.assembly.subassembly import Subassembly
from myalignment.target.target_type import TargetType

_EPS = 1e-9
_MAX_HEIGHT_M = 300.0  # 이 높이까지 지형과 만나지 않으면 미교차로 봄


@dataclass(frozen=True)
class CrossSectionSpec:
    """UI 옵션의 토공 표준횡단 설정 (길이 m, 기울기 %는 바깥쪽으로 올라가면 +)"""
    cut_ratio: float = 1.5  # 절토 사면 기울기 1:n
    fill_ratio: float = 1.8  # 성토 사면 기울기 1:n
    bench_width: float = 1.0  # 소단 폭, 0이면 소단 없음
    bench_height: float = 5.0  # 소단 설치 높이 간격
    formation_slope: float = -3.0  # 노반 횡단 기울기 (%), 중심에서 바깥쪽. 예: -3 = 바깥쪽 3% 내리막
    ditch: bool = False  # 절토 구간 측구 생성
    ditch_offset: float = 0.0  # 노반 끝 ~ 측구 안쪽 벽 거리 (어깨)
    ditch_offset_slope: float = -3.0  # 어깨 기울기 (%)
    ditch_inner_wall: float = 0.2  # 안쪽(선로 쪽) 벽 두께
    ditch_width: float = 0.6  # 수로 폭
    ditch_outer_wall: float = 0.3  # 바깥(사면 쪽) 벽 두께
    ditch_depth: float = 0.5  # 수로 깊이: 안쪽 벽 윗면 ~ 수로 바닥 (상세 "A"의 H3)
    ditch_outer_rise: float = 0.7  # 바깥 벽 윗면이 안쪽 벽 윗면보다 높은 값 (H1 - H2)
    ditch_berm_width: float = 1.0  # 측구 바깥 벽 ~ 절토 사면 시작점 거리
    ditch_berm_slope: float = -5.0  # 그 사이 기울기 (%), 도면 표기대로 측구 쪽으로 내리막이 음수

    def validate(self):
        values = [getattr(self, f) for f in self.__dataclass_fields__ if f != "ditch"]
        if not all(math.isfinite(v) for v in values):
            raise ValueError("표준횡단 값은 유한한 숫자여야 합니다.")
        if self.cut_ratio <= 0 or self.fill_ratio <= 0:
            raise ValueError("사면 기울기는 0보다 커야 합니다.")
        if self.bench_width < 0:
            raise ValueError("소단 폭은 0 이상이어야 합니다.")
        if self.bench_height <= 0:
            raise ValueError("소단 설치 높이는 0보다 커야 합니다.")
        if abs(self.formation_slope) > 20:
            raise ValueError("노반 기울기는 -20% ~ 20% 범위여야 합니다.")
        if self.ditch:
            if self.ditch_width <= 0 or self.ditch_depth <= 0:
                raise ValueError("측구 수로 폭과 깊이는 0보다 커야 합니다.")
            if min(self.ditch_offset, self.ditch_inner_wall, self.ditch_outer_wall, self.ditch_outer_rise) < 0:
                raise ValueError("측구 어깨 거리, 벽 두께, 바깥 벽 추가 높이는 0 이상이어야 합니다.")
            if self.ditch_berm_width < 0:
                raise ValueError("측구–사면 시작점 거리는 0 이상이어야 합니다.")
            if abs(self.ditch_offset_slope) > 20 or abs(self.ditch_berm_slope) > 20:
                raise ValueError("측구 앞뒤 기울기는 -20% ~ 20% 범위여야 합니다.")
        return self

    def describe(self):
        text = (f"노반 {self.formation_slope:+g}%, 절토 1:{self.cut_ratio}, 성토 1:{self.fill_ratio}, "
                f"소단 폭 {self.bench_width}m / 높이 {self.bench_height}m마다")
        if not self.ditch:
            return text + ", 측구 없음"
        return text + (f", 측구 어깨 {self.ditch_offset}m({self.ditch_offset_slope:+g}%) "
                       f"벽 {self.ditch_inner_wall}/{self.ditch_outer_wall}m 수로 {self.ditch_width}×{self.ditch_depth}m "
                       f"바깥 벽 +{self.ditch_outer_rise}m, 사면까지 {self.ditch_berm_width}m"
                       f"({self.ditch_berm_slope:+g}%)")


def _cross(ax, az, bx, bz):
    return ax * bz - az * bx


def _first_hit(p0, p1, ground):
    """설계선 p0→p1 과 지반 선분들의 첫 교점 비율 t (0..1), 없으면 None"""
    dx, dz = p1[0] - p0[0], p1[1] - p0[1]
    best = None
    for (ax, az), (bx, bz) in ground:
        ex, ez = bx - ax, bz - az
        denom = _cross(dx, dz, ex, ez)
        if abs(denom) < _EPS:
            continue  # 평행
        wx, wz = ax - p0[0], az - p0[1]
        t = _cross(wx, wz, ex, ez) / denom
        u = _cross(wx, wz, dx, dz) / denom
        if -_EPS <= t <= 1 + _EPS and -_EPS <= u <= 1 + _EPS and (best is None or t < best):
            best = max(0.0, min(1.0, t))
    return best


def _ground_at(ground, d):
    """거리 d 에서의 지반고 (여러 개면 가장 높은 값)"""
    zs = [az + (bz - az) * (d - ax) / (bx - ax) if abs(bx - ax) > _EPS else max(az, bz)
          for (ax, az), (bx, bz) in ground if min(ax, bx) - _EPS <= d <= max(ax, bx) + _EPS]
    return max(zs) if zs else None


def benched_profile(spec: CrossSectionSpec, ground, max_height=_MAX_HEIGHT_M):
    """힌지(0,0) 바깥쪽 횡단 꺾은선 계산 (로컬: d=바깥쪽 거리, z=힌지 대비 높이)

    ground: [((d1, z1), (d2, z2)), ...] 지반 단면 (같은 로컬 좌표)
    반환: (점 목록 [(d, z, code)], 지형과 만났는지, 절토 여부)
    """
    ground_here = _ground_at(ground, 0.0)
    if ground_here is None:
        candidates = [_walk(spec, ground, cut, max_height) for cut in (True, False)]
        hits = [c for c in candidates if c[1]]
        if hits:
            return min(hits, key=lambda c: c[0][-1][0])
        return candidates[1]  # 지형 밖: 성토 기본값
    cut = ground_here > _EPS
    result = _walk(spec, ground, cut, max_height)
    if not result[1] and cut:
        result = _walk(spec, ground, False, max_height)  # 측구 바깥에서 지반이 낮아지는 경우
    return result


def ditch_points(spec, ground=None):
    """측구 윗면 꺾은점 (힌지 (0,0) 다음부터, 마지막 = 바깥 벽 윗면 바깥 끝)

    ground 가 주어지면 바깥 벽 윗면이 원지반선(벽 바깥 끝 위치)을 넘지 않도록 바깥 벽을 낮춥니다.
    반환: (꺾은점 목록, 바깥 벽을 낮췄는지). 원지반이 안쪽 벽 윗면보다 낮아 측구를 생략하면 (None, True)
    """
    pts, d, z = [], 0.0, 0.0

    def add(nd, nz, code):
        nonlocal d, z
        if abs(nd - d) > _EPS or abs(nz - z) > _EPS:
            pts.append((nd, nz, code))
        d, z = nd, nz

    add(spec.ditch_offset, spec.ditch_offset * spec.ditch_offset_slope / 100, PointCode.HINGE_POINT)
    top = z
    add(d + spec.ditch_inner_wall, top, PointCode.HINGE_POINT)  # 안쪽 벽 윗면
    add(d, top - spec.ditch_depth, PointCode.DITCH_INNER)
    add(d + spec.ditch_width, top - spec.ditch_depth, PointCode.DITCH_BOTTOM)
    rise, lowered = spec.ditch_outer_rise, False
    if ground:
        g = _ground_at(ground, d + spec.ditch_outer_wall)
        if g is not None:
            if g < top - _EPS:
                return None, True  # 원지반이 노반 쪽 벽 윗면보다 낮음 → 측구 생략
            lowered = g < top + rise - _EPS
            rise = min(rise, g - top)
    add(d, top + rise, PointCode.DITCH_OUTER)
    add(d + spec.ditch_outer_wall, z, PointCode.DITCH_OUTER)  # 바깥 벽 윗면
    return pts, lowered


def _start_points(spec, cut, ground=None):
    """반환: (힌지 ~ 사면 시작 직전 꺾은점, 측구 바깥 평탄부 (시작, 끝) 또는 None)"""
    points = [(0.0, 0.0, PointCode.HINGE_POINT)]
    berm = None
    if cut and spec.ditch:
        pts, lowered = ditch_points(spec, ground)
        if pts is None:
            return points, None
        points += pts
        # 바깥 벽을 원지반까지 낮췄으면 거기가 지반이므로 평탄부 없음
        if not lowered and spec.ditch_berm_width > 0:
            d, z = points[-1][:2]
            w = spec.ditch_berm_width
            berm = ((d, z), (d + w, z - w * spec.ditch_berm_slope / 100))  # 측구 쪽 내리막(-) → 바깥으로 오르막
    return points, berm


def _walk(spec, ground, cut, max_height):
    points, berm = _start_points(spec, cut, ground)
    if berm is not None:  # 측구 바깥 평탄부: 도중에 지반과 만나면 거기서 끝
        t = _first_hit(*berm, ground)
        if t is not None:
            (d0, z0), (d1, z1) = berm
            if t <= 1e-9:
                points[-1] = (*points[-1][:2], PointCode.CATCH_POINT)
            else:
                points.append((d0 + (d1 - d0) * t, z0 + (z1 - z0) * t, PointCode.CATCH_POINT))
            return points, True, cut
        points.append((*berm[1], PointCode.HINGE_POINT))
    d, z = points[-1][0], points[-1][1]
    ratio, up = (spec.cut_ratio, 1.0) if cut else (spec.fill_ratio, -1.0)
    start, climbed = (d, z), 0.0
    while climbed < max_height - _EPS:
        h = min(spec.bench_height, max_height - climbed)
        pieces = [(d + ratio * h, z + up * h)]
        if spec.bench_width > 0:
            pieces.append((pieces[0][0] + spec.bench_width, z + up * h))
        for nd, nz in pieces:
            t = _first_hit((d, z), (nd, nz), ground)
            if t is not None:
                if t <= 1e-9:  # 시작점이 곧 지반 (낮춘 측구 바깥 벽 윗면 등)
                    points[-1] = (*points[-1][:2], PointCode.CATCH_POINT)
                else:
                    points.append((d + (nd - d) * t, z + (nz - z) * t, PointCode.CATCH_POINT))
                return points, True, cut
            d, z = nd, nz
            if spec.bench_width > 0:  # 소단이 없으면 같은 기울기로 이어지므로 꺾은점 불필요
                points.append((d, z, PointCode.HINGE_POINT))
        climbed += h
    # 미교차: 소단 설치 높이 한 단만큼의 사면 (코리더에서 이웃 측점 단면으로 대체)
    points, berm = _start_points(spec, cut, ground)
    if berm is not None:
        points.append((*berm[1], PointCode.HINGE_POINT))
    points.append((start[0] + ratio * spec.bench_height, start[1] + up * spec.bench_height, PointCode.CATCH_POINT))
    return points, False, cut


@dataclass(frozen=True, slots=True)
class BenchedSlope(Subassembly):
    """절토/성토 판별 + 소단 + 측구 사면 (지형 TIN 대상)"""

    uses_section_context = True

    name: str = "BenchedSlope"
    spec: CrossSectionSpec = field(default_factory=CrossSectionSpec)
    target: str = "EG"

    @property
    def target_parameters(self):
        return (self.target,)

    def generate_geometry(self, target_mapping=None):
        return self._geometry(target_mapping, None, 0.0, 0.0, self.side or 1)

    def place_at(self, origin_x, origin_z, side_sign=None, target_mapping=None, *, context=None):
        return self._place_with_context(origin_x, origin_z, side_sign, target_mapping, context)

    def _place_with_context(self, origin_x, origin_z, side_sign, target_mapping, context):
        sign = side_sign if side_sign is not None else self.side or 1
        geometry = self._geometry(target_mapping, context, origin_x, origin_z, sign)
        return self._transform_geometry(*geometry, origin_x, origin_z, sign)

    def _ground(self, mapping, context, origin_x, origin_z, sign):
        """지반 단면을 힌지 기준 로컬(바깥쪽 거리, 높이)로 변환"""
        if context is None or context.surface_section_at is None or mapping is None:
            return []
        ref = mapping.get(self.target)
        if ref is None or ref.target_type is not TargetType.SURFACE:
            return []
        base = (context.base_elevation or 0.0) + origin_z
        return [((sign * (ax - origin_x), az - base), (sign * (bx - origin_x), bz - base))
                for (ax, az), (bx, bz) in context.surface_section_at(ref.object_name)]

    def _geometry(self, mapping, context, origin_x, origin_z, sign):
        ground = self._ground(mapping, context, origin_x, origin_z, sign)
        profile, hit, _ = benched_profile(self.spec, ground)
        points = tuple(AssemblyPoint(code, d, z, is_parametric=hit and code is PointCode.CATCH_POINT)
                       for d, z, code in profile)
        links = tuple(AssemblyLink(LinkCode.SLOPE, a, b) for a, b in zip(points, points[1:]))
        return points, links


def backfill_profile(spec, ground, flat=0.0):
    """힌지(0, 0) 바깥쪽 사면 꺾은점 [(d, z)] 와 실제 수평부 길이

    지반이 힌지보다 높으면(절토) 먼저 flat 만큼 수평(되메움 윗면)으로 가고 그 끝에서 절토 사면,
    수평부에서 지반을 만나면 거기서 끝. 낮으면(성토) 바로 benched_profile.
    """
    g0 = _ground_at(ground, 0.0)
    if flat > 0 and g0 is not None and g0 > 0:
        t = _first_hit((0.0, 0.0), (flat, 0.0), ground)
        if t is not None:
            return [(0.0, 0.0), (t * flat, 0.0)], t * flat
        shifted = [((a - flat, za), (b - flat, zb)) for (a, za), (b, zb) in ground]
        profile, _hit, _cut = benched_profile(spec, shifted)
        return [(0.0, 0.0)] + [(flat + d, z) for d, z, _code in profile], flat
    profile, _hit, _cut = benched_profile(spec, ground)
    return [(d, z) for d, z, _code in profile], 0.0
