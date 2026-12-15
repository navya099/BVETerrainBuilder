"""토공 표준횡단: 절토/성토 사면, 소단, 측구

BenchedSlope 는 MyAlignment 서브어셈블리로, 노반 끝(힌지)에서 지형과 만날 때까지
사면(1:n, 소단 설치 높이마다) → 소단(수평) → 사면 … 을 이어 갑니다.
- 힌지 위치의 지반이 노반보다 높으면 절토(위로), 낮으면 성토(아래로)
- 절토 구간에서 측구를 켜면 노반 끝에 U형 측구를 두고 그 바깥에서 절토 사면을 시작
- 지형과 만나지 못하면(지형 밖) 소단 설치 높이 한 단만큼의 사면을 두고 is_parametric=False 로 표시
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
    """UI 옵션의 토공 표준횡단 설정"""
    cut_ratio: float = 1.5  # 절토 사면 기울기 1:n
    fill_ratio: float = 1.8  # 성토 사면 기울기 1:n
    bench_width: float = 1.0  # 소단 폭 (m), 0이면 소단 없음
    bench_height: float = 5.0  # 소단 설치 높이 간격 (m)
    ditch: bool = False  # 절토 구간 측구 생성
    ditch_width: float = 0.6  # 측구 폭 (m)
    ditch_depth: float = 0.5  # 측구 깊이 (m)

    def validate(self):
        if not all(math.isfinite(v) for v in (self.cut_ratio, self.fill_ratio, self.bench_width,
                                              self.bench_height, self.ditch_width, self.ditch_depth)):
            raise ValueError("표준횡단 값은 유한한 숫자여야 합니다.")
        if self.cut_ratio <= 0 or self.fill_ratio <= 0:
            raise ValueError("사면 기울기는 0보다 커야 합니다.")
        if self.bench_width < 0:
            raise ValueError("소단 폭은 0 이상이어야 합니다.")
        if self.bench_height <= 0:
            raise ValueError("소단 설치 높이는 0보다 커야 합니다.")
        if self.ditch and (self.ditch_width <= 0 or self.ditch_depth <= 0):
            raise ValueError("측구 폭과 깊이는 0보다 커야 합니다.")
        return self

    def describe(self):
        text = (f"절토 1:{self.cut_ratio}, 성토 1:{self.fill_ratio}, "
                f"소단 폭 {self.bench_width}m / 높이 {self.bench_height}m마다")
        return text + (f", 측구 {self.ditch_width}×{self.ditch_depth}m" if self.ditch else ", 측구 없음")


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


def _start_points(spec, cut):
    points = [(0.0, 0.0, PointCode.HINGE_POINT)]
    if cut and spec.ditch:
        w, h = spec.ditch_width, spec.ditch_depth
        points += [(0.0, -h, PointCode.DITCH_INNER), (w, -h, PointCode.DITCH_BOTTOM), (w, 0.0, PointCode.DITCH_OUTER)]
    return points


def _walk(spec, ground, cut, max_height):
    points = _start_points(spec, cut)
    ratio = spec.cut_ratio if cut else spec.fill_ratio
    up = 1.0 if cut else -1.0
    d, z, climbed = points[-1][0], 0.0, 0.0
    while climbed < max_height - _EPS:
        h = min(spec.bench_height, max_height - climbed)
        pieces = [(d + ratio * h, z + up * h)]
        if spec.bench_width > 0:
            pieces.append((pieces[0][0] + spec.bench_width, z + up * h))
        for nd, nz in pieces:
            t = _first_hit((d, z), (nd, nz), ground)
            if t is not None:
                points.append((d + (nd - d) * t, z + (nz - z) * t, PointCode.CATCH_POINT))
                return points, True, cut
            d, z = nd, nz
            if spec.bench_width > 0:  # 소단이 없으면 같은 기울기로 이어지므로 꺾은점 불필요
                points.append((d, z, PointCode.HINGE_POINT))
        climbed += h
    # 미교차: 소단 설치 높이 한 단만큼의 사면 (코리더에서 이웃 측점 단면으로 대체)
    points = _start_points(spec, cut)
    d = points[-1][0]
    points.append((d + ratio * spec.bench_height, up * spec.bench_height, PointCode.CATCH_POINT))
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

