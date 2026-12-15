"""MyAlignment 코리더 기반 트랙/사면 생성

한 트랙(자선 또는 rail_info 선로)의 연속 구간을 MyAlignment 코리더로 만듭니다.
- 선형: 25 m 측점 좌표를 PI로 하는 평면선형 (BVE도 블록마다 현으로 연결)
- 종단: (측점, 표고) 접선 연결
- 구간(Region): 구조물 목록으로 토공 / 교량 / 터널을 나눔
  - 토공: 노반 + ParametricSlope (지형 TIN과 만나는 점까지 사면)
  - 교량·터널: 노반만 (구조물 형상은 이후 단계에서 추가)
- 단면 결과를 기존 출력 형식(meshio 트랙 메쉬, 좌/우 사면 메쉬)으로 변환합니다.

지형 TIN 은 측점마다 주변 반경(config.CORRIDOR_TIN_RADIUS_M)만 잘라 넘깁니다.
라이브러리의 TIN 탐색은 삼각형을 모두 훑기 때문에 세그먼트 전체 TIN을 넘기면 약 15배 느립니다.
"""
import logging
from dataclasses import dataclass

import meshio
import numpy as np

import config
from myalignment.alignment import AlignmentBuilder
from myalignment.assembly import AssemblyBuilder
from myalignment.assembly.codes import PointCode
from myalignment.assembly.parameterized.parametric_slope import ParametricSlope
from myalignment.assembly.section_context import SectionContext
from myalignment.assembly.subassemblies.basic_lane import BasicLane
from myalignment.corridor import CorridorBuilder
from myalignment.profile.profile import Profile
from myalignment.surface.tin_surface import TinSurface
from myalignment.target.mapping import TargetMapping
from myalignment.target.reference import TargetReference

EARTHWORK, BRIDGE, TUNNEL = "토공", "교량", "터널"
_SURFACE = "EG"
_MIN_REGION_M = 0.5  # 이보다 짧은 구간은 앞뒤 구간에 흡수 (퇴화 면 방지)


@dataclass(frozen=True)
class SectionRange:
    kind: str
    start: float  # BVE 측점
    end: float


def classify_ranges(start, end, structure_list):
    """[start, end] 측점 범위를 구조물 목록으로 토공/교량/터널 구간으로 나눔 (BVE 측점)

    0.5 m 미만의 짧은 틈이나 구조물은 앞뒤 구간에 흡수합니다.
    """
    structures = sorted(
        [(s, e, BRIDGE) for _, s, e in structure_list.get('bridge', [])]
        + [(s, e, TUNNEL) for _, s, e in structure_list.get('tunnel', [])])
    ranges, cursor = [], start
    for s, e, kind in structures:
        s, e = max(s, cursor), min(e, end)
        if e - s < _MIN_REGION_M:
            continue  # 범위 밖이거나 앞 구조물과 겹침
        if s - cursor >= _MIN_REGION_M:
            ranges.append(SectionRange(EARTHWORK, cursor, s))
        else:
            s = cursor  # 아주 짧은 토공 틈은 구조물에 포함
        if ranges and ranges[-1].kind == kind and ranges[-1].end >= s - 1e-9:
            ranges[-1] = SectionRange(kind, ranges[-1].start, e)
        else:
            ranges.append(SectionRange(kind, s, e))
        cursor = e
    if end - cursor >= _MIN_REGION_M:
        ranges.append(SectionRange(EARTHWORK, cursor, end))
    elif ranges:
        ranges[-1] = SectionRange(ranges[-1].kind, ranges[-1].start, end)
    else:
        ranges.append(SectionRange(EARTHWORK, start, end))
    return ranges


class TrackCorridor:
    """한 트랙 연속 구간의 코리더 (노반 + 토공 사면)"""

    def __init__(self, name, stations, coords, structure_list, track_width, slope_ratio, terrain_mesh,
                 tin_radius=None):
        stations = np.asarray(stations, dtype=np.float64)
        coords = np.asarray(coords, dtype=np.float64)
        # 같은 위치가 반복된 점은 선형을 만들 수 없으므로 제거
        keep = np.r_[True, np.linalg.norm(np.diff(coords[:, :2], axis=0), axis=1) > 1e-6]
        self.name = name
        self.stations, self.coords = stations[keep], coords[keep]
        if len(self.stations) < 2:
            raise ValueError(f"{name}: 코리더를 만들 점이 부족합니다.")
        self.structure_list = structure_list
        self.half_width = track_width / 2
        self.slope_ratio = slope_ratio
        self.terrain_points = np.asarray(terrain_mesh.points, dtype=np.float64)
        self.tin_radius = config.CORRIDOR_TIN_RADIUS_M if tin_radius is None else tin_radius

        # 선형 측점: 25 m 현 길이 누적 (곡선에서 BVE 측점보다 조금 짧음)
        chord = np.linalg.norm(np.diff(self.coords[:, :2], axis=0), axis=1)
        self.axis_stations = self.stations[0] + np.r_[0.0, np.cumsum(chord)]
        self.axis = (AlignmentBuilder(name).with_pi_coords([tuple(p) for p in self.coords[:, :2]])
                     .with_start_station(float(self.axis_stations[0])).build())
        # 부동소수 누적 오차로 종단 범위가 선형보다 미세하게 짧으면 코리더 기준선이 거부되므로 끝을 맞춤
        if abs(self.axis.end_station - self.axis_stations[-1]) > 1e-3:
            raise ValueError(f"{name}: 선형 길이 계산이 맞지 않습니다 "
                             f"({self.axis.end_station:.3f} vs {self.axis_stations[-1]:.3f})")
        self.axis_stations[-1] = self.axis.end_station
        self.profile = Profile.from_points(
            [(float(s), float(z)) for s, z in zip(self.axis_stations, self.coords[:, 2])], name=f"{name} FG")
        self.corridor = self._build_corridor()

    # ── 코리더 구성 ───────────────────────────────────────────
    def _to_axis(self, bve_station):
        return float(np.interp(bve_station, self.stations, self.axis_stations))

    def _assembly(self, with_slope):
        builder = AssemblyBuilder()
        for side, add in ((-1, builder.add_left), (1, builder.add_right)):
            add(BasicLane(width=self.half_width, slope=0.0, side=side))
            if with_slope:
                add(ParametricSlope.create(self.slope_ratio, 5.0, side=side).with_params(target_surface=_SURFACE))
        return builder.build()

    def _build_corridor(self):
        builder = CorridorBuilder(self.name).add_baseline_from_alignment(self.axis, self.profile, name=self.name)
        targets = TargetMapping((TargetReference(_SURFACE, object_name=_SURFACE),))
        earth, deck = self._assembly(True), self._assembly(False)
        self.ranges = classify_ranges(self.stations[0], self.stations[-1], self.structure_list)
        for i, r in enumerate(self.ranges, start=1):
            builder.add_region_with_assembly(
                f"{r.kind} {i}", self._to_axis(r.start), self._to_axis(r.end),
                earth if r.kind == EARTHWORK else deck, 25.0,
                targets if r.kind == EARTHWORK else None, baseline_name=self.name)
        return builder.build()

    def _local_tin(self, station):
        c = self.axis.point_at(station, 0.0)
        d2 = (self.terrain_points[:, 0] - c.x) ** 2 + (self.terrain_points[:, 1] - c.y) ** 2
        near = self.terrain_points[d2 <= self.tin_radius ** 2]
        return TinSurface.from_points([tuple(p) for p in near], name=_SURFACE) if len(near) >= 3 else None

    def _region_stations(self, region):
        """구간 경계 + 그 안의 선형 측점(25 m 점)"""
        inside = self.axis_stations[(self.axis_stations > region.start_station + 1e-6)
                                    & (self.axis_stations < region.end_station - 1e-6)]
        return [region.start_station, *inside.tolist(), region.end_station]

    def _section(self, region, station, with_slope):
        context = None
        if with_slope:
            tin = self._local_tin(station)
            surfaces = {_SURFACE: tin} if tin is not None else None
            context = SectionContext.from_alignment(self.axis, station, profile=self.profile, surfaces=surfaces)
        points, _ = region.cross_section_at(station, context=context) if context else region.cross_section_at(station)
        base = self.profile.elevation_at(station)

        def world(p):
            w = self.axis.point_at(station, p.x)
            return np.array([w.x, w.y, base + p.z])

        lanes = [p for p in points if p.code is PointCode.LANE_EDGE]
        left_edge, right_edge = min(lanes, key=lambda p: p.x), max(lanes, key=lambda p: p.x)
        catches = {np.sign(p.x): p for p in points if p.code is PointCode.CATCH_POINT}
        slope = None
        if with_slope:
            slope = {side: (world(catches[s]), catches[s].is_parametric) for side, s in (("L", -1.0), ("R", 1.0))}
        return world(left_edge), world(right_edge), slope

    # ── 결과 ─────────────────────────────────────────────────
    def build(self):
        """반환: (트랙 메쉬, [좌측 사면 메쉬], [우측 사면 메쉬]) — 토공 구간마다 사면 1쌍"""
        lefts, rights, slope_lefts, slope_rights = [], [], [], []
        last_station = None
        for region, r in zip(self.corridor.regions, self.ranges):
            with_slope = r.kind == EARTHWORK
            sl_edge, sr_edge, sl_day, sr_day = [], [], [], []
            for station in self._region_stations(region):
                le, re_, slope = self._section(region, station, with_slope)
                if last_station is None or station > last_station + 1e-6:
                    lefts.append(le)
                    rights.append(re_)
                    last_station = station
                if slope:
                    sl_edge.append(le); sr_edge.append(re_)
                    sl_day.append(slope["L"]); sr_day.append(slope["R"])
            if with_slope and len(sl_edge) >= 2:
                slope_lefts.append(_slope_mesh(sl_edge, _fill_missed(sl_edge, sl_day, "좌")))
                slope_rights.append(_slope_mesh(sr_edge, _fill_missed(sr_edge, sr_day, "우")))
        return _strip_mesh(lefts, rights), slope_lefts, slope_rights


def _fill_missed(edges, daylights, side):
    """지형과 만나지 못한 사면 끝점(지형 메쉬 가장자리 밖)은 가장 가까운 정상 점의 오프셋을 사용

    라이브러리는 미교차 시 높이 5 m 고정 사면을 만들지만, 세그먼트 경계에서는
    이웃 사면을 따라가는 편이 자연스럽습니다. 모두 미교차면 라이브러리 값을 그대로 씁니다.
    """
    hits = [i for i, (_, ok) in enumerate(daylights) if ok]
    result = [p for p, _ in daylights]
    missed = len(daylights) - len(hits)
    if missed == 0:
        return result
    if not hits:
        logging.warning(f"사면({side}) {missed}개 점이 모두 지형과 만나지 않아 높이 5 m 고정 사면으로 대체합니다.")
        return result
    hits = np.array(hits)
    for i, (_, ok) in enumerate(daylights):
        if not ok:
            j = int(hits[np.argmin(np.abs(hits - i))])
            result[i] = edges[i] + (result[j] - edges[j])
    logging.debug(f"사면({side}) {missed}개 점이 지형 밖이라 이웃 사면 점으로 보간")
    return result


def _strip_mesh(a, b):
    """두 점열(a: n점, b: n점)을 잇는 띠 메쉬. 점 순서 = a + b (기존 트랙/사면 메쉬와 동일)"""
    n = len(a)
    vertices = np.vstack([np.asarray(a), np.asarray(b)]).astype(np.float64)
    faces = []
    for i in range(n - 1):
        for f in ([i, i + n, i + 1], [i + n, i + 1 + n, i + 1]):
            p, q, r = vertices[f]
            if np.linalg.norm(np.cross(q - p, r - p)) > 1e-9:
                faces.append(f)
    return meshio.Mesh(points=vertices, cells=[("triangle", np.array(faces, dtype=np.int64).reshape(-1, 3))])


def _slope_mesh(edges, daylights):
    return _strip_mesh(edges, daylights)
