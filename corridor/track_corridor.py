"""MyAlignment 코리더 기반 트랙/사면 생성

한 트랙(자선 또는 rail_info 선로)의 연속 구간을 MyAlignment 코리더로 만듭니다.
- 선형: 25 m 측점 좌표를 PI로 하는 평면선형 (BVE도 블록마다 현으로 연결)
- 종단: (측점, 표고) 접선 연결
- 구간(Region): 구조물 목록으로 토공 / 교량 / 터널을 나눔
  - 토공: 노반 + BenchedSlope (절토/성토 판별, 소단, 측구; 지형 TIN과 만나는 점까지 사면)
  - 교량·터널·U형: 사면 없음. 트랙(노반 면)도 구조물 구간(교량, 터널 + 갱문, U형)에서는 만들지 않음
- 단면 결과를 meshio 트랙 메쉬와 좌/우 사면 메쉬로 변환합니다.
  사면 메쉬는 단면 꺾은점 열(column)마다 측점 n개씩 이어 붙인 격자이며
  (0열 = 노반 끝, 마지막 열 = 사면 끝), 열 번호를 point_data["slope_col"]에 담습니다.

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
from myalignment.assembly.codes import LinkCode, PointCode
from myalignment.assembly.section_context import SectionContext
from myalignment.assembly.subassemblies.basic_lane import BasicLane
from myalignment.corridor import CorridorBuilder
from myalignment.profile.profile import Profile
from myalignment.surface.tin_point import TinPoint
from myalignment.surface.tin_surface import TinSurface
from myalignment.surface.triangle import Triangle
from myalignment.target.mapping import TargetMapping
from myalignment.target.reference import TargetReference

from corridor.cross_section import BenchedSlope, CrossSectionSpec
from corridor.track_group import HEIGHT_KEY, VALUE_KEY, GroupFormation, padded_side_profile

EARTHWORK, BRIDGE, TUNNEL, UTYPE, BOX = "토공", "교량", "터널", "U형", "개착박스"
_SURFACE = "EG"
_MIN_REGION_M = 0.5  # 이보다 짧은 구간은 앞뒤 구간에 흡수 (퇴화 면 방지)


@dataclass(frozen=True)
class SectionRange:
    kind: str
    start: float  # BVE 측점
    end: float


def classify_ranges(start, end, structure_list):
    """[start, end] 측점 범위를 구조물 목록으로 토공/교량/터널/U형 구간으로 나눔 (BVE 측점)

    structure_list['utype'] 은 이 선로의 U형 구조물·개착 박스 (이름, 시점, 종점[, 종류 "U형"/"개착박스"]).

    0.5 m 미만의 짧은 틈이나 구조물은 앞뒤 구간에 흡수합니다.
    """
    structures = sorted(
        [(s, e, BRIDGE) for _, s, e in structure_list.get('bridge', [])]
        + [(s, e, TUNNEL) for _, s, e in structure_list.get('tunnel', [])]
        + [(float(u[1]), float(u[2]), u[3] if len(u) > 3 and u[3] in (UTYPE, BOX) else UTYPE)
           for u in structure_list.get('utype', [])])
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

    def __init__(self, name, stations, coords, structure_list, track_width, section, terrain_mesh,
                 tin_radius=None, track_structure_list=None, groups=None):
        stations = np.asarray(stations, dtype=np.float64)
        coords = np.asarray(coords, dtype=np.float64)
        # 같은 위치가 반복된 점은 선형을 만들 수 없으므로 제거
        keep = np.r_[True, np.linalg.norm(np.diff(coords[:, :2], axis=0), axis=1) > 1e-6]
        self.name = name
        self.stations, self.coords = stations[keep], coords[keep]
        if len(self.stations) < 2:
            raise ValueError(f"{name}: 코리더를 만들 점이 부족합니다.")
        self.structure_list = structure_list
        # 트랙(노반 면)을 만들지 않는 구조물 구간 (BVE 측점). 기본은 코리더 구조물 구간
        track_sl = structure_list if track_structure_list is None else track_structure_list
        self.no_track = sorted((float(t[1]), float(t[2])) for kind in ("bridge", "tunnel", "utype")
                               for t in track_sl.get(kind, []) if float(t[2]) > float(t[1]))
        self.half_width = track_width / 2
        self.section = (section or CrossSectionSpec()).validate()
        self.terrain_points = np.asarray(terrain_mesh.points, dtype=np.float64)
        self.terrain_faces = np.asarray(terrain_mesh.cells[0].data, dtype=np.int64) if terrain_mesh.cells else \
            np.empty((0, 3), dtype=np.int64)
        self.terrain_centroids = self.terrain_points[self.terrain_faces].mean(axis=1)[:, :2] \
            if len(self.terrain_faces) else np.empty((0, 2))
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
        # 복선 노반 묶음 (본선만): 측점별로 묶인 옆 선로까지 노반을 넓힘
        self.groups = groups if groups is not None and groups.enabled else None
        self.group_counts = (self.groups.max_counts(self.stations[0], self.stations[-1])
                             if self.groups is not None else (0, 0))
        if self.group_counts == (0, 0):
            self.groups = None
        self.corridor = self._build_corridor()

    # ── 코리더 구성 ───────────────────────────────────────────
    def _to_axis(self, bve_station):
        return float(np.interp(bve_station, self.stations, self.axis_stations))

    def _assembly(self, with_slope):
        builder = AssemblyBuilder()
        for side, add in ((-1, builder.add_left), (1, builder.add_right)):
            if self.groups is not None:
                add(GroupFormation(side=side, half_width=self.half_width, slope=self.section.formation_slope / 100))
            else:
                add(BasicLane(width=self.half_width, slope=self.section.formation_slope / 100, side=side))
            if with_slope:
                add(BenchedSlope(side=side, spec=self.section, target=_SURFACE))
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
        """측점 주변 지형 TIN. 지형 메쉬의 삼각형을 그대로 써서 사면 끝점이 지형 면 위에 정확히 놓이게 함
        (점만 넘겨 다시 삼각분할하면 대각선 방향이 달라져 사면 끝과 잘린 지형 사이가 벌어짐)"""
        c = self.axis.point_at(station, 0.0)
        if len(self.terrain_faces):
            d2 = (self.terrain_centroids[:, 0] - c.x) ** 2 + (self.terrain_centroids[:, 1] - c.y) ** 2
            faces = self.terrain_faces[d2 <= self.tin_radius ** 2]
            if not len(faces):
                return None
            used, inv = np.unique(faces, return_inverse=True)
            faces = inv.reshape(-1, 3)
            return TinSurface(name=_SURFACE, points=tuple(TinPoint(*map(float, p)) for p in self.terrain_points[used]),
                              triangles=tuple(Triangle(int(a), int(b), int(c_)) for a, b, c_ in faces))
        d2 = (self.terrain_points[:, 0] - c.x) ** 2 + (self.terrain_points[:, 1] - c.y) ** 2
        near = self.terrain_points[d2 <= self.tin_radius ** 2]
        return TinSurface.from_points([tuple(p) for p in near], name=_SURFACE) if len(near) >= 3 else None

    def _region_stations(self, region):
        """구간 경계 + 그 안의 선형 측점(25 m 점)"""
        cuts = [self._to_axis(v) for r in self.no_track for v in r]  # 트랙 끊는 위치도 단면으로
        st = np.unique(np.r_[self.axis_stations, cuts])
        inside = st[(st > region.start_station + 1e-6) & (st < region.end_station - 1e-6)]
        return [region.start_station, *inside.tolist(), region.end_station]

    def _has_track(self, axis_stations):
        """측점 사이 구간마다 트랙을 만드는지 (구간 중앙이 구조물 구간 밖)"""
        a = np.asarray(axis_stations, dtype=np.float64)
        mid = np.interp((a[:-1] + a[1:]) / 2, self.axis_stations, self.stations)
        keep = np.ones(len(mid), dtype=bool)
        for s, e in self.no_track:
            keep &= ~((mid > s) & (mid < e))
        return keep

    def _section(self, region, station, with_slope):
        """반환: (노반 꺾은점 열 [왼쪽 끝 … 중심 … 오른쪽 끝], 사면 {L/R: (꺾은점, 교차 여부)} 또는 None)"""
        context = None
        values = None
        if self.groups is not None:
            bve = float(np.interp(station, self.axis_stations, self.stations))
            left, right = self.groups.offsets_at(bve)
            left_z, right_z = self.groups.heights_at(bve)
            values = {VALUE_KEY[-1]: left, VALUE_KEY[1]: right, HEIGHT_KEY[-1]: left_z, HEIGHT_KEY[1]: right_z}
        if with_slope or values:
            surfaces = None
            if with_slope:
                tin = self._local_tin(station)
                surfaces = {_SURFACE: tin} if tin is not None else None
            context = SectionContext.from_alignment(self.axis, station, profile=self.profile, surfaces=surfaces,
                                                    values=values)
        points, links = (region.cross_section_at(station, context=context) if context
                         else region.cross_section_at(station))
        base = self.profile.elevation_at(station)

        def world(p):
            w = self.axis.point_at(station, p.x)
            return np.array([w.x, w.y, base + p.z])

        lanes = [p for p in points if p.code is PointCode.LANE_EDGE]
        left_edge, right_edge = min(lanes, key=lambda p: p.x), max(lanes, key=lambda p: p.x)
        if values is not None:
            slope_ratio = self.section.formation_slope / 100
            lp = padded_side_profile(values[VALUE_KEY[-1]], self.half_width, slope_ratio, self.group_counts[0],
                                     values[HEIGHT_KEY[-1]])
            rp = padded_side_profile(values[VALUE_KEY[1]], self.half_width, slope_ratio, self.group_counts[1],
                                     values[HEIGHT_KEY[1]])
            formation = [(-d, z) for d, z in lp[::-1]] + rp[1:]
        else:
            formation = [(left_edge.x, left_edge.z), (0.0, 0.0), (right_edge.x, right_edge.z)]
        slope = None
        if with_slope:
            slope = {}
            for side, sign in (("L", -1.0), ("R", 1.0)):
                chain = [link for link in links
                         if link.code is LinkCode.SLOPE and np.sign(link.start.x + link.end.x) == sign]
                profile = [chain[0].start] + [link.end for link in chain]
                slope[side] = ([world(p) for p in profile], profile[-1].is_parametric)
        columns = []
        for x, z in formation:
            w = self.axis.point_at(station, x)
            columns.append(np.array([w.x, w.y, base + z]))
        return columns, slope

    # ── 결과 ─────────────────────────────────────────────────
    def build(self):
        """반환: (트랙 메쉬 3열, [좌측 사면 메쉬], [우측 사면 메쉬]) — 토공 구간마다 사면 1쌍

        트랙 메쉬 점은 전 구간(외곽선 계산용)이지만 면은 구조물(교량·터널) 구간 밖에만 만듭니다.
        """
        columns, slope_lefts, slope_rights, used = [], [], [], []
        last_station = None
        for region, r in zip(self.corridor.regions, self.ranges):
            with_slope = r.kind == EARTHWORK
            sections = {"L": [], "R": []}
            for station in self._region_stations(region):
                formation, slope = self._section(region, station, with_slope)
                if last_station is None or station > last_station + 1e-6:
                    columns.append(formation)
                    used.append(station)
                    last_station = station
                if slope:
                    for side in sections:
                        sections[side].append(slope[side])
            if with_slope and len(sections["L"]) >= 2:
                slope_lefts.append(slope_grid_mesh(_fill_missed(sections["L"], "좌")))
                slope_rights.append(slope_grid_mesh(_fill_missed(sections["R"], "우")))
        center = self.group_counts[0] * 2 + 1 if self.groups is not None else 1
        cols = [np.array(c) for c in zip(*columns)]
        return formation_grid_mesh(cols, center, self._has_track(used)), slope_lefts, slope_rights


def _fill_missed(sections, side):
    """지형과 만나지 못한 단면(지형 메쉬 가장자리 밖)은 가장 가까운 정상 단면 모양을 사용

    sections: [(단면 꺾은점 월드좌표 목록, 지형과 만났는지)]
    모두 미교차면 BenchedSlope 의 기본 단면(한 단 사면)을 그대로 씁니다.
    반환: 측점별 단면 꺾은점 목록
    """
    hits = [i for i, (_, ok) in enumerate(sections) if ok]
    result = [pts for pts, _ in sections]
    missed = len(sections) - len(hits)
    if missed == 0:
        return result
    if not hits:
        logging.warning(f"사면({side}) {missed}개 단면이 모두 지형과 만나지 않아 한 단 고정 사면으로 대체합니다.")
        return result
    hits = np.array(hits)
    for i, (pts, ok) in enumerate(sections):
        if not ok:
            j = int(hits[np.argmin(np.abs(hits - i))])
            result[i] = [pts[0] + (q - result[j][0]) for q in result[j]]
    logging.debug(f"사면({side}) {missed}개 단면이 지형 밖이라 이웃 단면 모양으로 보간")
    return result


def track_grid_mesh(lefts, centers, rights, keep=None):
    """트랙(노반) 메쉬: 좌측 가장자리 · 중심 · 우측 가장자리 3열 (노반 기울기가 있으면 중심이 솟음)

    keep: 측점 사이 구간(n-1)마다 면을 만들지 여부 (None 이면 전부)
    """
    mesh = _grid_mesh([np.asarray(lefts), np.asarray(centers), np.asarray(rights)], keep)
    mesh.point_data["track_col"] = np.repeat(np.arange(3), len(lefts))
    return mesh


def formation_grid_mesh(columns, center, keep=None):
    """노반 메쉬: 꺾은점 열 k개 (0 = 왼쪽 끝, center = 본선 중심, k-1 = 오른쪽 끝)

    track_col: 왼쪽 끝 0, 중심 1, 오른쪽 끝 2, 그 밖의 꺾은점(묶인 선로·마루) 3
    """
    if len(columns) == 3 and center == 1:
        return track_grid_mesh(*columns, keep=keep)
    mesh = _grid_mesh([np.asarray(c) for c in columns], keep)
    labels = np.full(len(columns), 3)
    labels[0], labels[center], labels[-1] = 0, 1, 2
    mesh.point_data["track_col"] = np.repeat(labels, len(columns[0]))
    return mesh


def track_columns(mesh):
    """트랙 메쉬의 (좌측, 중심, 우측) 점열. track_col 이 없으면 좌/우 절반과 그 평균"""
    pts = np.asarray(mesh.points, dtype=np.float64)
    col = mesh.point_data.get("track_col") if mesh.point_data else None
    if col is None:
        n = len(pts) // 2
        return pts[:n], (pts[:n] + pts[n:]) / 2, pts[n:]
    col = np.asarray(col)
    return pts[col == 0], pts[col == 1], pts[col == 2]


def _strip_mesh(a, b):
    """두 점열(a: n점, b: n점)을 잇는 띠 메쉬. 점 순서 = a + b"""
    return _grid_mesh([np.asarray(a), np.asarray(b)])


def _grid_mesh(columns, keep=None):
    """열(column) k개 × 측점 n개 격자 메쉬. 점 순서 = 0열 n개, 1열 n개, …

    keep: 측점 사이 구간(n-1)마다 면을 만들지 여부 (None 이면 전부)
    """
    n = len(columns[0])
    vertices = np.vstack(columns).astype(np.float64)
    faces = []
    for c in range(len(columns) - 1):
        o = c * n
        for i in range(n - 1):
            if keep is not None and not keep[i]:
                continue
            for f in ([o + i, o + i + n, o + i + 1], [o + i + n, o + i + 1 + n, o + i + 1]):
                p, q, r = vertices[f]
                if np.linalg.norm(np.cross(q - p, r - p)) > 1e-9:
                    faces.append(f)
    return meshio.Mesh(points=vertices, cells=[("triangle", np.array(faces, dtype=np.int64).reshape(-1, 3))])


def slope_grid_mesh(sections):
    """측점별 사면 단면(꺾은점 수가 달라도 됨)을 격자 메쉬로 변환

    꺾은점이 적은 단면은 마지막 점(사면 끝)을 반복해 열 수를 맞춥니다.
    이웃 측점과 소단 단수가 다르면 그 사이는 사면 끝점을 중심으로 부채꼴로 이어집니다.
    """
    k = max(2, max(len(pts) for pts in sections))
    padded = [list(pts) + [pts[-1]] * (k - len(pts)) for pts in sections]
    columns = [np.array([pts[c] for pts in padded]) for c in range(k)]
    mesh = _grid_mesh(columns)
    mesh.point_data["slope_col"] = np.repeat(np.arange(k), len(sections))
    return mesh


def slope_edge_and_daylight(mesh):
    """사면 메쉬의 노반 끝 점열과 사면 끝 점열 (slope_col 이 없으면 앞/뒤 절반)"""
    pts = np.asarray(mesh.points, dtype=np.float64)
    col = mesh.point_data.get("slope_col") if mesh.point_data else None
    if col is None:
        n = len(pts) // 2
        return pts[:n], pts[n:]
    col = np.asarray(col)
    return pts[col == 0], pts[col == col.max()]
