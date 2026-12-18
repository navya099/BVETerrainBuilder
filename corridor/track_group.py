"""복선 노반 묶음: 본선 옆에 붙은 선로를 본선 노반 하나로 합침

좌표 = 궤도 중심선 구조(선로마다 독립 객체)에서, 본선(0번 트랙)과 가까운 선로는
노반을 따로 만들지 않고 본선 코리더의 노반을 그 선로 바깥까지 넓힙니다.
- 노반 면: 선로 위치는 레일면 기준 높이(0), 선로 사이 가운데가 솟은 마루(crown),
  가장 바깥 선로에서 반폭(트랙 폭 / 2) 바깥이 노반 끝 (노반 횡단 기울기로 내리막)
- 사면은 묶음 바깥 끝에만 생김
- 선로 간격이 (트랙 폭 + config.TRACK_GROUP_GAP_M) 보다 벌어지면 묶지 않고 따로 노반을 만듦
- 높이 차가 config.SLOPE_TRACK_LEVEL_TOL_M 보다 큰 선로(입체교차)는 묶지 않음. 간격·높이 차는 바로 안쪽에
  묶인 선로 기준(사슬)이라, 정거장 측선처럼 본선에서 멀어지며 조금씩 낮아지는 선로도 계속 묶임
- 노반 면은 묶인 선로마다 그 선로 높이를 지남 (본선과 높이가 다른 측선)
- 구내 측점 범위(yard_ranges) 안에서는 바로 안쪽 선로와 높이가 거의 같으면(config.YARD_LEVEL_TOL_M)
  간격 config.YARD_GROUP_GAP_M 까지 묶음 (승강장이 낀 평탄한 정거장 구내를 노반 하나로)
- 따로 노반을 가진 선로가 _MIN_GROUP_RUN_M 보다 짧게만 묶이는 구간은 묶지 않음 (갈라지는 유치선이
  분기 근처에서 잠깐 붙었다 떨어지며 노반 폭이 튀고 부채꼴 면이 생기던 문제)

선로 간격은 본선 측점마다 옆 선로 중심선까지의 횡거(오른쪽 +)로 계산하므로 간격이 변해도 따라갑니다.
"""
import logging
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely import LineString

import config
from myalignment.assembly.codes import LinkCode, PointCode
from myalignment.assembly.link import AssemblyLink
from myalignment.assembly.point import AssemblyPoint
from myalignment.assembly.subassembly import Subassembly

_MIN_SPACING_M = 1.0   # 이보다 가까운 선로는 같은 선로(중복)로 봄
_END_EXTEND_M = 0.05   # 옆 선로 양 끝 연장 길이 (끝 측점 교차 판정용)
_MIN_GROUP_RUN_M = 100.0  # 옆 선로가 이보다 짧게 묶였다가 따로 노반으로 이어지면 묶지 않음 (노반 폭이 튀는 것 방지)
VALUE_KEY = {-1: "group_left", 1: "group_right"}
HEIGHT_KEY = {-1: "group_left_z", 1: "group_right_z"}


def side_profile(offsets, half_width, slope, heights=None):
    """한쪽(바깥쪽 거리 d >= 0) 노반 꺾은점 [(d, z, 코드)]

    offsets: 그쪽에 묶인 선로까지 거리 (오름차순). slope: 노반 횡단 기울기 (비율, 음수 = 바깥쪽 내리막)
    heights: 묶인 선로의 본선 대비 높이 (없으면 모두 0)
    """
    heights = tuple(heights) if heights is not None else (0.0,) * len(offsets)
    pts = [(0.0, 0.0, PointCode.LANE_EDGE)]
    prev, prev_z = 0.0, 0.0
    for d, z in zip(offsets, heights):
        mid = (prev + d) / 2
        pts.append((mid, (prev_z + z) / 2 - slope * (d - prev) / 2, PointCode.CROWN))
        pts.append((d, z, PointCode.EDGE))
        prev, prev_z = d, z
    pts.append((prev + half_width, prev_z + slope * half_width, PointCode.LANE_EDGE))
    return pts


def padded_side_profile(offsets, half_width, slope, count, heights=None):
    """side_profile 을 선로 count 개 기준 고정 개수(2*count + 2)로: 없는 선로는 마지막 선로 위치에 겹침

    트랙 메쉬는 측점마다 꺾은점 수가 같아야 격자로 이을 수 있으므로, 묶인 선로 수가 달라지는 곳은
    폭 0 띠가 벌어지며 이어집니다.
    """
    pts = side_profile(offsets, half_width, slope, heights)
    inner, edge = pts[:-1], pts[-1]
    last = inner[-1]
    while len(inner) < 2 * count + 1:
        inner.append((last[0], last[1], PointCode.EDGE))
    return [(d, z) for d, z, _ in inner + [edge]]


@dataclass(frozen=True, slots=True)
class GroupFormation(Subassembly):
    """묶인 선로까지 넓어지는 노반 (측점별 선로 거리는 SectionContext.values 로 받음)"""

    uses_section_context = True

    name: str = "GroupFormation"
    half_width: float = 4.0
    slope: float = -0.03
    offsets: tuple = field(default=())  # 컨텍스트가 없을 때 쓰는 선로 거리

    def _offsets(self, context, sign):
        if context is not None:
            value = context.values.get(VALUE_KEY[sign])
            if value is not None:
                return tuple(value), context.values.get(HEIGHT_KEY[sign])
        return tuple(self.offsets), None

    def generate_geometry(self, target_mapping=None):
        return self._geometry(*self._offsets(None, self.side or 1))

    def _place_with_context(self, origin_x, origin_z, side_sign, target_mapping, context):
        sign = side_sign if side_sign is not None else self.side or 1
        geometry = self._geometry(*self._offsets(context, sign))
        return self._transform_geometry(*geometry, origin_x, origin_z, sign)

    def _geometry(self, offsets, heights=None):
        points = tuple(AssemblyPoint(code, d, z)
                       for d, z, code in side_profile(offsets, self.half_width, self.slope, heights))
        links = tuple(AssemblyLink(LinkCode.LANE, a, b) for a, b in zip(points, points[1:]))
        return points, links


def _frames(xyz):
    """점열의 수평 접선 (꺾은점에서 앞뒤 평균)"""
    d = np.diff(xyz[:, :2], axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    t = np.vstack([d[:1], d[:-1] + d[1:], d[-1:]])
    return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)


def lateral_offsets(main_xyz, other_xyz, level_tol=None, reach=None, with_height=False):
    """본선 점마다 옆 선로 중심선까지 횡거 (오른쪽 +). 옆 선로가 없거나 높이가 다르면 nan

    with_height: (횡거, 본선 대비 높이 차) 를 돌려줌"""
    level_tol = config.SLOPE_TRACK_LEVEL_TOL_M if level_tol is None else level_tol
    reach = config.TRACK_PAIR_MAX_M if reach is None else reach
    main_xyz = np.asarray(main_xyz, dtype=np.float64)
    other_xyz = np.asarray(other_xyz, dtype=np.float64)
    out = np.full(len(main_xyz), np.nan)
    dz = np.full(len(main_xyz), np.nan)
    if len(other_xyz) < 2 or len(main_xyz) < 2:
        return (out, dz) if with_height else out
    # 끝점이 횡단선 위에 정확히 놓이면 부동소수 오차로 교차를 놓치므로 양 끝을 조금 연장
    xy = other_xyz[:, :2]
    d0, d1 = xy[0] - xy[1], xy[-1] - xy[-2]
    ext = np.vstack([xy[0] + d0 / max(np.linalg.norm(d0), 1e-12) * _END_EXTEND_M, xy,
                     xy[-1] + d1 / max(np.linalg.norm(d1), 1e-12) * _END_EXTEND_M])
    line = LineString(ext)
    shapely.prepare(line)
    t = _frames(main_xyz)
    right = np.column_stack([t[:, 1], -t[:, 0]])
    p = main_xyz[:, :2]
    # 본선 측점의 횡단선(법선)이 옆 선로와 만나는 점 중 가장 가까운 점
    rays = shapely.linestrings(np.stack([p - right * reach, p + right * reach], axis=1))
    hits = shapely.intersection(rays, line)
    cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(ext, axis=0), axis=1))]
    ext_z = np.r_[other_xyz[0, 2], other_xyz[:, 2], other_xyz[-1, 2]]
    for i in np.flatnonzero(~shapely.is_empty(hits)):
        q = shapely.get_coordinates(hits[i])
        lat = (q - p[i]) @ right[i]
        k = int(np.argmin(np.abs(lat)))
        z = np.interp(line.project(shapely.Point(q[k])), cum, ext_z)
        if abs(lat[k]) >= _MIN_SPACING_M and abs(z - main_xyz[i, 2]) <= level_tol:
            out[i] = lat[k]
            dz[i] = z - main_xyz[i, 2]
    return (out, dz) if with_height else out


class TrackGroups:
    """본선(첫 트랙)과 묶이는 선로 판정

    - offsets_at(측점) → (왼쪽 거리들, 오른쪽 거리들): 본선 노반을 넓힐 선로 거리 (양수, 오름차순)
    - heights_at(측점) → (왼쪽 높이들, 오른쪽 높이들): 그 선로들의 본선 대비 높이
    - grouped(트랙 번호, 측점들) → 본선 노반에 묶여 자체 노반을 만들지 않을 측점 마스크
    - partner(측점들) → (트랙 번호, 횡거): 가장 가까운 옆 선로 (교량 형식 선택용, 묶임과 무관)
    """

    def __init__(self, tracks, track_width, gap=None, level_tol=None, yard_ranges=()):
        gap = config.TRACK_GROUP_GAP_M if gap is None else gap
        level_tol = config.SLOPE_TRACK_LEVEL_TOL_M if level_tol is None else level_tol
        self.half_width = track_width / 2
        self.limit = track_width + gap
        main = _rails(tracks[0])
        self.stations = main[:, 0]
        self.yard_ranges = tuple(yard_ranges or ())
        self.in_yard = np.zeros(len(self.stations), dtype=bool)
        for a, b in self.yard_ranges:
            self.in_yard |= (self.stations >= a) & (self.stations <= b)
        self.yard_limit = max(self.limit, config.YARD_GROUP_GAP_M)
        self.offsets = {}  # 트랙 번호 → 본선 측점별 횡거 (본선과 같은 높이만: 교량·터널 짝 찾기용)
        raw = {}           # 트랙 번호 → (횡거, 높이 차) 높이 제한 없음 (사슬 묶음 판정용)
        for k, track in enumerate(tracks[1:], start=1):
            other = _rails(track)
            if len(other) < 2:
                continue
            lat, dz = lateral_offsets(main[:, 1:], other[:, 1:], np.inf, with_height=True)
            if np.isfinite(lat).any():
                raw[k] = (lat, dz)
                level = np.where(np.abs(dz) <= level_tol, lat, np.nan)
                if np.isfinite(level).any():
                    self.offsets[k] = level
        self._raw, self._level_tol = raw, level_tol
        self.members, self.member_mask = self._chain(set())
        drop = self._short_runs(raw)
        if drop:
            self.members, self.member_mask = self._chain(drop)
        grouped = sum(m.any() for m in self.member_mask.values())
        if grouped:
            logging.info(f"복선 노반 묶음: 본선과 같은 노반으로 묶이는 선로 {grouped}개 "
                         f"(선로 간격 {self.limit:g} m 이하)")
        if self.yard_ranges:
            logging.info(f"구내 노반 묶음: 측점 {', '.join(f'{a:g}~{b:g}' for a, b in self.yard_ranges)} "
                         f"(높이 차 {config.YARD_LEVEL_TOL_M:g} m 이하 선로는 간격 {self.yard_limit:g} m 까지)")

    def _chain(self, drop):
        """측점마다 안쪽부터 사슬로 묶음 → (측점별 (왼쪽, 오른쪽) [(거리, 트랙, 높이)], 트랙별 마스크)

        drop: 묶지 않을 (트랙, 측점 번호)"""
        n = len(self.stations)
        members = [((), ()) for _ in range(n)]
        mask = {k: np.zeros(n, dtype=bool) for k in self._raw}
        for i in range(n):
            sides = []
            for sign in (-1, 1):
                cand = sorted((sign * lat[i], k, dz[i]) for k, (lat, dz) in self._raw.items()
                              if np.isfinite(lat[i]) and sign * lat[i] > 0 and (k, i) not in drop)
                chosen, prev, prev_z = [], 0.0, 0.0
                for d, k, z in cand:
                    flat = self.in_yard[i] and abs(z - prev_z) <= config.YARD_LEVEL_TOL_M
                    if d - prev > (self.yard_limit if flat else self.limit):
                        break
                    if abs(z - prev_z) > self._level_tol:
                        continue  # 입체교차 등: 묶지 않고 건너뜀 (더 바깥 선로는 계속 봄)
                    if d - prev >= _MIN_SPACING_M:
                        chosen.append((float(d), k, float(z)))
                        prev, prev_z = d, z
                    mask[k][i] = True  # 앞 선로와 겹친 선로도 묶음에 흡수
                sides.append(tuple(chosen))
            members[i] = tuple(sides)
        return members, mask

    def _short_runs(self, raw):
        """짧게 묶였다가 앞이나 뒤로 따로(묶이지 않은 채) 이어지는 구간의 (트랙, 측점 번호)"""
        drop = set()
        for k, m in self.member_mask.items():
            present = np.isfinite(raw[k][0])
            i = 0
            while i < len(m):
                if not m[i]:
                    i += 1
                    continue
                j = i
                while j + 1 < len(m) and m[j + 1]:
                    j += 1
                apart = ((i > 0 and present[i - 1] and not m[i - 1])
                         or (j + 1 < len(m) and present[j + 1] and not m[j + 1]))
                if apart and self.stations[j] - self.stations[i] < _MIN_GROUP_RUN_M:
                    drop.update((k, t) for t in range(i, j + 1))
                i = j + 1
        return drop

    @property
    def enabled(self):
        return any(m.any() for m in self.member_mask.values())

    def _index(self, stations):
        s = np.atleast_1d(np.asarray(stations, dtype=np.float64))
        i = np.clip(np.searchsorted(self.stations, s), 1, len(self.stations) - 1)
        return np.where(np.abs(self.stations[i - 1] - s) <= np.abs(self.stations[i] - s), i - 1, i)

    def offsets_at(self, station):
        left, right = self.members[int(self._index([station])[0])]
        return tuple(m[0] for m in left), tuple(m[0] for m in right)

    def heights_at(self, station):
        left, right = self.members[int(self._index([station])[0])]
        return tuple(m[2] for m in left), tuple(m[2] for m in right)

    def max_counts(self, start, end):
        """측점 범위 안에서 한쪽에 묶인 선로 수의 최대 (왼쪽, 오른쪽)"""
        i0, i1 = self._index([start, end])
        rng = self.members[i0:i1 + 1] or [((), ())]
        return max(len(m[0]) for m in rng), max(len(m[1]) for m in rng)

    def grouped(self, track_idx, stations):
        """트랙의 측점마다 본선 노반에 묶였는지 (같은 BVE 측점의 본선 판정)"""
        mask = self.member_mask.get(track_idx)
        s = np.asarray(stations, dtype=np.float64)
        if mask is None or not len(s):
            return np.zeros(len(s), dtype=bool)
        inside = (s >= self.stations[0] - 1e-6) & (s <= self.stations[-1] + 1e-6)
        return mask[self._index(s)] & inside

    def partner(self, stations):
        """측점마다 가장 가까운 옆 선로 (트랙 번호, 횡거). 없으면 (-1, nan)"""
        idx = self._index(stations)
        tracks = np.full(len(idx), -1)
        lat = np.full(len(idx), np.nan)
        for k, off in self.offsets.items():
            v = off[idx]
            better = np.isfinite(v) & (np.isnan(lat) | (np.abs(v) < np.abs(np.nan_to_num(lat, nan=np.inf))))
            tracks[better], lat[better] = k, v[better]
        return tracks, lat


def _rails(alignment):
    rails = [r for r in alignment.raildata if r]
    return np.array([(r.station, r.coord.x, r.coord.y, r.coord.z) for r in rails], dtype=np.float64).reshape(-1, 4)


def ungrouped_runs(run, grouped_mask):
    """트랙 연속 구간(run: [(측점, x, y, z)])에서 묶이지 않은 부분 구간들 (묶인 쪽으로 1점씩 겹쳐 이어 붙임)"""
    keep = ~np.asarray(grouped_mask, dtype=bool)
    if keep.all():
        return [run]
    grow = keep.copy()
    grow[1:] |= keep[:-1]
    grow[:-1] |= keep[1:]
    out, cur = [], []
    for i, k in enumerate(grow):
        if k:
            cur.append(i)
        if (not k or i == len(grow) - 1) and cur:
            if len(cur) >= 2 and keep[cur].any():
                out.append([run[j] for j in cur])
            cur = []
    return out
