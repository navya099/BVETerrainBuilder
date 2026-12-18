"""선로 입력 정리: 로컬 좌표 변환, 운반용 레일 판별, 복선 상대선 생성

- 좌표 기준은 궤도 중심선(선로0 = 좌표 파일)이고, 다른 선로는 각각 독립 트랙입니다.
- BVE 노선은 대부분 (0, 0)에서 +Y 방향으로 시작하는 로컬 좌표라, 시점의 실제 좌표와
  방위각으로 회전·이동해 EPSG:5186에 맞춥니다.
- rail_info에는 사면·터널 객체를 싣는 운반용 레일도 들어 있어 노반을 만들면 안 됩니다.
  선로 번호로 제외하며, 의심되는 레일은 경고합니다.
- 복선인데 rail_info에 상대선이 없는 구간은 선로0에서 ±D 떨어진 가상 선로를 만듭니다.
  (하선 기준: 상선은 진행 방향 오른쪽, 상선 기준: 하선은 왼쪽)
"""
import logging
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.spatial import cKDTree

from util.vector3 import Vector3
from .alignment import Alignment
from .rail import Rail

# 좌표 파일 첫 점이 원점에서 이 거리 안이면 로컬 좌표로 봄
_LOCAL_ORIGIN_M = 1000.0
# 운반용 레일 판별: 선로0에서 이 거리 안인데 높이가 이만큼 다른 점이 절반 이상
_CARRIER_LATERAL_M = 60.0
_CARRIER_DZ_M = 2.0
# 가상 상대선: 실제 상대선이 같은 쪽으로 이만큼까지 벌어져도 상대선이 있는 것으로 봄
_DIVERGE_LIMIT_M = 500.0
_DIVERGE_ALONG_M = 20.0


@dataclass(frozen=True)
class GeoReference:
    """로컬 좌표 → EPSG:5186 변환 기준: 시점(측점 0 위치)의 실제 좌표와 진행 방위각

    azimuth: 수학 각도(도), 동쪽 = 0, 반시계 방향 +. z가 None이면 높이는 그대로.
    """
    x: float
    y: float
    azimuth: float
    z: Optional[float] = None

    def validate(self):
        vals = [self.x, self.y, self.azimuth] + ([] if self.z is None else [self.z])
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("좌표 기준점 값이 올바르지 않습니다.")
        return self

    def describe(self):
        z = "" if self.z is None else f", Z {self.z:g}"
        return f"좌표 기준점: X {self.x:g}, Y {self.y:g}{z}, 방위각 {self.azimuth:g}°"

    def fit(self, read_coords, start_bearing=None):
        """좌표 파일 첫 점과 시작 방위(라디안, 없으면 첫 두 점 방향)로 변환을 만듦"""
        pts = _xyz(read_coords)
        if len(pts) < 2:
            raise ValueError("좌표 기준점 변환에는 좌표가 2개 이상 필요합니다.")
        if start_bearing is None:
            d = pts[1] - pts[0]
            start_bearing = math.atan2(d[1], d[0])
        dz = 0.0 if self.z is None else self.z - pts[0][2]
        return GeoTransform(pts[0], start_bearing, (self.x, self.y), math.radians(self.azimuth), dz)


class GeoTransform:
    """평면 회전 + 이동 (+ 높이 이동)"""

    def __init__(self, local_origin, local_bearing, world_origin, world_bearing, dz=0.0):
        self.o = np.asarray(local_origin[:2], dtype=np.float64)
        self.w = np.asarray(world_origin, dtype=np.float64)
        self.rot = world_bearing - local_bearing
        self.c, self.s = math.cos(self.rot), math.sin(self.rot)
        self.dz = dz

    def point(self, x, y, z):
        dx, dy = x - self.o[0], y - self.o[1]
        return (self.w[0] + self.c * dx - self.s * dy, self.w[1] + self.s * dx + self.c * dy, z + self.dz)

    def apply_coords(self, read_coords):
        """좌표 파일 값 [(x,y,z)] 또는 [(sta,x,y,z)]"""
        out = []
        for c in read_coords:
            if len(c) == 4:
                out.append((c[0], *self.point(*c[1:4])))
            else:
                out.append(self.point(*c[:3]))
        return out

    def apply_rail_lines(self, lines):
        """rail_info 행 (측점, 선로, x, y, z, ...) 의 좌표만 변환"""
        out = []
        for line in lines:
            parts = line.strip().split(',')
            try:
                x, y, z = self.point(float(parts[2]), float(parts[3]), float(parts[4]))
            except (ValueError, IndexError):
                out.append(line)
                continue
            parts[2:5] = [f"{x:.4f}", f"{y:.4f}", f"{z:.4f}"]
            out.append(','.join(parts))
        return out


def _xyz(read_coords):
    return np.array([c[1:4] if len(c) == 4 else c[:3] for c in read_coords], dtype=np.float64)


def _stations(read_coords):
    pts = _xyz(read_coords)
    if read_coords and len(read_coords[0]) == 4:
        return np.array([c[0] for c in read_coords], dtype=np.float64), pts
    seg = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
    return np.r_[0.0, np.cumsum(seg)], pts


def looks_local(read_coords):
    """좌표 파일이 (0, 0) 근처에서 시작하는 로컬 좌표인지"""
    if not read_coords:
        return False
    p = _xyz(read_coords[:1])[0]
    return math.hypot(p[0], p[1]) < _LOCAL_ORIGIN_M


def parse_ranges(text):
    """'0-1500, 23000~23800' → [(0.0, 1500.0), (23000.0, 23800.0)] (측점 범위). 잘못된 값이면 ValueError"""
    out = []
    for tok in str(text or "").replace(" ", "").split(","):
        if not tok:
            continue
        m = re.fullmatch(r"(\d+(?:\.\d+)?)[-~](\d+(?:\.\d+)?)", tok)
        if not m:
            raise ValueError(f"측점 범위 형식이 올바르지 않습니다: {tok}")
        a, b = float(m.group(1)), float(m.group(2))
        if b <= a:
            raise ValueError(f"측점 범위의 끝이 시작보다 커야 합니다: {tok}")
        out.append((a, b))
    return sorted(out)


_YARD_REACH_M = 150.0      # 구내 판별: 선로0에서 이 횡거 안의 선로만 셈
_YARD_LEVEL_TOL_M = 0.3    # 구내 판별: 선로0과 이 높이 차 안이면 같은 평탄 구내
_YARD_MIN_TRACKS = 2       # 선로0 말고 이만큼(상선 + 측선 1) 이상 있으면 구내 후보
_YARD_JOIN_M = 100.0       # 후보 측점 사이가 이보다 가까우면 한 범위로 이음
_YARD_PAD_M = 50.0         # 범위 앞뒤로 넓힘
_YARD_MIN_LEN_M = 100.0    # 이보다 짧은 범위(건넘선 등)는 버림


def detect_yard_ranges(lines, exclude=(), reach=_YARD_REACH_M, level_tol=_YARD_LEVEL_TOL_M,
                       min_tracks=_YARD_MIN_TRACKS, join=_YARD_JOIN_M, pad=_YARD_PAD_M, min_len=_YARD_MIN_LEN_M):
    """rail_info 행으로 정거장 구내(평탄하게 여러 선로가 나란한 곳) 측점 범위 [(시작, 끝)]

    측점마다 선로0과 높이가 거의 같고(level_tol) 횡거 reach 안에 있는 다른 선로(그려지는 것만, exclude 제외)가
    min_tracks 개 이상이면 후보. 후보끼리 join 안이면 잇고 앞뒤 pad 만큼 넓힌 뒤 min_len 보다 짧으면 버림.
    좌표를 회전·이동해도 결과가 같으므로 로컬 좌표 rail_info 도 그대로 씀.
    """
    exclude = set(exclude or ())
    rail0, others = {}, defaultdict(list)
    for line in lines:
        parts = line.strip().split(',')
        try:
            s, r = round(float(parts[0]), 3), int(float(parts[1]))
            x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
            shown = len(parts) < 7 or (parts[5].strip() == '1' and parts[6].strip() == '1')
        except (ValueError, IndexError):
            continue
        if r == 0:
            rail0[s] = (x, y, z)
        elif shown and r not in exclude:
            others[s].append((x, y, z))
    st = sorted(rail0)
    if len(st) < 2:
        return []
    p0 = np.array([rail0[s] for s in st])
    d = np.diff(p0[:, :2], axis=0)
    t = np.vstack([d, d[-1:]])
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    hits = []
    for i, s in enumerate(st):
        pts = others.get(s)
        if not pts:
            continue
        q = np.array(pts)
        rel = q[:, :2] - p0[i, :2]
        lat = rel @ np.array([t[i, 1], -t[i, 0]])
        along = rel @ t[i]
        near = (np.abs(lat) <= reach) & (np.abs(along) <= reach) & (np.abs(q[:, 2] - p0[i, 2]) <= level_tol)
        if near.sum() >= min_tracks:
            hits.append(s)
    out = []
    for s in hits:
        if out and s - out[-1][1] <= join:
            out[-1][1] = s
        else:
            out.append([s, s])
    lo, hi = st[0], st[-1]
    return [(max(lo, a - pad), min(hi, b + pad)) for a, b in out if b - a >= min_len]


def format_ranges(ranges):
    """[(0, 1500), ...] → '0-1500, ...' (parse_ranges 의 역)"""
    return ", ".join(f"{a:g}-{b:g}" for a, b in ranges)


def parse_exclude(text):
    """'110, 200,201' → {110, 200, 201}. 잘못된 값이면 ValueError"""
    out = set()
    for tok in str(text or "").replace(" ", ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        n = int(tok)
        if n <= 0:
            raise ValueError("선로0(자선)은 제외할 수 없습니다.")
        out.add(n)
    return out


def carrier_rail_candidates(lines, exclude=()):
    """운반용(사면·터널 객체) 레일로 보이는 선로 번호

    그려지는 점 대부분이 선로0 가까이(60 m 이내)에 있으면서 높이가 2 m 넘게 다른 레일.
    실제 선로는 같은 측점의 다른 선로와 높이가 거의 같습니다.
    """
    rail0 = {}
    rows = defaultdict(list)
    for line in lines:
        parts = line.strip().split(',')
        try:
            s, r = round(float(parts[0]), 3), int(float(parts[1]))
            x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
            shown = len(parts) < 7 or (parts[5].strip() == '1' and parts[6].strip() == '1')
        except (ValueError, IndexError):
            continue
        if r == 0:
            rail0[s] = (x, y, z)
        elif shown and r not in exclude:
            rows[r].append((s, x, y, z))
    out = []
    for r, pts in sorted(rows.items()):
        hits = n = 0
        for s, x, y, z in pts:
            p0 = rail0.get(s)
            if p0 is None:
                continue
            n += 1
            if math.hypot(x - p0[0], y - p0[1]) <= _CARRIER_LATERAL_M and abs(z - p0[2]) > _CARRIER_DZ_M:
                hits += 1
        if n >= 4 and hits >= 0.5 * n:
            out.append(r)
    return out


def _covered_by_rail_info(base, out_dir, target, existing, tol):
    """가상 선로 위치마다 rail_info 상대선이 있는지

    그 위치(±tol)에 선로가 있으면 덮인 측점이고, 그 선로가 같은 쪽으로 이어서 벌어지는
    측점(상·하선이 갈라지는 구간)도 덮인 것으로 봅니다. 그래야 실제 상대선이 멀어질 때
    가상 선로가 끼어들어 짝을 가로채지 않습니다.
    """
    n = len(base)
    by_rail = defaultdict(list)
    for al in existing:
        for r in al.raildata:
            by_rail[r.railindex].append((r.coord.x, r.coord.y))
    if not by_rail:
        return np.zeros(n, dtype=bool)
    trees = {k: cKDTree(np.array(v)) for k, v in by_rail.items()}
    owner = [None] * n
    for k, tree in trees.items():
        d, _ = tree.query(target)
        for i in np.flatnonzero(d <= tol):
            if owner[i] is None:
                owner[i] = k

    fwd = np.c_[-out_dir[:, 1], out_dir[:, 0]]  # 진행 방향(부호 무관)

    def alongside(i, k):
        """선로 k가 측점 i에서 바깥쪽(out_dir)으로 _DIVERGE_LIMIT_M 안에 나란히 있는지"""
        pts = trees[k].data
        rel = pts - base[i]
        lat = rel @ out_dir[i]
        along = np.abs(rel @ fwd[i])
        return bool(np.any((along <= _DIVERGE_ALONG_M) & (lat > 0) & (lat <= _DIVERGE_LIMIT_M)))

    for order in (range(1, n), range(n - 2, -1, -1)):
        step = 1 if order.step > 0 else -1
        for i in order:
            k = owner[i - step]
            if owner[i] is None and k is not None and alongside(i, k):
                owner[i] = k
    return np.array([o is not None for o in owner])


def virtual_track(read_coords, distance, side, existing=(), rail_no=1, tol=1.5):
    """선로0에서 side(+1 오른쪽, -1 왼쪽) 방향으로 distance 떨어진 가상 선로

    이미 그 위치(±tol)에 rail_info 선로가 있는 측점은 건너뛰며, 빈 구간마다 Alignment 하나.
    구간 양 끝은 이웃 측점 한 개씩 겹쳐 실제 선로와 이어지게 합니다.
    """
    st, pts = _stations(read_coords)
    if len(st) < 2:
        return []
    t = np.gradient(pts[:, :2], axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    right = np.c_[t[:, 1], -t[:, 0]]
    target = pts[:, :2] + right * side * distance

    covered = _covered_by_rail_info(pts[:, :2], right * side, target, existing, tol)

    runs, cur = [], []
    for i in range(len(st)):
        if not covered[i]:
            if not cur and i > 0:
                cur.append(i - 1)
            cur.append(i)
        elif cur:
            cur.append(i)
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    runs = [r for r in runs if len(r) >= 2]

    out = []
    for k, run in enumerate(runs, start=1):
        name = f"선로{rail_no}" if len(runs) == 1 else f"선로{rail_no}-{k}"
        raildata = [Rail(station=float(st[i]), railindex=rail_no,
                         coord=Vector3(float(target[i, 0]), float(target[i, 1]), float(pts[i, 2])))
                    for i in run]
        out.append(Alignment.from_raildata(name, raildata))
    if out:
        total = sum(al.raildata[-1].station - al.raildata[0].station for al in out)
        logging.info(f"복선 상대선: rail_info에 없는 구간에 선로0 {'오른쪽' if side > 0 else '왼쪽'} "
                     f"{distance:g}m 가상 선로 {len(out)}개 생성 (총 {total:.0f}m)")
    return out


def virtual_rail_number(existing):
    """가상 상대선 번호: rail_info에 없는 가장 작은 번호 (보통 1)"""
    used = {r.railindex for al in existing for r in al.raildata[:1]}
    n = 1
    while n in used:
        n += 1
    return n
