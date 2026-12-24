"""OSM 건물 → 지형 위 건물 블록 (단색 벽·지붕)

입력은 OpenStreetMap 파일(.osm.pbf / .osm). 전국 파일을 그대로 써도 되며, 노선 주변 건물만 골라 출력 폴더의
``osm`` 에 캐시합니다 (같은 파일·같은 노선이면 다음 실행부터 바로 읽음).

- 높이: ``height`` → ``building:levels`` × 층고 → 종류별 기본값
- 노반·사면·교량·갱구부·U형 구조물과 겹치는 건물은 만들지 않음 (땅속 터널 위 건물은 만듦)
- 역사 건물·승강장 지붕은 노선에 이미 역 객체가 있는 경우가 많아 기본으로 뺌 (옵션). 켜면 선로 위에 걸친 역사는
  선로 위로 띄우고, 승강장 지붕은 레일면 기준 높이에 기둥과 함께 놓음

메쉬는 세계 좌표(반시계 = 앞면, out/winding.py)로 만듭니다.
"""
import hashlib
import json
import logging
import math
import os
import re
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient

import config
from structure.csv_object import MeshPart
from util.coordinate_utils import convert_coordinates

_CELL_DEG = 0.005          # 노선 주변을 고르는 격자 칸 (도, 약 450~550 m)
_CACHE_VERSION = 1
_KEEP_TAGS = ("building", "height", "min_height", "building:levels", "building:min_level", "layer", "location",
              "railway", "public_transport", "train", "subway")
_SIMPLIFY_M = 0.2
_EDGE_TOL_M = 0.3          # 이보다 얕게 닿는 것은 겹침으로 보지 않음
_EMBED_M = 1.0             # 벽을 가장 낮은 지반 아래로 묻는 깊이
_MIN_ABOVE_M = 2.0         # 비탈에서도 지붕이 가장 높은 지반보다 이만큼은 위
_MAX_HEIGHT_M = 700.0
_MAX_MESH_VERTICES = 30000
# 승강장 지붕·선상 역사
_PLATFORM_NEAR_M = 40.0
_TRACK_CLEAR_M = 2.5       # 선로 중심에서 이 안에 걸치면 선로 위 구조물
_CANOPY_M, _CANOPY_OVER_M = 5.5, 7.5   # 레일면 → 지붕 윗면 (승강장 위 / 선로까지 덮음)
_STATION_CLEAR_M = 7.0     # 레일면 → 선상 역사 바닥
_CANOPY_THICK_M, _POST_M, _POST_STEP_M = 0.4, 0.3, 10.0

# 종류 → (기본 높이 m | None = 옵션 기본값, 벽 색, 지붕 색)
STYLES = {
    "default": (None, (205, 200, 190), (140, 140, 138)),
    "house": (6.0, (214, 196, 170), (150, 95, 80)),
    "residential": (12.0, (196, 150, 125), (120, 125, 118)),
    "apartments": (45.0, (228, 226, 218), (150, 152, 155)),
    "commercial": (12.0, (190, 198, 205), (130, 133, 138)),
    "industrial": (8.0, (178, 190, 198), (92, 120, 148)),
    "public": (13.0, (212, 192, 168), (138, 132, 126)),
    "greenhouse": (3.0, (222, 232, 230), (222, 232, 230)),
    "small": (3.0, (190, 186, 178), (135, 135, 135)),
    "station": (12.0, (200, 208, 214), (120, 130, 142)),
    "roof": (5.0, (170, 174, 178), (150, 160, 170)),
}
_KIND = {
    "house": "house", "detached": "house", "terrace": "house", "farm": "house", "semidetached_house": "house",
    "bungalow": "house", "temple": "house", "pavilion": "house",
    "residential": "residential", "dormitory": "residential", "apartments": "apartments",
    "commercial": "commercial", "retail": "commercial", "office": "commercial", "hotel": "commercial",
    "restaurant": "commercial", "cafe": "commercial", "parking": "commercial", "supermarket": "commercial",
    "industrial": "industrial", "warehouse": "industrial", "factory": "industrial", "hangar": "industrial",
    "cowshed": "industrial", "barn": "industrial", "farm_auxiliary": "industrial", "transportation": "industrial",
    "school": "public", "university": "public", "college": "public", "kindergarten": "public", "hospital": "public",
    "civic": "public", "public": "public", "government": "public", "church": "public", "fire_station": "public",
    "greenhouse": "greenhouse",
    "container": "small", "garage": "small", "garages": "small", "shed": "small", "service": "small",
    "kiosk": "small", "hut": "small", "carport": "roof", "roof": "roof", "train_station": "station",
}
_SKIP = {"no", "bridge", "ruins", "demolished", "collapsed"}
# 층수 정보가 없는 작은 "apartments"(빌라·연립)는 단지 아파트보다 훨씬 낮음
_APARTMENT_AREA_M2 = 300.0


@dataclass(frozen=True)
class BuildingSpec:
    path: str = ""                   # OSM 파일 (.osm.pbf / .osm), 비우면 미생성
    active: bool = True
    distance: float = 300.0          # 본선에서 이 거리 안에 있는 건물만 (m)
    default_height: float = 9.0      # 높이·층수·종류를 모르는 건물 높이 (m)
    level_height: float = 3.0        # 층고 (m)
    stations: bool = False           # 역사 건물
    platform_roofs: bool = False     # 승강장 지붕

    @property
    def enabled(self):
        return self.active and bool(self.path)

    def validate(self):
        if not 0 < self.distance <= config.SEGMENT_BUFFER_M:
            raise ValueError(f"건물 거리는 0보다 크고 {config.SEGMENT_BUFFER_M:g} m 이하여야 합니다.")
        if self.default_height <= 0 or self.level_height <= 0:
            raise ValueError("건물 기본 높이와 층고는 0보다 커야 합니다.")
        return self

    def describe(self):
        if not self.enabled:
            return "건물: 생성 안 함"
        extra = [n for n, on in (("역사", self.stations), ("승강장 지붕", self.platform_roofs)) if on]
        return (f"건물: {os.path.basename(self.path)}, 본선 {self.distance:g} m 이내, 기본 높이 "
                f"{self.default_height:g} m, 층고 {self.level_height:g} m, "
                + (f"{'·'.join(extra)} 포함" if extra else "역사·승강장 지붕 제외"))


# ── OSM 읽기 ─────────────────────────────────────────────────
def _number(text):
    """'12', '12.5 m', '-2,10', '3;5' → 가장 큰 수 (없으면 None)"""
    values = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", text or "")]
    return max(values) if values else None


def _feet(text):
    """높이 태그 → m (OSM 기본 단위 m, 예외로 피트 표기)"""
    if not text:
        return None
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(?:'|ft|feet)\s*(?:(\d+(?:\.\d+)?)\s*(?:\"|in))?\s*", text)
    if m:
        return float(m[1]) * 0.3048 + float(m[2] or 0) * 0.0254
    return _number(text)


def route_cells(route_xy, distance):
    """노선에서 distance 안을 덮는 경위도 격자 칸"""
    line = LineString(route_xy).segmentize(200.0)
    pts = np.asarray(line.coords)[:, :2]
    ring = [(0, 0)] + [(math.cos(a), math.sin(a)) for a in np.arange(8) * math.pi / 4]
    r = distance + 200.0
    probe = np.vstack([pts + r * f * np.array(d) for d in ring for f in (0.5, 1.0)])
    lonlat = np.asarray(convert_coordinates([tuple(p) for p in probe], config.SRC_EPSG, config.DEM_EPSG))
    return {(int(a), int(b)) for a, b in np.floor(lonlat / _CELL_DEG)}


def _read_osm(path, cells):
    """cells 에 걸치는 건물 → [{"tags", "rings": [[바깥, 구멍…]…] 경위도}]"""
    try:
        import osmium
        from osmium.filter import EntityFilter, KeyFilter
    except ImportError as e:
        raise RuntimeError("건물을 만들려면 osmium 패키지가 필요합니다. 명령 창에서 'pip install osmium' 을 "
                           "실행하거나 옵션에서 건물 생성을 끄세요.") from e
    areas = (osmium.FileProcessor(path).with_areas(KeyFilter("building"))
             .with_filter(EntityFilter(osmium.osm.AREA)).with_filter(KeyFilter("building")))
    out = []
    for area in areas:
        polys, hit = [], False
        for outer in area.outer_rings():
            pts = [(n.lon, n.lat) for n in outer if n.location.valid()]
            # 건물은 칸보다 훨씬 작으므로 꼭짓점만 봐도 됨
            if not hit:
                hit = any((math.floor(x / _CELL_DEG), math.floor(y / _CELL_DEG)) in cells for x, y in pts)
                if not hit:
                    continue
            polys.append([pts] + [[(n.lon, n.lat) for n in inner if n.location.valid()]
                                  for inner in area.inner_rings(outer)])
        if hit:
            tags = area.tags
            out.append({"tags": {k: tags[k] for k in _KEEP_TAGS if k in tags}, "rings": polys})
    return out


def load_features(path, cells, cache_dir=None):
    """노선 주변 건물을 읽음. cache_dir 이 있으면 결과를 저장해 두고 다시 씀"""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"건물 OSM 파일이 없습니다: {path}")
    st = os.stat(path)
    key = json.dumps([_CACHE_VERSION, os.path.abspath(path), st.st_size, st.st_mtime_ns, sorted(cells)])
    cache = os.path.join(cache_dir, f"buildings_{hashlib.sha1(key.encode()).hexdigest()[:16]}.json") if cache_dir else None
    if cache and os.path.isfile(cache):
        try:
            with open(cache, encoding="utf-8") as f:
                features = json.load(f)
            logging.info(f"건물: 저장해 둔 노선 주변 건물 {len(features)}동 사용 ({cache})")
            return features
        except ValueError:
            logging.warning("건물 캐시가 손상되어 OSM 파일을 다시 읽습니다.")
    logging.info(f"건물: OSM 파일 읽는 중 ({st.st_size / 1e6:.0f} MB, 큰 파일은 처음 한 번 몇 분 걸릴 수 있음)...")
    features = _read_osm(path, cells)
    logging.info(f"건물: 노선 주변 {len(features)}동 읽음")
    if cache:
        os.makedirs(cache_dir, exist_ok=True)
        with open(cache + ".tmp", "w", encoding="utf-8") as f:
            json.dump(features, f, ensure_ascii=False, separators=(",", ":"))
        os.replace(cache + ".tmp", cache)
    return features


# ── 건물 목록 ────────────────────────────────────────────────
@dataclass
class Building:
    poly: Polygon
    kind: str               # STYLES 이름
    height: float           # 지반 → 지붕 (m)
    bottom: float = 0.0     # 지반 → 바닥 (min_height, 필로티·공중 통로)
    platform: bool = False  # 승강장 지붕 (레일면 기준 높이)
    test: Polygon = field(default=None, repr=False)  # 겹침 검사용으로 조금 줄인 외곽선

    def __post_init__(self):
        small = self.poly.buffer(-_EDGE_TOL_M)
        self.test = self.poly if small.is_empty else small


def _polygons(rings):
    """경위도 고리 묶음들 → EPSG:5186 Polygon 목록 (좌표 변환은 한 번에)"""
    flat = [p for feature in rings for poly in feature for ring in poly for p in ring]
    if not flat:
        return [[] for _ in rings]
    xy = np.asarray(convert_coordinates([tuple(p) for p in flat], config.DEM_EPSG, config.SRC_EPSG))
    out, i = [], 0
    for feature in rings:
        polys = []
        for poly in feature:
            parts = []
            for ring in poly:
                parts.append(xy[i:i + len(ring)])
                i += len(ring)
            if len(parts[0]) < 4:
                continue
            g = Polygon(parts[0], [r for r in parts[1:] if len(r) >= 4]).simplify(_SIMPLIFY_M)
            if not g.is_valid:
                g = g.buffer(0)
            polys += [orient(p) for p in getattr(g, "geoms", [g]) if isinstance(p, Polygon) and p.area >= 4.0]
        out.append(polys)
    return out


def _heights(tags, kind, area, spec):
    default = STYLES[kind][0]
    if kind == "apartments" and area < _APARTMENT_AREA_M2:
        default = STYLES["residential"][0]
    levels, height = _number(tags.get("building:levels")), _feet(tags.get("height"))
    if height is None or not 0 < height <= _MAX_HEIGHT_M:
        ok = levels is not None and 0 < levels * spec.level_height <= _MAX_HEIGHT_M
        height = levels * spec.level_height if ok else (default or spec.default_height)
    bottom = _feet(tags.get("min_height"))
    if bottom is None:
        bottom = (_number(tags.get("building:min_level")) or 0.0) * spec.level_height
    return height, bottom if 0 < bottom < height else 0.0


def _slenderness(poly):
    ring = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)
    a, b = np.linalg.norm(ring[1] - ring[0]), np.linalg.norm(ring[2] - ring[1])
    return max(a, b) / max(min(a, b), 0.1)


class OpenTracks:
    """땅 위(터널·개착 박스 밖) 선로 중심선: 건물과 선로의 겹침, 가까운 레일면 높이"""

    def __init__(self, tracks, structure_list, half_width):
        runs = []
        for t, al in enumerate(tracks):
            rails = [r for r in al.raildata if r]
            number = 0 if t == 0 else (int(rails[0].railindex or 0) if rails else 0)
            closed = [(x[1], x[2]) for key in ("tunnel", "box") for x in structure_list.get(key, ())
                      if len(x) < 4 or not isinstance(x[3], (int, float)) or int(x[3]) in (0, number)]
            run = []
            for r in rails + [None]:
                inside = r is not None and any(s < r.station < e for s, e in closed)
                gap = r is not None and run and r.station - run[-1].station > config.MAX_TRACK_STATION_GAP_M
                if r is None or inside or gap:
                    if len(run) >= 2:
                        runs.append(np.array([(p.coord.x, p.coord.y, p.coord.z) for p in run], dtype=np.float64))
                    run = []
                if r is not None and not inside:
                    run.append(r)
        # 긴 선로는 잘게 나눠야 공간 색인이 효과가 있음
        self.lines = [LineString(run[i:i + 9]) for run in runs for i in range(0, len(run) - 1, 8)]
        self.tree = shapely.STRtree(self.lines)
        # 노반·교량 폭 (잇는 곳의 틈이 없게 둥근 끝)
        self.beds = [line.buffer(half_width) for line in self.lines]

    def near(self, geom, distance):
        """geom 에서 distance 안의 (가장 가까운 거리, 레일면 높이), 없으면 None"""
        ids = self.tree.query(geom, predicate="dwithin", distance=distance) if self.lines else ()
        if not len(ids):
            return None
        d = [geom.distance(self.lines[i]) for i in ids]
        line = self.lines[ids[int(np.argmin(d))]]
        s = line.project(geom.representative_point())
        return min(d), line.interpolate(s).z


class BuildingBuilder:
    def __init__(self, spec, features, route_xy, open_tracks):
        self.spec = spec
        self.open_tracks = open_tracks
        self.buildings = []
        self.counts = {"역사": 0, "승강장 지붕": 0}
        route = LineString(route_xy)
        shapely.prepare(route)
        polys = _polygons([f["rings"] for f in features])
        for f, parts in zip(features, polys):
            tags = f["tags"]
            value = tags.get("building", "yes")
            if value in _SKIP or tags.get("location") == "underground" or (_number(tags.get("layer")) or 0) < 0:
                continue
            for poly in parts:
                if not shapely.dwithin(route, poly, spec.distance):
                    continue
                kind = _KIND.get(value, "default")
                rail_tag = tags.get("railway"), tags.get("public_transport")
                platform = "platform" in rail_tag or (
                    value in ("roof", "transportation") and "building:levels" not in tags and self._is_platform(poly))
                if platform:
                    kind = "roof"
                    self.counts["승강장 지붕"] += 1
                    if not spec.platform_roofs:
                        continue
                elif kind == "station" or rail_tag[0] in ("station", "halt"):
                    kind = "station"
                    self.counts["역사"] += 1
                    if not spec.stations:
                        continue
                height, bottom = _heights(tags, kind, poly.area, spec)
                self.buildings.append(Building(poly, kind, height, bottom, platform))

    def _is_platform(self, poly):
        """선로 옆의 가늘고 긴 지붕, 또는 선로에 바로 붙은 지붕"""
        near = self.open_tracks.near(poly, _PLATFORM_NEAR_M)
        return near is not None and (near[0] < 5.0 or _slenderness(poly) >= 3.0)

    def describe(self):
        skipped = [f"{k} {n}동" for k, on in (("역사", self.spec.stations), ("승강장 지붕", self.spec.platform_roofs))
                   for n in [self.counts[k]] if n and not on]
        return f"건물: 대상 {len(self.buildings)}동" + (f" (제외: {', '.join(skipped)})" if skipped else "")

    def assign_segments(self, boxes, centers):
        """건물을 중심점을 포함하는 세그먼트 중 중심이 가장 가까운 곳에 배정 (어디에도 없으면 뺌)"""
        boxes = np.asarray(boxes, dtype=np.float64)
        centers = np.asarray(centers, dtype=np.float64)[:, :2]
        owners = {}
        for b in self.buildings:
            p = b.poly.representative_point()
            inside = np.flatnonzero((boxes[:, 0] <= p.x) & (p.x <= boxes[:, 2]) &
                                    (boxes[:, 1] <= p.y) & (p.y <= boxes[:, 3]))
            if len(inside):
                best = inside[np.argmin(np.hypot(centers[inside, 0] - p.x, centers[inside, 1] - p.y))]
                owners.setdefault(int(best) + 1, []).append(b)
        return owners

    def build(self, buildings, ground_fn, blockers=()):
        """건물 → (MeshPart 목록 [(이름, 부재)], 만든 수, 겹쳐서 뺀 수). blockers = 사면·갱구부 등 평면 폴리곤"""
        tracks = self.open_tracks
        block = shapely.STRtree(list(blockers) + tracks.beds)
        kept, skipped = [], 0
        for b in buildings:
            near = tracks.near(b.poly, _PLATFORM_NEAR_M) if b.platform or b.kind == "station" else None
            if near is not None and (b.platform or tracks.near(b.test, _TRACK_CLEAR_M) is not None):
                kept.append((b, near[1]))         # 레일면 기준
            elif b.kind != "station" and len(block.query(b.test, predicate="intersects")):
                skipped += 1
            else:
                kept.append((b, None))
        mesh = _MeshSet()
        # 지반고는 건물 외곽 점을 모아 한 번에
        rings = [np.asarray(b.poly.exterior.segmentize(15.0).coords)[:, :2] for b, _ in kept]
        z = np.asarray(ground_fn(np.vstack(rings)), dtype=np.float64) if rings else np.empty(0)
        made, i = 0, 0
        for (b, rail), ring in zip(kept, rings):
            g = z[i:i + len(ring)]
            i += len(ring)
            g = g[np.isfinite(g)]
            if rail is None and not len(g):
                continue
            made += 1
            if rail is not None:
                self._over_tracks(mesh, b, rail, float(np.median(g)) if len(g) else rail)
                continue
            base, low = float(np.median(g)), float(g.min())
            top = max(base + b.height, float(g.max()) + _MIN_ABOVE_M)
            if b.kind == "roof":
                self._canopy(mesh, b, top, low - _EMBED_M)
            elif b.bottom:
                mesh.prism(b.kind, b.poly, min(base + b.bottom, top - 0.5), top, floor=True)
            else:
                mesh.prism(b.kind, b.poly, low - _EMBED_M, top)
        return mesh.parts(), made, skipped

    def _over_tracks(self, mesh, b, rail, ground):
        if b.platform:
            over = self.open_tracks.near(b.test, _TRACK_CLEAR_M) is not None
            top = rail + (_CANOPY_OVER_M if over else _CANOPY_M)
            self._canopy(mesh, b, top, rail - config.RAIL_TO_FORMATION_M)
        else:
            bottom = rail + _STATION_CLEAR_M
            mesh.prism(b.kind, b.poly, bottom, max(ground + b.height, bottom + 4.0), floor=True)

    def _canopy(self, mesh, b, top, foot):
        """지붕판 + 기둥 (선로 위에는 기둥을 세우지 않음)"""
        mesh.prism("roof", b.poly, top - _CANOPY_THICK_M, top, floor=True)
        for x, y, u in _posts(b.poly):
            sq = [(x + a * u[0] - c * u[1], y + a * u[1] + c * u[0])
                  for a, c in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))]
            post = Polygon([(x + (px - x) * _POST_M, y + (py - y) * _POST_M) for px, py in sq])
            if self.open_tracks.near(post, _TRACK_CLEAR_M) is None:
                mesh.prism("roof", orient(post), foot, top - _CANOPY_THICK_M, cap=False)


def _posts(poly):
    """지붕 기둥 자리 (x, y, 긴 쪽 방향): 폭 8 m 미만은 가운데 한 줄, 넓으면 두 줄"""
    ring = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)[:, :2]
    a, b = ring[1] - ring[0], ring[2] - ring[1]
    if np.linalg.norm(a) < np.linalg.norm(b):
        ring, a, b = ring[1:], b, -a
    length, width = np.linalg.norm(a), np.linalg.norm(b)
    u, v = a / length, b / max(width, 1e-6)
    n = max(int(round(length / _POST_STEP_M)), 2)
    inner = poly.buffer(-_POST_M)
    out = []
    for s in (np.arange(n) + 0.5) * length / n:
        for w in ((0.5,) if width < 8.0 else (0.2, 0.8)):
            p = ring[0] + u * s + v * w * width
            if inner.contains(shapely.Point(p)):
                out.append((float(p[0]), float(p[1]), u))
    return out


class _MeshSet:
    """종류·면(벽/지붕)별로 모은 삼각형 메쉬"""

    def __init__(self):
        self.groups = {}

    def _add(self, key, verts, faces):
        groups = self.groups.setdefault(key, [])
        if not groups or groups[-1][2] + len(verts) > _MAX_MESH_VERTICES:
            groups.append([[], [], 0])
        g = groups[-1]
        g[0].append(verts)
        g[1].append(np.asarray(faces, dtype=np.int64) + g[2])
        g[2] += len(verts)

    def prism(self, kind, poly, bottom, top, floor=False, cap=True):
        for ring in (poly.exterior, *poly.interiors):
            xy = np.asarray(ring.coords)[:-1, :2]
            n = len(xy)
            i = np.arange(n)
            j = (i + 1) % n
            verts = np.vstack([np.column_stack([xy, np.full(n, bottom)]), np.column_stack([xy, np.full(n, top)])])
            # 바깥 고리는 반시계, 구멍은 시계 → 둘 다 바깥(빈 쪽)이 앞면
            self._add((kind, "wall"), verts, np.vstack([np.column_stack([i, j, j + n]),
                                                        np.column_stack([i, j + n, i + n])]))
        if not cap:
            return
        index, faces = {}, []
        for tri in shapely.constrained_delaunay_triangles(poly).geoms:
            faces.append([index.setdefault(c[:2], len(index)) for c in orient(tri).exterior.coords[:3]])
        xy = np.array(list(index), dtype=np.float64)
        faces = np.array(faces)
        self._add((kind, "roof"), np.column_stack([xy, np.full(len(xy), top)]), faces)
        if floor:
            self._add((kind, "wall"), np.column_stack([xy, np.full(len(xy), bottom)]), faces[:, ::-1])

    def parts(self):
        out = []
        for (kind, face), groups in sorted(self.groups.items()):
            color = STYLES[kind][1 if face == "wall" else 2] + (255,)
            for k, (verts, faces, _) in enumerate(groups, start=1):
                f = np.vstack(faces)
                out.append((f"Building {kind} {face} {k}",
                            MeshPart(np.vstack(verts), f, np.zeros(len(f), dtype=bool), None, color, None)))
        return out


def create_building_builder(spec, main_al, tracks, structure_list, track_width):
    """건물 옵션이 켜져 있으면 노선 주변 건물을 읽어 BuildingBuilder 반환, 아니면 None"""
    if spec is None or not spec.enabled:
        return None
    route = [(r.coord.x, r.coord.y) for r in main_al.raildata if r]
    features = load_features(spec.path, route_cells(route, spec.distance), os.path.join(config.OUTPUT_ROOT, "osm"))
    builder = BuildingBuilder(spec, features, route, OpenTracks(tracks, structure_list, track_width / 2))
    logging.info(builder.describe())
    if not builder.buildings:
        logging.warning("건물: 노선 주변에 만들 건물이 없습니다. OSM 파일의 지역과 좌표 기준점을 확인하세요.")
    return builder


def mesh_footprints(meshes):
    """사면·노반 메쉬 → 평면 삼각형 폴리곤 (겹침 검사용)"""
    out = []
    for m in meshes:
        pts = np.asarray(m.points, dtype=np.float64)[:, :2]
        for c in m.cells:
            if c.type == "triangle" and len(c.data):
                tri = pts[np.asarray(c.data)]
                a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
                tri = tri[np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 0.02]
                out += list(shapely.polygons(tri)) if len(tri) else []
    return out
