"""교량 생성: OpenBVE 표준 교량 CSV 객체를 선형에 배치

템플릿 (OpenBVE 에서 블록마다 쓰던 교량 CSV 객체, BVE 좌표 x=오른쪽 y=위 z=진행)
- 원점 = 궤도 중심 레일면, 상판은 z = 0 ~ L0(기본 25 m) 한 블록
- 교각·받침은 블록 끝 이음부(z = L0)에 걸쳐 있는 부재
  → 면으로 이어진 덩어리(연결 요소) 중 z 가 0 ~ L0 를 벗어나는 덩어리를 하부구조(교각)로 분리
- 교각 기둥 바닥 = 하부구조에서 가장 낮은 정점들 → 지반고까지 늘림

배치
- 경간: 교량 길이를 표준 경간 길이에 가장 가까운 정수 개로 나눈 등간격
- 상판: 경간마다 템플릿 상판을 진행 방향으로 (경간 / L0) 만큼 늘리고 선형을 따라 휘어 배치
- 교각: 경간 이음부(교대 제외)마다 접선 방향으로 그대로 배치, 기둥 바닥만 지반 아래까지 연장
- 교대: 코드에서 생성 (받침부 + 흉벽 + 날개벽). 날개벽은 노반 끝에 맞춰 뒤쪽 성토부로 이어짐
- 교량 아래 지형은 깎지 않음 (코리더 교량 구간에는 사면이 없음)

트랙 좌표 z 는 레일면 표고입니다. 세그먼트 객체는 레일면 아래 config.RAIL_TO_FORMATION_M 만큼
내려 배치되므로(freeobj Y), 템플릿 정점의 높이에 그 값을 더해 맞춥니다.
"""
import logging
import math
import os
from dataclasses import dataclass

import numpy as np

import config
from structure.csv_object import MeshPart, load_csv_object

_ABUTMENT_COLOR = (170, 170, 165, 255)


@dataclass(frozen=True)
class BridgeSpec:
    """교량 생성 설정 (template_path 가 비어 있으면 교량을 만들지 않음)"""
    template_path: str = ""
    span: float = config.BRIDGE_DEFAULT_SPAN_M   # 표준 경간 길이 (m)
    block_length: float = 25.0                    # 템플릿 상판 블록 길이 L0 (m)
    abutment: bool = True

    @property
    def enabled(self):
        return bool(self.template_path)

    def validate(self):
        for name in ("span", "block_length"):
            v = getattr(self, name)
            if not math.isfinite(v) or v <= 0:
                raise ValueError(f"교량 {name} 값이 올바르지 않습니다: {v}")
        if self.enabled and not os.path.isfile(self.template_path):
            raise ValueError(f"교량 템플릿 파일이 없습니다: {self.template_path}")
        return self

    def describe(self):
        if not self.enabled:
            return "교량 생성 안 함"
        return (f"교량 템플릿 {os.path.basename(self.template_path)}, 표준 경간 {self.span:g} m"
                f"{', 교대 생성' if self.abutment else ''}")


# ── 템플릿 ───────────────────────────────────────────────────
def _components(vertices, faces):
    """면으로 이어진 정점 덩어리 번호 (union-find)

    스케치업 내보내기 CSV 는 면마다 정점을 따로 두므로, 같은 위치(1 mm)의 정점도 하나로 이어 봅니다.
    """
    n_vertices = len(vertices)
    parent = np.arange(n_vertices)
    _, same = np.unique(np.round(vertices, 3), axis=0, return_inverse=True)
    first = {}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, key in enumerate(same.ravel()):
        j = first.setdefault(int(key), i)
        if j != i:
            parent[find(i)] = find(j)
    for a, b, c in faces:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[find(rc)] = ra
    return np.array([find(i) for i in range(n_vertices)])


def _subset(part, vmask):
    """정점 마스크에 속한 면만 남긴 부분 메쉬 (재색인)"""
    fmask = vmask[part.faces].all(axis=1)
    if not fmask.any():
        return None
    used = np.zeros(len(part.vertices), dtype=bool)
    used[part.faces[fmask].ravel()] = True
    remap = -np.ones(len(part.vertices), dtype=np.int64)
    remap[used] = np.arange(used.sum())
    return MeshPart(part.vertices[used], remap[part.faces[fmask]], part.face2[fmask],
                    None if part.uv is None else part.uv[used], part.color, part.texture)


class BridgeTemplate:
    """상판(deck) 부재와 하부구조(교각) 부재로 나눈 교량 템플릿"""

    def __init__(self, parts, block_length=25.0, source_dir=""):
        self.block_length = float(block_length)
        self.source_dir = source_dir
        tol = 0.01
        self.deck, self.pier = [], []
        for part in parts:
            comp = _components(part.vertices, part.faces)
            z = part.vertices[:, 2]
            sub = np.zeros(len(part.vertices), dtype=bool)
            for c in np.unique(comp):
                m = comp == c
                if z[m].max() > self.block_length + tol or z[m].min() < -tol:
                    sub[m] = True
            for target, mask in ((self.deck, ~sub), (self.pier, sub)):
                piece = _subset(part, mask)
                if piece is not None:
                    target.append(piece)
        if not self.deck:
            raise ValueError("교량 템플릿에서 상판 부재(z = 0 ~ 블록 길이)를 찾지 못했습니다.")

        deck_v = np.vstack([p.vertices for p in self.deck])
        self.deck_half_width = float(np.abs(deck_v[:, 0]).max())
        self.deck_bottom = float(deck_v[:, 1].min())
        self.pier_foot_y = self.pier_top_limit = None
        if self.pier:
            ys = np.unique(np.round(np.concatenate([p.vertices[:, 1] for p in self.pier]), 3))
            self.pier_foot_y = float(ys[0])
            # 기둥 바닥을 올릴 수 있는 한계 = 바로 위 꺾은점(코핑 하단 등) 조금 아래
            self.pier_top_limit = float(ys[1] - 0.1) if len(ys) > 1 else float(ys[0])

    @classmethod
    def load(cls, path, block_length=25.0):
        parts = load_csv_object(path)
        if not parts:
            raise ValueError(f"교량 템플릿에 메쉬가 없습니다: {path}")
        return cls(parts, block_length, os.path.dirname(os.path.abspath(path)))

    def texture_files(self):
        """템플릿이 참조하는 텍스처 파일의 절대 경로 목록"""
        names = {p.texture for p in self.deck + self.pier if p.texture}
        return sorted(os.path.join(self.source_dir, n) for n in names)


# ── 선형 ─────────────────────────────────────────────────────
class TrackPath:
    """BVE 측점 → 3D 위치 / 수평 접선 (25 m 점 사이 직선 보간, 접선은 꺾은점에서 평균해 연속)"""

    def __init__(self, stations, coords):
        stations = np.asarray(stations, dtype=np.float64)
        coords = np.asarray(coords, dtype=np.float64)
        order = np.argsort(stations)
        stations, coords = stations[order], coords[order]
        keep = np.r_[True, np.diff(stations) > 1e-9]
        self.s, self.p = stations[keep], coords[keep]
        if len(self.s) < 2:
            raise ValueError("교량 배치용 선형 점이 부족합니다.")
        d = np.diff(self.p[:, :2], axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        t = np.vstack([d[:1], d[:-1] + d[1:], d[-1:]])
        self.t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
        self.d = d

    def frames(self, stations):
        """(위치 (n,3), 수평 접선 (n,2))"""
        s = np.atleast_1d(np.asarray(stations, dtype=np.float64))
        i = np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.s) - 2)
        s0, s1 = self.s[i], self.s[i + 1]
        u = (s - s0) / (s1 - s0)
        # 범위 밖은 끝 구간을 직선으로 연장 (위치), 접선은 끝 값 유지
        p = self.p[i] + (self.p[i + 1] - self.p[i]) * u[:, None]
        uc = np.clip(u, 0.0, 1.0)
        t = self.t[i] * (1 - uc)[:, None] + self.t[i + 1] * uc[:, None]
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
        return p, t


def _place(local, origin, tangent, height):
    """BVE 국소좌표 (x 오른쪽, y 위, z 진행) → 세계좌표. origin/tangent 는 정점별 또는 1개"""
    tangent = np.broadcast_to(tangent, (len(local), 2))
    origin = np.broadcast_to(origin, (len(local), 3))
    right = np.column_stack([tangent[:, 1], -tangent[:, 0]])
    out = origin.copy()
    out[:, :2] += right * local[:, :1] + tangent * local[:, 2:3]
    out[:, 2] += local[:, 1] + height
    return out


# ── 배치 단위 ────────────────────────────────────────────────
@dataclass(frozen=True)
class BridgePiece:
    bridge: str
    kind: str        # "deck" | "pier" | "abutment"
    station: float   # 소유 세그먼트 판정 기준 측점
    start: float = 0.0
    end: float = 0.0
    direction: int = 1  # 교대: +1 = 시점(교량이 앞쪽), -1 = 종점


def layout_bridge(name, start, end, span, abutment=True):
    """교량 1개를 경간/교각/교대 배치 단위로 나눔"""
    length = end - start
    if length <= 0.5:
        return []
    n = max(1, int(round(length / span)))
    a = length / n
    joints = [start + k * a for k in range(n + 1)]
    pieces = [BridgePiece(name, "deck", (s + e) / 2, s, e) for s, e in zip(joints[:-1], joints[1:])]
    pieces += [BridgePiece(name, "pier", s, s, s) for s in joints[1:-1]]
    if abutment:
        pieces += [BridgePiece(name, "abutment", start, start, start, 1),
                   BridgePiece(name, "abutment", end, end, end, -1)]
    return pieces


_END_KEEP_M = 2.0  # 상판 양 끝(받침·단부 가로보)은 늘리지 않고 그대로 둘 길이


def _stretch(z, block, span):
    """템플릿 진행 좌표 0~block 을 0~span 으로: 양 끝 _END_KEEP_M 는 그대로, 가운데만 늘림"""
    k = _END_KEEP_M
    if span <= 2 * k + 1.0 or block <= 2 * k:
        return z * (span / block)
    mid = k + (z - k) * (span - 2 * k) / (block - 2 * k)
    return np.where(z < k, z, np.where(z > block - k, span - (block - z), mid))


def _box(x0, x1, y0, y1, z0, z1):
    v = np.array([[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)], dtype=np.float64)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    f = [(q[0], q[1], q[2]) for q in quads] + [(q[0], q[2], q[3]) for q in quads]
    return v, np.array(f, dtype=np.int64)


class BridgeBuilder:
    """교량 목록 → 배치 단위 → 세계좌표 메쉬"""

    def __init__(self, template, spec, path, structure_list, ground_fn=None, formation_half_width=None):
        self.template = template
        self.spec = spec
        self.path = path
        self.ground_fn = ground_fn
        self.half_width = max(template.deck_half_width, formation_half_width or 0.0)
        self.height = config.RAIL_TO_FORMATION_M
        lo, hi = path.s[0], path.s[-1]
        self.pieces = []
        for name, s, e in structure_list.get("bridge", []):
            s, e = max(float(s), lo), min(float(e), hi)
            self.pieces += layout_bridge(name, s, e, spec.span, spec.abutment)

    def abutment_xy(self):
        stations = [p.station for p in self.pieces if p.kind == "abutment"]
        if not stations:
            return np.zeros((0, 2))
        return self.path.frames(stations)[0][:, :2]

    # 세그먼트 소유: 조각 위치를 포함하는 세그먼트 중 중심이 가장 가까운 곳 하나
    def assign_segments(self, boxes, centers):
        if not self.pieces:
            return {}
        pts, _ = self.path.frames([p.station for p in self.pieces])
        boxes = np.asarray(boxes, dtype=np.float64)
        centers = np.asarray(centers, dtype=np.float64)[:, :2]
        owners = {}
        for piece, (x, y, _z) in zip(self.pieces, pts):
            inside = ((boxes[:, 0] <= x) & (x <= boxes[:, 2]) & (boxes[:, 1] <= y) & (y <= boxes[:, 3]))
            cand = np.flatnonzero(inside) if inside.any() else np.arange(len(boxes))
            best = cand[np.argmin(np.hypot(centers[cand, 0] - x, centers[cand, 1] - y))]
            owners.setdefault(int(best) + 1, []).append(piece)
        return owners

    def _ground(self, xy):
        if self.ground_fn is None:
            return np.full(len(xy), np.nan)
        z = np.asarray(self.ground_fn(np.asarray(xy, dtype=np.float64)), dtype=np.float64)
        return z

    def _deck(self, piece):
        t = self.template
        out = []
        for part in t.deck:
            v = part.vertices
            origin, tangent = self.path.frames(piece.start + _stretch(v[:, 2], t.block_length,
                                                                      piece.end - piece.start))
            local = v.copy()
            local[:, 2] = 0.0
            out.append(part.copy_with(_place(local, origin, tangent, self.height)))
        return out

    def _bearings(self, piece):
        """시점 교대 위 받침: 템플릿 교각 부재 중 상판 바닥보다 높은 부재(받침)만 이음부에 배치"""
        t = self.template
        origin, tangent = self.path.frames([piece.station])
        out = []
        for part in t.pier:
            if part.vertices[:, 1].min() >= t.deck_bottom - 0.01:
                local = part.vertices.copy()
                local[:, 2] -= t.block_length
                out.append(part.copy_with(_place(local, origin[0], tangent[0], self.height)))
        return out

    def _pier(self, piece):
        t = self.template
        if not t.pier:
            return []
        origin, tangent = self.path.frames([piece.station])
        foot_xy = []
        for part in t.pier:
            local = part.vertices.copy()
            local[:, 2] -= t.block_length
            foot = np.abs(local[:, 1] - t.pier_foot_y) < 0.01
            foot_xy.append(_place(local[foot], origin[0], tangent[0], self.height)[:, :2])
        g = self._ground(np.vstack(foot_xy + [origin[:, :2]]))
        g = g[np.isfinite(g)]
        foot_y = None
        if len(g):
            foot_y = min(float(g.min()) - config.BRIDGE_FOOTING_EMBED_M - origin[0, 2] - self.height,
                         t.pier_top_limit)
        out = []
        for part in t.pier:
            local = part.vertices.copy()
            local[:, 2] -= t.block_length
            if foot_y is not None:
                local[np.abs(local[:, 1] - t.pier_foot_y) < 0.01, 1] = foot_y
            out.append(part.copy_with(_place(local, origin[0], tangent[0], self.height)))
        return out

    def _abutment(self, piece):
        """받침부(교량 쪽) + 흉벽(노반 높이) + 양쪽 날개벽(성토부로 3 m)"""
        t = self.template
        origin, tangent = self.path.frames([piece.station])
        tangent = tangent[0] * piece.direction
        w = self.half_width
        seat = t.deck_bottom
        top = -self.height  # 노반면
        g = self._ground(np.vstack([origin[:, :2], _place(
            np.array([[-w, 0, -4.5], [w, 0, -4.5], [-w, 0, 1.0], [w, 0, 1.0]]),
            origin[0], tangent, self.height)[:, :2]]))
        g = g[np.isfinite(g)]
        bottom = seat - 1.0
        if len(g):
            bottom = min(float(g.min()) - config.BRIDGE_FOOTING_EMBED_M - origin[0, 2] - self.height, bottom)
        boxes = [_box(-w, w, bottom, seat, -0.5, 1.0),           # 받침부
                 _box(-w, w, bottom, top, -1.5, -0.5),           # 흉벽
                 _box(-w, -w + 0.5, bottom, top, -4.5, -1.5),    # 날개벽 좌
                 _box(w - 0.5, w, bottom, top, -4.5, -1.5)]      # 날개벽 우
        verts, faces, off = [], [], 0
        for v, f in boxes:
            verts.append(v)
            faces.append(f + off)
            off += len(v)
        local = np.vstack(verts)
        faces = np.vstack(faces)
        world = _place(local, origin[0], tangent, self.height)
        body = MeshPart(world, faces, np.ones(len(faces), dtype=bool), None, _ABUTMENT_COLOR, None)
        return [body] + (self._bearings(piece) if piece.direction > 0 else [])

    def build(self, pieces):
        """배치 단위 목록 → 재질별로 합친 세계좌표 MeshPart 목록"""
        groups = {}
        for piece in pieces:
            parts = {"deck": self._deck, "pier": self._pier, "abutment": self._abutment}[piece.kind](piece)
            for part in parts:
                key = (piece.kind, part.texture, part.color, part.uv is not None)
                groups.setdefault(key, []).append(part)
        merged = []
        for (kind, texture, color, has_uv), parts in groups.items():
            off, faces = 0, []
            for p in parts:
                faces.append(p.faces + off)
                off += len(p.vertices)
            merged.append((kind, MeshPart(
                np.vstack([p.vertices for p in parts]), np.vstack(faces),
                np.concatenate([p.face2 for p in parts]),
                np.vstack([p.uv for p in parts]) if has_uv else None, color, texture)))
        return merged


def create_bridge_builder(spec, alignment, structure_list, ground_fn=None, formation_half_width=None):
    """설정과 본선 선형으로 BridgeBuilder 생성 (교량 생성이 꺼져 있거나 교량이 없으면 None)"""
    if spec is None or not spec.enabled or not structure_list.get("bridge"):
        return None
    spec.validate()
    template = BridgeTemplate.load(spec.template_path, spec.block_length)
    rails = [r for r in alignment.raildata if r]
    path = TrackPath([r.station for r in rails], [(r.coord.x, r.coord.y, r.coord.z) for r in rails])
    builder = BridgeBuilder(template, spec, path, structure_list, ground_fn, formation_half_width)
    n_deck = sum(p.kind == "deck" for p in builder.pieces)
    n_pier = sum(p.kind == "pier" for p in builder.pieces)
    logging.info(f"교량: {len(structure_list['bridge'])}개, 경간 {n_deck}개, 교각 {n_pier}개 "
                 f"(템플릿 상판 {len(template.deck)}개 / 교각 {len(template.pier)}개 메쉬)")
    return builder


def _slope_sections(mesh):
    """사면 격자 메쉬 → 측점별 단면 점열 (노반 끝 → 사면 끝), (n, k, 3)"""
    pts = np.asarray(mesh.points, dtype=np.float64)
    col = np.asarray(mesh.point_data["slope_col"])
    k = int(col.max()) + 1
    return pts.reshape(k, -1, 3).transpose(1, 0, 2)


def embankment_end_caps(slope_lefts, slope_rights, abutment_xy, tol=5.0):
    """교대에 닿는 성토 사면 끝의 단면을 막는 면 (지형이 사면 끝까지 잘려 생기는 구멍 방지)

    사면 쌍의 첫/끝 측점 단면 중, 노반 끝 중앙이 교대 위치에서 tol(m) 안이고
    양쪽 모두 성토(사면 끝이 노반 끝보다 낮음)인 단면만 막습니다.
    반환: [(vertices (m,3), faces (t,3))]
    """
    abutment_xy = np.asarray(abutment_xy, dtype=np.float64).reshape(-1, 2)
    caps = []
    if not len(abutment_xy):
        return caps
    for left, right in zip(slope_lefts, slope_rights):
        if len(left.points) == 0 or len(right.points) == 0:
            continue
        try:
            sl, sr = _slope_sections(left), _slope_sections(right)
        except (KeyError, ValueError):
            continue
        if len(sl) != len(sr):
            continue
        for j in (0, len(sl) - 1):
            cl, cr = sl[j], sr[j]
            mid = (cl[0, :2] + cr[0, :2]) / 2
            if np.min(np.hypot(*(abutment_xy - mid).T)) > tol:
                continue
            if not (cl[-1, 2] < cl[0, 2] - 0.1 and cr[-1, 2] < cr[0, 2] - 0.1):
                continue
            ring = [p for p in cl[::-1]] + [p for p in cr]
            dedup = [ring[0]]
            for p in ring[1:]:
                if np.linalg.norm(p - dedup[-1]) > 1e-6:
                    dedup.append(p)
            if len(dedup) < 3:
                continue
            base = (dedup[0] + dedup[-1]) / 2   # 양쪽 사면 끝 사이 지반선 중앙 → 부채꼴
            verts = np.vstack([base] + dedup)
            faces = np.array([(0, i, i + 1) for i in range(1, len(dedup))], dtype=np.int64)
            caps.append((verts, faces))
    return caps
