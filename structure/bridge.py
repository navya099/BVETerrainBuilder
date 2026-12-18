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
- 교대: 코드에서 생성 (받침부 + 흉벽 + 날개벽). 날개벽은 노반 끝에 맞춰 원추형 사면 꼭대기 선까지
- 본선 토공은 교대 뒤 setback 지점에서 끝나고, 그 앞은 원추형 사면(corridor/abutment_cone.py)이 감쌈
- 교량 아래 지형은 원추형 사면 범위만 깎음

고속철도 복선 교량 (BridgeSpec.kind = "hsr", assets/bridge/hsr)
- 복선교: 원점 = 왼쪽 선로, 오른쪽 선로 +4.8 m. 상·하선 간격이 다르면 x > 2.4 m 부분을 (간격 - 4.8) 만큼 옮겨 넓힘
  (본선이 오른쪽 선로면 좌우 반전해서 씀)
- 단선교 L / R: 상·하선이 벌어져 두 단선교가 겹치지 않는 곳(간격 >= L 오른쪽 폭 + R 왼쪽 폭)부터
  왼쪽 선로에 L, 오른쪽 선로에 R
- 교대는 묶인 노반(복선) 전체 폭으로 만듦

일반철도 복선 교량 (BridgeSpec.kind = "gen")
- 복선교 psc_girder_double.csv: 원점 = 왼쪽 선로, 오른쪽 선로 +4.3 m (넓힘·반전은 고속철도와 같음)
- 단선교 L = 기본 단선 템플릿(psc_girder_single.csv), R = 그 좌우 반전

트랙 좌표 z 는 레일면 표고입니다. 세그먼트 객체는 레일면 아래 config.RAIL_TO_FORMATION_M 만큼
내려 배치되므로(freeobj Y), 템플릿 정점의 높이에 그 값을 더해 맞춥니다.
"""
import logging
import math
import os
from dataclasses import dataclass, replace

import numpy as np

import config
from structure.csv_object import MeshPart, load_csv_object

_ABUTMENT_COLOR = (170, 170, 165, 255)
_WALL_BELOW_TRACK_M = 0.05  # 흉벽·날개벽 윗면을 트랙 면 가장 낮은 곳보다 낮출 거리


@dataclass(frozen=True)
class BridgeSpec:
    """교량 생성 설정 (template_path 가 비어 있으면 교량을 만들지 않음)"""
    template_path: str = ""
    span: float = config.BRIDGE_DEFAULT_SPAN_M   # 표준 경간 길이 (m)
    block_length: float = 25.0                    # 템플릿 상판 블록 길이 L0 (m)
    abutment: bool = True
    kind: str = "single"  # "single": template_path 하나 / "hsr"·"gen": 복선 (내장 복선교 + 단선교 L·R)

    KINDS = {"single": "단선 템플릿", "hsr": "고속철도 복선", "gen": "일반철도 복선"}

    @property
    def enabled(self):
        return self.is_double or bool(self.template_path)

    @property
    def is_double(self):
        """내장 복선 세트(복선교 + 단선교 L·R)를 쓰는 형식인지"""
        return self.kind in ("hsr", "gen")

    @property
    def track_spacing(self):
        """복선교 템플릿의 선로 간격 (m)"""
        return config.GEN_BRIDGE_SPACING_M if self.kind == "gen" else config.HSR_BRIDGE_SPACING_M

    @property
    def variant_paths(self):
        """복선 세트 템플릿 경로 {double, left, right}. right 가 None 이면 left 의 좌우 반전"""
        if self.kind == "gen":
            return {"double": config.GEN_BRIDGE_DOUBLE_TEMPLATE, "left": config.DEFAULT_BRIDGE_TEMPLATE,
                    "right": None}
        d = config.HSR_BRIDGE_DIR
        return {"double": os.path.join(d, "hsr_double.csv"), "left": os.path.join(d, "hsr_single_left.csv"),
                "right": os.path.join(d, "hsr_single_right.csv")}

    def load_variants(self):
        """복선 세트 템플릿 {double, left, right} 로드"""
        out = {k: BridgeTemplate.load(v, self.block_length) for k, v in self.variant_paths.items() if v}
        if "right" not in out:
            out["right"] = out["left"].mirrored()
        return out

    def validate(self):
        for name in ("span", "block_length"):
            v = getattr(self, name)
            if not math.isfinite(v) or v <= 0:
                raise ValueError(f"교량 {name} 값이 올바르지 않습니다: {v}")
        if self.kind not in self.KINDS:
            raise ValueError(f"교량 형식이 올바르지 않습니다: {self.kind}")
        paths = [v for v in self.variant_paths.values() if v] if self.is_double else (
            [self.template_path] if self.template_path else [])
        for path in paths:
            if not os.path.isfile(path):
                raise ValueError(f"교량 템플릿 파일이 없습니다: {path}")
        return self

    def describe(self):
        if not self.enabled:
            return "교량 생성 안 함"
        name = (f"{self.KINDS[self.kind]} (복선교 {self.track_spacing:g} m / 단선교 L·R)" if self.is_double
                else os.path.basename(self.template_path))
        return (f"교량 템플릿 {name}, 표준 경간 {self.span:g} m"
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

    def __init__(self, parts, block_length=25.0, source_dir="", name=""):
        self.block_length = float(block_length)
        self.source_dir = source_dir
        self.name = name
        tol = 0.01
        self.deck, self.pier = [], []
        for part in parts:
            comp = _components(part.vertices, part.faces)
            z, y = part.vertices[:, 2], part.vertices[:, 1]
            sub = np.zeros(len(part.vertices), dtype=bool)
            for c in np.unique(comp):
                m = comp == c
                # 블록 끝(이음부)에 걸치고 전체가 레일면 아래에 있는 덩어리 = 교각·받침
                # (블록 경계에 걸친 난간 기둥 등 레일면 위 부재는 상판으로 둠)
                if (z[m].max() > self.block_length + tol or z[m].min() < -tol) and y[m].max() < -0.5:
                    sub[m] = True
            for target, mask in ((self.deck, ~sub), (self.pier, sub)):
                piece = _subset(part, mask)
                if piece is not None:
                    target.append(piece)
        if not self.deck:
            raise ValueError("교량 템플릿에서 상판 부재(z = 0 ~ 블록 길이)를 찾지 못했습니다.")

        self.concrete_texture, self.concrete_uv_per_m = self._concrete()
        deck_v = np.vstack([p.vertices for p in self.deck])
        self.deck_left = float(max(0.0, -deck_v[:, 0].min()))   # 원점에서 상판 왼쪽 끝까지
        self.deck_right = float(max(0.0, deck_v[:, 0].max()))   # 원점에서 상판 오른쪽 끝까지
        self.deck_half_width = max(self.deck_left, self.deck_right)
        self.deck_bottom = float(deck_v[:, 1].min())
        self.pier_foot_y = self.pier_top_limit = None
        if self.pier:
            ys = np.unique(np.round(np.concatenate([p.vertices[:, 1] for p in self.pier]), 3))
            self.pier_foot_y = float(ys[0])
            # 기둥 바닥을 올릴 수 있는 한계 = 바로 위 꺾은점(코핑 하단 등) 조금 아래
            self.pier_top_limit = float(ys[1] - 0.1) if len(ys) > 1 else float(ys[0])

    def _concrete(self):
        """교대에 입힐 텍스처: 면이 가장 많은 텍스처 부재의 텍스처와 그 축척(UV / m)"""
        textured = [p for p in self.deck + self.pier if p.texture and p.uv is not None and len(p.faces)]
        if not textured:
            return None, 1.0
        part = max(textured, key=lambda p: len(p.faces))
        e = np.concatenate([part.faces[:, [0, 1]], part.faces[:, [1, 2]]])
        d = np.linalg.norm(part.vertices[e[:, 0]] - part.vertices[e[:, 1]], axis=1)
        du = np.linalg.norm(part.uv[e[:, 0]] - part.uv[e[:, 1]], axis=1)
        ok = (d > 0.1) & (du > 1e-9)  # UV 가 없는 면(0,0) 제외
        scale = float(np.median(du[ok] / d[ok])) if ok.any() else 1.0
        return part.texture, scale if scale > 1e-6 else 1.0

    @classmethod
    def load(cls, path, block_length=25.0):
        parts = load_csv_object(path)
        if not parts:
            raise ValueError(f"교량 템플릿에 메쉬가 없습니다: {path}")
        return cls(parts, block_length, os.path.dirname(os.path.abspath(path)), os.path.basename(path))

    def mirrored(self):
        """좌우 반전 템플릿 (x → -x, 면 방향 뒤집음)"""
        out = object.__new__(BridgeTemplate)
        out.__dict__.update(self.__dict__)

        def flip(part):
            v = part.vertices.copy()
            v[:, 0] *= -1
            return replace(part, vertices=v, faces=part.faces[:, ::-1].copy())
        out.deck = [flip(p) for p in self.deck]
        out.pier = [flip(p) for p in self.pier]
        out.deck_left, out.deck_right = self.deck_right, self.deck_left
        out.name = f"{self.name} (반전)"
        return out

    def texture_files(self):
        """템플릿이 참조하는 텍스처 파일의 절대 경로 목록 (형식별 템플릿 포함)"""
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
    variant: str = "single"  # 템플릿: single / double / double_m(반전) / left / right
    track: int = 0           # 배치할 선로 (0 = 본선, 그 밖은 tracks 번호)
    left: float = 0.0        # 교대: 선로 중심에서 왼쪽 끝까지 폭 (0 이면 기본)
    right: float = 0.0       # 교대: 오른쪽 끝까지 폭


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


def _box(x0, x1, y0, y1, z0, z1, uv_per_m=1.0):
    """직육면체: 면마다 정점을 따로 두고(각진 음영) 면 방향의 두 축으로 텍스처 좌표를 줌

    반환: (정점 (24, 3), 삼각형 (12, 3), UV (24, 2))
    """
    c = np.array([[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)], dtype=np.float64)
    # (사각형 꼭짓점, UV 로 쓸 두 축): 아래/위 = (x, z), 앞/뒤 = (x, y), 옆 = (z, y)
    quads = [((0, 1, 3, 2), (0, 1)), ((4, 6, 7, 5), (0, 1)), ((0, 4, 5, 1), (0, 2)),
             ((2, 3, 7, 6), (0, 2)), ((0, 2, 6, 4), (2, 1)), ((1, 5, 7, 3), (2, 1))]
    verts, uvs, faces = [], [], []
    for q, (a, b) in quads:
        n = len(verts)
        for i in q:
            verts.append(c[i])
            uvs.append((c[i][a] * uv_per_m, c[i][b] * uv_per_m))
        faces += [(n, n + 1, n + 2), (n, n + 2, n + 3)]
    return np.array(verts), np.array(faces, dtype=np.int64), np.array(uvs)


class BridgePairing:
    """본선 측점별 상대 선로 (고속철도 복선 교량 형식 선택용)

    stations: 본선 측점, tracks: 측점별 상대 선로 번호(-1 = 없음), lateral: 상대 선로 횡거(오른쪽 +, nan = 없음)
    paths: {선로 번호: TrackPath}, group_limit: 노반을 하나로 묶는 선로 간격 (교대를 묶음 폭으로)
    """

    def __init__(self, stations, tracks, lateral, paths, group_limit):
        self.stations = np.asarray(stations, dtype=np.float64)
        self.tracks = np.asarray(tracks)
        self.lateral = np.asarray(lateral, dtype=np.float64)
        self.paths = dict(paths)
        self.group_limit = float(group_limit)

    def at(self, stations):
        """측점마다 (상대 선로 번호, 횡거) — 가장 가까운 본선 측점 값"""
        s = np.atleast_1d(np.asarray(stations, dtype=np.float64))
        i = np.clip(np.searchsorted(self.stations, s), 1, len(self.stations) - 1)
        i = np.where(np.abs(self.stations[i - 1] - s) <= np.abs(self.stations[i] - s), i - 1, i)
        return self.tracks[i], self.lateral[i]

    def spacing(self, stations):
        """측점마다 상대 선로 횡거 (본선 측점 사이 선형 보간)"""
        ok = np.isfinite(self.lateral)
        if not ok.any():
            return np.full(len(np.atleast_1d(stations)), np.nan)
        return np.interp(stations, self.stations[ok], self.lateral[ok])


class BridgeBuilder:
    """교량 목록 → 배치 단위 → 세계좌표 메쉬"""

    def __init__(self, template, spec, path, structure_list, ground_fn=None, formation_half_width=None,
                 fill_ratio=1.8, formation_slope=0.0, variants=None, pairing=None):
        self.template = template  # 기본 템플릿 (상대 선로가 없는 곳)
        self.templates = {"single": template, **(variants or {})}
        if "double" in self.templates:
            self.templates["double_m"] = self.templates["double"].mirrored()
        self.pairing = pairing if variants else None
        self.paths = {0: path, **(self.pairing.paths if self.pairing is not None else {})}
        self.spec = spec
        self.path = path
        self.ground_fn = ground_fn
        self.formation_half_width = formation_half_width or 0.0
        self.half_width = max(template.deck_half_width, self.formation_half_width)
        self.height = config.RAIL_TO_FORMATION_M
        # 흉벽·날개벽 윗면 (레일면 기준): 교대 뒤 노반(트랙 면)의 가장 낮은 곳보다 조금 낮게.
        # 노반면과 같은 높이면 두 면이 겹쳐 깜빡이거나(z-fighting) 횡단 기울기 때문에 벽이 트랙 위로 비침
        fw = self.formation_half_width
        self.wall_top = -self.height + min(0.0, fw * formation_slope / 100.0) - _WALL_BELOW_TRACK_M
        # 교대 뒤로 물린 토공 끝(원추형 사면의 꼭대기 선): 교대 앞면(+1 m)에서 사면이
        # 받침면보다 0.5 m 낮아지도록 성토 기울기로 역산
        drop = (template.deck_bottom - 0.5) - (-self.height)
        self.setback = max(2.0, -drop * fill_ratio - 1.0) if spec.abutment else 0.0
        lo, hi = path.s[0], path.s[-1]
        self.pieces = []
        for name, s, e in structure_list.get("bridge", []):
            s, e = max(float(s), lo), min(float(e), hi)
            pieces = layout_bridge(name, s, e, spec.span, spec.abutment)
            self.pieces += self._assign_variants(pieces) if self.pairing is not None else pieces

    # ── 고속철도 복선: 형식 선택 ─────────────────────────────
    @property
    def overlap_spacing(self):
        """단선교 L·R 를 나란히 놓아도 겹치지 않는 최소 선로 간격"""
        return self.templates["left"].deck_right + self.templates["right"].deck_left

    def _decide(self, stations):
        """측점들(경간 시점·중앙·종점 등)에서 (본선 형식, 상대 선로 번호, 상대 형식, 횡거)

        상대 선로가 없으면 본선 단선교만, 두 단선교가 겹치면 복선교(본선이 오른쪽이면 반전),
        안 겹치면 왼쪽 선로 L / 오른쪽 선로 R.
        """
        tracks, lat = self.pairing.at(stations)
        if not np.isfinite(lat).all() or len(set(tracks.tolist())) != 1:
            return "single", -1, None, np.nan
        mid = float(lat[len(lat) // 2])
        if np.abs(lat).max() < self.overlap_spacing:
            return ("double" if mid > 0 else "double_m"), -1, None, mid
        main, other = ("left", "right") if mid > 0 else ("right", "left")
        return main, int(tracks[0]), other, mid

    def _assign_variants(self, pieces):
        out = []
        for p in pieces:
            if p.kind == "deck":
                variant, track, other, _ = self._decide([p.start, (p.start + p.end) / 2, p.end])
            elif p.kind == "pier":
                variant, track, other, _ = self._decide([p.station])
            else:
                continue
            out.append(replace(p, variant=variant))
            if other is not None:
                out.append(replace(p, variant=other, track=track))
        for p in pieces:
            if p.kind == "abutment":
                out += self._abutments(p)
        return out

    def _extent(self, variant, side):
        """형식별 상판 끝까지 폭 (side -1 = 왼쪽, +1 = 오른쪽)

        단선교는 그 선로 중심 기준. 복선교는 바깥쪽 선로 기준: 본선 쪽은 본선 중심에서,
        상대 선로 쪽은 상대 선로 중심(템플릿 선로 간격)에서 잰 폭
        """
        t = self.templates[variant]
        width = t.deck_left if side < 0 else t.deck_right
        partner_side = {"double": 1, "double_m": -1}.get(variant)
        return width - self.spec.track_spacing if side == partner_side else width

    def _abutments(self, piece):
        """교대: 상대 선로가 묶인 노반 안이면 두 선로를 덮는 교대 하나, 멀면 선로마다"""
        variant, track, other, lat = self._decide([piece.station])
        fw = self.formation_half_width
        if variant == "single":
            return [replace(piece, variant=variant)]
        if abs(lat) <= self.pairing.group_limit:
            other_v = other or variant
            if lat > 0:
                left, right = max(self._extent(variant, -1), fw), lat + max(self._extent(other_v, 1), fw)
            else:
                left, right = -lat + max(self._extent(other_v, -1), fw), max(self._extent(variant, 1), fw)
            out = [replace(piece, variant=variant, left=left, right=right)]
            if other is not None:  # 받침은 선로마다
                out.append(replace(piece, kind="bearing", variant=other, track=track))
            return out
        return [replace(piece, variant=variant), replace(piece, variant=other, track=track)]

    def abutment_crests(self, track=0):
        """선로 track 의 교대마다 원추형 사면 꼭대기 선 위치: [(측점, xy (2,), 교량 쪽 수평 방향 (2,))]"""
        out = []
        for p in self.pieces:
            if p.kind != "abutment" or p.track != track:
                continue
            st = p.station - p.direction * self.setback
            pos, tan = self.paths[track].frames([st])
            out.append((st, pos[0, :2], tan[0] * p.direction))
        return out

    @property
    def partner_tracks(self):
        """교대를 따로 만드는 상대 선로 번호 (상·하선이 벌어진 교량)"""
        return sorted({p.track for p in self.pieces if p.kind == "abutment" and p.track > 0})

    def texture_files(self):
        """모든 형식 템플릿의 텍스처 파일 절대 경로"""
        return sorted({f for t in self.templates.values() for f in t.texture_files()})

    def corridor_structures(self, structure_list):
        """본선 코리더용 구조물 목록: 교대 쪽 토공 끝을 setback 만큼 물림 (그 사이는 노반만)"""
        if self.setback <= 0:
            return structure_list
        out = dict(structure_list)
        out["bridge"] = [(n, s - self.setback, e + self.setback) for n, s, e in structure_list.get("bridge", [])]
        return out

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

    def _widen(self, piece, local, stations):
        """복선교: 상대 선로 쪽 절반(|x| > 간격/2)을 실제 선로 간격만큼 옮김"""
        if piece.variant not in ("double", "double_m") or self.pairing is None:
            return local
        spacing = self.spec.track_spacing
        sign = 1.0 if piece.variant == "double" else -1.0
        lat = np.abs(np.broadcast_to(self.pairing.spacing(stations), (len(local),)))
        shift = np.where(np.isfinite(lat), lat - spacing, 0.0)
        far = local[:, 0] * sign > spacing / 2
        local = local.copy()
        local[far, 0] += sign * shift[far]
        return local

    def _deck(self, piece):
        t = self.templates[piece.variant]
        path = self.paths[piece.track]
        out = []
        for part in t.deck:
            v = part.vertices
            stations = piece.start + _stretch(v[:, 2], t.block_length, piece.end - piece.start)
            origin, tangent = path.frames(stations)
            local = self._widen(piece, v.copy(), stations)
            local[:, 2] = 0.0
            out.append(part.copy_with(_place(local, origin, tangent, self.height)))
        return out

    def _bearings(self, piece):
        """시점 교대 위 받침: 템플릿 교각 부재 중 상판 바닥보다 높은 부재(받침)만 이음부에 배치"""
        t = self.templates[piece.variant]
        origin, tangent = self.paths[piece.track].frames([piece.station])
        out = []
        for part in t.pier:
            if part.vertices[:, 1].min() >= t.deck_bottom - 0.01:
                local = part.vertices.copy()
                local[:, 2] -= t.block_length
                local = self._widen(piece, local, [piece.station])
                out.append(part.copy_with(_place(local, origin[0], tangent[0], self.height)))
        return out

    def _pier(self, piece):
        t = self.templates[piece.variant]
        if not t.pier:
            return []
        origin, tangent = self.paths[piece.track].frames([piece.station])
        foot_xy = []
        for part in t.pier:
            local = self._widen(piece, part.vertices.copy(), [piece.station])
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
            local = self._widen(piece, part.vertices.copy(), [piece.station])
            local[:, 2] -= t.block_length
            if foot_y is not None:
                local[np.abs(local[:, 1] - t.pier_foot_y) < 0.01, 1] = foot_y
            out.append(part.copy_with(_place(local, origin[0], tangent[0], self.height)))
        return out

    def _abutment(self, piece):
        """받침부(교량 쪽) + 흉벽(노반 높이) + 양쪽 날개벽(원추형 사면 꼭대기 선까지)"""
        t = self.templates[piece.variant]
        origin, tangent = self.paths[piece.track].frames([piece.station])
        tangent = tangent[0] * piece.direction
        fw = self.formation_half_width
        wl = piece.left or max(self._extent(piece.variant, -1), fw)
        wr = piece.right or max(self._extent(piece.variant, 1), fw)
        if piece.variant in ("double", "double_m") and not (piece.left or piece.right):
            lat = abs(float(self.pairing.spacing([piece.station])[0]))
            wl, wr = (wl, lat + wr) if piece.variant == "double" else (lat + wl, wr)
        if piece.direction < 0:  # 종점 교대는 진행 방향을 뒤집어 배치하므로 좌우가 바뀜
            wl, wr = wr, wl
        seat = t.deck_bottom
        top = self.wall_top  # 노반면 바로 아래
        back = -max(self.setback, 3.0)
        g = self._ground(np.vstack([origin[:, :2], _place(
            np.array([[-wl, 0, back], [wr, 0, back], [-wl, 0, 1.0], [wr, 0, 1.0]]),
            origin[0], tangent, self.height)[:, :2]]))
        g = g[np.isfinite(g)]
        bottom = seat - 1.0
        if len(g):
            bottom = min(float(g.min()) - config.BRIDGE_FOOTING_EMBED_M - origin[0, 2] - self.height, bottom)
        k = t.concrete_uv_per_m
        boxes = [_box(-wl, wr, bottom, seat, -0.5, 1.0, k),           # 받침부
                 _box(-wl, wr, bottom, top, -1.5, -0.5, k),           # 흉벽
                 _box(-wl, -wl + 0.5, bottom, top, back, -1.5, k),    # 날개벽 좌
                 _box(wr - 0.5, wr, bottom, top, back, -1.5, k)]      # 날개벽 우
        verts, faces, uvs, off = [], [], [], 0
        for v, f, uv in boxes:
            verts.append(v)
            faces.append(f + off)
            uvs.append(uv)
            off += len(v)
        local = np.vstack(verts)
        faces = np.vstack(faces)
        world = _place(local, origin[0], tangent, self.height)
        if t.concrete_texture:  # 템플릿 콘크리트 텍스처를 같은 축척으로
            body = MeshPart(world, faces, np.ones(len(faces), dtype=bool), np.vstack(uvs),
                            (255, 255, 255, 255), t.concrete_texture)
        else:
            body = MeshPart(world, faces, np.ones(len(faces), dtype=bool), None, _ABUTMENT_COLOR, None)
        return [body] + (self._bearings(piece) if piece.direction > 0 else [])

    def build(self, pieces):
        """배치 단위 목록 → 재질별로 합친 세계좌표 MeshPart 목록"""
        groups = {}
        for piece in pieces:
            parts = {"deck": self._deck, "pier": self._pier, "abutment": self._abutment,
                     "bearing": self._bearings}[piece.kind](piece)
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


def create_bridge_builder(spec, alignment, structure_list, ground_fn=None, formation_half_width=None,
                          fill_ratio=1.8, formation_slope=0.0, tracks=None, groups=None):
    """설정과 본선 선형으로 BridgeBuilder 생성 (교량 생성이 꺼져 있거나 교량이 없으면 None)

    복선 형식(spec.kind == "hsr"/"gen")은 tracks(전체 선로, 0 = 본선)와 groups(TrackGroups)로 상대 선로를 찾음
    """
    if spec is None or not spec.enabled or not structure_list.get("bridge"):
        return None
    spec.validate()
    variants = None
    if spec.is_double:
        variants = spec.load_variants()
        template = variants["left"]  # 상대 선로가 없는 곳은 단선교 L
    else:
        template = BridgeTemplate.load(spec.template_path, spec.block_length)
    path = _track_path(alignment)
    pairing = make_pairing(path, tracks, groups) if variants is not None else None
    builder = BridgeBuilder(template, spec, path, structure_list, ground_fn, formation_half_width, fill_ratio,
                            formation_slope, variants=variants, pairing=pairing)
    n_deck = sum(p.kind == "deck" for p in builder.pieces)
    n_pier = sum(p.kind == "pier" for p in builder.pieces)
    logging.info(f"교량: {len(structure_list['bridge'])}개, 경간 {n_deck}개, 교각 {n_pier}개 "
                 f"(템플릿 상판 {len(template.deck)}개 / 교각 {len(template.pier)}개 메쉬)")
    if variants is not None:
        counts = {}
        for p in builder.pieces:
            if p.kind == "deck":
                counts[p.variant] = counts.get(p.variant, 0) + 1
        names = {"single": "단선교 L(상대 선로 없음)", "double": "복선교", "double_m": "복선교(반전)",
                 "left": "단선교 L", "right": "단선교 R"}
        logging.info(f"{spec.KINDS[spec.kind]} 교량 형식: " + ", ".join(f"{names[k]} {v}경간" for k, v in sorted(counts.items())))
    return builder


def make_pairing(path, tracks, groups):
    """본선 측점별 상대 선로 (TrackGroups.partner) → BridgePairing (터널 갱문·라이닝도 같이 씀)"""
    if tracks is None or groups is None:
        return None
    partner, lateral = groups.partner(path.s)
    paths = {int(k): _track_path(tracks[int(k)]) for k in np.unique(partner) if k > 0}
    return BridgePairing(path.s, partner, lateral, paths, groups.limit)


def _track_path(alignment):
    rails = [r for r in alignment.raildata if r]
    return TrackPath([r.station for r in rails], [(r.coord.x, r.coord.y, r.coord.z) for r in rails])

