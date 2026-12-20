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
import re
from dataclasses import dataclass, replace

import numpy as np

import config
from structure.csv_object import MeshPart, load_csv_object

_ABUTMENT_COLOR = (170, 170, 165, 255)
_WALL_BELOW_TRACK_M = 0.05  # 흉벽·날개벽 윗면을 트랙 면 가장 낮은 곳보다 낮출 거리
_LEVEL_M = 2.0        # 한 교량으로 묶는 선로 높이 차
_SAMPLE_M = 5.0       # 경간 안에서 선로 배치를 확인하는 간격
_SAME_TRACK_M = 1.0   # 이보다 가까운 선로는 같은 선로(분기 끝·중복)로 봄
_COLUMN_GAP_M = 0.5   # 확폭교 교각 기둥 사이 최소 틈 (더 가까우면 기둥 하나로 합침)
_REACH_M = 100.0      # 본선 교량에 들어오는 선로: 이미 들어온 선로에서 이 거리 안, 같은 높이인 곳이 한 번이라도 있음


@dataclass(frozen=True)
class BridgeSpec:
    """교량 생성 설정 (template_path 가 비어 있으면 교량을 만들지 않음)"""
    template_path: str = ""
    span: float = config.BRIDGE_DEFAULT_SPAN_M   # 표준 경간 길이 (m)
    block_length: float = 25.0                    # 템플릿 상판 블록 길이 L0 (m)
    abutment: bool = True
    kind: str = "single"  # "single": template_path 하나 / "hsr"·"gen": 복선 (내장 복선교 + 단선교 L·R)
    # 라멘 정거장(구조물표 `라멘` 시트): 코드로 만드는 라멘고가 치수 (m)
    rahmen_block: float = config.RAHMEN_BLOCK_M        # 블록 길이 (블록마다 폭 일정, 블록 사이 신축이음)
    rahmen_col_long: float = config.RAHMEN_COL_LONG_M  # 기둥 진행 방향 간격
    rahmen_col_cross: float = config.RAHMEN_COL_CROSS_M  # 기둥 가로 방향 최대 간격
    rahmen_col: float = config.RAHMEN_COL_M            # 기둥 단면 (정사각형 한 변)
    rahmen_slab: float = config.RAHMEN_SLAB_M          # 슬래브 두께
    rahmen_beam: float = config.RAHMEN_BEAM_M          # 보 높이 (슬래브 아래)
    rahmen_edge: float = 0.0                           # 바깥 선로 중심 ~ 슬래브 끝 (0 = 복선교 상판과 같게)
    rahmen_parapet: float = config.RAHMEN_PARAPET_M    # 방호벽 높이 (0 = 없음)
    # 교량 정의 xlsx (`교량구간` 시트: 교량이름, 시작측점, 끝측점, 상부형식, 경간구성). 비우면 모두 PSC + 표준 경간
    detail_path: str = ""
    stbox_depth: float = 0.0                           # 강박스 거더 높이 (0 = 경간 / STBOX_DEPTH_RATIO)
    stbox_width: float = config.STBOX_WIDTH_M          # 박스 하부 폭
    arch_rise: float = config.ARCH_RISE_RATIO          # 아치 높이 / 경간
    arch_rib: float = config.ARCH_RIB_M                # 리브 폭
    arch_tie: float = config.ARCH_TIE_M                # 타이 높이
    arch_panel: float = config.ARCH_PANEL_M            # 행어 격점 간격
    arch_clear: float = config.ARCH_CLEAR_M            # 브레이싱 최소 높이 (레일면 위)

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
        for name in ("rahmen_block", "rahmen_col_long", "rahmen_col_cross", "rahmen_col", "rahmen_slab"):
            v = getattr(self, name)
            if not math.isfinite(v) or v <= 0:
                raise ValueError(f"라멘 {name} 값이 올바르지 않습니다: {v}")
        for name in ("stbox_width", "arch_rise", "arch_rib", "arch_tie", "arch_panel", "arch_clear"):
            v = getattr(self, name)
            if not math.isfinite(v) or v <= 0:
                raise ValueError(f"교량 상부형식 {name} 값이 올바르지 않습니다: {v}")
        if not math.isfinite(self.stbox_depth) or self.stbox_depth < 0:
            raise ValueError(f"강박스 거더 높이가 올바르지 않습니다: {self.stbox_depth}")
        if self.detail_path and not os.path.isfile(self.detail_path):
            raise ValueError(f"교량 정의 파일이 없습니다: {self.detail_path}")
        for name in ("rahmen_beam", "rahmen_edge", "rahmen_parapet"):
            v = getattr(self, name)
            if not math.isfinite(v) or v < 0:
                raise ValueError(f"라멘 {name} 값이 올바르지 않습니다: {v}")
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


def _clip_above(part, cut):
    """y >= cut 부분만 남긴 메쉬 (걸친 삼각형은 잘라 다각형 부채꼴로, UV 보간)"""
    v, f = part.vertices, part.faces
    above = v[:, 1] >= cut - 1e-9
    keep = above[f].all(axis=1)
    cross = above[f].any(axis=1) & ~keep
    verts = [v]
    uvs = [part.uv] if part.uv is not None else None
    faces, face2 = [f[keep]], [part.face2[keep]]
    n = len(v)
    for fi in np.flatnonzero(cross):
        tri = f[fi]
        poly = []
        for k in range(3):
            i, j = tri[k], tri[(k + 1) % 3]
            if above[i]:
                poly.append(("v", i))
            if above[i] != above[j]:
                t = (cut - v[i, 1]) / (v[j, 1] - v[i, 1])
                p = v[i] + (v[j] - v[i]) * t
                p[1] = cut
                verts.append(p[None])
                if uvs is not None:
                    uvs.append((part.uv[i] + (part.uv[j] - part.uv[i]) * t)[None])
                poly.append(("v", n))
                n += 1
        idx = [q[1] for q in poly]
        for k in range(1, len(idx) - 1):
            faces.append(np.array([[idx[0], idx[k], idx[k + 1]]], dtype=np.int64))
            face2.append(part.face2[fi:fi + 1])
    faces = np.vstack(faces) if faces else np.zeros((0, 3), dtype=np.int64)
    if not len(faces):
        return None
    clipped = MeshPart(np.vstack(verts), faces, np.concatenate(face2),
                       np.vstack(uvs) if uvs is not None else None, part.color, part.texture)
    used = np.zeros(len(clipped.vertices), dtype=bool)
    used[faces.ravel()] = True
    return _subset(clipped, used)


def _subset(part, vmask=None, fmask=None):
    """정점 마스크(또는 면 마스크)에 속한 면만 남긴 부분 메쉬 (재색인)"""
    if fmask is None:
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
        out._slab = None
        return out

    def pier_split(self):
        """교각 → (기둥 부재들, 코핑 부재들)

        기둥 = 정점이 모두 기둥 바닥 평면 범위(x) 안이고 코핑 하단(둘째 높이)보다 아래로 내려가는 면
        (템플릿 기둥은 코핑 안까지 올라가 있음)"""
        if not self.pier:
            return [], []
        allv = np.vstack([p.vertices for p in self.pier])
        ys = np.unique(np.round(allv[:, 1], 3))
        top = (ys[1] if len(ys) > 1 else ys[0]) + 0.01
        foot = allv[np.abs(allv[:, 1] - self.pier_foot_y) < 0.01, 0]
        x0, x1 = foot.min() - 0.01, foot.max() + 0.01
        cols, caps = [], []
        for part in self.pier:
            v = part.vertices
            inside = ((v[:, 0] >= x0) & (v[:, 0] <= x1))[part.faces].all(axis=1)
            low = inside & (v[:, 1][part.faces].min(axis=1) < top)
            for target, fm in ((cols, low), (caps, ~low)):
                sub = _subset(part, fmask=fm) if fm.any() else None
                if sub is not None:
                    target.append(sub)
        return cols, caps

    @property
    def slab_cut(self):
        """슬래브 하면 (레일면 기준 y): 내장 템플릿은 config 표, 그 밖은 상판 폭의 60 % 이상인 수평 모서리 중 가장 낮은 높이"""
        key = self.name.replace(" (반전)", "")
        if key in config.BRIDGE_SLAB_CUT:
            return config.BRIDGE_SLAB_CUT[key]
        width = self.deck_left + self.deck_right
        best = None
        for part in self.deck:
            v, f = part.vertices, part.faces
            for i, j in ((0, 1), (1, 2), (2, 0)):
                a, b = v[f[:, i]], v[f[:, j]]
                flat = (np.abs(a[:, 1] - b[:, 1]) < 1e-3) & (np.abs(a[:, 0] - b[:, 0]) >= 0.6 * width)
                if flat.any():
                    y = float(a[flat, 1].min())
                    best = y if best is None else min(best, y)
        return best - 0.02 if best is not None and best > self.deck_bottom + 0.3 else -1.0

    def slab(self):
        """형식별 거더로 바꿀 때 남기는 슬래브: 상판 부재를 slab_cut 위로 자르고 아래를 판 하나로 막음

        반환 (부재 목록, 자른 높이의 왼쪽 끝 x, 오른쪽 끝 x)"""
        if getattr(self, "_slab", None) is not None:
            return self._slab
        cut = self.slab_cut
        parts, xs = [], []
        for part in self.deck:
            clipped = _clip_above(part, cut)
            if clipped is not None:
                parts.append(clipped)
                low = np.abs(clipped.vertices[:, 1] - cut) < 1e-6
                xs += list(clipped.vertices[low, 0])
        xl, xr = (min(xs), max(xs)) if xs else (-self.deck_left, self.deck_right)
        quad = np.array([[xl, cut, 0.0], [xr, cut, 0.0], [xr, cut, self.block_length], [xl, cut, self.block_length]])
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)  # 아래가 앞면 (BVE 국소좌표 규칙)
        tex = self.concrete_texture
        uv = quad[:, [0, 2]] * self.concrete_uv_per_m if tex else None
        parts.append(MeshPart(quad, faces, np.ones(2, dtype=bool), uv,
                              (255, 255, 255, 255) if tex else _ABUTMENT_COLOR, tex))
        self._slab = (parts, float(xl), float(xr))
        return self._slab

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
    partner: int = -1        # 복선교 상대 선로 (-1 = BridgePairing 값)
    wide: int = -1           # 확폭교: BridgeBuilder.wides 번호
    form: str = "psc"        # 상부형식 (FORMS)
    adj: tuple = ()          # 교각·교대: 맞닿은 경간 ((형식, 길이), ...)
    layout: int = -1         # 선로별 교량 정의를 따른 배치면 그 선로 번호 (-1 = 공통 배치)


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


# ── 상부형식 (교량 정의 xlsx) ────────────────────────────────
FORMS = {"psc": "PSC", "stbox": "STBOX", "arch": "아치"}
_FORM_ALIAS = {"psc": "psc", "psc거더": "psc", "기본": "psc", "거더": "psc",
               "stbox": "stbox", "stb": "stbox", "강박스": "stbox", "강박스거더": "stbox", "스틸박스": "stbox",
               "arch": "arch", "아치": "arch", "닐슨": "arch", "닐슨아치": "arch", "nielsen": "arch",
               "타이드아치": "arch", "tiedarch": "arch"}


def parse_form(text):
    """상부형식 글자 → FORMS 키 (빈 칸 = psc, 모르는 형식 = None)"""
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return "psc"
    key = re.sub(r"[\s_\-]", "", str(text)).lower()
    return "psc" if not key else _FORM_ALIAS.get(key)


def parse_spans(text):
    """경간구성 → None(표준 경간) / 숫자(그 경간에 가까운 등분) / 경간 목록(`40+3@50+40`)"""
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return None
    if isinstance(text, (int, float)):
        return float(text) if text > 0 else None
    t = str(text).strip().replace("×", "@").replace("*", "@").replace(",", "+")
    if not t:
        return None
    if "+" not in t and "@" not in t:
        v = float(t)
        return v if v > 0 else None
    out = []
    for item in t.split("+"):
        item = item.strip()
        if not item:
            continue
        if "@" in item:
            n, v = item.split("@", 1)
            out += [float(v)] * int(float(n))
        else:
            out.append(float(item))
    if not out or min(out) <= 0:
        raise ValueError(f"경간구성이 올바르지 않습니다: {text}")
    return out


@dataclass(frozen=True)
class BridgeSection:
    """교량 정의 한 줄: 교량 안 측점 a~b 의 상부형식과 경간 (spans: None / 표준 경간 / 경간 목록)"""
    bridge: str
    start: float
    end: float
    form: str = "psc"
    spans: object = None
    rail: object = None   # 선로 번호 (None = 교량 안 모든 선로 묶음, 그 밖은 그 선로를 포함하는 묶음만)

    def joints(self, a, b, default_span):
        """a~b (이 구간 안) 경간 이음 측점"""
        if isinstance(self.spans, list):
            lengths = np.asarray(self.spans, dtype=np.float64)
            js = self.start + np.r_[0.0, np.cumsum(lengths)] * (self.end - self.start) / lengths.sum()
            inner = [float(j) for j in js[1:-1] if a + 0.5 < j < b - 0.5]
            return [a, *inner, b]
        span = self.spans or default_span
        n = max(1, int(round((b - a) / span)))
        return [a + k * (b - a) / n for k in range(n + 1)]


def _layout_zones(name, start, end, span, abutment, zones, sections=()):
    """교량 하나를 라멘 구간·상부형식 구간 경계에서 나눠 구간마다 경간·교각 배치 (경계에는 교각, 교대는 교량 양 끝)

    sections: 이 교량의 BridgeSection 목록 (겹치면 뒤의 줄). 덮지 않는 곳은 PSC + 표준 경간"""
    if end - start <= 0.5:
        return []
    if not zones and not sections:
        return layout_bridge(name, start, end, span, abutment)
    cuts = {start, end, *[v for z in zones for v in z], *[v for sec in sections for v in (sec.start, sec.end)]}
    cuts = sorted(c for c in cuts if start - 1e-6 <= c <= end + 1e-6)
    default = BridgeSection(name, start, end)
    joints, forms = [cuts[0]], []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a < 1e-6:
            continue
        m = (a + b) / 2
        sec = next((x for x in reversed(sections) if x.start - 1e-6 <= m <= x.end + 1e-6), default)
        js = sec.joints(a, b, span)
        joints += js[1:]
        forms += [sec.form] * (len(js) - 1)
    decks = [BridgePiece(name, "deck", (s + e) / 2, s, e, form=f) for s, e, f in zip(joints[:-1], joints[1:], forms)]
    pieces = list(decks)
    for k in range(1, len(decks)):
        a, b = decks[k - 1], decks[k]
        pieces.append(BridgePiece(name, "pier", a.end, a.end, a.end, form=b.form,
                                  adj=((a.form, a.end - a.start), (b.form, b.end - b.start))))
    if abutment:
        pieces += [BridgePiece(name, "abutment", start, start, start, 1, form=decks[0].form,
                               adj=((decks[0].form, decks[0].end - decks[0].start),)),
                   BridgePiece(name, "abutment", end, end, end, -1, form=decks[-1].form,
                               adj=((decks[-1].form, decks[-1].end - decks[-1].start),))]
    return pieces


def _spans_text(lengths):
    """경간 목록 → `40+3@50+40` (0.1 m 단위로 같은 경간을 묶음)"""
    out = []
    for x in np.round(lengths, 1):
        if out and out[-1][0] == x:
            out[-1][1] += 1
        else:
            out.append([x, 1])
    return "+".join(f"{x:g}" if n == 1 else f"{n}@{x:g}" for x, n in out)


def match_sections(bridges, rows):
    """교량 정의 줄 → {교량 이름: [BridgeSection]} (이름이 같은 교량, 없으면 줄 가운데를 포함하는 교량, 교량 범위로 자름)"""
    out = {}
    for row in rows:
        name, s, e, form_text, spans_text, rail = (list(row) + [None] * 6)[:6]
        if rail is not None and not (isinstance(rail, float) and math.isnan(rail)):
            try:
                rail = int(float(rail))
            except (TypeError, ValueError):
                logging.warning(f"교량 정의 {name} {s}~{e}: 선로 번호 '{rail}' 가 숫자가 아니라 모든 선로에 적용합니다.")
                rail = None
        else:
            rail = None
        s, e = float(s), float(e)
        if e < s:
            s, e = e, s
        form = parse_form(form_text)
        if form is None:
            logging.warning(f"교량 정의 {name} {s:g}~{e:g}: 상부형식 '{form_text}' 를 몰라 PSC 로 만듭니다.")
            form = "psc"
        spans = parse_spans(spans_text)
        key = str(name).strip() if name is not None else ""
        hit = [b for b in bridges if str(b[0]).strip() == key and float(b[1]) < e and float(b[2]) > s]
        if not hit:
            hit = [b for b in bridges if float(b[1]) <= (s + e) / 2 <= float(b[2])]
        if not hit:
            logging.warning(f"교량 정의 {name} {s:g}~{e:g}: 구조물표에 맞는 교량이 없어 무시합니다.")
            continue
        b = hit[0]
        a, z = max(s, float(b[1])), min(e, float(b[2]))
        if z - a < 1.0:
            continue
        if a > s + 0.5 or z < e - 0.5:
            logging.warning(f"교량 정의 {name} {s:g}~{e:g}: 교량 {b[0]} 범위({float(b[1]):g}~{float(b[2]):g})로 자릅니다.")
        if isinstance(spans, list) and abs(sum(spans) - (e - s)) > 0.5:
            logging.warning(f"교량 정의 {name} {s:g}~{e:g}: 경간 합 {sum(spans):g} m 가 구간 길이 {e - s:g} m 와 달라 "
                            f"비율대로 맞춥니다.")
        sec = BridgeSection(b[0], s, e, form, spans, rail)
        out.setdefault(b[0], []).append(sec if (a, z) == (s, e) else _clip_section(sec, a, z))
    return out


def _clip_section(sec, a, b):
    """교량 범위로 자른 구간 (경간 목록은 원래 측점 이음을 유지하도록 앞뒤 경간을 잘라 냄)"""
    if not isinstance(sec.spans, list):
        return replace(sec, start=a, end=b)
    js = np.asarray(sec.joints(sec.start, sec.end, 1.0))
    keep = [a] + [j for j in js if a + 0.5 < j < b - 0.5] + [b]
    return replace(sec, start=a, end=b, spans=[float(x) for x in np.diff(keep)])


def merge_rahmen(structure_list):
    """라멘 구간을 교량 목록에 반영 (코리더·교량 배치는 교량으로 봄): 겹치는 교량은 늘리고 없으면 새 교량"""
    rahmen = structure_list.get("rahmen") or []
    if not rahmen:
        return structure_list
    bridges = [list(b) for b in structure_list.get("bridge", [])]
    for item in rahmen:
        name, s, e = item[0], float(item[1]), float(item[2])
        hit = [b for b in bridges if float(b[1]) < e + 1e-6 and float(b[2]) > s - 1e-6]
        if hit:
            for b in hit:
                b[1], b[2] = min(float(b[1]), s), max(float(b[2]), e)
        else:
            bridges.append([name, s, e])
            logging.info(f"라멘 {name} {s:g}~{e:g}: 구조물표 교량이 없어 교량 구간으로 추가")
    out = dict(structure_list)
    out["bridge"] = [tuple(b) for b in sorted(bridges, key=lambda b: float(b[1]))]
    return out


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

    BVE 국소좌표 규칙(템플릿과 같음): (b-a)×(c-a) 가 바깥 → ``_place`` 후 저장할 때 out/winding.py 가 맞춤.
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
        faces += [(n, n + 2, n + 1), (n, n + 3, n + 2)]
    return np.array(verts), np.array(faces, dtype=np.int64), np.array(uvs)


def _strut(p, q, w):
    """세계좌표 두 점 사이 정사각 단면(한 변 w) 부재: (정점, 면, UV)"""
    p, q = np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64)
    d = q - p
    length = float(np.linalg.norm(d))
    d = d / max(length, 1e-9)
    up = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
    a = np.cross(d, up)
    a /= np.linalg.norm(a)
    b = np.cross(a, d)
    v, f, uv = _box(-w / 2, w / 2, -w / 2, w / 2, 0.0, length)
    world = p + v[:, :1] * a + v[:, 1:2] * b + v[:, 2:3] * d
    return world, f, uv


def _assemble(meshes, color, texture=None, uv_per_m=1.0):
    """(정점, 면, UV(m)) 목록 → MeshPart 하나 (양면)"""
    verts, faces, uvs, off = [], [], [], 0
    for v, f, uv in meshes:
        verts.append(v)
        faces.append(f + off)
        uvs.append(uv * uv_per_m)
        off += len(v)
    faces = np.vstack(faces)
    return MeshPart(np.vstack(verts), faces, np.ones(len(faces), dtype=bool),
                    np.vstack(uvs) if texture else None, (255, 255, 255, 255) if texture else color, texture)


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


@dataclass
class WideDeck:
    """확폭교 조각 하나의 선로 배치 (복선교를 바깥 선로까지 늘림)

    ref: 놓는 선로, stations: 확인 측점, left/right: ref 기준 가장 왼쪽·오른쪽 선로 횡거 (left <= 0 <= right),
    lats: 측점별 묶음 선로 횡거 (오름차순, 교각 기둥 위치용)
    """
    ref: int
    stations: np.ndarray
    left: np.ndarray
    right: np.ndarray
    lats: list
    members: tuple

    def bounds(self, stations):
        s = np.asarray(stations, dtype=np.float64)
        if len(self.stations) == 1:
            return np.full(s.shape, self.left[0]), np.full(s.shape, self.right[0])
        return np.interp(s, self.stations, self.left), np.interp(s, self.stations, self.right)


def envelope_x(x, left, right, spacing):
    """복선 템플릿 x → 확폭: x <= 0 은 left 만큼, x >= 간격 은 (right - 간격) 만큼 옮기고 사이는 늘림"""
    x = np.asarray(x, dtype=np.float64)
    mid = left + x / spacing * (right - left)
    return np.where(x <= 0, x + left, np.where(x >= spacing, x + right - spacing, mid))


class _Sets:
    """선로 번호 union-find"""

    def __init__(self):
        self.parent = {}

    def find(self, a):
        self.parent.setdefault(a, a)
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)

    def groups(self):
        out = {}
        for a in list(self.parent):
            out.setdefault(self.find(a), set()).add(a)
        return list(out.values())


class _RowTracks:
    """교량 하나의 확인 측점(grid)에서 선로별 위치·접선·존재 여부"""

    def __init__(self, paths, grid):
        self.grid = np.asarray(grid, dtype=np.float64)
        self.pos, self.tan, self.present = {}, {}, {}
        for k, path in paths.items():
            inside = (self.grid >= path.s[0] - 1e-6) & (self.grid <= path.s[-1] + 1e-6)
            if not inside.any():
                continue
            p, t = path.frames(self.grid)
            ok = inside & np.isfinite(p).all(axis=1) & np.isfinite(t).all(axis=1)
            if ok.any():
                self.pos[k], self.tan[k], self.present[k] = p, t, ok

    def keep(self, tracks):
        for d in (self.pos, self.tan, self.present):
            for k in list(d):
                if k not in tracks:
                    del d[k]

    def index(self, s):
        return int(np.argmin(np.abs(self.grid - s)))

    def at(self, g):
        """grid 칸 g 에 있는 선로 번호들"""
        return sorted(k for k, ok in self.present.items() if ok[g])

    def lateral(self, ref, k, g):
        """grid 칸 g 에서 ref 기준 k 의 (횡거 오른쪽 +, 높이 차)"""
        t = self.tan[ref][g]
        d = self.pos[k][g] - self.pos[ref][g]
        return float(d[0] * t[1] - d[1] * t[0]), float(d[2])


class BridgeBuilder:
    """교량 목록 → 배치 단위 → 세계좌표 메쉬

    복선 형식(variants)은 교량 측점 범위 안의 모든 선로를 묶음으로 나눠 교량을 놓음:
    같은 높이(±2 m)이고 단선교끼리 겹치는 간격(overlap_spacing 미만)인 선로들이 한 묶음.
    1선 → 단선교(L/R: 가장 가까운 같은 높이 선로 반대쪽), 2선 → 복선교, 그 밖 → 확폭교(복선교를 바깥 선로까지 늘림).
    """

    def __init__(self, template, spec, path, structure_list, ground_fn=None, formation_half_width=None,
                 fill_ratio=1.8, formation_slope=0.0, variants=None, pairing=None, track_paths=None, labels=None,
                 sections=None):
        self.template = template  # 기본 템플릿 (상대 선로가 없는 곳)
        self.templates = {"single": template, **(variants or {})}
        if "double" in self.templates:
            self.templates["double_m"] = self.templates["double"].mirrored()
            self.templates["wide"] = self.templates["double"]
        self.pairing = pairing if variants else None
        self.group_limit = pairing.group_limit if pairing is not None else (
            2 * (formation_half_width or 0.0) + config.TRACK_GROUP_GAP_M)
        others = track_paths if track_paths is not None else (pairing.paths if pairing is not None else {})
        self.paths = {0: path, **({int(k): p for k, p in others.items() if int(k) != 0} if variants else {})}
        self.labels = labels or {}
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
        self.pieces, self.wides, self.abutment_members = [], [], set()
        self.rahmen_tracks = {}  # 라멘 구간 (이름, 시점, 종점) → 라멘에 넣은 선로들
        self.templates.setdefault("rahmen", self.templates.get("double", template))
        self.rahmen_edge = spec.rahmen_edge or self.templates["rahmen"].deck_left
        self.rahmen_top = -self.height  # 슬래브 윗면 = 노반면 (레일면 기준)
        rail_to_track = {v: k for k, v in self.labels.items()}
        rahmen = []
        for item in structure_list.get("rahmen", []):
            rn, rs, re_, rail = item[0], float(item[1]), float(item[2]), int(item[3]) if len(item) > 3 else 0
            track = rail_to_track.get(rail, rail if rail in self.paths else None)
            if track is None:
                logging.warning(f"라멘 {rn}: 선로 번호 {rail} 이 없어 본선 기준으로 만듭니다.")
                track = 0
            rahmen.append((rn, rs, re_, track))
        self.sections = sections or {}
        rail_tracks = {}  # 선로 번호 → 그 번호의 선로들 (한 선로가 여러 조각이면 모두)
        for k, v in self.labels.items():
            rail_tracks.setdefault(v, set()).add(k)
        self.track_rail = {}  # 선로별 교량 정의가 걸린 선로 → 선로 번호
        for name, s, e in structure_list.get("bridge", []):
            s, e = max(float(s), lo), min(float(e), hi)
            zones = sorted((rn, max(rs, s), min(re_, e), k) for rn, rs, re_, k in rahmen if rs < e and re_ > s)
            secs = [replace(x, start=max(x.start, s), end=min(x.end, e)) if isinstance(x.spans, (float, type(None)))
                    else _clip_section(x, max(x.start, s), min(x.end, e))
                    for x in self.sections.get(name, []) if x.start < e - 0.5 and x.end > s + 0.5]
            # 선로 번호가 있는 줄: 그 선로를 포함하는 묶음만 따로 배치 (공통 줄 + 그 선로 줄)
            common, special = [], {}
            for x in secs:
                if x.rail is None:
                    common.append(x)
                    continue
                ks = rail_tracks.get(x.rail) or ({x.rail} if x.rail in self.paths else set())
                if not ks or (not variants and 0 not in ks):
                    logging.warning(f"교량 정의 {name} {x.start:g}~{x.end:g}: 선로 번호 {x.rail} 이 "
                                    f"{'없어' if not ks else '단선 템플릿에서는 쓸 수 없어'} 무시합니다.")
                    continue
                if not variants:  # 단선 템플릿: 본선 = 공통
                    common.append(x)
                    continue
                special.setdefault(x.rail, []).append(x)
                for k in ks:
                    self.track_rail[k] = x.rail
            cuts = [z[1:3] for z in zones]
            layouts = [(-1, _layout_zones(name, s, e, spec.span, spec.abutment, cuts, common))]
            for k in sorted(special):
                merged = sorted(common + special[k], key=lambda x: x not in special[k])  # 선로 줄이 뒤(우선)
                layouts.append((k, _layout_zones(name, s, e, spec.span, spec.abutment, cuts, merged)))
            made = self._layout_tracks(layouts, s, e, zones, grouped=bool(variants))
            for k, rows_k in special.items():
                for x in rows_k:
                    if not any(p.kind == "deck" and p.layout == k and p.start < x.end - 1e-6 and p.end > x.start + 1e-6
                               for p in made):
                        there = sorted({self.labels.get(t, t) for p in made if p.kind == "deck"
                                        and p.start < x.end and p.end > x.start for t in self._members(p)})
                        logging.warning(f"교량 정의 {name} {x.start:g}~{x.end:g}: 선로 {x.rail} 이 그 구간 교량에 없어 "
                                        f"무시합니다 (교량 선로: {', '.join(map(str, there))}).")
            self.pieces += made

    # ── 복선 형식: 선로 묶음별 형식 선택 ─────────────────────
    @property
    def overlap_spacing(self):
        """단선교 L·R 를 나란히 놓아도 겹치지 않는 최소 선로 간격"""
        return self.templates["left"].deck_right + self.templates["right"].deck_left

    def _extent(self, variant, side):
        """형식별 상판 끝까지 폭 (side -1 = 왼쪽, +1 = 오른쪽)

        단선교는 그 선로 중심 기준. 복선교는 바깥쪽 선로 기준: 본선 쪽은 본선 중심에서,
        상대 선로 쪽은 상대 선로 중심(템플릿 선로 간격)에서 잰 폭
        """
        t = self.templates[variant]
        width = t.deck_left if side < 0 else t.deck_right
        partner_side = {"double": 1, "double_m": -1}.get(variant)
        return width - self.spec.track_spacing if side == partner_side else width

    def _joining(self, rows):
        """본선 교량에 들어오는 선로: 본선(또는 들어온 선로)과 같은 높이로 _REACH_M 안에 있는 곳이 있는 선로

        (교량 측점 범위 안이라도 멀리 떨어진 다른 노선·도로 등은 뺌) 한 번 들어오면 범위 안 전체에 놓음"""
        joined = {0}
        changed = True
        while changed:
            changed = False
            for k in rows.present:
                if k in joined:
                    continue
                for j in list(joined):
                    both = np.flatnonzero(rows.present[k] & rows.present[j])
                    if not len(both):
                        continue
                    d = rows.pos[k][both] - rows.pos[j][both]
                    if ((np.hypot(d[:, 0], d[:, 1]) <= _REACH_M) & (np.abs(d[:, 2]) <= _LEVEL_M)).any():
                        joined.add(k)
                        changed = True
                        break
        return joined

    def _clusters(self, rows, g, limit, skip=()):
        """grid 칸 g 의 선로 묶음: 같은 높이이고 간격 < limit 인 선로끼리 이음 → [set] (skip 선로 제외)"""
        ks = [k for k in rows.at(g) if k not in skip]
        sets = _Sets()
        for k in ks:
            sets.find(k)
        for i, a in enumerate(ks):
            for b in ks[i + 1:]:
                d = rows.pos[b][g] - rows.pos[a][g]
                if math.hypot(d[0], d[1]) > limit + 1.0:
                    continue
                lat, dz = rows.lateral(a, b, g)
                if abs(dz) <= _LEVEL_M and abs(lat) < limit:
                    sets.union(a, b)
        return sets.groups()

    def _side(self, rows, k, gs, exclude=()):
        """단선교 형식: 가장 가까운 같은 높이 선로가 왼쪽이면 R, 오른쪽이면 L, 없으면 single"""
        best = None
        for g in gs:
            if not rows.present[k][g]:
                continue
            for o in rows.at(g):
                if o == k or o in exclude:
                    continue
                lat, dz = rows.lateral(k, o, g)
                if abs(dz) <= _LEVEL_M and abs(lat) >= _SAME_TRACK_M and abs(lat) <= config.TRACK_PAIR_MAX_M \
                        and (best is None or abs(lat) < abs(best)):
                    best = lat
        if best is None:
            return "single"
        return "left" if best > 0 else "right"

    def _distinct(self, rows, members, ref, g):
        """grid 칸 g 의 묶음 선로 횡거 (ref 기준, 오름차순, 1 m 안 중복은 하나로)"""
        lats = sorted(rows.lateral(ref, k, g)[0] for k in members if rows.present[k][g])
        out = []
        for v in lats:
            if not out or v - out[-1] >= _SAME_TRACK_M:
                out.append(v)
        return out

    def _effective(self, rows, members, gs, count):
        """묶음에서 다른 선로와 늘 겹치는 선로(분기 끝 등, 1 m 안)를 뺀 선로들"""
        kept = []
        for k in sorted(members, key=lambda k: (-count[k], k)):
            dup = kept and all(any(rows.present[j][g] and abs(rows.lateral(j, k, g)[0]) < _SAME_TRACK_M
                                   for j in kept) for g in gs if rows.present[k][g])
            if not dup:
                kept.append(k)
        return set(kept)

    def _cluster_pieces(self, rows, members, gs, base):
        """묶음(members, grid 칸 gs) 하나 → 배치 단위 목록 (base: 경간·교각 BridgePiece)"""
        count = {k: int(rows.present[k][gs].sum()) for k in members}
        members = self._effective(rows, members, gs, count)
        ref = min(members, key=lambda k: (-count[k], k))
        n = max(len(self._distinct(rows, members, ref, g)) for g in gs)
        if n <= 1:
            return [replace(base, variant=self._side(rows, ref, gs, members), track=ref)]
        everywhere = all(count[k] == len(gs) for k in members)
        if n == 2 and len(members) == 2 and everywhere:
            other = next(k for k in members if k != ref)
            lats = [rows.lateral(ref, other, g) for g in gs]
            if all(abs(dz) <= _LEVEL_M and abs(v) < self.overlap_spacing for v, dz in lats):
                variant = "double" if lats[len(lats) // 2][0] > 0 else "double_m"
                return [replace(base, variant=variant, track=ref, partner=other)]
            right = lats[len(lats) // 2][0] > 0
            return [replace(base, variant="left" if right else "right", track=ref),
                    replace(base, variant="right" if right else "left", track=other)]
        lats = [self._distinct(rows, members, ref, g) or [0.0] for g in gs]
        wide = WideDeck(ref, rows.grid[gs], np.array([min(0.0, v[0]) for v in lats]),
                        np.array([max(0.0, v[-1]) for v in lats]), lats, tuple(sorted(members)))
        self.wides.append(wide)
        return [replace(base, variant="wide", track=ref, wide=len(self.wides) - 1)]

    def _span_pieces(self, rows, base, gs, skip=()):
        """경간(또는 교각) 하나: grid 칸들 gs 의 묶음을 합쳐(같은 선로 공유) 묶음마다 배치 단위 (skip: 라멘 선로)"""
        sets = _Sets()
        for g in gs:
            for c in self._clusters(rows, g, self.overlap_spacing, skip):
                c = sorted(c)
                for k in c:
                    sets.find(k)
                for k in c[1:]:
                    sets.union(c[0], k)
        out = []
        for members in sorted(sets.groups(), key=min):
            out += self._cluster_pieces(rows, members, gs, base)
        return out

    def _members(self, p):
        """배치 단위가 덮는 선로들"""
        if p.wide >= 0:
            return set(self.wides[p.wide].members)
        return {p.track} | ({p.partner} if p.partner >= 0 else set())

    def _layout_tracks(self, layouts, start, end, zones=(), grouped=True):
        """교량 하나(본선 측점 start~end)의 배치 단위를 선로 묶음별로

        layouts: [(선로 번호 또는 -1, 배치 단위)] — -1 = 공통 배치, r = 선로 번호 r 의 선로를 포함하는 묶음이
        따르는 배치(선로별 교량 정의, self.track_rail). 묶음에 여러 선로별 배치가 걸리면 번호가 작은 선로 것. 단일 목록도 받음(공통 배치).
        zones: 라멘 구간 [(이름, 시점, 종점, 선로)]. 그 선로를 포함하는 정거장 선로 묶음은 경간·교각 대신 라멘 블록,
        나머지 선로는 보통 교량. grouped=False(단선 템플릿): 본선만"""
        if layouts and isinstance(layouts[0], BridgePiece):
            layouts = [(-1, layouts)]
        layouts = [(k, ps) for k, ps in layouts if any(p.kind == "deck" for p in ps)]
        if not layouts:
            return []
        specials = {k for k, _ in layouts if k >= 0}
        track_rail = getattr(self, "track_rail", {})
        span_grids = {}
        for _, ps in layouts:
            for p in ps:
                if p.kind == "deck" and (p.start, p.end) not in span_grids:
                    n = max(3, int(math.ceil((p.end - p.start) / _SAMPLE_M)) + 1)
                    span_grids[(p.start, p.end)] = np.linspace(p.start, p.end, n)
        grid = np.unique(np.round(np.concatenate(list(span_grids.values())), 6))
        paths = {k: p for k, p in self.paths.items()
                 if k == 0 or (p.s[-1] >= start - 1e-6 and p.s[0] <= end + 1e-6)}
        rows = _RowTracks(paths if grouped else {0: self.path}, grid)
        rows.keep(self._joining(rows))
        out, first, last = [], [], []
        skips = []
        for name, a, b, track in zones:
            track = track if grouped else 0
            members = self._rahmen_members(rows, a, b, track) if grouped else {0}
            self.rahmen_tracks[(name, a, b)] = members
            skips.append((a, b, members))
            made = self._rahmen_pieces(rows, name, a, b, track, members)
            out += made
            first += [p for p in made if p.start <= start + 1e-6]
            last += [p for p in made if p.end >= end - 1e-6]

        def skip_at(lo, hi):
            return set().union(*[m for a, b, m in skips if lo >= a - 1e-6 and hi <= b + 1e-6])

        def owns(key, made):
            """이 배치(key)가 맡는 묶음만"""
            if not specials:
                return made
            keep = []
            for q in made:
                hit = {track_rail[t] for t in self._members(q) if t in track_rail} & specials
                if (min(hit) if hit else -1) == key:
                    keep.append(replace(q, layout=key) if key >= 0 else q)
            return keep

        for key, pieces in layouts:
            for p in pieces:
                if p.kind != "deck":
                    continue
                gs = np.unique([rows.index(s) for s in span_grids[(p.start, p.end)]])
                skip = skip_at(p.start, p.end)
                made = owns(key, self._span_pieces(rows, p, gs, skip) if grouped else
                            ([] if 0 in skip else [p]))
                out += made
                if p.start <= start + 1e-6:
                    first += made
                if p.end >= end - 1e-6:
                    last += made
            for p in pieces:
                if p.kind == "pier":
                    skip = skip_at(p.station, p.station)
                    if grouped:
                        out += owns(key, self._span_pieces(rows, p, np.array([rows.index(p.station)]), skip))
                    elif 0 not in skip:
                        out.append(p)
        for p in layouts[0][1]:
            if p.kind == "abutment":
                near = first if p.direction > 0 else last
                if grouped or any(d.kind == "rahmen" for d in near):
                    out += self._abutments(rows, p, near)
                else:
                    out.append(p)
        return out

    def _rahmen_members(self, rows, a, b, track):
        """라멘 선로: 구간 안에서 track 과 같은 높이로 RAHMEN_GROUP_GAP_M 사슬로 이어지는 선로들 (승강장 사이 포함)"""
        members = {track}
        for g in np.flatnonzero((rows.grid >= a - 1e-6) & (rows.grid <= b + 1e-6)):
            for c in self._clusters(rows, g, config.RAHMEN_GROUP_GAP_M):
                if track in c:
                    members |= c
        return members

    def _rahmen_pieces(self, rows, name, a, b, track, members):
        """라멘 구간 → 블록(길이 rahmen_block 에 가까운 등분)마다 배치 단위. 블록 폭 = 블록 안 가장 바깥 선로 (일정)"""
        n = max(1, int(round((b - a) / self.spec.rahmen_block)))
        edges = np.linspace(a, b, n + 1)
        out = []
        for p, q in zip(edges[:-1], edges[1:]):
            gs = np.flatnonzero((rows.grid >= p - 1e-6) & (rows.grid <= q + 1e-6))
            if not len(gs):
                gs = np.array([rows.index((p + q) / 2)])
            lats = [self._distinct(rows, members, track, g) or [0.0] for g in gs] if track in rows.pos else [[0.0]]
            lo = min(0.0, min(v[0] for v in lats))
            hi = max(0.0, max(v[-1] for v in lats))
            self.wides.append(WideDeck(track, np.array([p, q]), np.array([lo, lo]), np.array([hi, hi]),
                                       [sorted({x for v in lats for x in v})], tuple(sorted(members))))
            out.append(BridgePiece(name, "rahmen", (p + q) / 2, p, q, variant="rahmen", track=track,
                                   wide=len(self.wides) - 1))
        return out

    def _deck_edges(self, rows, deck, ref, g):
        """상판 조각 deck 의 왼쪽·오른쪽 끝 (ref 선로 기준 횡거, 아치는 타이까지)"""
        a, b = self._deck_edges_slab(rows, deck, ref, g)
        if deck.form == "arch":
            a, b = a - self.spec.arch_rib, b + self.spec.arch_rib
        return a, b

    def _deck_edges_slab(self, rows, deck, ref, g):
        t = self.templates[deck.variant]
        base = rows.lateral(ref, deck.track, g)[0] if deck.track != ref else 0.0
        D = self.spec.track_spacing
        if deck.variant == "rahmen":
            w = self.wides[deck.wide]
            return base + w.left[0] - self.rahmen_edge, base + w.right[0] + self.rahmen_edge
        if deck.variant == "wide":
            lo, hi = self.wides[deck.wide].bounds([rows.grid[g]])
            return base + lo[0] - t.deck_left, base + hi[0] + t.deck_right - D
        if deck.variant in ("double", "double_m"):
            lat = rows.lateral(deck.track, deck.partner, g)[0]
            a, b = sorted((0.0, lat))
            if deck.variant == "double":
                return base + a - t.deck_left, base + b + t.deck_right - D
            return base + a - (t.deck_left - D), base + b + t.deck_right
        return base - t.deck_left, base + t.deck_right

    def _abutments(self, rows, piece, decks):
        """교대: 노반이 묶이는 간격(group_limit) 안의 선로들은 그 상판들을 모두 덮는 교대 하나, 멀면 따로"""
        g = rows.index(piece.station)
        fw = self.formation_half_width
        out = []
        for members in sorted(self._clusters(rows, g, self.group_limit + 1e-6), key=min):
            ref = min(members)
            own = [d for d in decks if d.track in members or d.partner in members
                   or (d.wide >= 0 and set(self.wides[d.wide].members) & members)]
            if not own:
                continue
            lo, hi = [], []
            for d in own:
                a, b = self._deck_edges(rows, d, ref, g)
                lo.append(a)
                hi.append(b)
            for k in members:
                lat = rows.lateral(ref, k, g)[0]
                lo.append(lat - fw)
                hi.append(lat + fw)
            main = next((d for d in own if d.track == ref), own[0])
            ab = replace(piece, variant=main.variant, track=main.track, partner=main.partner, wide=main.wide,
                         form=main.form if main.kind == "deck" else piece.form,
                         adj=((main.form, main.end - main.start),) if main.kind == "deck" else piece.adj,
                         left=max(1e-3, -min(lo)), right=max(1e-3, max(hi)))
            if main.track != ref:  # 교대 폭은 ref 기준 → 놓는 선로 기준으로 옮김
                lat = rows.lateral(ref, main.track, g)[0]
                ab = replace(ab, left=max(1e-3, ab.left + lat), right=max(1e-3, ab.right - lat))
            out.append(ab)
            self.abutment_members |= {k for k in members if k > 0}
            if piece.direction > 0:  # 받침은 상판마다
                out += [replace(piece, kind="bearing", variant=d.variant, track=d.track, partner=d.partner,
                                wide=d.wide, form=d.form) for d in own if d is not main]
        return out

    def wide_summary(self):
        """확폭교 구간 로그: 교량·놓는 선로별로 이어진 경간을 묶어 (측점 범위, 선로, 최대 폭)"""
        runs = []
        for p in sorted((p for p in self.pieces if p.kind == "deck" and p.variant == "wide"),
                        key=lambda p: (p.bridge, p.track, p.start)):
            w = self.wides[p.wide]
            if runs and runs[-1][0] == p.bridge and runs[-1][1] == p.track and abs(runs[-1][3] - p.start) < 1e-3:
                r = runs[-1]
                runs[-1] = (r[0], r[1], r[2], p.end, r[4] | set(w.members), max(r[5], float((w.right - w.left).max())),
                            r[6] + 1)
            else:
                runs.append((p.bridge, p.track, p.start, p.end, set(w.members), float((w.right - w.left).max()), 1))
        label = self.labels.get
        return [f"교량 {name}: 확폭교 {s:.0f}~{e:.0f} ({n}경간, 선로 "
                f"{', '.join(str(label(k, k)) for k in sorted(members))}, 바깥 선로 간격 최대 {w:.1f} m)"
                for name, _, s, e, members, w, n in runs]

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
        """교대가 있는 상대 선로 번호 (토공을 교대 뒤 꼭대기 선에서 끝냄)"""
        return sorted(self.abutment_members | {p.track for p in self.pieces if p.kind == "abutment" and p.track > 0})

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
        pts = np.vstack([self.paths[p.track].frames([p.station])[0] for p in self.pieces])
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

    def _partner_lateral(self, piece, stations):
        """복선교 상대 선로 횡거 (놓는 선로 기준, 측점마다)"""
        stations = np.atleast_1d(np.asarray(stations, dtype=np.float64))
        if piece.partner < 0:
            return np.asarray(self.pairing.spacing(stations)) if self.pairing is not None else \
                np.full(len(stations), np.nan)
        p, t = self.paths[piece.track].frames(stations)
        q, _ = self.paths[piece.partner].frames(stations)
        d = q - p
        return d[:, 0] * t[:, 1] - d[:, 1] * t[:, 0]

    def _widen(self, piece, local, stations):
        """복선교: 상대 선로 쪽 절반(|x| > 간격/2)을 실제 선로 간격만큼 옮김. 확폭교: 바깥 선로까지 늘림"""
        spacing = self.spec.track_spacing
        if piece.variant == "wide":
            lo, hi = self.wides[piece.wide].bounds(np.broadcast_to(stations, (len(local),)))
            local = local.copy()
            local[:, 0] = envelope_x(local[:, 0], lo, hi, spacing)
            return local
        if piece.variant not in ("double", "double_m") or (self.pairing is None and piece.partner < 0):
            return local
        sign = 1.0 if piece.variant == "double" else -1.0
        lat = np.abs(np.broadcast_to(self._partner_lateral(piece, np.atleast_1d(stations)), (len(local),)))
        shift = np.where(np.isfinite(lat), lat - spacing, 0.0)
        far = local[:, 0] * sign > spacing / 2
        local = local.copy()
        local[far, 0] += sign * shift[far]
        return local

    def _deck(self, piece):
        if piece.form != "psc":
            return self._form_deck(piece)
        t = self.templates[piece.variant]
        return self._deck_parts(piece, t.deck, piece.start, piece.end)

    def _deck_parts(self, piece, parts, a, b):
        t = self.templates[piece.variant]
        path = self.paths[piece.track]
        out = []
        for part in parts:
            v = part.vertices
            stations = a + _stretch(v[:, 2], t.block_length, b - a)
            origin, tangent = path.frames(stations)
            local = self._widen(piece, v.copy(), stations)
            local[:, 2] = 0.0
            out.append(part.copy_with(_place(local, origin, tangent, self.height)))
        return out

    # ── 상부형식 (STBOX·아치): 템플릿 슬래브 + 코드로 만든 거더 ──────────
    def _slab_edges(self, piece, stations):
        """자른 슬래브 하면의 왼쪽·오른쪽 끝 (놓는 선로 기준 x, 측점마다, 복선·확폭 반영)"""
        t = self.templates[piece.variant]
        _, xl, xr = t.slab()
        stations = np.atleast_1d(np.asarray(stations, dtype=np.float64))
        n = len(stations)
        local = np.zeros((2 * n, 3))
        local[:n, 0], local[n:, 0] = xl, xr
        local = self._widen(piece, local, np.r_[stations, stations])
        return local[:n, 0], local[n:, 0]

    def stbox_depth(self, span):
        return self.spec.stbox_depth or max(config.STBOX_MIN_DEPTH_M, span / config.STBOX_DEPTH_RATIO)

    def _arch_tie(self):
        """아치 타이 (윗면, 아랫면) 레일면 기준"""
        top = 0.8
        return top, top - self.spec.arch_tie

    def _seat(self, piece, form, span):
        """교각·교대 받침면 높이 (레일면 기준 y): 형식별 거더 아래 - 받침"""
        t = self.templates[piece.variant]
        if form == "stbox":
            return t.slab_cut - self.stbox_depth(span) - config.BEARING_M
        if form == "arch":
            return self._arch_tie()[1] - 0.3 - config.BEARING_M
        return t.deck_bottom

    def _form_extent(self, piece, form, station):
        """형식별 거더가 차지하는 x 범위 (교각 코핑이 덮어야 할 폭)"""
        xl, xr = (float(v[0]) for v in self._slab_edges(piece, [station]))
        if form == "stbox":
            n = max(1, int(round((xr - xl) / config.STBOX_PITCH_M)))
            c0, c1 = xl + 0.5 * (xr - xl) / n, xr - 0.5 * (xr - xl) / n
            return c0 - self.spec.stbox_width / 2, c1 + self.spec.stbox_width / 2
        if form == "arch":
            return xl - self.spec.arch_rib, xr + self.spec.arch_rib
        return xl, xr

    def _form_deck(self, piece):
        """슬래브(템플릿 블록 길이마다 이어 붙임) + 형식별 거더"""
        t = self.templates[piece.variant]
        parts, _, _ = t.slab()
        L = piece.end - piece.start
        k = max(1, int(round(L / t.block_length)))
        out = []
        for i in range(k):
            out += self._deck_parts(piece, parts, piece.start + L * i / k, piece.start + L * (i + 1) / k)
        meshes = self._stbox(piece) if piece.form == "stbox" else self._arch(piece)
        out.append(_assemble(meshes, config.STEEL_COLOR))
        return out

    def _stations(self, piece, step=2.5):
        n = max(3, int(math.ceil((piece.end - piece.start) / step)) + 1)
        return np.linspace(piece.start, piece.end, n)

    def _local_box(self, piece, station, box):
        """국소 직육면체(_box) 를 측점 station 에 배치한 (정점, 면, UV)"""
        v, f, uv = box
        origin, tangent = self.paths[piece.track].frames([station])
        return _place(v, origin[0], tangent[0], self.height), f, uv

    def _stbox(self, piece):
        """강박스 거더: 슬래브 폭을 STBOX_PITCH_M 로 나눈 개수의 사다리꼴 박스 + 박스 사이 가로보 + 양 끝 받침"""
        t = self.templates[piece.variant]
        cut, L = t.slab_cut, piece.end - piece.start
        h, w = self.stbox_depth(L), self.spec.stbox_width
        wt = w + 0.6
        st = self._stations(piece)
        xl, xr = self._slab_edges(piece, st)
        n = max(1, int(round(float(np.median(xr - xl)) / config.STBOX_PITCH_M)))
        centers = [xl + (i + 0.5) * (xr - xl) / n for i in range(n)]
        path = self.paths[piece.track]
        meshes = []
        ones = np.ones(len(st))
        for c in centers:
            poly = np.stack([np.column_stack([c - w / 2, ones * (cut - h)]), np.column_stack([c + w / 2, ones * (cut - h)]),
                             np.column_stack([c + wt / 2, ones * cut]), np.column_stack([c - wt / 2, ones * cut])], axis=1)
            meshes += self._sweep(poly, st, path)
        if n > 1:  # 가로보 (약 6 m 마다, 양 끝 포함)
            m = max(2, int(round(L / 6.0)))
            for r in np.linspace(piece.start + 0.3, piece.end - 0.3, m + 1):
                cs = [float(np.interp(r, st, c)) for c in centers]
                for a, b in zip(cs[:-1], cs[1:]):
                    meshes.append(self._local_box(piece, r, _box(a + w / 2, b - w / 2, cut - 0.15 - 0.6 * h, cut - 0.15,
                                                                 -0.15, 0.15)))
        for r, z0, z1 in ((piece.start, 0.3, 1.2), (piece.end, -1.2, -0.3)):  # 받침
            for c in centers:
                x = float(np.interp(r, st, c))
                meshes.append(self._local_box(piece, r, _box(x - 0.5, x + 0.5, cut - h - config.BEARING_M, cut - h,
                                                             z0, z1)))
        return meshes

    def _arch(self, piece):
        """닐슨 아치: 슬래브 양옆 타이 + 그 위 포물선 리브 + 경사 행어(격점 하나 건너 교차) + 격점 가로보 + 리브 사이 브레이싱"""
        sp = self.spec
        t = self.templates[piece.variant]
        cut, L = t.slab_cut, piece.end - piece.start
        rw = sp.arch_rib
        rh = 1.3 * rw
        top, bot = self._arch_tie()
        rise = sp.arch_rise * L
        st = self._stations(piece, 2.0)
        xl, xr = self._slab_edges(piece, st)
        cl, cr = xl - rw / 2, xr + rw / 2
        path = self.paths[piece.track]

        def rib_y(s):
            u = (np.asarray(s, dtype=np.float64) - piece.start) / L
            return top - 0.3 * rh + rise * 4 * u * (1 - u)

        def rect(x0, x1, y0, y1):
            return np.stack([np.column_stack([x0, y0]), np.column_stack([x1, y0]),
                             np.column_stack([x1, y1]), np.column_stack([x0, y1])], axis=1)

        ones = np.ones(len(st))
        yr = rib_y(st)
        meshes = []
        for c in (cl, cr):
            meshes += self._sweep(rect(c - rw / 2, c + rw / 2, ones * bot, ones * top), st, path)       # 타이
            meshes += self._sweep(rect(c - rw / 2, c + rw / 2, yr - rh / 2, yr + rh / 2), st, path)     # 리브
        m = max(4, int(round(L / sp.arch_panel)))
        nodes = piece.start + L * np.arange(m + 1) / m
        xs = {side: np.interp(nodes, st, c) for side, c in (("l", cl), ("r", cr))}
        ry = rib_y(nodes) - rh / 2
        for side in ("l", "r"):
            low = self._world(path, xs[side], np.full(m + 1, top), nodes)
            high = self._world(path, xs[side], ry, nodes)
            for i in range(m + 1):
                for j in (i - 1, i + 1):
                    if 1 <= j <= m - 1:
                        meshes.append(_strut(low[i], high[j], 0.15))
        for i, r in enumerate(nodes):  # 가로보 (양 끝은 단부 가로보)
            a, b = float(xs["l"][i]) + rw / 2, float(xs["r"][i]) - rw / 2
            if i in (0, m):
                z0, z1 = (0.0, 1.2) if i == 0 else (-1.2, 0.0)
                meshes.append(self._local_box(piece, r, _box(a, b, bot - 0.3, cut, z0, z1)))
                for x in (xs["l"][i], xs["r"][i]):  # 받침
                    zb = (0.2, 1.0) if i == 0 else (-1.0, -0.2)
                    meshes.append(self._local_box(piece, r, _box(x - 0.6, x + 0.6, bot - 0.3 - config.BEARING_M,
                                                                 bot - 0.3, *zb)))
            else:
                meshes.append(self._local_box(piece, r, _box(a, b, cut - 0.8, cut, -0.3, 0.3)))
            if 0 < i < m and ry[i] >= sp.arch_clear:  # 리브 사이 수평 브레이싱
                y = ry[i] + rh / 2
                meshes.append(self._local_box(piece, r, _box(float(xs["l"][i]), float(xs["r"][i]), y - 0.35, y + 0.35,
                                                             -0.3, 0.3)))
        return meshes

    def _world(self, path, x, y, s):
        origin, tangent = path.frames(np.asarray(s, dtype=np.float64))
        local = np.column_stack([x, y, np.zeros(len(x))])
        return _place(local, origin, tangent, self.height)

    def _bearings(self, piece):
        """시점 교대 위 받침: 템플릿 교각 부재 중 상판 바닥보다 높은 부재(받침)만 이음부에 배치"""
        if piece.form != "psc":  # 형식별 거더는 받침을 같이 만듦
            return []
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

    def _foot_y(self, foot_xy, origin, t, dy=0.0):
        """기둥 바닥 높이 (템플릿 y): 기둥 바닥·선로 아래 지반 중 가장 낮은 곳 - 근입, 코핑 하단(+ dy)보다 낮게"""
        g = self._ground(np.vstack(foot_xy + [origin[:, :2]]))
        g = g[np.isfinite(g)]
        if not len(g):
            return None
        return min(float(g.min()) - config.BRIDGE_FOOTING_EMBED_M - origin[0, 2] - self.height,
                   t.pier_top_limit + dy)

    def _pier_adjust(self, piece, t):
        """맞닿은 경간이 PSC 가 아니면: (높이 이동 dy, 코핑이 덮을 x 범위 또는 None, 받침대 국소 직육면체 목록)

        코핑 윗면 = 맞닿은 경간 받침면 중 낮은 쪽, 높은 쪽 경간 아래에는 그 차이만큼 받침대"""
        if not piece.adj or all(f == "psc" for f, _ in piece.adj):
            return 0.0, None, []
        seats = [self._seat(piece, f, L) for f, L in piece.adj]
        new = min(seats)
        lo, hi = [], []
        for f, _ in piece.adj:
            a, b = self._form_extent(piece, f, piece.station)
            lo.append(a)
            hi.append(b)
        pedestals = []
        if len(piece.adj) == 2:
            for (f, _), seat, a, b, side in zip(piece.adj, seats, lo, hi, (-1, 1)):
                if seat > new + 0.05:
                    z0, z1 = (-1.2, 0.0) if side < 0 else (0.0, 1.2)
                    pedestals.append(_box(a, b, new, seat, z0, z1, t.concrete_uv_per_m))
        return new - t.deck_bottom, (min(lo), max(hi)), pedestals

    def _pedestal_parts(self, piece, t, boxes, origin, tangent):
        if not boxes:
            return []
        world = [(_place(v, origin, tangent, self.height), f, uv) for v, f, uv in boxes]
        return [_assemble(world, _ABUTMENT_COLOR, t.concrete_texture, 1.0)]

    @staticmethod
    def _stretch_caps(caps, need):
        """코핑 부재 x 를 need 범위(+0.3 m)까지 늘림 [(부재, 국소 정점)]"""
        if need is None or not caps:
            return caps
        x = np.concatenate([l[:, 0] for _, l in caps])
        a, b = float(x.min()), float(x.max())
        na, nb = min(a, need[0] - 0.3), max(b, need[1] + 0.3)
        if (na, nb) == (a, b) or b - a < 1e-6:
            return caps
        out = []
        for part, local in caps:
            local = local.copy()
            local[:, 0] = na + (local[:, 0] - a) * (nb - na) / (b - a)
            out.append((part, local))
        return out

    def _column_centers(self, lats, lo, hi, width, bottom):
        """확폭교 기둥 묶음 중심: 선로 둘씩 가운데(홀수면 마지막 선로), 코핑 하단 안, 겹치면 합침"""
        lats = sorted(lats)
        centers = [(a + b) / 2 for a, b in zip(lats[0::2], lats[1::2])]
        if len(lats) % 2:
            centers.append(lats[-1])
        a, b = bottom[0] + width / 2, bottom[1] - width / 2
        centers = [min(max(c, a), b) if a <= b else (bottom[0] + bottom[1]) / 2 for c in centers]
        merged = []
        for c in sorted(centers):
            if merged and c - merged[-1][0] / merged[-1][1] < width + _COLUMN_GAP_M:
                merged[-1] = (merged[-1][0] + c, merged[-1][1] + 1)
            else:
                merged.append((c, 1))
        return [v / n for v, n in merged]

    def _wide_pier(self, piece):
        """확폭교 교각: 코핑은 상판처럼 바깥 선로까지 늘리고, 기둥은 선로 둘마다 템플릿 기둥(복선교 기둥 묶음)을 반복"""
        t = self.templates["wide"]
        cols, caps = t.pier_split()
        if not cols:
            return []
        wide = self.wides[piece.wide]
        D = self.spec.track_spacing
        lo, hi = (float(v[0]) for v in wide.bounds([piece.station]))
        lats = wide.lats[int(np.argmin(np.abs(wide.stations - piece.station)))]
        origin, tangent = self.paths[piece.track].frames([piece.station])
        dy, need, pedestals = self._pier_adjust(piece, t)
        cap_parts = []
        for part in caps:
            local = part.vertices.copy()
            local[:, 2] -= t.block_length
            local[:, 0] = envelope_x(local[:, 0], lo, hi, D)
            cap_parts.append((part, local))
        cap_parts = self._stretch_caps(cap_parts, need)
        cv = np.vstack([p.vertices for p in cols])
        cx, width = (cv[:, 0].min() + cv[:, 0].max()) / 2, cv[:, 0].max() - cv[:, 0].min()
        y0 = min(float(p.vertices[:, 1].min()) for p in caps) if caps else float(cv[:, 1].max())
        bottom = [envelope_x(np.array(v), lo, hi, D) for v in (cv[:, 0].min(), cv[:, 0].max())]
        if caps:  # 코핑 아래 끝 폭 (늘린 뒤)
            low = np.vstack([l[np.abs(p.vertices[:, 1] - y0) < 0.01] for p, l in cap_parts])
            if len(low):
                bottom = [low[:, 0].min(), low[:, 0].max()]
        centers = self._column_centers(lats, lo, hi, width, bottom)
        col_parts = []
        for c in centers:
            for part in cols:
                local = part.vertices.copy()
                local[:, 2] -= t.block_length
                local[:, 0] += c - cx
                col_parts.append((part, local))
        foot = [_place(l[np.abs(l[:, 1] - t.pier_foot_y) < 0.01], origin[0], tangent[0], self.height)[:, :2]
                for _, l in col_parts]
        foot_y = self._foot_y(foot, origin, t, dy)
        out = []
        for part, local in col_parts:
            foot = np.abs(local[:, 1] - t.pier_foot_y) < 0.01
            local[~foot, 1] += dy
            if foot_y is not None:
                local[foot, 1] = foot_y
            out.append(part.copy_with(_place(local, origin[0], tangent[0], self.height)))
        for _, local in cap_parts:
            local[:, 1] += dy
        y0 += dy
        if need is not None:
            low = np.vstack([l[np.abs(l[:, 1] - y0) < 0.01] for _, l in cap_parts] or [np.zeros((0, 3))])
            if len(low):
                bottom = [low[:, 0].min(), low[:, 0].max()]
        out += [part.copy_with(_place(local, origin[0], tangent[0], self.height)) for part, local in cap_parts]
        out += self._pedestal_parts(piece, t, pedestals, origin[0], tangent[0])
        if caps and len(centers) > 1:  # 늘린 코핑 아래 면 (템플릿은 기둥 윗면이 막고 있어 없음)
            ref = caps[0]
            zs = np.concatenate([l[:, 2] for _, l in cap_parts])
            z0, z1 = float(zs.min()), float(zs.max())
            y = y0 - 0.01
            quad = np.array([[bottom[0], y, z0], [bottom[1], y, z0], [bottom[1], y, z1], [bottom[0], y, z1]])
            faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
            uv = quad[:, [0, 2]] * t.concrete_uv_per_m if ref.uv is not None else None
            out.append(MeshPart(_place(quad, origin[0], tangent[0], self.height), faces,
                                np.ones(2, dtype=bool), uv, ref.color, ref.texture))
        return out

    def _pier(self, piece):
        t = self.templates[piece.variant]
        if not t.pier:
            return []
        if piece.variant == "wide":
            return self._wide_pier(piece)
        origin, tangent = self.paths[piece.track].frames([piece.station])
        dy, need, pedestals = self._pier_adjust(piece, t)
        st = [piece.station]
        if need is None:
            items = [(p, self._widen(piece, p.vertices.copy(), st)) for p in t.pier]
        else:  # 코핑만 늘림 (기둥은 그대로)
            cols, caps = t.pier_split()
            items = [(p, self._widen(piece, p.vertices.copy(), st)) for p in cols] + self._stretch_caps(
                [(p, self._widen(piece, p.vertices.copy(), st)) for p in caps], need)
        locals_ = []
        for part, local in items:
            local = local.copy()
            local[:, 2] -= t.block_length
            locals_.append((part, local))
        foot_xy = []
        for part, local in locals_:
            foot = np.abs(local[:, 1] - t.pier_foot_y) < 0.01
            foot_xy.append(_place(local[foot], origin[0], tangent[0], self.height)[:, :2])
        foot_y = self._foot_y(foot_xy, origin, t, dy)
        out = []
        for part, local in locals_:
            foot = np.abs(local[:, 1] - t.pier_foot_y) < 0.01
            local[~foot, 1] += dy
            if foot_y is not None:
                local[foot, 1] = foot_y
            out.append(part.copy_with(_place(local, origin[0], tangent[0], self.height)))
        return out + self._pedestal_parts(piece, t, pedestals, origin[0], tangent[0])

    def _abutment(self, piece):
        """받침부(교량 쪽) + 흉벽(노반 높이) + 양쪽 날개벽(원추형 사면 꼭대기 선까지)"""
        t = self.templates[piece.variant]
        origin, tangent = self.paths[piece.track].frames([piece.station])
        tangent = tangent[0] * piece.direction
        fw = self.formation_half_width
        wl = piece.left or max(self._extent(piece.variant, -1), fw)
        wr = piece.right or max(self._extent(piece.variant, 1), fw)
        if piece.variant in ("double", "double_m") and not (piece.left or piece.right):
            lat = abs(float(self._partner_lateral(piece, [piece.station])[0]))
            wl, wr = (wl, lat + wr) if piece.variant == "double" else (lat + wl, wr)
        if piece.direction < 0:  # 종점 교대는 진행 방향을 뒤집어 배치하므로 좌우가 바뀜
            wl, wr = wr, wl
        if piece.variant == "rahmen":
            seat = self.rahmen_top - self.spec.rahmen_slab
        elif piece.form != "psc" and piece.adj:
            seat = self._seat(piece, piece.form, piece.adj[0][1])
            a, b = self._form_extent(piece, piece.form, piece.station)
            if piece.direction < 0:
                a, b = -b, -a
            wl, wr = max(wl, -a + 0.3), max(wr, b + 0.3)
        else:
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
        return [body] + (self._bearings(piece) if piece.direction > 0 and piece.form == "psc" else [])

    # ── 라멘 정거장 (라멘고가) ───────────────────────────────
    def _sweep(self, poly, stations, path):
        """단면 다각형(국소 x, y, 닫힌 고리)을 선로를 따라 늘린 기둥꼴: (정점, 삼각형, UV(m)) 목록, 양 끝 막음

        면은 BVE 국소좌표 규칙(템플릿과 같음)으로 바깥이 앞면: 다각형은 반시계로 맞추고 옆면 법선 = (q_y, -q_x)."""
        poly = np.asarray(poly, dtype=np.float64)
        first = poly if poly.ndim == 2 else poly[0]
        if np.sum(first[:, 0] * np.roll(first[:, 1], -1) - np.roll(first[:, 0], -1) * first[:, 1]) < 0:
            poly = poly[..., ::-1, :]  # 시계 방향 → 반시계
        origin, tangent = path.frames(stations)
        n = len(stations)
        polys = np.broadcast_to(poly, (n,) + poly.shape[-2:]) if poly.ndim == 2 else poly
        m = polys.shape[1]
        ring = np.concatenate([polys, polys[:, :1]], axis=1)
        per = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(ring[0], axis=0), axis=1))]
        local = np.zeros((n, m + 1, 3))
        local[:, :, :2] = ring
        world = _place(local.reshape(-1, 3), np.repeat(origin, m + 1, axis=0),
                       np.repeat(tangent, m + 1, axis=0), self.height)
        along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(origin[:, :2], axis=0), axis=1))]
        uv = np.column_stack([np.repeat(along, m + 1), np.tile(per, n)])
        i, j = np.meshgrid(np.arange(n - 1), np.arange(m), indexing="ij")
        a = (i * (m + 1) + j).ravel()
        faces = np.vstack([np.column_stack([a, a + m + 2, a + m + 1]), np.column_stack([a, a + 1, a + m + 2])])
        out = [(world, faces, uv)]
        fan = np.array([(0, k, k + 1) for k in range(1, m - 1)], dtype=np.int64)
        for k in (0, n - 1):  # 시점 막음은 뒤(-z), 종점 막음은 앞(+z)
            cap = np.zeros((m, 3))
            cap[:, :2] = polys[k]
            out.append((_place(cap, origin[k], tangent[k], self.height), fan[:, ::-1] if k == 0 else fan,
                        polys[k].copy()))
        return out

    def _rahmen_columns(self, lo, hi):
        """기둥 가로 위치: 바깥 선로 사이를 최대 간격 이하로 고르게 (좁으면 가운데 하나)"""
        c, cross = self.spec.rahmen_col, self.spec.rahmen_col_cross
        if hi - lo < 2 * c + 0.5:
            return [(lo + hi) / 2]
        n = max(2, int(math.ceil((hi - lo) / cross)) + 1)
        return list(np.linspace(lo, hi, n))

    def _rahmen(self, piece):
        """라멘 블록: 슬래브(+방호벽) + 기둥 줄마다 가로보 + 기둥 열마다 세로보 + 기둥 (지반 아래 근입까지)

        폭 = 블록 안 가장 바깥 선로 ± rahmen_edge, 기둥 줄 = 블록을 rahmen_col_long 에 가까운 등분의 가운데"""
        sp = self.spec
        w = self.wides[piece.wide]
        lo, hi = float(w.left[0]), float(w.right[0])
        xl, xr = lo - self.rahmen_edge, hi + self.rahmen_edge
        top, ts, bh, c = self.rahmen_top, sp.rahmen_slab, sp.rahmen_beam, sp.rahmen_col
        beam_bottom = top - ts - bh
        path = self.paths[piece.track]
        xs = self._rahmen_columns(lo, hi)
        n = max(2, int(math.ceil((piece.end - piece.start) / 2.5)) + 1)
        st = np.linspace(piece.start, piece.end, n)

        def rect(x0, x1, y0, y1):
            return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

        polys = [rect(xl, xr, top - ts, top)]
        if sp.rahmen_parapet > 0:
            polys += [rect(xl, xl + 0.3, top, top + sp.rahmen_parapet), rect(xr - 0.3, xr, top, top + sp.rahmen_parapet)]
        if bh > 0:
            polys += [rect(x - c / 2, x + c / 2, beam_bottom, top - ts) for x in xs]
        meshes = []
        for poly in polys:
            meshes += self._sweep(poly, st, path)
        m = max(1, int(round((piece.end - piece.start) / sp.rahmen_col_long)))
        for r in piece.start + (piece.end - piece.start) * (np.arange(m) + 0.5) / m:
            origin, tangent = path.frames([r])
            feet = _place(np.array([[x, 0.0, 0.0] for x in xs]), origin[0], tangent[0], self.height)
            g = self._ground(feet[:, :2])
            boxes = [_box(xl, xr, beam_bottom, top - ts, -c / 2, c / 2)] if bh > 0 else []
            for x, gz in zip(xs, g):
                foot = beam_bottom - 8.0 if not np.isfinite(gz) else \
                    gz - config.BRIDGE_FOOTING_EMBED_M - origin[0, 2] - self.height
                foot = min(foot, beam_bottom - 0.5)
                boxes.append(_box(x - c / 2, x + c / 2, foot, beam_bottom if bh > 0 else top - ts, -c / 2, c / 2))
            for v, f, uv in boxes:
                meshes.append((_place(v, origin[0], tangent[0], self.height), f, uv))
        t = self.templates["rahmen"]
        k = t.concrete_uv_per_m
        verts, faces, uvs, off = [], [], [], 0
        for v, f, uv in meshes:
            verts.append(v)
            faces.append(f + off)
            uvs.append(uv * k)
            off += len(v)
        faces = np.vstack(faces)
        if t.concrete_texture:
            return [MeshPart(np.vstack(verts), faces, np.ones(len(faces), dtype=bool), np.vstack(uvs),
                             (255, 255, 255, 255), t.concrete_texture)]
        return [MeshPart(np.vstack(verts), faces, np.ones(len(faces), dtype=bool), None, _ABUTMENT_COLOR, None)]

    def form_summary(self):
        """상부형식 구간 로그: 교량·형식별로 이어진 본선(놓는 선로 0 또는 첫 선로) 경간"""
        out = []
        for name in self.sections:
            keys = sorted({p.layout for p in self.pieces if p.kind == "deck" and p.bridge == name})
            for key in keys:
                out.append(self._form_line(name, key, len(keys) > 1))
        return out

    def _form_line(self, name, key, labelled):
        """교량 하나·배치 하나의 형식별 경간 줄"""
        decks = sorted({(p.start, p.end, p.form) for p in self.pieces
                        if p.kind == "deck" and p.bridge == name and p.layout == key})
        runs = []
        for a, b, f in decks:
            if runs and runs[-1][2] == f and abs(runs[-1][1] - a) < 1e-6:
                runs[-1][1] = b
                runs[-1][3].append(b - a)
            else:
                runs.append([a, b, f, [b - a]])
        text = ", ".join(f"{FORMS[f]} {a:.0f}~{b:.0f} ({_spans_text(ls)})" for a, b, f, ls in runs)
        if not labelled:
            return f"교량 {name}: {text}"
        who = "공통" if key < 0 else f"선로 {key} 묶음"
        return f"교량 {name} ({who}): {text}"

    def rahmen_summary(self):
        """라멘 구간 로그: (이름, 측점 범위, 블록 수, 선로, 폭 범위)"""
        out = []
        for (name, a, b), members in self.rahmen_tracks.items():
            blocks = [p for p in self.pieces if p.kind == "rahmen" and p.bridge == name and a - 1e-6 <= p.start
                      and p.end <= b + 1e-6]
            if not blocks:
                continue
            widths = [float(self.wides[p.wide].right[0] - self.wides[p.wide].left[0]) + 2 * self.rahmen_edge
                      for p in blocks]
            label = self.labels.get
            out.append(f"라멘 {name}: {a:.0f}~{b:.0f} 블록 {len(blocks)}개, 선로 "
                       f"{', '.join(str(label(k, k)) for k in sorted(members))}, 슬래브 폭 "
                       f"{min(widths):.1f}~{max(widths):.1f} m")
        return out

    def build(self, pieces):
        """배치 단위 목록 → 재질별로 합친 세계좌표 MeshPart 목록"""
        groups = {}
        for piece in pieces:
            parts = {"deck": self._deck, "pier": self._pier, "abutment": self._abutment,
                     "bearing": self._bearings, "rahmen": self._rahmen}[piece.kind](piece)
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
    track_paths, labels = None, {0: 0}
    if variants is not None and tracks is not None:
        track_paths = {}
        for k, al in enumerate(tracks[1:], start=1):
            try:
                track_paths[k] = _track_path(al)
            except ValueError:  # 점이 하나뿐인 선로
                continue
            no = next((r.railindex for r in al.raildata if r), None)
            labels[k] = k if no is None else no
    sections = None
    if spec.detail_path:
        from structure.structure_io import parse_bridge_detail
        sections = match_sections(structure_list["bridge"], parse_bridge_detail(spec.detail_path))
    builder = BridgeBuilder(template, spec, path, structure_list, ground_fn, formation_half_width, fill_ratio,
                            formation_slope, variants=variants, pairing=pairing, track_paths=track_paths,
                            labels=labels, sections=sections)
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
                 "left": "단선교 L", "right": "단선교 R", "wide": "확폭교"}
        logging.info(f"{spec.KINDS[spec.kind]} 교량 형식: " + ", ".join(f"{names[k]} {v}경간" for k, v in sorted(counts.items())))
        for line in builder.wide_summary():
            logging.info(line)
    for line in builder.form_summary() + builder.rahmen_summary():
        logging.info(line)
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

