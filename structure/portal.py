"""터널 갱문 생성: 갱구부 CSV 객체 배치 + 갱구부 사면(압성토 / 절토)

템플릿 (OpenBVE CSV 객체, x=오른쪽 y=위 z=진행, 원점 = 궤도 중심 레일면)
- z = 0 이 터널 시점 갱구면, 갱문(경사형 후드)은 z < 0 쪽(터널 밖)으로 hood_length 만큼 나옴
- 시점은 갱구부.csv, 종점은 좌우가 반전된 갱구부M.csv 를 180° 돌려 배치
- 템플릿에 들어 있는 지형(사면) 덩어리는 완전히 제거
  (grass 텍스처 또는 폭이 ±15 m 를 넘는 메쉬)

갱구부 사면 (설정 slope_ratio, 기본 1:1.5 = 템플릿 값)
- 경사형 갱문의 테두리는 갱문 끝(toe)을 지나는 1:n 평면 위에 있습니다. 되메우기 평면은 이 평면을
  터널 쪽으로 setback(기본 1 m) 물린 평면이라 갱문 테두리가 그만큼 밖으로 나옵니다.
  되메우기 평면이 노반 끝 높이와 만나는 측점(힌지)에서 본선 토공이 끝나고,
  평면은 갱구면 위 토피(cover)를 확보하는 높이(꼭대기 선)까지 올라갑니다.
  평면 중 갱문 단면 안쪽(갱문 테두리 아래)은 비워 둡니다.
- 평면 좌/우 끝선과 꼭대기 선에서 바깥으로 지반 단면을 따라 절토/성토 사면
  (좌 옆 → 좌 1/4 원 → 꼭대기 → 우 1/4 원 → 우 옆, 교대 원추형 사면과 같은 계산)
  힌지 단면(옆 방향 첫 단면)은 토공 표준횡단으로 계산해 토공 사면 끝 단면과 맞춤
- 지형은 사면 끝 선으로 둘러싼 범위를 깎음

터널 세트 (PortalSpec.kind, TUNNEL_SETS): 갱문 하나 + 라이닝 블록(25 m) 템플릿 묶음
- 예: 고속철도 복선 D=5.0 (경부, assets/tunnel/hsr_d5). 원점 = 왼쪽 선로, 오른쪽 선로 +D
- 종점 갱문은 시점 갱문을 좌우 반전해 씀. 본선이 오른쪽 선로(상대 선로가 왼쪽)면 한 번 더 반전
- 상대 선로 간격이 D 와 다르면 상대 선로 쪽(|x| > D/2)을 그 차이만큼 옮겨 넓힘
- 템플릿 텍스처는 모두 기본 콘크리트로 덮어씀(UV 다시 계산)
- 갱구부 사면 힌지는 묶인 노반 폭(선로0 반폭 / 상대 선로 바깥 반폭)

트랙 좌표 z 는 노반 중심 표고이고 레일면은 그보다 config.RAIL_TO_FORMATION_M 위입니다.
"""
import logging
import math
import os
from dataclasses import dataclass, replace

import numpy as np
import shapely
from shapely import Polygon

import config
from corridor.abutment_cone import _ray_ground
from corridor.cross_section import backfill_profile
from corridor.track_corridor import slope_grid_mesh
from structure.bridge import BridgePairing, TrackPath, _place, _track_path, make_pairing
from structure.csv_object import MeshPart, load_csv_object, retexture
from structure.tunnel_lining import (LiningTemplate, _uv_scale, lining_pieces, place_blocks, sweep,
                                     tunnel_section)

_TERRAIN_HALF_WIDTH_M = 15.0  # 이보다 넓은 템플릿 메쉬는 지형(사면)으로 보고 제거
_SIDE_STEP_M = 1.0            # 평면 끝선을 따라 옆 사면 단면 간격
_TOP_STEP_M = 2.0             # 꼭대기 선을 따라 단면 간격
_ARC_STEPS = 6                # 1/4 원 분할 수
_FACE_X_STEP_M = 0.25         # 갱문 테두리를 따라 평면 열 간격
_BEVEL_OVERHANG_M = 1.0       # 경사 절단 갱문: 아치 꼭대기가 갱구면 밖으로 나오는 길이
_JOIN_TOL_M = 5.0             # 터널 끝이 다른 터널 시점과 이 거리 안이면 맞붙은 것으로 봄 (갱문 없음)
_BRANCH_STEP_M = 5.0          # 분기 선로 판정 측점 간격
_BRANCH_REACH_M = 60.0        # 터널 안 분기 선로를 찾는 횡 거리
_BRANCH_LEVEL_M = 2.0         # 같은 높이로 보는 선로 높이 차
_BRANCH_MIN_RUN_M = 10.0      # 이보다 짧은 단선·확폭 구간은 앞 구간에 붙임
_DETAIL_REACH_M = 200.0       # 터널구간 분기단선·단선병렬 선로를 찾는 횡 거리
_WIDEN_TOL_M = 0.3            # 포락 폭이 보통 복선 단면보다 이만큼 넓어야 확폭
_REF_TIE_M = 0.3              # 확폭 기준선 자동 선택: 곧기 차이가 이 안이면 a선 우선


# 터널 세트: 갱문(시점 기준, 종점은 반전) + 라이닝 블록 + 덮어쓸 텍스처, 템플릿 선로 간격 D
# 파일 경로는 dir 기준 (다른 세트 파일도 "../세트/파일" 로 재사용 가능)
# single: 상·하선이 벌어진(노반 묶음 밖) 터널에 선로마다 놓을 단선 세트
# fit: 갱문을 라이닝 단면에 맞추는 변형 (x 원본점, ((변형 후 높이 y, x 대상점), ...), y 배율). 없으면 그대로
#      x 는 대응점 사이 꺾은선, 대상점은 높이별로 줄 수 있음(사이는 선형 보간: 아래로 좁아지는 벽 등)
_TUNNEL_DIR = os.path.join(config.ASSETS_DIR, "tunnel")
TUNNEL_SETS = {
    "hsr_d5": dict(label="고속철도 복선 D=5.0 (경부)", dir=os.path.join(_TUNNEL_DIR, "hsr_d5"),
                   portal="portal.csv", lining="lining.csv", texture="Polished Concrete New.jpg", spacing=5.0,
                   single="hsr_single"),
    # 호남: 경부 갱문을 호남 라이닝 안쪽 단면(벽 -4.23 / 9.03, 아치 꼭대기 8.75, D=4.8)에 맞춰 줄여 씀
    "hsr_d48": dict(label="고속철도 복선 D=4.8 (호남)", dir=os.path.join(_TUNNEL_DIR, "hsr_d48"),
                    portal="../hsr_d5/portal.csv", lining="lining.csv",
                    texture="../hsr_d5/Polished Concrete New.jpg", spacing=4.8,
                    fit=((-4.6, 0.0, 5.0, 9.6), ((0.0, (-4.23, 0.0, 4.8, 9.03)),), 8.75 / 9.09),
                    single="hsr_single"),
    # 고속철도 단선(L): 통로가 왼쪽. 상대 선로가 왼쪽이면 반전(R).
    # 갱문 템플릿이 없어 라이닝 블록을 갱구면 밖으로 이어 1:n(갱구부 사면 기울기) 경사면으로 잘라 만듦
    "hsr_single": dict(label="고속철도 단선 (L/R)", dir=os.path.join(_TUNNEL_DIR, "hsr_single"),
                       portal="lining.csv", lining="lining.csv", bevel=True,
                       texture="../hsr_d5/Polished Concrete New.jpg", spacing=0.0, single_bore=True),
    # 일반철도 복선 D=4.3: 갱문(10 m, 라이닝과 같은 단면) + 라이닝 블록. 원점 = 왼쪽 선로, 오른쪽 +4.3 m
    "gen_d43": dict(label="일반철도 복선 D=4.3", dir=os.path.join(_TUNNEL_DIR, "gen_d43"),
                    portal="portal.csv", lining="lining.csv", texture="../hsr_d5/Polished Concrete New.jpg",
                    spacing=4.3, single="gen_single"),
    # 일반철도 단선: 저장소 기본 갱문(충남선 등에서 쓰던 portal_start.csv, 종점 = 반전). 라이닝은 갱문 단면을 늘려 만듦
    # 원본 텍스처 유지. 상대 선로가 왼쪽이면 좌우 반전(R)
    "gen_single": dict(label="일반철도 단선 (기본 갱문)", dir=_TUNNEL_DIR, portal="portal_start.csv", lining="",
                       texture="", spacing=0.0, single_bore=True),
}


@dataclass(frozen=True)
class PortalSpec:
    """갱문 생성 설정 (템플릿 경로가 비어 있으면 만들지 않음)"""
    start_template: str = ""
    end_template: str = ""
    cover: float = config.PORTAL_DEFAULT_COVER_M  # 갱구면에서 갱문 꼭대기 위 최소 토피 (m)
    setback: float = config.PORTAL_DEFAULT_SETBACK_M  # 되메우기 사면을 갱문 경사 시점에서 터널 쪽으로 물린 거리 (m)
    slope_ratio: float = 1.5  # 갱구부 사면 기울기 1:n (절토/성토 공통, 템플릿 값)
    lining: bool = True       # 갱구면 사이 터널 내부(라이닝) 생성
    kind: str = "single"      # "single" = 시점/종점 템플릿 직접 지정, 그 밖은 TUNNEL_SETS 이름
    lining_template: str = ""  # 라이닝 블록 템플릿 (비우면 갱문 단면을 늘려 만듦)
    mirror_end: bool = False   # 종점 갱문 = 시점 템플릿 좌우 반전
    texture: str = ""          # 모든 부재 텍스처를 이 파일로 덮어씀
    track_spacing: float = 0.0  # 복선 템플릿의 선로 간격 D (0 = 단선 템플릿, 넓힘 없음)
    portal_fit: tuple = ()     # 갱문 변형 (x 원본점, ((높이, x 대상점), ...), y 배율), TUNNEL_SETS 의 fit
    single_bore: bool = False  # 단선 터널 세트: 상대 선로 쪽(거리 무관)에 따라 L/R 반전만, 넓힘 없음
    portal_bevel: bool = False  # 갱문 = 시점 템플릿(라이닝 블록)을 1:slope_ratio 경사면으로 자른 것
    single_set: str = ""        # 상·하선이 벌어진 터널에 선로마다 놓을 단선 세트 (TUNNEL_SETS 이름)
    widen_crown_max: float = 0.0  # 확폭 터널 최대 천장 높이 (레일면 기준 안쪽 꼭대기, 0 = 제한 없음)
    widen_step: float = config.TUNNEL_WIDEN_STEP_M  # 계단식 확폭: 단면 폭이 이만큼 바뀔 때마다 단차 (0 = 연속 확폭)
    # 확폭 기준선: auto(구간마다 a·b·c 중 실제 좌표에서 가장 곧은 선, GUI 는 이것만) / a / b / c (테스트·고정용)
    widen_ref: str = "auto"

    WIDEN_REFS = {"auto": "자동", "a": "a선 기준 (선로0 쪽 벽 고정)",
                  "b": "b선 기준 (상대선 쪽 벽 고정)", "c": "c 기준 (가운데 고정, 양측 대칭)"}

    KINDS = {"single": "기본 템플릿", **{k: v["label"] for k, v in TUNNEL_SETS.items()}}

    @classmethod
    def from_set(cls, kind, **kwargs):
        """터널 세트 이름 → 설정 ("single" 이면 kwargs 그대로)"""
        if kind == "single":
            return cls(**kwargs)
        if kind not in TUNNEL_SETS:
            raise ValueError(f"터널 형식이 올바르지 않습니다: {kind}")
        t = TUNNEL_SETS[kind]

        def path(name):
            return os.path.normpath(os.path.join(t["dir"], name)) if name else ""
        portal = path(t["portal"])
        kwargs = {k: v for k, v in kwargs.items() if k not in ("start_template", "end_template")}
        return cls(start_template=portal, end_template=portal, kind=kind, mirror_end=True,
                   lining_template=path(t["lining"]), texture=path(t["texture"]),
                   track_spacing=t["spacing"], portal_fit=t.get("fit", ()),
                   single_bore=t.get("single_bore", False), portal_bevel=t.get("bevel", False),
                   single_set=t.get("single", ""), **kwargs)

    @property
    def enabled(self):
        return bool(self.start_template and self.end_template)

    def validate(self):
        for name in ("cover", "slope_ratio", "setback", "widen_crown_max", "widen_step"):
            v = getattr(self, name)
            if not math.isfinite(v) or v < 0 or (name == "slope_ratio" and v == 0):
                raise ValueError(f"갱문 {name} 값이 올바르지 않습니다: {v}")
        if self.widen_ref not in self.WIDEN_REFS:
            raise ValueError(f"확폭 기준선이 올바르지 않습니다: {self.widen_ref}")
        if self.enabled:
            for path in (self.start_template, self.end_template, self.lining_template, self.texture):
                if path and not os.path.isfile(path):
                    raise ValueError(f"갱문 템플릿 파일이 없습니다: {path}")
        return self

    def describe(self):
        if not self.enabled:
            return "갱문 생성 안 함"
        name = f"{self.KINDS.get(self.kind, self.kind)}, " if self.kind != "single" else ""
        return (f"{name}갱문 토피 {self.cover:g} m, 갱구부 사면 1:{self.slope_ratio:g}, "
                f"되메우기 이격 {self.setback:g} m, 터널 내부 {'생성' if self.lining else '안 함'}")


def _upper_hull(points):
    """(x, y) 점들의 위쪽 볼록 껍질 (x 오름차순)"""
    top = {}
    for x, y in points:  # 같은 x 는 가장 높은 점만 (np.interp 용 x 오름차순)
        k = round(float(x), 4)
        top[k] = max(top.get(k, -np.inf), float(y))
    pts = sorted(top.items())
    hull = []
    for p in pts:
        while len(hull) >= 2:
            (ax, ay), (bx, by) = hull[-2], hull[-1]
            if (bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax) >= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    return np.array(hull)


class PortalTemplate:
    """지형 덩어리를 뺀 갱문 템플릿과 배치에 필요한 치수"""

    def __init__(self, parts, source_dir="", name=""):
        self.source_dir = source_dir
        self.name = name
        self.parts, dropped = [], []
        for p in parts:
            wide = np.abs(p.vertices[:, 0]).max() > _TERRAIN_HALF_WIDTH_M
            if "grass" in (p.texture or "").lower() or wide:
                dropped.append(p)
            else:
                self.parts.append(p)
        if dropped:
            logging.info(f"갱문 템플릿 {name}: 지형(사면) 메쉬 {len(dropped)}개 제거 "
                         f"({', '.join(str(p.texture or p.color) for p in dropped)})")
        if not self.parts:
            raise ValueError(f"갱문 템플릿에 갱문 메쉬가 없습니다: {name}")
        v = np.vstack([p.vertices for p in self.parts])
        self.hood_length = float(max(0.0, -v[:, 2].min()))
        self.top = float(v[:, 1].max())
        toe = v[:, 2] < v[:, 2].min() + 0.01
        self.toe_y = float(v[toe, 1].max())
        self.x_left, self.x_right = float(v[:, 0].min()), float(v[:, 0].max())
        # 갱문 바깥 윤곽 (갱구면 쪽 완전한 단면의 위쪽 껍질)
        ring = v[v[:, 2] > v[:, 2].max() - 0.01]
        self.outline = _upper_hull(ring[:, :2] if len(ring) >= 3 else v[:, :2])

    def top_at(self, x):
        """갱문 바깥 윤곽의 높이 (레일면 기준), 갱문 폭 밖은 nan (끝 1 mm 는 허용)"""
        ox = self.outline[:, 0]
        x = np.asarray(x, dtype=np.float64)
        y = np.interp(np.clip(x, ox[0], ox[-1]), ox, self.outline[:, 1])
        return np.where((x < ox[0] - 1e-3) | (x > ox[-1] + 1e-3), np.nan, y)

    @classmethod
    def load(cls, path):
        parts = load_csv_object(path)
        if not parts:
            raise ValueError(f"갱문 템플릿에 메쉬가 없습니다: {path}")
        return cls(parts, os.path.dirname(os.path.abspath(path)), os.path.basename(path))

    def with_parts(self, parts, name=None):
        return PortalTemplate(parts, self.source_dir, name or self.name)

    def retextured(self, texture, uv_per_m):
        """모든 부재를 한 텍스처로 (UV 다시 계산)"""
        return self.with_parts([retexture(p, texture, uv_per_m) for p in self.parts])

    def transformed(self, fn, flip):
        """정점 x 변환 fn(x) (좌우 반전·넓힘), flip 이면 면 방향 뒤집음"""
        parts = []
        for p in self.parts:
            v = p.vertices.copy()
            v[:, 0] = fn(v[:, 0])
            parts.append(replace(p, vertices=v, faces=p.faces[:, ::-1].copy() if flip else p.faces))
        return self.with_parts(parts)

    def mirrored(self):
        return self.transformed(lambda x: -x, True)

    def fitted(self, x_src, levels, y_scale):
        """갱문을 라이닝 단면에 맞춤: y 는 배율(레일면 0 고정), x 는 원본점 → 대상점 꺾은선
        (양 끝 바깥은 끝 구간 기울기로 연장). levels = ((변형 후 높이, x 대상점), ...) 높이 사이는 선형 보간"""
        xs = np.asarray(x_src, dtype=np.float64)
        ly = np.array([y for y, _ in levels], dtype=np.float64)
        lx = np.array([d for _, d in levels], dtype=np.float64)
        if (len(xs) < 2 or lx.ndim != 2 or lx.shape[1] != len(xs) or np.any(np.diff(xs) <= 0)
                or np.any(np.diff(lx, axis=1) <= 0) or np.any(np.diff(ly) <= 0)):
            raise ValueError(f"갱문 변형 대응점이 올바르지 않습니다: {x_src} → {levels}")

        def fx(x, y):
            # 정점마다 그 높이의 대상점 (n, k)
            xd = np.column_stack([np.interp(y, ly, lx[:, j]) for j in range(len(xs))])
            out = np.empty_like(x)
            for j in range(len(xs) - 1):
                lo = -np.inf if j == 0 else xs[j]
                hi = np.inf if j == len(xs) - 2 else xs[j + 1]
                m = (x >= lo) & (x <= hi) if j == 0 else (x > lo) & (x <= hi)
                t = (x[m] - xs[j]) / (xs[j + 1] - xs[j])
                out[m] = xd[m, j] + t * (xd[m, j + 1] - xd[m, j])
            return out
        parts = []
        for p in self.parts:
            v = p.vertices.copy()
            v[:, 1] *= y_scale
            v[:, 0] = fx(v[:, 0], v[:, 1])
            parts.append(replace(p, vertices=v))
        return self.with_parts(parts)

    def texture_files(self):
        names = {p.texture for p in self.parts if p.texture}
        return sorted(os.path.join(self.source_dir, n) for n in names)


def _clip_triangles(verts, faces, f):
    """삼각형을 f(정점) >= 0 쪽만 남기고 자름 (정점 열 전체를 선형 보간: xyz + uv 등)"""
    out_v, out_f = [], []
    for tri in faces:
        poly = verts[tri]
        d = f(poly)
        if (d >= 0).all():
            kept = list(poly)
        elif (d < 0).all():
            continue
        else:
            kept = []
            for i in range(3):
                a, b, da, db = poly[i], poly[(i + 1) % 3], d[i], d[(i + 1) % 3]
                if da >= 0:
                    kept.append(a)
                if (da >= 0) != (db >= 0):
                    kept.append(a + (b - a) * (da / (da - db)))
        base = len(out_v)
        out_v += kept
        out_f += [(base, base + k, base + k + 1) for k in range(1, len(kept) - 1)]
    cols = verts.shape[1]
    return (np.array(out_v, dtype=np.float64).reshape(-1, cols),
            np.array(out_f, dtype=np.int64).reshape(-1, 3))


def bevel_portal(path, slope=1.5, crown_overhang=1.0, block_length=25.0):
    """라이닝 블록을 갱구면(z = 0) 밖으로 이어 1:slope 경사면으로 자른 경사형 갱문

    경사면은 블록 꼭대기(바깥 아치 정점)에서 crown_overhang 만큼 밖(z = -crown_overhang)을 지나고,
    아래로 1 : slope 로 내려가며 밖으로 나감: z_rim(y) = -crown_overhang - slope × (top - y).
    잘린 테두리는 블록 끝 단면 면(z = 0 의 면)을 경사면 위로 옮겨 만듦. 블록 길이를 넘으면 블록을 이어 붙임.
    블록 전체 길이에 걸치지 않는 부재(벽 부착물 등)는 뺌.
    """
    parts = load_csv_object(path)
    L, tol = float(block_length), 0.01
    full = [p for p in parts if p.vertices[:, 2].min() < tol and p.vertices[:, 2].max() > L - tol]
    if not full:
        raise ValueError(f"라이닝 블록에 전체 길이 부재가 없습니다: {path}")
    top = max(float(p.vertices[:, 1].max()) for p in full)
    bottom = min(float(p.vertices[:, 1].min()) for p in full)
    reach = crown_overhang + slope * (top - bottom)  # 갱문 길이 (갱구면 ~ 바닥 끝)
    n = int(np.ceil(reach / L - 1e-9))

    def z_rim(y):
        return -crown_overhang - slope * (top - y)
    outward = np.array([0.0, slope, -1.0])  # 경사면 바깥 (위·터널 밖) 방향
    out = []
    for p in full:
        tri = p.vertices[p.faces]
        z = tri[:, :, 2]
        cap0 = (np.abs(z) < tol).all(axis=1)
        cap = cap0 | (np.abs(z - L) < tol).all(axis=1)
        uv = p.uv if p.uv is not None else np.zeros((len(p.vertices), 2))
        cols = np.column_stack([p.vertices, uv])
        verts, faces = [], []
        for k in range(n):  # 블록을 갱구면 밖으로 k 번째 (z: -(k+1)L ~ -kL)
            v = cols.copy()
            v[:, 2] -= (k + 1) * L
            cv, cf = _clip_triangles(v, p.faces[~cap], lambda q: q[:, 2] - z_rim(q[:, 1]))
            faces.append(cf + sum(len(a) for a in verts))
            verts.append(cv)
        # 테두리: 블록 끝 단면(z = 0) 면을 경사면 위로
        rim_f = p.faces[cap0]
        if len(rim_f):
            rv = cols[np.unique(rim_f)].copy()
            idx = {int(i): j for j, i in enumerate(np.unique(rim_f))}
            rf = np.array([[idx[int(i)] for i in t] for t in rim_f])
            rv[:, 2] = z_rim(rv[:, 1])
            tr = rv[rf][:, :, :3]
            nrm = np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0])
            rf = np.where((nrm @ outward < 0)[:, None], rf[:, ::-1], rf)
            faces.append(rf + sum(len(a) for a in verts))
            verts.append(rv)
        allv, allf = np.vstack(verts), np.vstack(faces)
        out.append(MeshPart(allv[:, :3], allf, np.zeros(len(allf), dtype=bool),
                            allv[:, 3:5] if p.uv is not None else None, p.color, p.texture))
    return PortalTemplate(out, os.path.dirname(os.path.abspath(path)), os.path.basename(path) + " (경사 절단)")


@dataclass(frozen=True)
class Portal:
    tunnel: str
    station: float  # 갱구면 측점
    sign: int       # +1 = 시점(터널이 진행 방향 앞), -1 = 종점
    track: int = 0  # 선로 번호 (tracks 인덱스, 0 = 본선)


class PortalBuilder:
    """터널 목록 → 갱문 배치와 갱구부 사면"""

    def __init__(self, spec, start_template, end_template, path, structure_list, section,
                 formation_half_width=4.0, pairing=None, lining_template=None, track=0, joined=(),
                 envelope=None):
        self.spec = spec
        self.track = track
        self.templates = {1: start_template, -1: end_template}
        # 복선 템플릿: 상대 선로(BridgePairing)로 반전·넓힘, 노반 폭
        self.pairing = pairing if spec.track_spacing > 0 or spec.single_bore else None
        self.lining_template = lining_template if spec.lining else None
        self._variants = {}
        self.path = path
        self.height = config.RAIL_TO_FORMATION_M
        self.section = section
        self.slope_spec = replace(section, cut_ratio=spec.slope_ratio, fill_ratio=spec.slope_ratio,
                                  bench_width=0.0, ditch=False)
        self.half_width = float(formation_half_width)
        # 노반 끝 높이 (레일면 기준): 힌지 선은 이 높이
        self.edge_y = -self.height + self.half_width * section.formation_slope / 100.0
        lo, hi = path.s[0], path.s[-1]
        self.portals = []
        # joined: 다른 터널과 땅속에서 맞붙는 측점 (갱문·갱구부 사면 없이 이어짐)
        open_end = lambda st: lo < st < hi and not any(abs(st - j) <= _JOIN_TOL_M for j in joined)
        for name, s, e in structure_list.get("tunnel", []):
            s, e = float(s), float(e)
            if open_end(s):
                self.portals.append(Portal(name, s, 1, track))
            if open_end(e):
                self.portals.append(Portal(name, e, -1, track))
        # 터널 내부: 시점 템플릿 단면 (종점 템플릿은 좌우 반전 + 180° 회전이라 진행 방향 단면이 같음)
        # 터널 안에는 트랙이 없으므로 템플릿 궤도 바닥 전체를 씀
        self.lining_section = (tunnel_section(start_template, formation_half_width=0.0)
                               if spec.lining and self.lining_template is None else [])
        self.lining = []
        if self.lining_section or self.lining_template is not None:
            for name, s, e in structure_list.get("tunnel", []):
                self.lining += lining_pieces(name, max(float(s), lo), min(float(e), hi))
        # 확폭(분기 선로가 합류하는 곳): 경계 측점에서 조각을 끊고, 확폭 조각은 외곽 포락 변환
        self.envelope = envelope
        if envelope is not None:
            self.lining = _split_pieces(self.lining, envelope.breaks)
        # 확폭 조각은 아치를 둥글게 다듬은 블록을 넓힘 (각진 단면을 키우면 천장 가운데가 뾰족해 보임)
        self.wide_template = self.lining_template
        if envelope is not None and envelope.arch is not None and isinstance(self.lining_template, LiningTemplate):
            self.wide_template = self.lining_template.rounded_arch(envelope.spacing / 2, envelope.arch[0])

    # ── 치수 ──
    def face_distance(self, sign):
        """힌지(토공 끝) ~ 갱구면 거리: 되메우기 평면이 노반 끝 높이와 만나는 곳

        되메우기 평면은 갱문 경사 시점(갱문 끝 윗면)에서 터널 쪽으로 setback 만큼 물린 점을 지나는 1:n 평면.
        갱문 테두리는 그만큼 평면 밖으로 나옵니다(setback = 0 이면 테두리가 평면 위).
        """
        t = self.templates[sign]
        setback = min(self.spec.setback, t.hood_length)
        return max(0.5, t.hood_length - setback + max(0.0, t.toe_y - self.edge_y) * self.spec.slope_ratio)

    def crest_distance(self, sign):
        """힌지 ~ 꼭대기 선 거리: 갱구면을 지나고 갱문 위 토피를 확보하는 곳"""
        t = self.templates[sign]
        need = (t.top + self.spec.cover - self.edge_y) * self.spec.slope_ratio
        return max(self.face_distance(sign), need)

    def corridor_structures(self, structure_list):
        """본선 코리더용 구조물 목록: 갱문이 있는 터널 끝을 힌지까지 늘림 (그 사이는 노반만)"""
        ends = {(p.tunnel, p.sign): p for p in self.portals}
        out = dict(structure_list)
        tunnels = []
        for name, s, e in structure_list.get("tunnel", []):
            s2 = float(s) - self.face_distance(1) if (name, 1) in ends else s
            e2 = float(e) + self.face_distance(-1) if (name, -1) in ends else e
            tunnels.append((name, s2, e2))
        out["tunnel"] = tunnels
        return out

    def track_structures(self, structure_list):
        """트랙(노반 면)을 만들지 않는 구간: 갱문이 있는 터널 끝을 갱문 길이만큼 늘림 (갱문 바닥이 대신함)"""
        ends = {(p.tunnel, p.sign) for p in self.portals}
        out = dict(structure_list)
        out["tunnel"] = [(name, float(s) - (self.templates[1].hood_length if (name, 1) in ends else 0.0),
                          float(e) + (self.templates[-1].hood_length if (name, -1) in ends else 0.0))
                         for name, s, e in structure_list.get("tunnel", [])]
        return out

    def _frame(self, portal, d):
        """힌지에서 터널 쪽으로 d 만큼 간 곳의 (위치 (n,3), 터널 쪽 방향 (n,2), 오른쪽 (n,2))"""
        hinge = portal.station - portal.sign * self.face_distance(portal.sign)
        pos, tan = self.path.frames(hinge + portal.sign * np.atleast_1d(d))
        fwd = tan * portal.sign
        right = np.column_stack([fwd[:, 1], -fwd[:, 0]])
        return pos, fwd, right

    def _point(self, portal, d, lateral, y):
        """갱문 기준 좌표 (힌지에서 거리 d, 오른쪽 lateral, 레일면 기준 높이 y) → 세계좌표 (n,3)"""
        d, lateral, y = np.broadcast_arrays(np.atleast_1d(d), np.atleast_1d(lateral), np.atleast_1d(y))
        pos, _, right = self._frame(portal, d)
        out = pos.copy()
        out[:, :2] += right * lateral[:, None]
        out[:, 2] += y + self.height
        return out

    def footprint_center(self, portal):
        return self._point(portal, self.face_distance(portal.sign), 0.0, 0.0)[0]

    # ── 세그먼트 소유 (갱구면 위치를 포함하는 세그먼트 중 중심이 가장 가까운 곳) ──
    def assign_segments(self, boxes, centers):
        boxes = np.asarray(boxes, dtype=np.float64)
        centers = np.asarray(centers, dtype=np.float64)[:, :2]
        owners = {}
        for portal in self.portals:
            x, y, _ = self.footprint_center(portal)
            inside = (boxes[:, 0] <= x) & (x <= boxes[:, 2]) & (boxes[:, 1] <= y) & (y <= boxes[:, 3])
            cand = np.flatnonzero(inside) if inside.any() else np.arange(len(boxes))
            best = cand[np.argmin(np.hypot(centers[cand, 0] - x, centers[cand, 1] - y))]
            owners.setdefault(int(best) + 1, []).append(portal)
        return owners

    def assign_lining(self, boxes, centers):
        """터널 내부 조각을 조각 중앙을 포함하는 세그먼트 중 중심이 가장 가까운 곳에 배정"""
        if not self.lining:
            return {}
        boxes = np.asarray(boxes, dtype=np.float64)
        centers = np.asarray(centers, dtype=np.float64)[:, :2]
        mid, _ = self.path.frames(np.array([(a + b) / 2 for _, a, b in self.lining]))
        owners = {}
        for piece, (x, y, _) in zip(self.lining, mid):
            inside = (boxes[:, 0] <= x) & (x <= boxes[:, 2]) & (boxes[:, 1] <= y) & (y <= boxes[:, 3])
            cand = np.flatnonzero(inside) if inside.any() else np.arange(len(boxes))
            best = cand[np.argmin(np.hypot(centers[cand, 0] - x, centers[cand, 1] - y))]
            owners.setdefault(int(best) + 1, []).append(piece)
        return owners

    def build_lining(self, piece):
        """터널 내부 조각 (이름, 시작, 끝) → 재질별 MeshPart 목록"""
        _name, s, e = piece[:3]
        if self.lining_template is not None:
            wide = self.envelope.transform(s, e) if self.envelope is not None else None
            return place_blocks(self.lining_template if wide is None else self.wide_template,
                                self.path, s, e, self.height, wide or self._lining_transform(s, e))
        section = self.lining_section
        wide = self.envelope.transform(s, e) if self.envelope is not None else None
        if wide is not None:
            return sweep(section, self.path, s, e, self.height, transform=wide)
        if self.spec.single_bore and self.pairing is not None and self._lateral([(s + e) / 2])[0] < 0:
            # 단선 터널 R: 갱문처럼 단면 좌우 반전 (선분 양 끝을 바꿔 면 방향 유지)
            section = [replace(sp, segments=sp.segments[:, ::-1] * np.array([-1.0, 1.0])) for sp in section]
        return sweep(section, self.path, s, e, self.height)

    # ── 복선 템플릿: 상대 선로 ──
    def _lateral(self, stations):
        """측점별 상대 선로 횡거 (오른쪽 +). 상대 선로가 없거나 노반 묶음 밖이면 nan"""
        return paired_lateral(self.pairing, self.spec, stations)

    def _travel_fn(self, lat):
        return travel_fn(self.spec, lat)

    def _lining_transform(self, s, e):
        return paired_transform(self.pairing, self.spec, s, e)

    def _variant(self, portal):
        """갱문별 (템플릿, 노반 끝 횡거 {-1: 왼쪽, 1: 오른쪽}) — 갱문 기준 좌표(터널 쪽 방향)"""
        key = (portal.tunnel, portal.station, portal.sign)
        if key in self._variants:
            return self._variants[key]
        base = self.templates[portal.sign]
        hw = self.half_width
        lat = float(self._lateral([portal.station])[0]) if self.pairing is not None else np.nan
        if not np.isfinite(lat):
            if self.pairing is not None and not self.spec.single_bore:
                logging.warning(f"갱문 {portal.tunnel} ({portal.station:.0f}): 노반이 묶인 상대 선로가 없어 "
                                f"복선 갱문을 선로0 기준 그대로 놓습니다.")
            result = (base, {-1: hw, 1: hw})
        else:
            fn, flip = self._travel_fn(lat)
            # 템플릿 좌표(갱문 기준) = 진행 방향 x × sign
            t = base.transformed(lambda x: portal.sign * fn(portal.sign * x), flip)
            left, right = hw + max(0.0, -lat), hw + max(0.0, lat)  # 진행 방향 기준
            if self.spec.single_bore:  # 단선 터널: 본선 노반만, 반전(L/R)만
                left = right = hw
                if abs(lat) < base.x_right - base.x_left:
                    logging.warning(f"갱문 {portal.tunnel} ({portal.station:.0f}): 상대 선로가 {abs(lat):.1f} m 로 "
                                    f"가까워 단선 터널 단면이 상대 선로와 겹칩니다 (복선 터널 형식을 확인하세요).")
            ext = {-1: left, 1: right} if portal.sign > 0 else {-1: right, 1: left}
            result = (t, ext)
        self._variants[key] = result
        return result

    # ── 갱문 ──
    def build_hood(self, portal):
        """갱문 메쉬 (재질별 MeshPart 목록). 정점은 측점을 따라 휘어 배치"""
        t, _ = self._variant(portal)
        out = []
        for part in t.parts:
            v = part.vertices
            # 시점: 측점 = 갱구면 + z, 종점(180° 회전): 측점 = 갱구면 - z, 횡 = -x
            origin, tangent = self.path.frames(portal.station + portal.sign * v[:, 2])
            local = np.column_stack([portal.sign * v[:, 0], v[:, 1], np.zeros(len(v))])
            out.append(part.copy_with(_place(local, origin, tangent, self.height)))
        return out

    # ── 갱구부 사면 ──
    def _plane_y(self, d):
        return self.edge_y + np.asarray(d, dtype=np.float64) / self.spec.slope_ratio

    def side_width(self, portal, side, d):
        """평면 좌(-1)/우(+1) 끝선의 횡 거리: 힌지에서는 노반 끝, 갱문 끝(toe)부터는 갱문 바깥 벽
        (노반이 갱문보다 넓으면 노반 끝 그대로)"""
        t, ext = self._variant(portal)
        w = ext[side]
        full = max(w, -t.x_left if side < 0 else t.x_right)
        d_toe = self.face_distance(portal.sign) - t.hood_length
        k = np.clip(np.asarray(d, dtype=np.float64) / d_toe, 0.0, 1.0) if d_toe > 1e-6 else 1.0
        return w + (full - w) * k

    def face_mesh(self, portal):
        """1:n 평면 (힌지 ~ 꼭대기 선, 좌우 끝선 사이). 갱문 테두리 아래(갱문 단면 안)는 비움

        열(column)마다 (힌지에서 거리 d → 횡 위치, 시작 거리): 갱문 폭 안은 테두리에서 시작
        """
        t, ext = self._variant(portal)
        wl, wr, d_top = ext[-1], ext[1], self.crest_distance(portal.sign)
        ratio = self.spec.slope_ratio
        cols = []
        if t.x_left > -wl:  # 갱문 왼쪽 노반 (힌지부터)
            for a in np.linspace(0.0, 1.0, max(2, int(np.ceil((t.x_left + wl) / 0.5)) + 1)):
                cols.append((lambda d, a=a: -self.side_width(portal, -1, d) * (1 - a) + t.x_left * a, 0.0))
        for x in np.linspace(t.x_left, t.x_right, max(2, int(np.ceil((t.x_right - t.x_left) / _FACE_X_STEP_M)) + 1)):
            start = (t.top_at(x) - self.edge_y) * ratio
            cols.append((lambda d, x=x: np.full_like(d, x), min(max(start, 0.0), d_top)))
        if t.x_right < wr:
            for a in np.linspace(0.0, 1.0, max(2, int(np.ceil((wr - t.x_right) / 0.5)) + 1)):
                cols.append((lambda d, a=a: t.x_right * (1 - a) + self.side_width(portal, 1, d) * a, 0.0))
        n_rows = max(2, int(np.ceil(d_top / _SIDE_STEP_M)) + 1)
        sections = []
        for x_of, start in cols:
            d = np.linspace(start, d_top, n_rows)
            sections.append(list(self._point(portal, d, x_of(d), self._plane_y(d))))
        return slope_grid_mesh(sections)

    def _section(self, origin, direction, spec, ground_fn, flat=0.0):
        """원점에서 방향으로 지반 단면을 따라 사면 꺾은점 (세계좌표 목록)과 수평부 길이. 지반이 없으면 None"""
        ground = _ray_ground(ground_fn, origin[:2], direction, origin[2])
        if not ground:
            return None, 0.0
        local, flat = backfill_profile(spec, ground, flat)
        return [(origin[0] + d * direction[0], origin[1] + d * direction[1], origin[2] + z)
                for d, z in local], flat

    def build_slopes(self, portal, ground_fn):
        """갱구부 사면 (평면 메쉬, 둘레 사면 메쉬 또는 None, 지형 클리핑 폴리곤 또는 None)

        둘레 단면 순서: 좌 옆(힌지 → 꼭대기 선) → 좌 1/4 원 → 꼭대기 → 우 1/4 원 → 우 옆(꼭대기 선 → 힌지)
        - 옆 단면: 평면 끝선에서 바깥으로. 절토면 힌지로부터 거리만큼 평면 높이로 되메운 뒤 절토 사면
          (= 토공 절토 사면이 그대로 이어지고, 갱문 옆은 평면 높이까지 묻힘), 성토면 바로 성토 사면
        - 힌지 단면은 토공 표준횡단으로 계산해 토공 사면 끝 단면과 맞춤
        - 1/4 원과 꼭대기 단면은 옆 단면의 수평부 끝(되메움 모서리)에서 시작
        """
        face = self.face_mesh(portal)
        ext = self._variant(portal)[1]
        d_top = self.crest_distance(portal.sign)
        ds = np.linspace(0.0, d_top, max(2, int(np.ceil(d_top / _SIDE_STEP_M)) + 1))
        sides, reach = {}, {}
        for side in (-1, 1):
            secs, flat = [], 0.0
            for i, d in enumerate(ds):
                _, _, r = self._frame(portal, d)
                origin = self._point(portal, d, side * self.side_width(portal, side, d), self._plane_y(d))[0]
                spec = self.section if i == 0 else self.slope_spec
                sec, flat = self._section(origin, side * r[0], spec, ground_fn, flat=d)
                if sec is not None:
                    secs.append(sec)
            # 꼭대기 선 높이의 되메움 모서리 (횡 위치)
            sides[side], reach[side] = secs, float(self.side_width(portal, side, d_top)) + flat
        y_top = float(self._plane_y(d_top))
        _, f, r = self._frame(portal, d_top)
        f, r = f[0], r[0]
        top = []
        corner_l = self._point(portal, d_top, -reach[-1], y_top)[0]
        corner_r = self._point(portal, d_top, reach[1], y_top)[0]
        for th in np.linspace(0.0, np.pi / 2, _ARC_STEPS + 1)[1:]:
            top.append((corner_l, np.cos(th) * -r + np.sin(th) * f))
        width = reach[-1] + reach[1]
        n = max(1, int(np.ceil(width / _TOP_STEP_M)))
        for u in np.linspace(-reach[-1], reach[1], n + 1)[1:-1]:
            top.append((self._point(portal, d_top, u, y_top)[0], f))
        for th in np.linspace(np.pi / 2, 0.0, _ARC_STEPS + 1)[:-1]:
            top.append((corner_r, np.cos(th) * r + np.sin(th) * f))
        top_secs = [sec for sec, _ in (self._section(o, dr, self.slope_spec, ground_fn) for o, dr in top)
                    if sec is not None]
        sections = sides[-1] + top_secs + sides[1][::-1]
        if len(sections) < 2:
            logging.warning(f"갱문 {portal.tunnel} ({portal.station:.0f}): 지반을 찾지 못해 사면 생략")
            return face, None, None
        outer = slope_grid_mesh(sections)
        daylight = np.array([s[-1][:2] for s in sections])
        hinge = self._point(portal, [0.0, 0.0], [ext[1], -ext[-1]], self.edge_y)[:, :2]
        poly = Polygon(np.concatenate([daylight, hinge]))
        if not poly.is_valid:
            poly = poly.buffer(0)
        return face, outer, poly

    @staticmethod
    def merge(parts):
        """재질이 같은 MeshPart 를 합침"""
        groups = {}
        for part in parts:
            groups.setdefault((part.texture, part.color, part.uv is not None), []).append(part)
        merged = []
        for (texture, color, has_uv), ps in groups.items():
            off, faces = 0, []
            for p in ps:
                faces.append(p.faces + off)
                off += len(p.vertices)
            merged.append(MeshPart(np.vstack([p.vertices for p in ps]), np.vstack(faces),
                                   np.concatenate([p.face2 for p in ps]),
                                   np.vstack([p.uv for p in ps]) if has_uv else None, color, texture))
        return merged

    def texture_files(self):
        files = {f for t in self.templates.values() for f in t.texture_files()}
        if self.lining_template is not None:
            files |= set(self.lining_template.texture_files())
        return sorted(files)


_portal_profile = backfill_profile  # 이전 이름 (테스트 호환)


def _load_set(spec):
    """설정 → (시점 갱문, 종점 갱문, 라이닝 블록 또는 None) 템플릿 (텍스처 덮어쓰기 포함)"""
    if spec.portal_bevel:
        start = bevel_portal(spec.start_template, spec.slope_ratio, _BEVEL_OVERHANG_M)
    else:
        start = PortalTemplate.load(spec.start_template)
    if spec.portal_fit:
        x_src, levels, y_scale = spec.portal_fit
        start = start.fitted(x_src, levels, y_scale)
    end = start.mirrored() if spec.mirror_end else PortalTemplate.load(spec.end_template)
    lining = LiningTemplate.load(spec.lining_template) if spec.lining_template and spec.lining else None
    if spec.texture:  # 모든 부재를 기본 콘크리트 텍스처로 (템플릿의 같은 텍스처 축척 유지)
        name = os.path.basename(spec.texture)
        same = [p for t in (start, lining) if t is not None for p in t.parts if p.texture == name]
        k = float(np.median([_uv_scale(p) for p in same])) if same else 0.5
        start, end = start.retextured(name, k), end.retextured(name, k)
        start.source_dir = end.source_dir = os.path.dirname(os.path.abspath(spec.texture))
        if lining is not None:
            lining = lining.retextured(name, k)
            lining.source_dir = start.source_dir
    return start, end, lining


def paired_lateral(pairing, spec, stations):
    """측점별 상대 선로 횡거 (오른쪽 +). 상대 선로가 없거나 노반 묶음 밖이면 nan (단선 세트는 거리 무관)"""
    if pairing is None:
        return np.full(len(np.atleast_1d(stations)), np.nan)
    _, lat = pairing.at(stations)
    near = np.isfinite(lat) & ((np.abs(lat) <= pairing.group_limit) | spec.single_bore)
    smooth = pairing.spacing(stations)
    return np.where(near, smooth, np.nan)


def travel_fn(spec, lat):
    """진행 방향 기준 x 변환 (상대 선로가 왼쪽이면 반전, 간격 D 와 다르면 상대 선로 쪽 이동), 반전 여부"""
    D = spec.track_spacing
    lat = np.asarray(lat, dtype=np.float64)
    sign = np.where(np.nan_to_num(lat, nan=1.0) < 0, -1.0, 1.0)

    def fn(x):
        x = np.asarray(x, dtype=np.float64) * sign
        shift = np.where(np.isfinite(lat) & (not spec.single_bore), np.abs(lat) - D, 0.0)
        return np.where(x * sign > D / 2, x + sign * shift, x)
    return fn, bool(np.all(sign < 0))


def paired_transform(pairing, spec, s, e):
    """측점 s~e 조각의 템플릿 국소좌표 변환 transform(local (n,3), stations (n,)) → (local, 면 뒤집기)

    상대 선로가 없으면 None (템플릿 그대로)"""
    if pairing is None:
        return None
    mid = paired_lateral(pairing, spec, [(s + e) / 2])[0]
    if not np.isfinite(mid):
        return None
    mirror = mid < 0

    def transform(local, stations):
        lat = paired_lateral(pairing, spec, stations)
        lat = np.where(np.isfinite(lat), lat, mid)  # 조각 안 측점은 같은 쪽으로
        lat = np.where(np.sign(lat) == np.sign(mid), lat, mid)
        fn, _ = travel_fn(spec, lat)
        out = local.copy()
        out[:, 0] = fn(local[:, 0])
        return out, mirror
    return transform


def _reverse_pairing(pairing, main_path):
    """상대 선로에서 본 본선 (선로 0, 횡거 부호 반대): 상대 선로 단선 터널의 L/R 선택용"""
    return BridgePairing(pairing.stations, np.zeros(len(pairing.stations), dtype=int), -pairing.lateral,
                         {0: main_path}, pairing.group_limit)


def joined_ends(tunnels):
    """다른 터널의 끝과 맞붙은 터널 끝 측점 (예: 복선 터널 → 상·하선 단선 터널로 이어지는 곳)"""
    ends = [(float(s), float(e)) for _, s, e in tunnels]
    out = []
    for i, (s, e) in enumerate(ends):
        for j, (s2, e2) in enumerate(ends):
            if i != j and abs(e - s2) <= _JOIN_TOL_M:
                out += [e, s2]
    return sorted(set(out))


_SPLIT_STEP_M = 5.0
_SPLIT_MIN_M = 50.0  # 터널 안 복선/단선 구간이 이보다 짧으면 나누지 않음


def split_diverging(tunnels, pairing, bore_width):
    """터널 안에서 상·하선이 벌어지는(두 단선 단면이 겹치지 않는) 곳을 경계로 터널을 나눔

    구조물표가 복선 터널과 단선 터널을 따로 적지 않았거나 위치 보정·자동 판별이 하나로 합친 경우용.
    같은 상대 선로가 단선 단면 폭보다 먼 구간(50 m 이상)과 아닌 구간으로 나누고, 단선 쪽 이름에 `-단선`.
    반환 (터널 목록, 나눈 측점 목록)"""
    out, cuts = [], []
    for name, s, e in tunnels:
        s, e = float(s), float(e)
        st = np.unique(np.r_[np.arange(s, e, _SPLIT_STEP_M), e])
        tr, lat = pairing.at(st)
        apart = np.isfinite(lat) & (np.abs(lat) > bore_width) & (tr > 0)
        key = np.where(apart, tr, -1)
        # 상대 선로를 못 찾은 측점(높이 차·거리 한도)은 복선 근거가 아님 → 앞(없으면 뒤) 측점 값을 이어 씀
        known = np.isfinite(lat) & (tr > 0)
        if not known.any():
            out.append((name, s, e))
            continue
        idx = np.where(known, np.arange(len(st)), -1)
        idx = np.maximum.accumulate(idx)
        idx[idx < 0] = int(np.argmax(known))
        key = key[idx]
        runs = []  # [시점, 종점, 키]
        for i in range(len(st)):
            k = int(key[i])
            if runs and runs[-1][2] == k:
                runs[-1][1] = st[i]
            else:
                if runs:  # 경계 = 벌어진 쪽의 첫(마지막) 점 (그 측점에서 단선 단면이 겹치지 않음)
                    runs[-1][1] = st[i] if k > 0 else st[i - 1]
                runs.append([runs[-1][1] if runs else st[i], st[i], k])
        runs[-1][1] = e
        merged = []
        for r in runs:  # 짧은 구간은 앞(없으면 뒤) 구간에 붙임
            if merged and (r[1] - r[0] < _SPLIT_MIN_M or merged[-1][2] == r[2]):
                merged[-1][1] = r[1]
            else:
                merged.append(list(r))
        if len(merged) > 1 and merged[0][1] - merged[0][0] < _SPLIT_MIN_M:
            merged[1][0] = merged[0][0]
            merged.pop(0)
        if len(merged) == 1:
            out.append((name, s, e))
            continue
        for a, b, k in merged:
            out.append((f"{name}-단선" if k > 0 else name, float(a), float(b)))
        cuts += [float(r[0]) for r in merged[1:]]
        logging.info(f"갱문: 터널 {name} {s:g}~{e:g} 안에서 상·하선이 벌어져 나눔 → " + ", ".join(
            f"{_round_station(a):g}~{_round_station(b):g} {'단선' if k > 0 else '복선'}" for a, b, k in merged))
    return out, cuts


def _round_station(x):
    return float(round(float(x), 1))


def _split_tunnels(tunnels, pairing, spec, bore_width):
    """터널 → (본선 한 갱문, 선로별 단선 {상대 선로: [터널]})

    양 끝 모두 같은 상대 선로가 단선 단면 폭보다 멀면(두 단선 터널이 겹치지 않으면) 선로마다 단선"""
    main, pairs = [], {}
    for name, s, e in tunnels:
        tr, lat = pairing.at([float(s), float(e)])
        if np.isfinite(lat).all() and (np.abs(lat) > bore_width).all() and tr[0] == tr[1] and tr[0] > 0:
            pairs.setdefault(int(tr[0]), []).append((name, s, e))
        else:
            main.append((name, s, e))
    return main, pairs


def _plane_section(parts, origin, tangent):
    """MeshPart 들을 origin 을 지나고 수평 법선이 tangent 인 연직 평면으로 자른 선분 (횡거 오른쪽 +, 높이)"""
    right = np.array([tangent[1], -tangent[0]])
    lines = []
    for part in parts:
        tri = part.vertices[part.faces]
        d = (tri[:, :, :2] - origin[:2]) @ tangent
        cross = (d.min(axis=1) < 0) & (d.max(axis=1) > 0)
        for t, dd in zip(tri[cross], d[cross]):
            pts = []
            for a, b in ((0, 1), (1, 2), (2, 0)):
                if dd[a] * dd[b] < 0:
                    q = t[a] + (t[b] - t[a]) * (dd[a] / (dd[a] - dd[b]))
                    pts.append(((q[:2] - origin[:2]) @ right, q[2]))
            if len(pts) == 2:
                lines.append(pts)
    return lines


def _clear_section(lines, gap=0.05):
    """단면 선분 → 안쪽 빈 공간 폴리곤 (선분을 gap 만큼 두껍게 해 작은 틈을 메운 뒤 가장 큰 구멍)"""
    if not lines:
        return None
    body = shapely.union_all(shapely.buffer(shapely.linestrings(lines), gap))
    holes = [Polygon(r) for g in getattr(body, "geoms", [body]) for r in g.interiors]
    if not holes:
        return None
    return max(holes, key=lambda h: h.area).buffer(gap)


def _wall_mesh(poly, origin, tangent, template_part, min_area=0.05):
    """(횡거, 높이) 평면 폴리곤 → origin 위치 연직 벽 MeshPart (양면, 라이닝 텍스처 같은 축척)"""
    polys = [g for g in getattr(poly, "geoms", [poly]) if isinstance(g, Polygon) and g.area > min_area]
    if not polys:
        return None
    right = np.array([tangent[1], -tangent[0]])
    tris = []
    for g in polys:
        tris += [np.asarray(t.exterior.coords)[:3] for t in shapely.constrained_delaunay_triangles(g).geoms]
    if not tris:
        return None
    flat = np.vstack(tris)  # (3m, 2) = (횡거, 높이)
    verts = np.column_stack([origin[0] + flat[:, 0] * right[0], origin[1] + flat[:, 0] * right[1], flat[:, 1]])
    faces = np.arange(len(verts)).reshape(-1, 3)
    texture, uv = template_part.texture, None
    if texture and template_part.uv is not None:
        k = _uv_scale(template_part)
        uv = np.column_stack([flat[:, 0] * k, flat[:, 1] * k])
    return MeshPart(verts, faces, np.ones(len(faces), dtype=bool), uv, template_part.color, texture)


class PortalGroup:
    """선로·세트별 PortalBuilder 묶음 (상·하선이 벌어진 터널은 선로마다 단선 갱문·라이닝)

    PortalBuilder 와 같은 메서드를 갱문(Portal.track)·라이닝 조각(끝에 빌더 번호)별 빌더로 넘김.
    corridor_structures / track_structures 는 본선(선로 0) 빌더만, 상대 선로는 track_structure_lists.
    """

    def __init__(self, builders, joined=()):
        self.builders = builders
        self.portals = [p for b in builders for p in b.portals]
        self._owner = {p: b for b in builders for p in b.portals}
        self.lining = [piece + (i,) for i, b in enumerate(builders) for piece in b.lining]
        self.spec = builders[0].spec
        # 맞붙은 터널 끝(땅속 복선 → 단선 등): 그 측점에서 끝나는 라이닝 조각 중 첫 조각이 전이 벽체를 만듦
        self._wall_at = {}
        for j in joined:
            ends = [(i, piece) for i, b in enumerate(builders) for piece in b.lining
                    if abs(piece[2] - j) <= _JOIN_TOL_M]
            if ends:
                i, piece = min(ends, key=lambda x: (round(abs(x[1][2] - j), 3), x[0]))  # 경계에 가장 가까운 끝
                self._wall_at[(i, piece)] = float(piece[2])

    def _of(self, portal):
        return self._owner[portal]

    def footprint_center(self, portal):
        return self._of(portal).footprint_center(portal)

    def build_hood(self, portal):
        return self._of(portal).build_hood(portal)

    def build_slopes(self, portal, ground_fn):
        return self._of(portal).build_slopes(portal, ground_fn)

    def build_lining(self, piece):
        parts = self.builders[piece[3]].build_lining(piece[:3])
        station = self._wall_at.get((piece[3], tuple(piece[:3])))
        if station is not None:
            parts = parts + self.transition_walls(station)
        return parts

    def transition_walls(self, station, probe=0.5):
        """맞붙은 터널 측점의 전이 벽체: 앞(끝나는) 라이닝과 뒤(시작하는) 라이닝 안쪽 단면이 다른 부분을 막음

        - 앞 단면 - 뒤 단면들 (복선 터널 끝 격벽, 두 단선 터널 입구 사이 기둥 포함)
        - 뒤 단면들 - 앞 단면 (단선 터널이 복선 단면 밖으로 나간 부분)
        """
        before, after = [], []
        for b in self.builders:
            for name, s, e in b.lining:
                if abs(e - station) <= _JOIN_TOL_M:
                    before.append((b, (name, max(s, e - 2.0), e)))
                if abs(s - station) <= _JOIN_TOL_M:
                    after.append((b, (name, s, min(e, s + 2.0))))
        if not before or not after:
            return []
        origin, tangent = self.builders[0].path.frames([station])
        origin, tangent = origin[0], tangent[0]
        sec_before = [(_clear_section(_plane_section(parts, origin - np.r_[tangent, 0] * probe, tangent)), parts)
                      for parts in (b.build_lining(p) for b, p in before)]
        sec_after = [_clear_section(_plane_section(b.build_lining(p), origin + np.r_[tangent, 0] * probe, tangent))
                     for b, p in after]
        front = shapely.union_all([p for p, _ in sec_before if p is not None])
        back = shapely.union_all([p for p in sec_after if p is not None])
        if front.is_empty or back.is_empty:
            return []
        textured = [q for _, parts in sec_before for q in parts if q.texture] or \
            [q for _, parts in sec_before for q in parts]
        template = max(textured, key=lambda q: len(q.faces))
        walls = [_wall_mesh(front.difference(back), origin, tangent, template),
                 _wall_mesh(back.difference(front), origin, tangent, template)]
        walls = [w for w in walls if w is not None]
        if walls:
            logging.info(f"터널 전이 벽체 ({station:.0f}): 앞 단면 {front.area:.1f} m², 뒤 단면 {back.area:.1f} m² → "
                         f"벽 {sum(len(w.faces) for w in walls)}면")
        return walls

    def face_distance(self, sign):
        return self.builders[0].face_distance(sign)

    def crest_distance(self, sign):
        return self.builders[0].crest_distance(sign)

    def assign_segments(self, boxes, centers):
        owners = {}
        for b in self.builders:
            for k, v in b.assign_segments(boxes, centers).items():
                owners.setdefault(k, []).extend(v)
        return owners

    def assign_lining(self, boxes, centers):
        owners = {}
        for i, b in enumerate(self.builders):
            for k, v in b.assign_lining(boxes, centers).items():
                owners.setdefault(k, []).extend(piece + (i,) for piece in v)
        return owners

    def _chain(self, method, structure_list, track):
        for b in self.builders:
            if b.track == track:
                structure_list = getattr(b, method)(structure_list)
        return structure_list

    def corridor_structures(self, structure_list):
        return self._chain("corridor_structures", structure_list, 0)

    def track_structures(self, structure_list):
        return self._chain("track_structures", structure_list, 0)

    def track_structure_lists(self, structure_list):
        """상대 선로별 (코리더 구조물, 트랙 없는 구간) — 단선 갱문이 있는 선로만"""
        return {t: (self._chain("corridor_structures", structure_list, t),
                    self._chain("track_structures", structure_list, t))
                for t in sorted({b.track for b in self.builders} - {0})}

    merge = staticmethod(PortalBuilder.merge)

    def texture_files(self):
        return sorted({f for b in self.builders for f in b.texture_files()})


def _split_pieces(pieces, breaks):
    """라이닝 조각을 경계 측점에서 끊음"""
    out = []
    for name, s, e in pieces:
        cuts = [b for b in sorted(breaks) if s + 0.5 < b < e - 0.5]
        edges = [s] + cuts + [e]
        out += [(name, float(a), float(b)) for a, b in zip(edges[:-1], edges[1:])]
    return out


def _x_extent(template):
    """템플릿 (갱문 또는 라이닝 블록) 횡 범위 (왼쪽, 오른쪽)"""
    if hasattr(template, "x_left"):
        return template.x_left, template.x_right
    v = np.vstack([p.vertices for p in template.parts])
    return float(v[:, 0].min()), float(v[:, 0].max())


class TunnelEnvelope:
    """확폭 터널: 측점 구간별 외곽 포락 (가장 왼쪽·오른쪽 선로 횡거) → 복선 라이닝 단면 변환

    복선 단면(본선 x = 0, 상대 선로 x = D)에서 x <= 0 은 가장 왼쪽 선로로, x >= D 는 가장 오른쪽 선로로 옮기고
    사이는 늘림 (다선 박스 WideLayout 과 같은 방식). runs: [(시작, 끝, 측점, 왼쪽, 오른쪽)]"""

    def __init__(self, runs, breaks, spacing, arch=None, crown_max=0.0):
        self.runs = runs
        self.breaks = sorted(breaks)
        self.spacing = float(spacing)
        # arch = (스프링라인 높이, 스프링라인 안쪽 반폭, 안쪽 꼭대기 높이): 있으면 아치를 폭 비율대로 키움
        self.arch = arch
        self.crown_max = float(crown_max)

    def crown(self, width):
        """포락 폭(가장 왼쪽 ~ 오른쪽 선로) → 확폭 안쪽 꼭대기 높이 (아치 정보가 없으면 None)"""
        if self.arch is None:
            return None
        spring, half, top = self.arch
        _, kv = self._scales(np.atleast_1d(width))
        return float(spring + (top - spring) * kv[0])

    def _scales(self, width):
        """포락 폭 → (아치 가로 배율, 세로 배율): 스프링라인 안쪽 폭 비율, 세로는 최대 천장 높이로 제한"""
        spring, half, top = self.arch
        k = np.maximum(1.0, (width + 2 * half - self.spacing) / (2 * half))
        kv = k
        if self.crown_max > 0 and top > spring:
            kv = np.clip((self.crown_max - spring) / (top - spring), 1.0, k)
        return k, kv

    def transform(self, s, e):
        mid = (s + e) / 2
        run = next((r for r in self.runs if r[0] - 1e-6 <= mid <= r[1] + 1e-6), None)
        if run is None:
            return None
        _, _, st, left, right = run
        d = self.spacing

        def fn(local, stations):
            l, r = np.interp(stations, st, left), np.interp(stations, st, right)
            x = local[:, 0]
            out = local.copy()
            out[:, 0] = np.where(x <= 0, x + l, np.where(x >= d, x + r - d, l + (r - l) * x / d))
            if self.arch is not None:
                # 스프링라인 위(아치)는 가운데를 기준으로 닮음꼴로 키움: 스프링라인 안쪽 폭이 벽 위치와 맞음
                spring, _, _ = self.arch
                k, kv = self._scales(r - l)
                up = local[:, 1] > spring
                out[:, 0] = np.where(up, (l + r) / 2 + (x - d / 2) * k, out[:, 0])
                out[:, 1] = np.where(up, spring + (local[:, 1] - spring) * kv, local[:, 1])
            return out, False
        return fn


def _arch_profile(template, spacing):
    """복선 라이닝 단면 → (스프링라인 높이, 스프링라인 안쪽 반폭, 안쪽 꼭대기 높이)

    스프링라인 = 레일면 위에서 단면 가운데(x = D/2)로부터 가장 먼 안쪽 점의 높이 (벽이 아치로 바뀌는 곳).
    라이닝 템플릿은 바깥 껍질 면을 버려도 정점이 남아 있으므로 면이 쓰는 정점만 봄"""
    v = np.vstack([p.vertices[np.unique(p.faces)] for p in template.parts])[:, :2]
    c = spacing / 2
    above = v[v[:, 1] > 0]
    if len(above) == 0:
        return None
    i = int(np.argmax(np.abs(above[:, 0] - c)))
    spring, half = float(above[i, 1]), float(abs(above[i, 0] - c))
    mid = v[(np.abs(v[:, 0] - c) < 0.3) & (v[:, 1] > spring + 1.0), 1]
    if len(mid) == 0:
        return None
    return spring, half, float(mid.min())


def _run_partner(a, b, st, tr, lats, lp):
    """확폭 구간 a~b 의 b선 (선로 번호 또는 None, 측점별 횡거)

    확폭 구간 바로 뒤(없으면 바로 앞) 보통 복선 단면의 상대선을 구간 끝까지 따라감
    (구간 안에서는 합류하는 분기 선로가 상대선으로 잡혀 기준선이 튈 수 있으므로). 못 찾으면 구간 안 최빈 상대선"""
    after = np.flatnonzero(st > b + 1e-6)
    before = np.flatnonzero(st < a - 1e-6)
    cand = [int(tr[i]) for i in list(after[:2]) + list(before[-2:][::-1])
            if int(tr[i]) in lats and np.isfinite(lats[int(tr[i])][i])]
    if not cand:
        m = (st >= a - 1e-6) & (st <= b + 1e-6)
        cand = [int(t) for t in tr[m] if int(t) in lats]
        if not cand:
            return None, lp
        cand = [max(set(cand), key=cand.count)]
    v = lats[cand[0]]
    ok = np.isfinite(v)
    return (cand[0], np.interp(st, st[ok], v[ok])) if ok.sum() > 1 else (None, lp)


def _chord_deviation(xy):
    """평면 점열이 양 끝을 잇는 직선에서 벗어난 최대 거리"""
    d = xy[-1] - xy[0]
    n = np.hypot(*d)
    if n < 1e-9:
        return 0.0
    return float(np.max(np.abs((xy[:, 0] - xy[0, 0]) * d[1] - (xy[:, 1] - xy[0, 1]) * d[0]) / n))


def _choose_ref(a, b, path, b_path):
    """확폭 기준선 자동 선택: a선·b선·가운데 c선 중 실제 좌표에서 가장 곧은 선 (비슷하면 a → b → c 순)

    곧은 선 = 확폭 구간 양 끝을 잇는 직선에서 벗어난 최대 거리가 가장 작은 선.
    선로0(a)은 노선 선형 자체라 차이가 _REF_TIE_M 안이면 a"""
    if b_path is None:
        return "a", None
    ss = np.linspace(a, b, max(3, int(np.ceil((b - a) / _BRANCH_STEP_M)) + 1))
    pa = path.frames(ss)[0][:, :2]
    pb = b_path.frames(ss)[0][:, :2]
    devs = {"a": _chord_deviation(pa), "b": _chord_deviation(pb), "c": _chord_deviation((pa + pb) / 2)}
    best = min(devs.values())
    return next(k for k in ("a", "b", "c") if devs[k] <= best + _REF_TIE_M), devs


def _ref_frame(lp, D):
    """상대선 횡거 → (b 쪽 부호, b 횡거 크기) (상대선이 없으면 오른쪽 D 에 있다고 봄)"""
    p = np.where(np.isfinite(lp), lp, D)
    side = np.where(p < 0, -1.0, 1.0)
    return side, np.abs(p)


def _ref_need(lo, hi, pb, ref):
    """b 쪽 + 좌표의 선로 범위 lo~hi, b 횡거 pb → 기준선별 필요한 단면 폭 (선로 x = 0 ~ D 사이 폭)"""
    if ref == "a":
        return hi - np.minimum(0.0, lo)
    if ref == "b":
        return np.maximum(pb, hi) - lo
    c = pb / 2
    return 2 * np.maximum(c - lo, hi - c)


def _ref_blocks(a, b, st, left, right, lp, D, step, ref):
    """확폭 구간 a~b → 기준선(a/b/c)에 맞춘 블록 [(시작, 끝, 측점, 왼쪽, 오른쪽)]

    a: 선로0 쪽 벽 고정, 넓힘은 b 쪽으로 / b: 상대선 쪽 벽이 상대선을 따라감, 넓힘은 a 쪽으로 /
    c: 두 선로 가운데(가상 중심선)를 중심으로 양쪽 대칭. 기준 쪽에도 선로가 있으면 그 선로를 덮을 만큼만 밀어냄.
    step > 0 이면 폭을 D + step 배수로 올림해 같은 폭이 이어지는 곳을 일정 단면 블록으로 (계단식)"""
    m = (st >= a - 1e-6) & (st <= b + 1e-6)
    if m.sum() < 2:
        m = np.abs(st - (a + b) / 2) <= np.sort(np.abs(st - (a + b) / 2))[min(1, len(st) - 1)]
    side_all, pb_all = _ref_frame(lp, D)
    sgn = 1.0 if np.median(side_all[m]) >= 0 else -1.0
    lo_all = np.where(sgn > 0, left, -right)  # b 쪽이 + 인 좌표
    hi_all = np.where(sgn > 0, right, -left)

    def quant(w):
        w = np.maximum(w, D)
        return D + np.ceil(np.round((w - D) / step, 6)) * step if step > 0 else w
    sm = st[m]
    need = _ref_need(lo_all[m], hi_all[m], pb_all[m], ref)
    spans = (_state_runs([float(x) for x in quant(need)], sm, _BRANCH_MIN_RUN_M) if step > 0
             else [(None, sm[0], sm[-1])])
    # 블록 경계를 필요한 폭이 두 블록 중 작은 폭과 같아지는 측점으로 옮김 (경계에서 작은 블록이 선로를 덮도록)
    spans = [list(x) for x in spans]
    for (v1, _, e1), nxt in zip(spans[:-1], spans[1:]):
        thr = min(v1, nxt[0]) if v1 is not None else None
        w = (sm >= e1 - _BRANCH_STEP_M - 1e-6) & (sm <= e1 + _BRANCH_STEP_M + 1e-6)
        xs, d = sm[w], need[w] - (thr if thr is not None else 0.0)
        cut = [xs[i] - d[i] * (xs[i + 1] - xs[i]) / (d[i + 1] - d[i])
               for i in range(len(xs) - 1) if d[i] * d[i + 1] < 0 or (d[i] == 0 and d[i + 1] != 0)]
        if thr is not None and cut:
            x = min(cut, key=lambda c: abs(c - e1))
            nxt[1] = x
            spans[spans.index(nxt) - 1][2] = x
    out = []
    for _, s, e in spans:
        s, e = (a if s == sm[0] else s), (b if e == sm[-1] else e)
        # 블록 [s, e] 안 값 (끝은 보간): 블록 폭이 블록 안 선로를 모두 덮도록
        ss = np.r_[s, sm[(sm > s + 1e-6) & (sm < e - 1e-6)], e]
        at = (lambda v: np.interp(ss, st, v)) if len(st) > 1 else (lambda v: np.full(len(ss), v[0]))
        lo, hi, pb = at(lo_all), at(hi_all), at(pb_all)
        pbs = pb
        if ref == "a":
            base = min(0.0, float(lo.min()))
            w = quant(np.full(len(ss), float(hi.max()) - base)) if step > 0 else quant(hi - base)
            y_lo = np.full(len(ss), base)
            y_hi = y_lo + w
        elif ref == "b":
            ext = max(0.0, float((hi - pb).max()))
            if step > 0:
                w = quant(np.full(len(ss), float((pb + ext - lo).max())))
            else:
                w = quant(pbs + ext - lo)
            y_hi = pbs + ext
            y_lo = y_hi - w
        else:
            half = np.maximum(pb / 2 - lo, hi - pb / 2)
            w = quant(np.full(len(ss), 2 * float(half.max()))) if step > 0 else quant(2 * half)
            y_lo, y_hi = pbs / 2 - w / 2, pbs / 2 + w / 2
        l, r = (y_lo, y_hi) if sgn > 0 else (-y_hi, -y_lo)
        out.append((s, e, ss, l, r))
    return out


def _state_runs(states, stations, min_len):
    """측점별 상태 → [(상태, 시작 측점, 끝 측점)] (경계 = 상태가 바뀌는 두 측점 가운데, 짧은 구간은 앞에 붙임)"""
    runs = []
    for i, v in enumerate(states):
        if runs and runs[-1][0] == v:
            runs[-1][2] = i
        else:
            runs.append([v, i, i])
    edges = lambda a, b: (stations[0] if a == 0 else (stations[a - 1] + stations[a]) / 2,
                          stations[-1] if b == len(stations) - 1 else (stations[b] + stations[b + 1]) / 2)
    merged = []
    for v, a, b in runs:
        s, e = edges(a, b)
        if merged and (e - s < min_len or merged[-1][0] == v):
            merged[-1][2] = e
        else:
            merged.append([v, s, e])
    if len(merged) > 1 and merged[0][2] - merged[0][1] < min_len:
        merged[1][1] = merged[0][1]
        merged.pop(0)
    return [tuple(r) for r in merged]


def _branch_bores(tunnels, path, tracks, pairing, spec, double_tpl, single_ext, modes=None, branches=()):
    """복선 터널 안의 같은 높이 분기 선로 → (TunnelEnvelope 또는 None, {선로: [(이름, 시작, 끝, 횡거 함수)]})

    분기 선로 단선 단면이 복선(또는 확폭) 단면과 겹치지 않는 곳은 그 선로에 단선 터널,
    겹치는 곳은 복선 라이닝을 가장 바깥 선로까지 넓힘 (겹치는 선로를 차례로 포락에 넣음)
    modes: {터널: 터널구간 형식} — 복선 = 판별 없이 복선, 확폭 = 터널 전체 확폭 (없으면 자동 판별)
    branches: [(선로, 시작, 끝)] 터널구간 분기단선 (그 구간은 그 선로에 단선 터널, 명시 형식 터널에서도)"""
    from structure.tunnel_detail import WIDEN
    modes = modes or {}
    from corridor.track_group import lateral_offsets
    D = spec.track_spacing
    xl_d, xr_d = _x_extent(double_tpl)
    xl_s, xr_s = single_ext
    others = {}
    for k in range(1, len(tracks)):
        try:
            others[k] = _track_path(tracks[k])
        except ValueError:
            continue
    def label(k):  # 내부 선로 번호 (노선 .rail 번호)
        no = next((r.railindex for r in tracks[k].raildata if r), None)
        return f"{k}" if no is None or int(no) == k else f"{k}(.rail {int(no)})"
    runs, breaks, bores = [], set(), {}
    lo, hi = path.s[0], path.s[-1]
    for tun in tunnels:
        name, s0, e0 = tun
        row = modes.get(tun)
        form = row.form if row is not None else None
        s0, e0 = max(float(s0), lo), min(float(e0), hi)
        if e0 - s0 < 2 * _BRANCH_STEP_M:
            continue
        st = np.linspace(s0, e0, int(np.ceil((e0 - s0) / _BRANCH_STEP_M)) + 1)
        main_xyz = path.frames(st)[0]
        br = [(k, a, b) for k, a, b in branches if a < e0 and b > s0 and k in others]
        lats = {}
        for k, p in others.items():
            if p.s[-1] < s0 or p.s[0] > e0:
                continue
            reach = _DETAIL_REACH_M if any(k == kb for kb, _, _ in br) else _BRANCH_REACH_M
            lat = lateral_offsets(main_xyz, p.p, level_tol=_BRANCH_LEVEL_M, reach=reach)
            if np.isfinite(lat).any():
                lats[k] = lat
        for k, a, b in br:
            if k not in lats:
                logging.warning(f"터널구간 {name}: 분기단선 선로 {label(k)} 가 {a:g}~{b:g} 에서 본선 옆(같은 높이 "
                                f"±{_BRANCH_LEVEL_M:g} m, {_DETAIL_REACH_M:g} m 안)에 없어 단선 터널을 만들지 않습니다.")
        br = [x for x in br if x[0] in lats]
        if not lats:
            if form == WIDEN:
                logging.warning(f"터널구간 {name}: 확폭 구간에 다른 선로가 없어 복선 단면 그대로 둡니다.")
            continue
        explicit_sep = [{k for k, a, b in br if a <= x <= b} for x in st]
        lp = paired_lateral(pairing, spec, st)
        ref = spec.widen_ref
        # 상대선 위치는 다른 선로와 같은 방법(법선 교점)으로 잰 값
        tr, _ = pairing.at(st)
        lp = np.array([lats[int(t)][i] if int(t) in lats and np.isfinite(lats[int(t)][i]) else lp[i]
                       for i, t in enumerate(tr)])
        l0 = np.where(np.isfinite(lp), np.minimum(0.0, lp), 0.0)
        r0 = np.where(np.isfinite(lp), np.maximum(0.0, lp), D)
        wide_key, left, right = [], l0.copy(), r0.copy()
        separate = {k: np.zeros(len(st), dtype=bool) for k in lats}
        for i in range(len(st)):
            inside, l, r = set(), l0[i], r0[i]
            changed = True
            while changed:
                changed = False
                for k, lat in lats.items():
                    x = lat[i]
                    if k in inside or not np.isfinite(x) or k in explicit_sep[i]:
                        continue
                    a, b = (x + xl_s, x + xr_s) if x < 0 else (x - xr_s, x - xl_s)
                    if a < r + xr_d - D and b > l + xl_d:
                        inside.add(k)
                        l, r = min(l, x), max(r, x)
                        changed = True
            for k, lat in lats.items():
                separate[k][i] = np.isfinite(lat[i]) and k not in inside
            left[i], right[i] = l, r
            # 분기 선로가 복선 단면 밖으로 나가거나, 두 선로가 벌어져 복선 단면 폭(D)보다 넓으면 확폭
            widened = l < l0[i] - _WIDEN_TOL_M or r > r0[i] + _WIDEN_TOL_M or r - l > D + _WIDEN_TOL_M
            wide_key.append(frozenset(inside) if widened else None)
        states = [(w, frozenset(k for k in lats if separate[k][i])) for i, w in enumerate(wide_key)]
        if form is not None:  # 터널구간 명시 형식: 판별 대신 행대로 (분기단선 경계에서만 나눔)
            key = None
            if form == WIDEN:
                key = frozenset(k for i in range(len(st)) for k in lats
                                if np.isfinite(lats[k][i]) and not separate[k][i] and k not in explicit_sep[i])
            cuts = sorted({s0, e0} | {min(e0, max(s0, x)) for _, a, b in br for x in (a, b)})
            seq = []
            for a, b in zip(cuts, cuts[1:]):
                if b - a < 1.0:
                    continue
                m = (a + b) / 2
                seq.append(((key, frozenset(k for k, ka, kb in br if ka <= m <= kb)), a, b))
        else:
            seq = None
        pieces = {}
        # 분기 선로가 터널 안에서 시작·끝나면 경계를 그 선로 끝에 맞춤 (전이 벽체가 단선 터널 끝을 막음)
        ends = np.array([x for k in lats for x in (others[k].s[0], others[k].s[-1]) if s0 < x < e0])

        def snap(x):
            if len(ends) and np.abs(ends - x).min() <= _BRANCH_STEP_M:
                return float(ends[np.argmin(np.abs(ends - x))])
            return x
        for (key, sep), a, b in (seq if seq is not None else _state_runs(states, st, _BRANCH_MIN_RUN_M)):
            if seq is None:
                a, b = snap(a), snap(b)
            breaks |= {x for x in (a, b) if s0 < x < e0}
            if key is not None:
                m = (st >= a) & (st <= b)  # 구간 안 값만 (경계 밖은 끝 값 유지: 경계에서 바로 넓어짐)
                if not m.any():
                    m = np.abs(st - (a + b) / 2) == np.abs(st - (a + b) / 2).min()
                kb, p_run = _run_partner(a, b, st, tr, lats, lp)
                run_ref, devs = ref, None
                if ref == "auto":
                    run_ref, devs = _choose_ref(a, b, path, others.get(kb))
                blocks = _ref_blocks(a, b, st, left, right, p_run, D, spec.widen_step, run_ref)
                runs += blocks
                breaks |= {x for blk in blocks for x in blk[:2] if s0 < x < e0}
                steps = f", 계단식 {len(blocks)}단 (단계 폭 {spec.widen_step:g} m)" if spec.widen_step > 0 else ""
                steps += f", 기준선 {spec.WIDEN_REFS[run_ref]}"
                if devs is not None:
                    steps += (f" — 구간 직선에서 벗어난 양 a {devs['a']:.2f}, b {devs['b']:.2f}, "
                              f"c {devs['c']:.2f} m")
                logging.info(f"터널 {name}: 확폭 {a:.0f}~{b:.0f} (안 선로 0, {', '.join(label(k) for k in sorted(key))}, "
                             f"본선 기준 폭 {left[m].min():+.1f} ~ {right[m].max():+.1f} m{steps})")
            for k in sep:
                if k in pieces and abs(pieces[k][-1][1] - a) < 1e-6:
                    pieces[k][-1][1] = b
                else:
                    pieces.setdefault(k, []).append([a, b])
        for k, ab in pieces.items():
            for a, b in ab:
                bores.setdefault(k, []).append((name, a, b, st, -lats[k]))
                logging.info(f"터널 {name}: 분기 선로 {label(k)} 단선 터널 {a:.0f}~{b:.0f} "
                             f"(본선에서 {np.nanmin(np.abs(lats[k][(st >= a) & (st <= b)])):.1f} m 이상 떨어짐)")
    arch = _arch_profile(double_tpl, D) if runs else None
    envelope = TunnelEnvelope(runs, breaks, D, arch, spec.widen_crown_max) if runs or breaks else None
    for a, b, _, left, right in runs:
        w = float(np.max(right - left))
        arch_msg = (f", 아치를 폭 비율대로 키움 (스프링라인 {arch[0]:.2f} m, 천장 {arch[2]:.2f} → "
                    f"최대 {envelope.crown(w):.2f} m)") if arch is not None else ""
        logging.info(f"터널 확폭 {a:.0f}~{b:.0f}: 왼쪽 선로 {left[0]:+.2f}→{left[-1]:+.2f}, "
                     f"오른쪽 선로 {right[0]:+.2f}→{right[-1]:+.2f} m{arch_msg}")
    return envelope, bores


def _detail_pieces(tunnels, detail):
    """터널을 터널구간 본선 형식 행(복선·확폭·단선병렬) 경계로 나눔 → (조각 목록, {조각: 행 또는 없음(자동)})"""
    from structure.tunnel_detail import FORM_LABEL, MAIN_FORMS
    out, forms = [], {}
    for name, s, e in tunnels:
        s, e = float(s), float(e)
        rows = sorted((d for d in detail if d.form in MAIN_FORMS and d.tunnel == name and d.start < e and d.end > s),
                      key=lambda d: d.start)
        if not rows:
            out.append((name, s, e))
            continue
        cuts = [s]
        for x in sorted({min(e, max(s, x)) for d in rows for x in (d.start, d.end)} | {e}):
            if x - cuts[-1] >= 1.0:
                cuts.append(x)
        cuts[-1] = e
        for a, b in zip(cuts, cuts[1:]):
            m = (a + b) / 2
            row = next((d for d in rows if d.start <= m <= d.end), None)
            piece = (f"{name}-{FORM_LABEL[row.form]}" if row is not None else name, a, b)
            out.append(piece)
            if row is not None:
                forms[piece] = row
        over = [(p, q) for p, q in zip(rows, rows[1:]) if q.start < p.end - 0.5]
        for p, q in over:
            logging.warning(f"터널구간 {q.label}: 앞 행({p.label})과 겹쳐 겹친 부분은 앞 행을 따릅니다.")
    return out, forms


def _rail_tracks(tracks, rail, s, e):
    """노선 .rail 번호 → 그 구간(s~e)과 겹치는 선로 인덱스 목록 (선로0 = 본선, 조각 선로는 모두)"""
    out = []
    for k in range(1, len(tracks)):
        rails = [r for r in tracks[k].raildata if r]
        if not rails:
            continue
        no = rails[0].railindex
        if (int(no) if no is not None else k) != int(rail):
            continue
        if rails[0].station < e and rails[-1].station > s:
            out.append(k)
    return out


def _parallel_partner(tunnel, rail, path, tracks, pairing):
    """터널구간 단선병렬의 상대 선로 → (선로, 본선 기준 BridgePairing, 상대 선로 경로) 또는 None

    선로 번호가 있으면 그 선로, 없으면 구간 안 상대 선로(pairing) 중 가장 많은 것. 횡거는 법선 교점 실측값."""
    from corridor.track_group import lateral_offsets
    if not tracks:
        return None
    _, s, e = tunnel
    st = np.linspace(float(s), float(e), max(3, int(np.ceil((float(e) - float(s)) / _BRANCH_STEP_M)) + 1))
    if rail is not None:
        cands = _rail_tracks(tracks, rail, float(s), float(e))
    else:
        tr = pairing.at(st)[0] if pairing is not None else np.array([])
        tr = tr[tr > 0]
        cands = [int(np.bincount(tr).argmax())] if len(tr) else list(range(1, len(tracks)))
    xyz = path.frames(st)[0]
    best = None
    for k in cands:
        try:
            p = _track_path(tracks[k])
        except ValueError:
            continue
        lat = lateral_offsets(xyz, p.p, level_tol=_BRANCH_LEVEL_M, reach=_DETAIL_REACH_M)
        ok = np.isfinite(lat)
        if ok.sum() < 2:
            continue
        score = (ok.sum(), -np.nanmean(np.abs(lat)))
        if best is None or score > best[0]:
            best = (score, k, lat, p)
    if best is None:
        return None
    _, k, lat, p = best
    ok = np.isfinite(lat)
    lat = np.interp(st, st[ok], lat[ok])
    return k, BridgePairing(st, np.full(len(st), k), lat, {k: p}, np.inf), p


def create_portal_builder(spec, alignment, structure_list, section, formation_half_width=4.0,
                          tracks=None, groups=None, joined_extra=()):
    """설정과 본선 선형으로 PortalBuilder 생성 (꺼져 있거나 터널이 없으면 None)

    복선 터널 세트(spec.track_spacing > 0)는 tracks·groups 로 상대 선로를 찾아 반전·넓힘.
    상·하선이 벌어진 터널은 단선 세트(spec.single_set, 단선 세트·기본 템플릿이면 자신)로 선로마다 놓음 → PortalGroup
    joined_extra: 갱문을 만들지 않을 터널 끝 측점 (U형 구조물과 맞붙은 곳)"""
    if spec is None or not spec.enabled or not structure_list.get("tunnel"):
        return None
    spec.validate()
    rails = [r for r in alignment.raildata if r]
    path = TrackPath([r.station for r in rails], [(r.coord.x, r.coord.y, r.coord.z) for r in rails])
    start, end, lining = _load_set(spec)
    basic = spec.kind == "single"  # 기본 템플릿: 벌어진 터널은 같은 갱문을 단선으로 선로마다 (상대 선로 왼쪽이면 반전)
    paired = spec.track_spacing > 0 or spec.single_bore or basic
    pairing = make_pairing(path, tracks, groups) if paired else None

    single_spec = None
    if spec.single_bore:
        single_spec = spec
    elif basic and pairing is not None:
        single_spec = replace(spec, single_bore=True)
    elif spec.single_set and pairing is not None:
        single_spec = PortalSpec.from_set(spec.single_set, cover=spec.cover, setback=spec.setback,
                                          slope_ratio=spec.slope_ratio, lining=spec.lining).validate()
    from structure.tunnel_detail import BRANCH, PARALLEL
    detail = list(structure_list.get("tunnel_detail") or [])
    tunnels, forms = _detail_pieces(list(structure_list["tunnel"]), detail)
    auto = [t for t in tunnels if forms.get(t) is None]  # 세부 행이 없는 곳: 자동 판별
    explicit = [t for t in tunnels if forms.get(t) is not None]
    if single_spec is not None and pairing is not None and auto:
        s_tmpl = (start if single_spec is spec or basic else _load_set(single_spec)[0])
        auto, _ = split_diverging(auto, pairing, s_tmpl.x_right - s_tmpl.x_left)
    tunnels = sorted(auto + explicit, key=lambda t: float(t[1]))
    structure_list = {**structure_list, "tunnel": tunnels}
    joined = joined_ends(tunnels)
    if joined_extra:
        logging.info(f"갱문: U형 구조물과 맞붙은 터널 끝 {len(joined_extra)}곳은 갱문 없이 이어짐 "
                     f"({', '.join(f'{j:.0f}' for j in joined_extra)})")
    if joined:
        logging.info(f"갱문: 다른 터널과 맞붙은 터널 끝 {len(joined)}곳은 갱문 없이 이어짐 "
                     f"({', '.join(f'{j:.0f}' for j in joined)})")
    joined = sorted(set(joined) | {float(j) for j in joined_extra})
    main_tunnels, pairs = list(auto), {}
    single = None
    if single_spec is not None and pairing is not None:
        single = (start, end, lining) if single_spec is spec or basic else _load_set(single_spec)
        main_tunnels, pairs = _split_tunnels(auto, pairing, spec, single[0].x_right - single[0].x_left)
    # 터널구간 명시 형식: 복선·확폭은 본선 터널, 단선병렬은 본선·상대 선로 단선 터널
    explicit_pairs = []
    for t in explicit:
        row = forms[t]
        if row.form != PARALLEL:
            main_tunnels.append(t)
            continue
        found = _parallel_partner(t, row.rail, path, tracks, pairing) if single is not None else None
        if found is None:
            why = "단선 세트가 없어" if single is None else "상대 선로를 찾지 못해"
            logging.warning(f"터널구간 {row.label}: {why} 복선 터널로 만듭니다.")
            main_tunnels.append(t)
            continue
        explicit_pairs.append((t, *found))
    main_tunnels.sort(key=lambda t: float(t[1]))
    branches = []
    for sec in detail:
        if sec.form == BRANCH:
            ks = _rail_tracks(tracks, sec.rail, sec.start, sec.end) if tracks else []
            if not ks:
                logging.warning(f"터널구간 {sec.label}: 그 구간에 선로 {sec.rail} 이 없어 뺍니다.")
            branches += [(k, sec.start, sec.end) for k in ks]
    # 복선 터널 안 분기 선로 (합류부): 떨어진 곳은 그 선로 단선 터널, 겹치는 곳은 확폭
    envelope, bores = None, {}
    if main_tunnels and pairing is not None and spec.track_spacing > 0 and not spec.single_bore and tracks:
        if single is None and single_spec is not None:
            single = _load_set(single_spec)
        s_ext = _x_extent(single[2] or single[0]) if single is not None else _x_extent(start)
        envelope, bores = _branch_bores(main_tunnels, path, tracks, pairing, spec, lining or start,
                                        s_ext, modes={t: forms[t] for t in main_tunnels if t in forms},
                                        branches=branches)  # 상·하선 단선 짝 선로도 복선 터널 안에서는 확폭 대상
        if envelope is not None:
            joined = sorted(set(joined) | set(envelope.breaks))
    elif branches:
        logging.warning("터널구간 분기단선: 복선 터널 세트·상대 선로가 없어 분기 선로 단선 터널을 만들지 않습니다.")
    builders = []
    if main_tunnels:
        builders.append(PortalBuilder(spec, start, end, path, {"tunnel": main_tunnels}, section,
                                      formation_half_width, pairing=pairing, lining_template=lining, joined=joined,
                                      envelope=envelope))
    for k, runs in bores.items():
        if single_spec is None:
            logging.warning(f"갱문: 분기 선로 {k} 가 복선 터널 단면 밖에 있지만 단선 세트가 없어 터널을 만들지 않습니다.")
            continue
        s_start, s_end, s_lining = single
        st = np.concatenate([r[3] for r in runs])
        lat = np.concatenate([r[4] for r in runs])
        order = np.argsort(st)
        rev = BridgePairing(st[order], np.zeros(len(st), dtype=int), lat[order], {0: path}, np.inf)
        builders.append(PortalBuilder(single_spec, s_start, s_end, _track_path(tracks[k]),
                                      {"tunnel": [r[:3] for r in runs]}, section, formation_half_width,
                                      pairing=rev, lining_template=s_lining, track=k, joined=joined))
    for t, k, prs, pk in explicit_pairs:
        s_start, s_end, s_lining = single
        builders.append(PortalBuilder(single_spec, s_start, s_end, path, {"tunnel": [t]}, section,
                                      formation_half_width, pairing=prs, lining_template=s_lining, joined=joined))
        builders.append(PortalBuilder(single_spec, s_start, s_end, pk, {"tunnel": [t]}, section,
                                      formation_half_width, pairing=_reverse_pairing(prs, path),
                                      lining_template=s_lining, track=k, joined=joined))
        logging.info(f"터널구간 {forms[t].label}: 선로0·선로 {k} 에 단선 터널 "
                     f"({PortalSpec.KINDS.get(single_spec.kind, single_spec.kind)})")
    for k, tunnels in pairs.items():
        s_start, s_end, s_lining = single
        builders.append(PortalBuilder(single_spec, s_start, s_end, path, {"tunnel": tunnels}, section,
                                      formation_half_width, pairing=pairing, lining_template=s_lining, joined=joined))
        builders.append(PortalBuilder(single_spec, s_start, s_end, pairing.paths[k], {"tunnel": tunnels}, section,
                                      formation_half_width, pairing=_reverse_pairing(pairing, path),
                                      lining_template=s_lining, track=k, joined=joined))
        logging.info(f"갱문: 상·하선이 벌어진 터널 {len(tunnels)}개 ({', '.join(n for n, _, _ in tunnels)}) → "
                     f"선로0·선로 {k} 에 단선 터널 ({PortalSpec.KINDS.get(single_spec.kind, single_spec.kind)})")
    builder = (builders[0] if len(builders) == 1 and builders[0].track == 0 and not pairs and envelope is None
               and not explicit_pairs
               else PortalGroup(builders, joined))
    b0 = builders[0]
    logging.info(f"갱문: 터널 {len(structure_list['tunnel'])}개, 갱문 {len(builder.portals)}개 "
                 f"(힌지~갱구면 {b0.face_distance(1):.1f} m, 꼭대기 선 {b0.crest_distance(1):.1f} m)")
    return builder
