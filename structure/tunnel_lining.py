"""갱문 템플릿 단면으로 만드는 터널 내부 (라이닝, 측면 통로·연석)

갱문 템플릿의 갱구면 바로 앞(z = -0.5 m, 완전한 단면) 단면을 잘라 터널 시·종점 갱구면 사이를
선형을 따라 늘립니다.
- 라이닝 등 안쪽 부재: 단면 전체
- 가장 넓은 부재(갱문 콘크리트 껍질): 안쪽 부재 폭 안, 라이닝 아래끝 이하의 면만 (측면 통로 윗면, 연석).
  바깥 껍질과 바닥 슬래브는 땅속이라 버림. 궤도 바닥(노반 높이)은 formation_half_width 밖만 씀
  (구조물 구간에는 트랙이 없으므로 0 = 전체)
- 단면 꺾은선은 2 cm 오차로 단순화
- 면 방향(앞/뒤)은 템플릿 면의 법선을 따르고, 텍스처는 템플릿과 같은 축척(UV / m)으로 반복

단면은 시점 템플릿 기준(진행 방향 x=오른쪽)입니다. 종점 템플릿은 좌우 반전 + 180° 회전이라
진행 방향 기준 단면이 시점과 같습니다.
"""
import os
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator

from structure.bridge import _place
from structure.csv_object import MeshPart, load_csv_object, retexture

_SECTION_Z_M = -0.5      # 단면을 자르는 템플릿 z (갱구면 바로 바깥, 경사 절단 전)
_STEP_M = 10.0           # 진행 방향 분할 간격
PIECE_M = 100.0          # 세그먼트 배분 단위 길이
ARCH_STEP_DEG = 7.5      # 확폭 터널 아치를 나누는 최대 각도
_SNAP_M = 2e-3
_BED_Y_M = -0.5          # 이보다 낮은 수평 면은 궤도 바닥(노반과 겹침)으로 봄
_SIMPLIFY_M = 0.02       # 단면 꺾은선 단순화 허용 오차
_BOTTOM_Y_M = -0.75      # 이보다 낮은 점이 있는 면은 땅속 슬래브로 봄


@dataclass(frozen=True)
class SectionPart:
    segments: np.ndarray  # (n, 2, 2) 단면 선분 (x, y), 면 방향에 맞춰 정렬
    texture: str
    color: tuple
    uv_per_m: float


def _uv_scale(part):
    """템플릿 텍스처 축척 (UV / m): 변 길이 대비 UV 변화량의 중앙값"""
    if part.uv is None:
        return 1.0
    e = np.concatenate([part.faces[:, [0, 1]], part.faces[:, [1, 2]]])
    d = np.linalg.norm(part.vertices[e[:, 0]] - part.vertices[e[:, 1]], axis=1)
    du = np.linalg.norm(part.uv[e[:, 0]] - part.uv[e[:, 1]], axis=1)
    ok = (d > 0.1) & (du > 1e-9)
    return float(np.median(du[ok] / d[ok])) if ok.any() else 1.0


def _cut(part, z):
    """메쉬를 z 평면으로 자른 선분 (n, 2, 2). 선분 방향은 p→q 를 진행(+z)으로 늘린 면의 법선이
    원래 삼각형 법선과 같은 쪽이 되도록 정렬"""
    out = []
    for tri in part.faces:
        p = part.vertices[tri]
        d = p[:, 2] - z
        pts = []
        for i in range(3):
            a, b, da, db = p[i], p[(i + 1) % 3], d[i], d[(i + 1) % 3]
            if (da < 0) != (db < 0):
                pts.append((a + (b - a) * (da / (da - db)))[:2])
        if len(pts) != 2 or np.linalg.norm(pts[1] - pts[0]) < 1e-4:
            continue
        n = np.cross(p[1] - p[0], p[2] - p[0])
        q = pts[1] - pts[0]
        # 선분 p→q 를 +z 로 늘린 사각형 (p0, q0, q1) 의 법선 = (q_y, -q_x, 0)
        if q[1] * n[0] - q[0] * n[1] < 0:
            pts = pts[::-1]
        out.append(pts)
    return np.array(out, dtype=np.float64).reshape(-1, 2, 2)


def _clip_x(segs, half_width):
    """선분 중 |x| >= half_width 인 부분만 (노반과 겹치는 궤도 바닥 가운데를 잘라냄)"""
    out = []
    for p, q in segs:
        for lo, hi in ((-np.inf, -half_width), (half_width, np.inf)):
            dx = q[0] - p[0]
            if abs(dx) < 1e-9:
                if lo <= p[0] <= hi:
                    out.append((p, q))
                continue
            t0, t1 = sorted(((lo - p[0]) / dx, (hi - p[0]) / dx))
            t0, t1 = max(t0, 0.0), min(t1, 1.0)
            if t1 - t0 > 1e-6:
                out.append((p + (q - p) * t0, p + (q - p) * t1))
    return np.array(out, dtype=np.float64).reshape(-1, 2, 2)


def _chains(segs, eps=1e-4):
    """끝점이 이어지는 선분(q == 다음 p)을 꺾은선으로 묶음"""
    segs = [tuple(map(np.asarray, s)) for s in segs]
    used = [False] * len(segs)
    chains = []
    for i in range(len(segs)):
        if used[i]:
            continue
        used[i] = True
        chain = [segs[i][0], segs[i][1]]
        for end in (1, 0):  # 뒤로, 앞으로 늘림
            grown = True
            while grown:
                grown = False
                tip = chain[-1] if end else chain[0]
                for j, (p, q) in enumerate(segs):
                    if used[j]:
                        continue
                    if end and np.linalg.norm(p - tip) < eps:
                        chain.append(q)
                    elif not end and np.linalg.norm(q - tip) < eps:
                        chain.insert(0, p)
                    else:
                        continue
                    used[j] = grown = True
                    break
        chains.append(np.array(chain))
    return chains


def _douglas_peucker(pts, tol):
    if len(pts) <= 2:
        return pts
    a, b = pts[0], pts[-1]
    ab = b - a
    n = np.linalg.norm(ab)
    rel = pts[1:-1] - a
    d = np.abs(ab[0] * rel[:, 1] - ab[1] * rel[:, 0]) / n if n > 1e-12 else np.linalg.norm(rel, axis=1)
    k = int(np.argmax(d))
    if d[k] <= tol:
        return np.array([a, b])
    left = _douglas_peucker(pts[:k + 2], tol)
    return np.vstack([left[:-1], _douglas_peucker(pts[k + 1:], tol)])


def simplify(segs, tol=_SIMPLIFY_M):
    """이어진 선분을 꺾은선 단순화(허용 오차 tol)해 선분 수를 줄임 (방향 유지)"""
    out = []
    for chain in _chains(segs):
        pts = _douglas_peucker(chain, tol)
        out += [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    return np.array(out, dtype=np.float64).reshape(-1, 2, 2)


def tunnel_section(template, z=_SECTION_Z_M, formation_half_width=None):
    """갱문 템플릿 → 터널 단면 부재 목록

    formation_half_width 를 주면 궤도 바닥 중 |x| >= formation_half_width 부분을 남김 (0 이면 전체)"""
    cuts = [(part, _cut(part, z)) for part in template.parts]
    cuts = [(p, c) for p, c in cuts if len(c)]
    if not cuts:
        return []
    width = [np.ptp(c[:, :, 0]) for _, c in cuts]
    shell = int(np.argmax(width))
    inner = [c for i, (_, c) in enumerate(cuts) if i != shell]
    if inner:
        lo = min(c[:, :, 0].min() for c in inner) - 0.01
        hi = max(c[:, :, 0].max() for c in inner) + 0.01
        floor = min(c[:, :, 1].min() for c in inner) + 0.01  # 라이닝 아래끝(측면 통로 높이)
    out = []
    for i, (part, c) in enumerate(cuts):
        if i == shell and inner:
            x, y = c[:, :, 0], c[:, :, 1]
            body = ((x >= lo) & (x <= hi)).all(axis=1) & (y.min(axis=1) >= _BOTTOM_Y_M) \
                & (y.max(axis=1) <= floor)
            bed = body & (y.max(axis=1) < _BED_Y_M)
            parts = [c[body & ~bed]]
            if formation_half_width is not None:
                parts.append(_clip_x(c[bed], formation_half_width))
            c = np.concatenate(parts)
        if len(c):
            out.append(SectionPart(simplify(c), part.texture, part.color, _uv_scale(part)))
    return out


def lining_pieces(name, start, end, piece=PIECE_M):
    """터널 내부 [start, end] 를 세그먼트 배분 단위로 나눔: [(이름, 시작, 끝)]"""
    if end - start <= 0.5:
        return []
    n = max(1, int(np.ceil((end - start) / piece)))
    edges = np.linspace(start, end, n + 1)
    return [(name, float(a), float(b)) for a, b in zip(edges[:-1], edges[1:])]


def sweep(section, path, start, end, height, step=_STEP_M, transform=None):
    """단면을 측점 start~end 로 늘린 MeshPart 목록 (부재별)

    transform(local (n,3), stations (n,)) → (local, 면 뒤집기 여부): 좌우 반전·넓힘 등 (선택)"""
    n = max(2, int(np.ceil((end - start) / step)) + 1)
    stations = np.linspace(start, end, n)
    return [sweep_segments(np.broadcast_to(sp.segments, (n,) + sp.segments.shape), stations, path, height,
                           sp.texture, sp.color, sp.uv_per_m, transform) for sp in section]


def sweep_segments(segments, stations, path, height, texture, color, uv_per_m, transform=None):
    """측점마다 단면 선분 (n 측점, m 선분, 2, 2) 을 이어 붙인 MeshPart (단면이 측점마다 달라도 됨)

    선분 p→q 를 진행 방향으로 늘린 면의 법선 = (q_y, -q_x) 쪽 (tunnel_section 과 같은 규칙)"""
    segments = np.asarray(segments, dtype=np.float64)
    n, m = len(stations), segments.shape[1] * 2
    origin, tangent = path.frames(stations)
    verts, flip = [], False
    for j in range(n):
        pts = segments[j].reshape(-1, 2)          # 선분 끝점 (2m, 2): p0, q0, p1, q1, ...
        local = np.column_stack([pts, np.zeros(m)])
        if transform is not None:
            local, flip = transform(local, np.full(m, stations[j]))
        verts.append(_place(local, origin[j], tangent[j], height))
    verts = np.vstack(verts)
    seg = np.arange(segments.shape[1]) * 2
    faces = []
    for j in range(n - 1):
        a, b = j * m + seg, j * m + seg + 1
        c, d = (j + 1) * m + seg + 1, (j + 1) * m + seg
        faces.append(np.column_stack([a, b, c]))
        faces.append(np.column_stack([a, c, d]))
    faces = np.vstack(faces)
    if flip:
        faces = faces[:, ::-1]
    uv = None
    if texture:
        k = uv_per_m
        pts = segments.reshape(n, m, 2)
        u = (np.abs(pts[:, :, 0]) + pts[:, :, 1]) * k
        uv = np.column_stack([u.ravel(), np.repeat((stations - stations[0]) * k, m)])
    return MeshPart(verts, faces, np.zeros(len(faces), dtype=bool), uv, color, texture)


# ── 둥근 아치 (확폭 터널) ─────────────────
def _polar(xy, center, spring):
    d = xy - np.array([center, spring])
    return np.arctan2(d[:, 1], d[:, 0]), np.hypot(d[:, 0], d[:, 1])


def _arch_faces(part, spring):
    """스프링라인 위에 있는 면 (스프링라인에 걸친 아래 끝 포함)"""
    y = part.vertices[part.faces][:, :, 1]
    return (y >= spring - 1e-6).all(axis=1) & (y > spring + 1e-6).any(axis=1)


def _arch_knots(parts, center, spring):
    """아치 꼭짓점 → [(각도, 반지름)] 각도 순 (같은 각도는 안쪽 점)"""
    v = [p.vertices[np.unique(p.faces[_arch_faces(p, spring)])] for p in parts]
    v = np.unique(np.round(np.vstack(v)[:, :2], 4), axis=0)
    out = []
    for a, r in sorted(zip(*_polar(v, center, spring))):
        if out and a - out[-1][0] < 1e-3:
            out[-1][1] = min(out[-1][1], r)
        else:
            out.append([a, r])
    return np.array(out).reshape(-1, 2)


def _split_at(poly, angle, center, spring):
    """볼록 다각형 (n, 3+uv) 을 아치 중심을 지나는 각도 평면으로 나눔: (각도 작은 쪽, 큰 쪽)"""
    d = (poly[:, 1] - spring) * np.cos(angle) - (poly[:, 0] - center) * np.sin(angle)
    d[np.abs(d) < _SNAP_M] = 0.0  # 꼭짓점 바로 옆을 자르면 실면이 생기므로 꼭짓점을 지나게 함
    low, high = [], []
    for i in range(len(poly)):
        j = (i + 1) % len(poly)
        if d[i] <= 0:
            low.append(poly[i])
        if d[i] >= 0:
            high.append(poly[i])
        if d[i] * d[j] < 0:
            q = poly[i] + (poly[j] - poly[i]) * (d[i] / (d[i] - d[j]))
            low.append(q)
            high.append(q)
    return ([] if (d >= 0).all() else np.array(low)), ([] if (d <= 0).all() else np.array(high))


def _round_part(part, center, spring, cuts, ang, rad, smooth):
    arch = _arch_faces(part, spring)
    if not arch.any():
        return part
    data = part.vertices if part.uv is None else np.column_stack([part.vertices, part.uv])
    verts, faces, face2, off = [data], [part.faces[~arch]], [part.face2[~arch]], len(data)
    for tri, two in zip(part.faces[arch], part.face2[arch]):
        rest, polys = data[tri], []
        for a in cuts:
            if not len(rest):
                break
            low, rest = _split_at(rest, a, center, spring)
            if len(low):
                polys.append(low)
        if len(rest):
            polys.append(rest)
        for poly in polys:
            k = np.arange(1, len(poly) - 1)
            verts.append(poly)
            faces.append(np.column_stack([np.zeros(len(k), dtype=int), k, k + 1]) + off)
            face2.append(np.full(len(k), two))
            off += len(poly)
    verts = np.vstack(verts)
    new = verts[len(data):]
    # 꼭짓점 사이 현 위의 점을 곡선까지 밀어냄 (현의 반지름 → 곡선 반지름 비율)
    a, _ = _polar(new[:, :2], center, spring)
    a = np.clip(a, ang[0], ang[-1])
    i = np.clip(np.searchsorted(ang, a, side="right") - 1, 0, len(ang) - 2)
    a1, a2, r1, r2 = ang[i], ang[i + 1], rad[i], rad[i + 1]
    chord = r1 * r2 * np.sin(a2 - a1) / (r1 * np.sin(a - a1) + r2 * np.sin(a2 - a))
    ratio = (smooth(a) / chord)[:, None]
    new[:, :2] = [center, spring] + (new[:, :2] - [center, spring]) * ratio
    used, index = np.unique(np.vstack(faces), return_inverse=True)  # 나눈 면의 원래 정점은 버림
    verts = verts[used]
    return MeshPart(verts[:, :3], index.reshape(-1, 3), np.concatenate(face2),
                    verts[:, 3:] if part.uv is not None else None, part.color, part.texture)


# ── 라이닝 블록 템플릿 (예: 고속철도 복선 NATM) ─────────────────
class LiningTemplate:
    """진행 방향 0 ~ block_length 한 블록짜리 터널 내부 객체 (OpenBVE 에서 블록마다 놓던 CSV)

    블록 양 끝 면(z = 0 / block_length 평면 위의 면, 라이닝 두께 단면)은 블록끼리 맞닿는 곳이라 버리고,
    바깥(땅속)을 향한 면(라이닝 바깥 껍질, 바닥 슬래브 밑면)도 버립니다. 토피가 얇은 곳에서 지형 위로 비치지 않게.
    """

    def __init__(self, parts, block_length=25.0, source_dir="", name=""):
        self.block_length = float(block_length)
        self.source_dir = source_dir
        self.name = name
        tol = 0.01
        self.parts = []
        allv = np.vstack([p.vertices for p in parts])
        center = (allv[:, :2].min(axis=0) + allv[:, :2].max(axis=0)) / 2  # 단면 가운데 (x, y)
        dropped = 0
        for part in parts:
            tri = part.vertices[part.faces]
            z = tri[:, :, 2]
            cap = (np.abs(z) < tol).all(axis=1) | (np.abs(z - self.block_length) < tol).all(axis=1)
            # 바깥(땅속)을 향한 면: 면 법선(감은 방향)이 단면 가운데에서 멀어지는 쪽 — 라이닝 바깥 껍질, 슬래브 밑면
            normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, :2]
            outward = np.einsum("ij,ij->i", normal, tri.mean(axis=1)[:, :2] - center) > 0
            keep = ~cap & ~outward
            dropped += int((~cap & outward).sum())
            if keep.any():
                self.parts.append(MeshPart(part.vertices, part.faces[keep], part.face2[keep], part.uv,
                                           part.color, part.texture))
        if not self.parts:
            raise ValueError(f"라이닝 템플릿에 메쉬가 없습니다: {name}")

    @classmethod
    def load(cls, path, block_length=25.0):
        parts = load_csv_object(path)
        return cls(parts, block_length, os.path.dirname(os.path.abspath(path)), os.path.basename(path))

    def retextured(self, texture, uv_per_m):
        out = object.__new__(LiningTemplate)
        out.__dict__.update(self.__dict__)
        out.parts = [retexture(p, texture, uv_per_m) for p in self.parts]
        return out

    def rounded_arch(self, center, spring, step_deg=ARCH_STEP_DEG):
        """스프링라인 위 아치를 step_deg 이하 간격으로 잘게 나누고 둥근 곡선에 맞춘 복사본 (확폭 터널용)

        각진 아치를 크게 키우면 꺾임이 두드러지므로, 원래 꼭짓점을 지나는 매끄러운 곡선 r(각도)
        (중심 = (center, spring))로 사이 점을 밀어냄. 원래 꼭짓점 위치와 스프링라인 아래는 그대로"""
        knots = _arch_knots(self.parts, center, spring)
        if len(knots) < 3:
            return self
        ang, rad = knots[:, 0], knots[:, 1]
        smooth = PchipInterpolator(ang, rad)
        cuts = np.concatenate([np.linspace(a, b, max(1, int(np.ceil(np.degrees(b - a) / step_deg - 1e-6))) + 1)[1:]
                               for a, b in zip(ang[:-1], ang[1:])])[:-1]
        out = object.__new__(LiningTemplate)
        out.__dict__.update(self.__dict__)
        out.parts = [_round_part(p, center, spring, cuts, ang, rad, smooth) for p in self.parts]
        return out

    def texture_files(self):
        return sorted({os.path.join(self.source_dir, p.texture) for p in self.parts if p.texture})


def place_blocks(template, path, start, end, height, transform=None):
    """측점 start~end 를 블록 길이에 가장 가까운 정수 개로 나눠 블록을 선형을 따라 휘어 배치

    transform(local (n,3), stations (n,)) → (local, 면 뒤집기 여부): 좌우 반전·넓힘 등 (선택)
    """
    length = end - start
    if length <= 0.5:
        return []
    n = max(1, int(round(length / template.block_length)))
    edges = np.linspace(start, end, n + 1)
    out = []
    for part in template.parts:
        verts, faces, uvs, off = [], [], [], 0
        flip = False
        for a, b in zip(edges[:-1], edges[1:]):
            v = part.vertices
            stations = a + v[:, 2] * (b - a) / template.block_length
            local = np.column_stack([v[:, 0], v[:, 1], np.zeros(len(v))])
            if transform is not None:
                local, flip = transform(local, stations)
            origin, tangent = path.frames(stations)
            verts.append(_place(local, origin, tangent, height))
            faces.append((part.faces[:, ::-1] if flip else part.faces) + off)
            if part.uv is not None:
                uvs.append(part.uv)
            off += len(v)
        out.append(MeshPart(np.vstack(verts), np.vstack(faces), np.tile(part.face2, n),
                            np.vstack(uvs) if part.uv is not None else None, part.color, part.texture))
    return out
