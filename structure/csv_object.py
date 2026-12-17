"""OpenBVE CSV 객체(.csv) 읽기

구조물 템플릿(교량 상판·교각 등)을 OpenBVE 에서 쓰던 CSV 객체 그대로 불러오기 위한 최소 파서입니다.
지원 명령: CreateMeshBuilder, AddVertex, AddFace, AddFace2, SetColor, LoadTexture,
SetTextureCoordinates, Translate(All), Scale(All), Rotate(All).
그 밖의 명령(Cube, Cylinder, SetEmissiveColor 등)은 무시하고 경고만 남깁니다.

좌표는 BVE 기준 그대로 둡니다: x = 오른쪽, y = 위, z = 진행 방향.
면은 원래 감기 방향을 유지한 채 삼각형 부채꼴로 나눕니다.
"""
import logging
import os
from dataclasses import dataclass, field

import numpy as np

_IGNORED = {"generatenormals", "setemissivecolor", "setblendmode", "setdecaltransparentcolor",
            "enablecrossfading", "setwrapmode", "setemissivecolorall"}


@dataclass
class MeshPart:
    """CreateMeshBuilder 하나 (BVE 좌표)"""
    vertices: np.ndarray                 # (n, 3)
    faces: np.ndarray                    # (m, 3) 삼각형
    face2: np.ndarray                    # (m,) 양면(AddFace2) 여부
    uv: np.ndarray | None = None         # (n, 2) 또는 None
    color: tuple = (255, 255, 255, 255)
    texture: str | None = None           # 템플릿 파일 기준 상대 경로

    def copy_with(self, vertices):
        return MeshPart(np.asarray(vertices, dtype=np.float64), self.faces, self.face2,
                        self.uv, self.color, self.texture)


def retexture(part, texture, uv_per_m=0.5):
    """부재 텍스처를 바꾸고 UV 를 다시 계산 (면 법선의 주축을 뺀 두 축으로 투영, 1 m 당 uv_per_m)

    스케치업 내보내기처럼 면(다각형)마다 정점을 따로 두면 면마다 투영이 맞습니다.
    """
    v, f = part.vertices, part.faces
    normal = np.zeros_like(v)
    if len(f):
        n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        for k in range(3):
            np.add.at(normal, f[:, k], n)
    axis = np.argmax(np.abs(normal), axis=1)
    uv = np.where(axis[:, None] == 0, v[:, [2, 1]], np.where(axis[:, None] == 1, v[:, [0, 2]], v[:, [0, 1]]))
    return MeshPart(v, f, part.face2, uv * uv_per_m, (255, 255, 255, 255), texture)


@dataclass
class _Builder:
    vertices: list = field(default_factory=list)
    faces: list = field(default_factory=list)
    face2: list = field(default_factory=list)
    uv: dict = field(default_factory=dict)
    color: tuple = (255, 255, 255, 255)
    texture: str | None = None

    def to_part(self):
        n = len(self.vertices)
        uv = None
        if self.uv:
            uv = np.zeros((n, 2), dtype=np.float64)
            for i, t in self.uv.items():
                if 0 <= i < n:
                    uv[i] = t
        faces = np.asarray(self.faces, dtype=np.int64).reshape(-1, 3)
        return MeshPart(np.asarray(self.vertices, dtype=np.float64).reshape(-1, 3), faces,
                        np.asarray(self.face2, dtype=bool), uv, self.color, self.texture)


def _floats(args, n, default=0.0):
    out = []
    for i in range(n):
        try:
            out.append(float(args[i]) if i < len(args) and args[i] != "" else default)
        except ValueError:
            out.append(default)
    return out


def _rotation(axis, deg):
    axis = np.asarray(axis, dtype=np.float64)
    norm = np.linalg.norm(axis)
    if norm < 1e-12:
        return np.eye(3)
    x, y, z = axis / norm
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def _read_lines(path):
    with open(path, "rb") as f:
        raw = f.read()
    for enc in ("utf-8-sig", "cp949"):
        try:
            return raw.decode(enc).splitlines()
        except UnicodeDecodeError:
            continue
    return raw.decode("cp949", errors="replace").splitlines()


def load_csv_object(path):
    """CSV 객체 파일을 MeshPart 목록으로 읽음 (빈 메쉬는 제외)"""
    done, cur = [], None
    unknown = set()

    def transform(builders, fn):
        for b in builders:
            if b.vertices:
                b.vertices = [list(fn(np.asarray(v))) for v in b.vertices]

    for line in _read_lines(path):
        line = line.split(";", 1)[0].strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        cmd, args = parts[0].lower().replace(" ", ""), parts[1:]
        if cmd == "createmeshbuilder":
            cur = _Builder()
            done.append(cur)
            continue
        if cur is None:
            if cmd:
                unknown.add(cmd)
            continue
        if cmd == "addvertex":
            cur.vertices.append(_floats(args, 3))
        elif cmd in ("addface", "addface2"):
            idx = []
            for a in args:
                try:
                    idx.append(int(a))
                except ValueError:
                    pass
            if len(idx) < 3 or max(idx) >= len(cur.vertices) or min(idx) < 0:
                continue
            for k in range(1, len(idx) - 1):  # 부채꼴 분할, 감기 방향 유지
                cur.faces.append((idx[0], idx[k], idx[k + 1]))
                cur.face2.append(cmd == "addface2")
        elif cmd == "setcolor":
            r, g, b, a = _floats(args, 4, 255.0)
            cur.color = tuple(int(np.clip(round(c), 0, 255)) for c in (r, g, b, a))
        elif cmd == "loadtexture":
            cur.texture = args[0] if args and args[0] else None
        elif cmd == "settexturecoordinates":
            i, u, v = _floats(args, 3)
            cur.uv[int(i)] = (u, v)
        elif cmd in ("translate", "translateall"):
            d = np.array(_floats(args, 3))
            transform(done if cmd.endswith("all") else [cur], lambda v: v + d)
        elif cmd in ("scale", "scaleall"):
            s = np.array(_floats(args, 3, 1.0))
            transform(done if cmd.endswith("all") else [cur], lambda v: v * s)
        elif cmd in ("rotate", "rotateall"):
            x, y, z, deg = _floats(args, 4)
            R = _rotation((x, y, z), deg)
            transform(done if cmd.endswith("all") else [cur], lambda v: R @ v)
        elif cmd not in _IGNORED:
            unknown.add(cmd)
    if unknown:
        logging.warning(f"{os.path.basename(path)}: 지원하지 않는 CSV 명령 무시: {sorted(unknown)}")
    meshes = [b.to_part() for b in done]
    return [m for m in meshes if len(m.vertices) and len(m.faces)]
