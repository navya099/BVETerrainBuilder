"""면 감기 방향 정리

내부(세계) 좌표는 오른손 좌표계 (x 동, y 북 = 진행, z 위)이고 면의 앞면은 반시계 감기
(``(b-a)×(c-a)`` 가 보이는 쪽)입니다. 내보내기는 이 규칙을 가정합니다:

- OBJ: 그대로 씀.
- OpenBVE CSV: y↔z 를 바꿔 쓰고(거울) 인덱스 순서를 뒤집어 같은 면이 앞면이 되게 함.

구조물 부재(템플릿·라이닝·U형 등)는 BVE 국소좌표 (x 오른쪽, y 위, z 진행 = 왼손 좌표계)
규칙으로 감겨 있고 ``_place`` 로 세계 좌표에 놓일 때 거울이 한 번 들어가므로, 저장 전에
:func:`to_world_winding` 으로 뒤집어야 합니다. 지형·사면·노반처럼 세계 좌표에서 만든
겉면은 :func:`face_up` 으로 위(하늘 쪽)를 앞면으로 맞춥니다.
"""
import numpy as np


def to_world_winding(faces):
    """BVE 국소좌표 규칙으로 감긴 삼각형 → 세계 좌표 규칙 (순서 뒤집기)"""
    faces = np.asarray(faces)
    return faces[:, ::-1].copy() if len(faces) else faces


def face_up(points, faces, tol=0.01):
    """법선이 아래를 향하는(단위 법선 z < -tol) 삼각형을 뒤집어 위쪽이 앞면이 되게 함 (연직에 가까운 면은 그대로)"""
    faces = np.asarray(faces)
    if not len(faces):
        return faces
    p = np.asarray(points, dtype=np.float64)
    a, b, c = p[faces[:, 0]], p[faces[:, 1]], p[faces[:, 2]]
    n = np.cross(b - a, c - a)
    down = n[:, 2] < -tol * np.linalg.norm(n, axis=1)
    if not down.any():
        return faces
    out = faces.copy()
    out[down] = out[down][:, ::-1]
    return out
