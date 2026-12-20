import os
import numpy as np

from coord.coord_io import CoordinateLoader
from coord.coord_sampler import CoordinateProcessor
from out.bvecsvexporter import BveCsvExporter


def test_coordinate_loader_skips_header_and_supports_cp949(tmp_path):
    path = tmp_path / "coords.txt"
    path.write_text("측점,X,Y,Z\n0,200000,500000,10\n\n25,200025,500000,10.5\n", encoding="cp949")
    coords = CoordinateLoader().load(str(path))
    assert coords == [(0.0, 200000.0, 500000.0, 10.0), (25.0, 200025.0, 500000.0, 10.5)]


def test_filter_coords_by_segment_handles_empty():
    assert CoordinateProcessor.filter_coords_by_segment([], (0, 0, 1, 1)) == []


def test_bve_csv_exporter_writes_valid_commands(tmp_path):
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1]], dtype=float)
    faces = [[0, 1, 2], [1, 3, 2, 0]]
    uv = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float)
    out = tmp_path / "seg.csv"
    BveCsvExporter.save_to_bve_csv(str(out), [(vertices, faces, "orange", "Clipped Terrain", uv)],
                                   texture_img_path="c:/x/segment_1.png")
    text = out.read_text(encoding="utf-8")
    commands = {line.split(",")[0] for line in text.splitlines() if line and not line.startswith(";")}
    assert commands <= {"CreateMeshBuilder", "AddVertex", "AddFace2", "LoadTexture", "SetColor",
                        "SetTextureCoordinates"}
    assert "AddVertex, 1.000000, 1.000000, 1.000000" in text  # Y/Z 스왑
    assert "AddFace2, 0, 2, 1" in text
    assert "LoadTexture, segment_1.png" in text


def test_split_by_station_gap():
    pts = [(s, 0, 0, 0) for s in (0, 25, 50, 100, 400, 425, 900)]
    runs = CoordinateProcessor.split_by_station_gap(pts, 100)
    assert [[p[0] for p in r] for r in runs] == [[0, 25, 50, 100], [400, 425], [900]]
    assert CoordinateProcessor.split_by_station_gap([], 100) == []


def test_structure_xlsx_round_trip(tmp_path):
    """내보낸 구조물 xlsx는 입력 형식과 같아 그대로 다시 읽힘 (시트·열 순서, 헤더 없음, 연장)"""
    import pytest
    pd = pytest.importorskip("pandas")
    pytest.importorskip("openpyxl")
    from structure.structure_io import StructureLoader, StructureWriter

    sl = {"bridge": [("Bridge 2", 3275.0, 3638.0), ("Bridge 1", 1450, 3064.5)],
          "tunnel": [("1터널", 27311, 27850)]}
    path = StructureWriter().save(sl, str(tmp_path / "out.xlsx"))
    df = pd.read_excel(path, sheet_name="교량", header=None)
    assert df.values.tolist() == [["Bridge 1", 1450, 3064.5, 1614.5], ["Bridge 2", 3275, 3638, 363]]
    loaded = StructureLoader().load(path)
    assert loaded == {"bridge": [("Bridge 1", 1450, 3064.5), ("Bridge 2", 3275, 3638)],
                      "tunnel": [("1터널", 27311, 27850)]}


def test_structure_xlsx_empty_sheet(tmp_path):
    import pytest
    pytest.importorskip("openpyxl")
    from structure.structure_io import StructureLoader, StructureWriter

    path = StructureWriter().save({"bridge": [("Bridge 1", 100, 200)], "tunnel": []}, str(tmp_path / "e.xlsx"))
    assert StructureLoader().load(path) == {"bridge": [("Bridge 1", 100, 200)], "tunnel": []}


def _csv_faces(text):
    """CSV 에서 (정점, 삼각형) 읽기 (부채꼴 분할)"""
    v, f = [], []
    for line in text.splitlines():
        cmd = line.split(",")[0].strip().lower()
        if cmd == "addvertex":
            v.append([float(x) for x in line.split(",")[1:4]])
        elif cmd in ("addface", "addface2"):
            idx = [int(x) for x in line.split(",")[1:]]
            f += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
    return np.array(v), np.array(f)


def _bve_normals(v, f):
    """OpenBVE 좌표 그대로 (b-a)×(c-a): 사용자 템플릿에서 보이는 쪽(앞면) 방향"""
    return np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])


def test_csv_terrain_faces_up_in_openbve(tmp_path):
    """세계 좌표 반시계(위가 앞면) 지형 → CSV 에서도 위가 앞면, 아래를 향한 면은 face_up 으로 바로잡음"""
    from out.winding import face_up
    pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    faces = np.array([[0, 1, 2], [0, 3, 2]])  # 둘째 면은 아래를 향함
    faces = face_up(pts, faces)
    assert (np.cross(pts[faces[:, 1]] - pts[faces[:, 0]], pts[faces[:, 2]] - pts[faces[:, 0]])[:, 2] > 0).all()
    out = tmp_path / "t.csv"
    BveCsvExporter.save_to_bve_csv(str(out), [(pts, faces, "orange", "Clipped Terrain", None)])
    v, f = _csv_faces(out.read_text(encoding="utf-8"))
    assert (_bve_normals(v, f)[:, 1] > 0).all()  # OpenBVE y = 위


def test_csv_template_round_trip_keeps_front_faces(tmp_path):
    """템플릿(BVE 국소좌표) → _place(세계) → to_world_winding → CSV 의 면 앞쪽이 원본 템플릿과 같음"""
    from structure.bridge import _place
    from structure.csv_object import load_csv_object
    from out.winding import to_world_winding
    src = os.path.join(os.path.dirname(__file__), "..", "assets", "bridge", "hsr", "hsr_double.csv")
    part = next(p for p in load_csv_object(src) if len(p.faces))
    world = _place(part.vertices, np.zeros(3), np.array([0.0, 1.0]), 0.0)  # 북쪽 진행
    out = tmp_path / "b.csv"
    material = {"color": part.color, "texture": None, "face2": part.face2}
    BveCsvExporter.save_to_bve_csv(str(out), [(world, to_world_winding(part.faces), "gray", "Bridge deck 1", None,
                                               material)])
    v, f = _csv_faces(out.read_text(encoding="utf-8"))
    n_src = _bve_normals(part.vertices, part.faces)
    n_out = _bve_normals(v, f)
    ok = np.einsum("ij,ij->i", n_src, n_out) > 0
    big = np.linalg.norm(n_src, axis=1) > 1e-9
    assert ok[big].all()
