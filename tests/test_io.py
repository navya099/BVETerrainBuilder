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
