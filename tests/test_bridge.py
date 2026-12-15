"""교량 생성 (OpenBVE CSV 템플릿 읽기, 경간/교각/교대 배치, 출력)"""
import math

import numpy as np
import pytest

from structure.bridge import (BridgeBuilder, BridgeSpec, BridgeTemplate, TrackPath, _stretch,
                              embankment_end_caps, layout_bridge)
from structure.csv_object import load_csv_object

# 상판: 폭 6 m, 두께 1 m, z 0~25 (양면/단면 섞음, 텍스처 + UV)
# 교각: z 24~26, 기둥 바닥 y=-20 (스케치업처럼 면마다 정점을 따로 둠)
TEMPLATE = """; test bridge
CreateMeshBuilder
AddVertex, -3, 0, 0
AddVertex, 3, 0, 0
AddVertex, 3, 0, 25
AddVertex, -3, 0, 25
AddVertex, -3, -1, 0
AddVertex, 3, -1, 0
AddVertex, 3, -1, 25
AddVertex, -3, -1, 25
AddFace, 0, 1, 2, 3
AddFace2, 4, 5, 6, 7
LoadTexture, deck.png
SetTextureCoordinates, 0, 0, 0
SetTextureCoordinates, 1, 1, 0
SetTextureCoordinates, 2, 1, 5
SetTextureCoordinates, 3, 0, 5
CreateMeshBuilder
AddVertex, -1, -1, 24
AddVertex, 1, -1, 24
AddVertex, 1, -20, 24
AddVertex, -1, -20, 24
AddVertex, -1, -1, 26
AddVertex, 1, -1, 26
AddVertex, 1, -20, 26
AddVertex, -1, -20, 26
AddVertex, -1, -1, 24
AddVertex, -1, -1, 26
AddVertex, -1, -20, 26
AddVertex, -1, -20, 24
AddFace, 0, 1, 2, 3
AddFace, 4, 5, 6, 7
AddFace, 8, 9, 10, 11
SetColor, 100, 110, 120
Translate, 0, 0, 0
UnknownCommand, 1
"""


@pytest.fixture
def template_file(tmp_path):
    path = tmp_path / "교량.csv"
    path.write_bytes(TEMPLATE.encode("cp949"))
    return path


def straight_path(length=500.0, z=50.0):
    s = np.arange(0.0, length + 1, 25.0)
    return TrackPath(s, np.c_[s, np.zeros_like(s), np.full_like(s, z)])


def test_load_csv_object_fan_triangulates_and_keeps_attributes(template_file, caplog):
    parts = load_csv_object(str(template_file))
    assert len(parts) == 2
    deck, pier = parts
    assert deck.faces.tolist() == [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]]
    assert deck.face2.tolist() == [False, False, True, True]
    assert deck.texture == "deck.png" and deck.uv[2].tolist() == [1, 5]
    assert pier.color == (100, 110, 120, 255) and pier.uv is None
    assert "unknowncommand" in caplog.text


def test_load_csv_object_transforms(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("CreateMeshBuilder\nAddVertex,1,0,0\nAddVertex,0,1,0\nAddVertex,0,0,1\nAddFace,0,1,2\n"
                    "Rotate,0,1,0,90\nTranslate,0,2,0\nScaleAll,2,2,2\n", encoding="utf-8")
    (part,) = load_csv_object(str(path))
    # (1,0,0) → y축 90° 회전 → (0,0,-1) → +2y → ×2
    assert np.allclose(part.vertices[0], [0, 4, -2])


def test_template_splits_deck_and_pier(template_file):
    t = BridgeTemplate.load(str(template_file))
    assert len(t.deck) == 1 and len(t.pier) == 1
    assert t.deck_half_width == 3 and t.deck_bottom == -1
    assert t.pier_foot_y == -20 and t.pier_top_limit == pytest.approx(-1.1)
    assert [p.split("/")[-1].split("\\")[-1] for p in t.texture_files()] == ["deck.png"]


def test_layout_rounds_to_nearest_span_count():
    pieces = layout_bridge("A", 100.0, 290.0, 25.0)
    decks = [p for p in pieces if p.kind == "deck"]
    assert len(decks) == 8  # 190 / 25 = 7.6 → 8경간
    assert decks[0].end - decks[0].start == pytest.approx(23.75)
    assert [round(p.station, 2) for p in pieces if p.kind == "pier"] == [round(100 + 23.75 * k, 2) for k in range(1, 8)]
    assert [(p.station, p.direction) for p in pieces if p.kind == "abutment"] == [(100.0, 1), (290.0, -1)]
    assert len(layout_bridge("B", 0.0, 10.0, 25.0, abutment=False)) == 1  # 짧아도 최소 1경간


def test_stretch_keeps_span_ends():
    z = np.array([0.0, 1.0, 12.5, 24.0, 25.0])
    out = _stretch(z, 25.0, 31.0)
    assert out[0] == 0 and out[1] == 1 and out[-2] == pytest.approx(30.0) and out[-1] == pytest.approx(31.0)
    assert out[2] == pytest.approx(15.5)


def test_track_path_frames_on_curve():
    s = np.arange(0, 201, 25.0)
    th = s / 300
    path = TrackPath(s, np.c_[300 * np.sin(th), 300 * (1 - np.cos(th)), s * 0])
    p, t = path.frames([100.0, 112.5])
    assert np.allclose(p[0, :2], [300 * math.sin(1 / 3), 300 * (1 - math.cos(1 / 3))])
    # 꺾은점 접선 = 앞뒤 현의 평균 → 원의 접선과 거의 같음
    assert np.degrees(np.arctan2(t[0, 1], t[0, 0])) == pytest.approx(np.degrees(1 / 3), abs=0.01)
    assert np.linalg.norm(t, axis=1) == pytest.approx(1)


def test_builder_places_deck_pier_and_abutments(template_file):
    t = BridgeTemplate.load(str(template_file))
    ground = lambda xy: np.full(len(xy), 20.0)
    b = BridgeBuilder(t, BridgeSpec(span=25.0), straight_path(), {"bridge": [("A", 100, 200)]}, ground, 2.0)
    meshes = dict(b.build(b.pieces))
    assert set(meshes) == {"deck", "pier", "abutment"}
    deck = meshes["deck"]
    assert len(deck.vertices) == 4 * 8
    # 직선(+x)에서 x=-3(왼쪽) → 세계 +y, 높이 = 레일면 50 + 0.68
    assert deck.vertices[:, 0].min() == pytest.approx(100) and deck.vertices[:, 0].max() == pytest.approx(200)
    assert deck.vertices[:, 1].max() == pytest.approx(3) and deck.vertices[:, 2].max() == pytest.approx(50.68)
    assert deck.texture == "deck.png" and deck.uv.shape == (32, 2) and deck.face2.sum() == 8

    pier = meshes["pier"]
    assert len(pier.vertices) == 12 * 3  # 이음부 125, 150, 175
    # 기둥 바닥 = 지반 20 - 근입 1 m
    assert pier.vertices[:, 2].min() == pytest.approx(19.0)
    assert sorted(set(np.round(pier.vertices[:, 0]))) == [124, 126, 149, 151, 174, 176]

    abut = meshes["abutment"]
    assert abut.face2.all() and abut.vertices[:, 2].min() == pytest.approx(19.0)
    assert np.abs(abut.vertices[:, 1]).max() == pytest.approx(3)  # max(상판 반폭 3, 노반 반폭 2)
    # 종점 교대는 반대 방향: 흉벽·날개벽이 교량 뒤쪽(+x)으로
    assert abut.vertices[:, 0].min() == pytest.approx(95.5) and abut.vertices[:, 0].max() == pytest.approx(204.5)


def test_pier_foot_never_rises_above_cap(template_file):
    t = BridgeTemplate.load(str(template_file))
    high_ground = lambda xy: np.full(len(xy), 60.0)  # 지반이 상판보다 높음
    b = BridgeBuilder(t, BridgeSpec(), straight_path(), {"bridge": [("A", 100, 150)]}, high_ground)
    pier = dict(b.build(b.pieces))["pier"]
    assert pier.vertices[:, 2].min() == pytest.approx(50 + 0.68 - 1.1)


def test_segment_assignment_is_unique(template_file):
    t = BridgeTemplate.load(str(template_file))
    b = BridgeBuilder(t, BridgeSpec(), straight_path(1000), {"bridge": [("A", 300, 700)]})
    boxes = [(-1000, -1000, 1000, 1000), (0, -1000, 2000, 1000)]
    owners = b.assign_segments(boxes, [(0, 0, 0), (1000, 0, 0)])
    assert sum(len(v) for v in owners.values()) == len(b.pieces)
    assert all(p.station <= 500 for p in owners[1]) and all(p.station > 500 for p in owners[2])


def _slope(section_points):
    """측점 2개, 열 k 개의 사면 격자 메쉬 (slope_col)"""
    from corridor.track_corridor import slope_grid_mesh
    return slope_grid_mesh(section_points)


def test_embankment_end_cap_only_for_fill_at_abutment():
    left = _slope([[(0, 2, 10), (0, 12, 0)], [(10, 2, 10), (10, 12, 0)]])
    right = _slope([[(0, -2, 10), (0, -12, 0)], [(10, -2, 10), (10, -12, 0)]])
    caps = embankment_end_caps([left], [right], [(10.0, 0.0)])
    assert len(caps) == 1
    v, f = caps[0]
    assert np.allclose(v[0], [10, 0, 0]) and len(f) == 3 and v[:, 0].tolist() == [10] * 5
    assert embankment_end_caps([left], [right], [(50.0, 0.0)]) == []  # 교대가 멀면 없음
    cut = _slope([[(0, 2, 10), (0, 12, 20)], [(10, 2, 10), (10, 12, 20)]])
    assert embankment_end_caps([cut], [right], [(10.0, 0.0)]) == []  # 절토 쪽이 있으면 막지 않음


def test_bridge_spec_validation(tmp_path):
    assert not BridgeSpec().enabled and BridgeSpec().validate()
    with pytest.raises(ValueError):
        BridgeSpec(span=0).validate()
    with pytest.raises(ValueError):
        BridgeSpec(template_path=str(tmp_path / "missing.csv")).validate()


def test_csv_exporter_writes_bridge_material(tmp_path):
    from out.bvecsvexporter import BveCsvExporter
    from out.output_manger import OutputExporter
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    faces = np.array([[0, 1, 2], [0, 2, 1]])
    material = {"color": (10, 20, 30, 255), "texture": "sub/deck.png", "face2": np.array([False, True])}
    items = [(pts, faces, "gray", "Bridge deck 1", np.zeros((3, 2)), material),
             (pts, faces[:1], "gray", "Bridge pier 2", None, {"color": (1, 2, 3, 255), "texture": None,
                                                              "face2": np.array([True])})]
    BveCsvExporter.save_to_bve_csv(str(tmp_path / "s.csv"), items)
    text = (tmp_path / "s.csv").read_text(encoding="utf-8")
    assert "AddFace, 0, 2, 1\nAddFace2, 0, 1, 2\nLoadTexture, deck.png\nSetColor, 10, 20, 30, 255" in text
    assert "SetColor, 1, 2, 3, 255" in text and text.count("SetTextureCoordinates") == 3
    OutputExporter.save_obj_with_groups(str(tmp_path / "s.obj"), items)
    mtl = (tmp_path / "s.mtl").read_text(encoding="utf-8")
    assert "newmtl Mat_Bridge_deck_1" in mtl and "map_Kd deck.png" in mtl
    assert "usemtl Mat_Bridge_pier_2" in (tmp_path / "s.obj").read_text(encoding="utf-8")


def test_pipeline_generates_bridge(pipeline_workspace, template_file):
    from app import MainAPP
    ws = pipeline_workspace
    (template_file.parent / "deck.png").write_bytes(b"png")
    MainAPP()._process({
        'coord_path': str(ws["coord"]), 'rail': '', 'struct': str(ws["struct"]),
        'segs': [1], 'is_visible': False, 'track_width': 8.0, 'track_type': '단선', 'track_distance': 0.0,
        'bridge': BridgeSpec(template_path=str(template_file), span=25.0),
    })
    text = (ws["out"] / "csv" / "segment_1.csv").read_text(encoding="utf-8")
    assert "Bridge deck" in text and "Bridge pier" in text and "Bridge abutment" in text
    assert "LoadTexture, deck.png" in text
    assert (ws["out"] / "csv" / "deck.png").exists() and (ws["out"] / "obj" / "deck.png").exists()
    obj = (ws["out"] / "obj" / "segment_1.obj").read_text(encoding="utf-8")
    assert "g Bridge deck 1" in obj and "usemtl Mat_Bridge_deck_1" in obj
