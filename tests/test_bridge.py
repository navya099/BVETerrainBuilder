"""교량 생성 (OpenBVE CSV 템플릿 읽기, 경간/교각/교대 배치, 출력)"""
import math
import os

import numpy as np
import pytest

from structure.bridge import (BridgeBuilder, BridgeSpec, BridgeTemplate, TrackPath, _stretch,
                              layout_bridge)
from corridor.abutment_cone import abutment_cone, cone_rays, cones_at_abutments
from corridor.cross_section import CrossSectionSpec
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


def test_bundled_psc_template():
    import config
    t = BridgeTemplate.load(config.DEFAULT_BRIDGE_TEMPLATE)
    assert len(t.deck) == 8 and len(t.pier) == 4
    assert t.deck_half_width == pytest.approx(3.2) and t.deck_bottom == pytest.approx(-3.5, abs=0.01)
    assert t.pier_foot_y == pytest.approx(-26.871)
    names = sorted(os.path.basename(p) for p in t.texture_files())
    assert names == ["Metal_Corrogated_Shiny.jpg", "Polished Concrete New.jpg", "이미지 222.png"]
    assert all(os.path.isfile(p) for p in t.texture_files())  # 텍스처도 저장소에 포함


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
    # 교대: 템플릿 콘크리트 텍스처를 같은 축척(상판 UV / m)으로, 면마다 정점을 따로
    assert abut.texture == "deck.png" and abut.uv.shape == (len(abut.vertices), 2)
    assert t.concrete_texture == "deck.png" and t.concrete_uv_per_m == pytest.approx((1 / 6 + 5.099 / 25.71) / 2, rel=1e-3)
    assert len(abut.vertices) == 2 * 4 * 24
    assert np.abs(abut.vertices[:, 1]).max() == pytest.approx(3)  # max(상판 반폭 3, 노반 반폭 2)
    # 날개벽은 원추형 사면 꼭대기 선까지 (최소 3 m). 종점 교대는 반대 방향(+x)으로
    assert b.setback == pytest.approx(2.0)  # 얕은 템플릿 → 최소 2 m
    assert abut.vertices[:, 0].min() == pytest.approx(97) and abut.vertices[:, 0].max() == pytest.approx(203)


@pytest.mark.parametrize("slope, expected", [(2.0, 50.0 - 0.05), (-2.0, 50.0 - 0.04 - 0.05)])
def test_abutment_walls_stay_below_track_surface(template_file, slope, expected):
    # 흉벽·날개벽 윗면은 노반면(레일 50.68 - 0.68 = 50)의 가장 낮은 곳보다 5 cm 아래 (트랙 면과 겹치지 않게)
    t = BridgeTemplate.load(str(template_file))
    ground = lambda xy: np.full(len(xy), 20.0)
    b = BridgeBuilder(t, BridgeSpec(span=25.0), straight_path(), {"bridge": [("A", 100, 200)]}, ground, 2.0,
                      formation_slope=slope)
    abut = dict(b.build(b.pieces))["abutment"]
    behind = abut.vertices[(abut.vertices[:, 0] < 99.5 - 1e-6) | (abut.vertices[:, 0] > 200.5 + 1e-6)]
    assert behind[:, 2].max() == pytest.approx(expected)


def test_setback_moves_earthwork_end_behind_abutment(template_file):
    t = BridgeTemplate.load(str(template_file))
    t.deck_bottom = -3.5  # 실제 PSC 템플릿 받침 하단
    b = BridgeBuilder(t, BridgeSpec(), straight_path(), {"bridge": [("A", 100, 200)]}, fill_ratio=1.8)
    # 교대 앞면(+1 m)에서 사면이 받침면보다 0.5 m 낮게: (3.5 + 0.5 - 0.68) * 1.8 - 1
    assert b.setback == pytest.approx(3.32 * 1.8 - 1)
    assert b.corridor_structures({"bridge": [("A", 100, 200)], "tunnel": []})["bridge"] == [
        ("A", 100 - b.setback, 200 + b.setback)]
    (s0, xy0, f0), (s1, xy1, f1) = b.abutment_crests()
    assert s0 == pytest.approx(100 - b.setback) and np.allclose(f0, [1, 0])
    assert s1 == pytest.approx(200 + b.setback) and np.allclose(f1, [-1, 0])
    assert BridgeBuilder(t, BridgeSpec(abutment=False), straight_path(), {"bridge": []}).setback == 0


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
    """측점별 단면 점열 → 사면 격자 메쉬 (slope_col)"""
    from corridor.track_corridor import slope_grid_mesh
    return slope_grid_mesh(section_points)


def test_cone_rays_sweep_outside_to_forward_for_both_ends():
    for forward in ((1.0, 0.0), (-1.0, 0.0)):
        rays = cone_rays((0, 2, 10), (0, -2, 10), forward, arc_steps=2, strip_step=2.0)
        dirs = np.array([r[1] for r in rays])
        assert np.allclose(dirs[0], [0, 1]) and np.allclose(dirs[-1], [0, -1])  # 양 끝 = 바깥 옆
        assert np.allclose(dirs[2], forward) and np.allclose(dirs[3], forward)  # 가운데 = 교량 쪽
        assert [tuple(np.round(r[0], 6)) for r in rays[2:5]] == [(0, 2), (0, 0), (0, -2)]


def test_abutment_cone_on_flat_ground_is_fill_cone():
    spec = CrossSectionSpec(bench_width=0.0, fill_ratio=2.0)
    flat = lambda xy: np.zeros(len(xy))
    mesh, poly = abutment_cone(spec, (0, 2, 10), (0, -2, 10), (1, 0), flat, arc_steps=4)
    pts = mesh.points
    col = mesh.point_data["slope_col"]
    day = pts[col == col.max()]
    assert np.allclose(day[:, 2], 0)
    # 높이 10, 1:2 → 꼭대기에서 수평 20 m: 옆은 y = ±22, 교량 쪽은 x = 20
    assert day[:, 1].max() == pytest.approx(22) and day[:, 0].max() == pytest.approx(20)
    assert poly.is_valid and poly.area == pytest.approx(4 * 20 + np.pi * 20 ** 2 / 2, rel=0.05)


def test_abutment_cone_digs_behind_abutment_on_cut_side():
    # 노반(높이 10) 왼쪽(+y) 지반은 11 (절토), 오른쪽은 0 (성토). 꼭대기 선 x=0, 교대는 x=5
    spec = CrossSectionSpec(bench_width=0.0, cut_ratio=1.5, fill_ratio=2.0, formation_slope=0.0, ditch=False)
    ground = lambda xy: np.where(np.asarray(xy)[:, 1] > 0, 11.0, 0.0)
    mesh, poly = abutment_cone(spec, (0, 2, 10), (0, -2, 10), (1, 0), ground, arc_steps=4, setback=5.0)
    col = mesh.point_data["slope_col"]
    crest = mesh.points[col == 0]
    # 절토 쪽: 노반 끝을 따라 교대까지 옆 단면, 1/4 원은 교대 쪽 모서리(5, 2)에서
    left = crest[np.isclose(crest[:, 1], 2.0)]
    assert left[:, 0].min() == pytest.approx(0.0) and left[:, 0].max() == pytest.approx(5.0)
    # 성토 쪽: 1/4 원은 꼭대기 선 모서리(0, -2)에서 그대로
    right = crest[np.isclose(crest[:, 1], -2.0)]
    assert np.allclose(right[:, 0], 0.0)
    # 교대 뒤 노반 폭(굴착)은 지형에서 잘라냄, 절토 옆 단면은 1:1.5 로 지반(+1 m)과 만남
    from shapely import Point
    assert poly.contains(Point(2.5, 1.0)) and poly.contains(Point(2.5, -1.0))
    day = mesh.points[col == col.max()]
    side = day[(day[:, 0] > 0.5) & (day[:, 0] < 4.5) & (day[:, 1] > 2)]
    assert len(side) and np.allclose(side[:, 1], 3.5) and np.allclose(side[:, 2], 11.0)


def test_abutment_cone_without_cut_keeps_crest_cone():
    spec = CrossSectionSpec(bench_width=0.0, fill_ratio=2.0)
    flat = lambda xy: np.zeros(len(xy))
    a, pa = abutment_cone(spec, (0, 2, 10), (0, -2, 10), (1, 0), flat, arc_steps=4)
    b, pb = abutment_cone(spec, (0, 2, 10), (0, -2, 10), (1, 0), flat, arc_steps=4, setback=5.0)
    assert np.allclose(a.points, b.points) and pa.equals(pb)  # 성토만이면 교대 뒤 굴착 없음


def test_cones_only_at_slope_ends_touching_abutment_crest():
    left = _slope([[(0, 2, 10), (0, 12, 0)], [(10, 2, 10), (10, 12, 0)]])
    right = _slope([[(0, -2, 10), (0, -12, 0)], [(10, -2, 10), (10, -12, 0)]])
    flat = lambda xy: np.zeros(len(xy))
    spec = CrossSectionSpec(bench_width=0.0)
    cones = cones_at_abutments(spec, [left], [right], [(10.0, np.array([10.0, 0.0]), np.array([1.0, 0.0]))], flat)
    assert len(cones) == 1
    assert cones[0][0].points[:, 0].min() == pytest.approx(10)  # 사면 끝(x=10)에서 앞으로
    assert cones_at_abutments(spec, [left], [right], [(50.0, np.array([50.0, 0.0]), np.array([1.0, 0.0]))],
                              flat) == []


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
    assert "Slope Cone" in text  # 합성 노선 교량(500~700)은 성토 → 양쪽 교대에 원추형 사면
    assert "LoadTexture, deck.png" in text
    assert (ws["out"] / "csv" / "deck.png").exists() and (ws["out"] / "obj" / "deck.png").exists()
    obj = (ws["out"] / "obj" / "segment_1.obj").read_text(encoding="utf-8")
    assert "g Bridge deck 1" in obj and "usemtl Mat_Bridge_deck_1" in obj
