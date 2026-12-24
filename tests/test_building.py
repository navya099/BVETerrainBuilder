"""OSM 건물: 높이 태그, 배치·제외 규칙, 면 방향, 파일 읽기·캐시, 전체 파이프라인"""
import re
from types import SimpleNamespace as NS

import numpy as np
import pytest
from shapely.geometry import box

import config
from structure.building import (BuildingBuilder, BuildingSpec, OpenTracks, _feet, _heights, _number, load_features,
                                mesh_footprints, route_cells)
from util.coordinate_utils import convert_coordinates

X0, Y0 = 200000.0, 550000.0


def _track(x=0.0, z=50.0, length=1000, number=0):
    return NS(raildata=[NS(station=s, railindex=number, coord=NS(x=X0 + x, y=Y0 + s, z=z))
                        for s in range(0, length + 1, 25)])


def _feature(x1, y1, x2, y2, hole=None, **tags):
    def ring(a, b, c, d):
        pts = [(X0 + px, Y0 + py) for px, py in ((a, b), (c, b), (c, d), (a, d), (a, b))]
        return [list(p) for p in convert_coordinates(pts, config.SRC_EPSG, config.DEM_EPSG)]
    rings = [ring(x1, y1, x2, y2)] + ([ring(*hole)] if hole else [])
    return {"tags": {"building": "yes", **{k.replace("__", ":"): v for k, v in tags.items()}}, "rings": [rings]}


def _builder(features, structures=None, **spec):
    track = _track()
    return BuildingBuilder(BuildingSpec(path="x.pbf", **spec), features, [(X0, Y0), (X0, Y0 + 1000)],
                           OpenTracks([track], structures or {"bridge": [], "tunnel": []}, 4.0))


def _flat(z=48.0):
    return lambda xy: np.full(len(xy), z)


def _volume(parts):
    """닫힌 겉면의 부호 있는 부피 (바깥이 앞면이면 +)"""
    return sum(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6
               for _, p in parts for t in [(p.vertices - [X0, Y0, 0])[p.faces]])


def test_tag_numbers():
    assert _number("-2,10") == 10 and _number("3;5") == 5 and _number("abc") is None and _number(None) is None
    assert _feet("12 m") == 12 and _feet("7.5") == 7.5
    assert _feet("10'") == pytest.approx(3.048) and _feet("10' 6\"") == pytest.approx(3.2004)


@pytest.mark.parametrize("tags,kind,area,expected", [
    ({"height": "30", "building:levels": "5"}, "default", 100, 30),
    ({"building:levels": "5"}, "default", 100, 15),
    ({"building:levels": "0"}, "default", 100, 9),       # 잘못된 층수
    ({"height": "9999"}, "house", 100, 6),                # 말이 안 되는 높이
    ({}, "apartments", 800, 45), ({}, "apartments", 150, 12), ({}, "default", 100, 9),
])
def test_height_priority(tags, kind, area, expected):
    assert _heights(tags, kind, area, BuildingSpec())[0] == expected


def test_block_shape_and_winding():
    """구멍 있는 건물: 앞면이 모두 바깥, 부피 = 바닥 면적 × 높이, 벽 아래는 지반 밑으로 묻힘"""
    b = _builder([_feature(50, 100, 80, 130, hole=(60, 110, 70, 120), height="12")])
    parts, made, skipped = b.build(b.buildings, _flat())
    assert (made, skipped) == (1, 0)
    z = np.vstack([p.vertices for _, p in parts])[:, 2]
    assert z.min() == pytest.approx(47.0) and z.max() == pytest.approx(60.0)
    # 아래가 열린 겉면: 원점 높이를 바닥에 맞추면 바닥 면의 기여가 0
    shifted = [(n, NS(vertices=p.vertices - [0, 0, 47.0], faces=p.faces)) for n, p in parts]
    assert _volume(shifted) == pytest.approx((900 - 100) * 13.0, rel=0.01)
    assert {n.split()[2] for n, _ in parts} == {"wall", "roof"}


def test_slope_keeps_roof_above_ground():
    b = _builder([_feature(50, 100, 80, 130, height="3")])
    parts, *_ = b.build(b.buildings, lambda xy: 48 + (xy[:, 0] - X0 - 50) * 0.5)
    z = np.vstack([p.vertices for _, p in parts])[:, 2]
    assert z.min() == pytest.approx(47.0, abs=0.1) and z.max() == pytest.approx(65.0, abs=0.1)


def test_distance_and_skipped_tags():
    b = _builder([_feature(290, 0, 310, 20), _feature(320, 0, 340, 20), _feature(50, 0, 60, 10, layer="-1"),
                  _feature(50, 0, 60, 10, location="underground"), _feature(50, 0, 60, 10, building="bridge")])
    assert len(b.buildings) == 1


def test_overlap_with_track_or_slope_is_removed_but_kept_over_tunnel():
    features = [_feature(-10, 100, 10, 120), _feature(20, 100, 30, 110), _feature(-10, 600, 10, 620)]
    b = _builder(features, {"bridge": [], "tunnel": [("터널", 500, 700)]})
    slope = box(X0 + 4, Y0, X0 + 25, Y0 + 400)
    _, made, skipped = b.build(b.buildings, _flat(), [slope])
    assert (made, skipped) == (1, 2)   # 선로 위, 사면 위는 빼고 터널 위는 남김


def test_station_and_platform_roof_options():
    features = [_feature(-20, 100, 20, 140, building="train_station"),
                _feature(4, 200, 9, 300, building="roof"), _feature(100, 200, 112, 210, building="roof")]
    off = _builder(features)
    assert [x.kind for x in off.buildings] == ["roof"] and not off.buildings[0].platform  # 주유소 지붕 등은 남김
    assert "역사 1동" in off.describe() and "승강장 지붕 1동" in off.describe()

    on = _builder(features, stations=True, platform_roofs=True)
    station, canopy, _ = on.buildings
    parts, made, _ = on.build([station], _flat())
    z = np.vstack([p.vertices for _, p in parts])[:, 2]
    assert made == 1 and z.min() == pytest.approx(57.0) and z.max() >= 60.0   # 선로 위로 띄움 (레일면 50)
    assert _volume(parts) > 0

    parts, *_ = on.build([canopy], _flat())
    v = np.vstack([p.vertices for _, p in parts])
    assert v[:, 2].max() == pytest.approx(55.5)
    low = v[v[:, 2] < 51]                                                    # 기둥 밑
    assert len(low) and np.abs(low[:, 0] - X0).min() > 2.5


def test_assign_segments_drops_buildings_outside_terrain():
    b = _builder([_feature(50, 100, 60, 110), _feature(50, 900, 60, 910)])
    owners = b.assign_segments([(X0 - 500, Y0 - 500, X0 + 500, Y0 + 500)], [(X0, Y0, 0)])
    assert {k: len(v) for k, v in owners.items()} == {1: 1}


def test_mesh_footprints_ignores_degenerate():
    m = NS(points=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 5]]),
           cells=[NS(type="triangle", data=np.array([[0, 1, 2], [0, 1, 3]]))])
    assert len(mesh_footprints([m])) == 1


def _write_osm(path, features):
    lines, nid = ['<?xml version="1.0"?><osm version="0.6">'], 0
    ways = []
    for w, f in enumerate(features, start=1):
        ring = f["rings"][0][0][:-1]
        refs = []
        for lon, lat in ring:
            nid += 1
            lines.append(f'<node id="{nid}" version="1" lat="{lat:.7f}" lon="{lon:.7f}"/>')
            refs.append(nid)
        ways.append(f'<way id="{w}" version="1">' + "".join(f'<nd ref="{r}"/>' for r in refs + refs[:1])
                    + "".join(f'<tag k="{k}" v="{v}"/>' for k, v in f["tags"].items()) + "</way>")
    path.write_text("\n".join(lines + ways + ["</osm>"]), encoding="utf-8")


def test_load_and_cache(tmp_path, monkeypatch):
    pytest.importorskip("osmium")
    src = tmp_path / "a.osm"
    road = _feature(50, 100, 60, 110)
    road["tags"] = {"highway": "service"}
    _write_osm(src, [_feature(50, 100, 60, 110, height="12"), _feature(50000, 100, 50010, 110), road])
    cells = route_cells([(X0, Y0), (X0, Y0 + 1000)], 300)
    first = load_features(str(src), cells, str(tmp_path / "cache"))
    assert len(first) == 1 and first[0]["tags"] == {"building": "yes", "height": "12"}
    import structure.building as module
    monkeypatch.setattr(module, "_read_osm", lambda *a: pytest.fail("캐시를 쓰지 않음"))
    again = load_features(str(src), cells, str(tmp_path / "cache"))
    assert again[0]["tags"] == first[0]["tags"]
    assert np.allclose(again[0]["rings"][0][0], first[0]["rings"][0][0])


def test_missing_file_and_validation(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_features(str(tmp_path / "none.pbf"), set())
    for bad in ({"distance": 0}, {"distance": 1001}, {"default_height": 0}, {"level_height": -1}):
        with pytest.raises(ValueError):
            BuildingSpec(**bad).validate()
    assert not BuildingSpec().enabled and not BuildingSpec(path="a", active=False).enabled


def test_pipeline_writes_buildings(pipeline_workspace, tmp_path):
    pytest.importorskip("osmium")
    from app import MainAPP
    ws = pipeline_workspace
    first = [float(v) for v in ws["coord"].read_text().splitlines()[0].split(",")]
    dx, dy = first[1] - X0, first[2] - Y0
    osm = tmp_path / "b.osm"
    # 시점 옆 200 m 건물, 시점 위 건물(노반과 겹침)
    _write_osm(osm, [_feature(dx - 10, dy + 200, dx + 10, dy + 220, height="20"),
                     _feature(dx + 5, dy - 5, dx + 25, dy + 15)])
    MainAPP()._process({
        'coord_path': str(ws["coord"]), 'rail': '', 'struct': str(ws["struct"]), 'segs': [1], 'is_visible': False,
        'track_width': 8.0, 'track_type': '단선', 'track_distance': 0.0, 'building': BuildingSpec(path=str(osm)),
    })
    text = (ws["out"] / "csv" / "segment_1.csv").read_text(encoding="utf-8")
    groups = dict(zip(*[iter(re.split(r"; ─── GROUP: (.*) ───\n", text)[1:])] * 2))
    names = [n for n in groups if n.startswith("Building")]
    assert names == ["Building default roof 1", "Building default wall 1"]
    assert groups[names[0]].count("AddVertex") == 4 and "SetColor, 140, 140, 138, 255" in groups[names[0]]
    assert "LoadTexture" not in groups[names[0]]
