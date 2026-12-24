"""설정 저장·불러오기 (tkinter 불필요)"""
import json
import os
import shutil
from dataclasses import replace

import pytest

import config
from alignment.track_input import GeoReference
from corridor.cross_section import CrossSectionSpec
from structure.bridge import BridgeSpec
from structure.building import BuildingSpec
from structure.placement import PlacementSpec
from structure.portal import PortalSpec
from structure.utype import UTypeSpec
from ui import settings


def _custom(folder):
    """모든 항목이 기본값과 다른 설정"""
    files = {}
    for key, name in (("coord", "정렬.txt"), ("struct", "구조물.xlsx"), ("rail", "rail_info.txt"), ("detail", "세부.xlsx"),
                      ("osm", "건물.osm.pbf")):
        files[key] = str(folder / name)
        (folder / name).write_bytes(b"")
    return {
        "coord": files["coord"], "struct": files["struct"], "rail": files["rail"],
        "exclude_rails": "110,200", "yard_ranges": "0-1500", "segments": "1,2", "is_visible": False,
        "track_width": 9.0, "track_type": "복선-하선", "track_distance": 4.8, "elevation_offset": 0.0,
        "section": CrossSectionSpec(cut_ratio=1.2, ditch=True),
        "bridge": BridgeSpec(template_path=config.DEFAULT_BRIDGE_TEMPLATE, kind="hsr", span=40.0, abutment=False,
                             detail_path=files["detail"], arch_rise=0.2),
        "portal": settings.default_portal(kind="hsr_d48", cover=2.0, widen_step=1.0, lining=False),
        "utype": UTypeSpec(enabled=False, box_ceiling=7.8, u_linear=False),
        "placement": PlacementSpec(mode="xlsx", max_shift=100.0),
        "georef": GeoReference(x=1.5, y=2.5, azimuth=312.2875),
        "building": BuildingSpec(path=files["osm"], distance=500.0, stations=True, platform_roofs=True),
    }


def test_round_trip_every_field(tmp_path):
    state = _custom(tmp_path)
    assert set(state) == set(settings.defaults())
    assert all(state[k] != v for k, v in settings.defaults().items())
    path = tmp_path / "노선.json"
    for relative in (True, False):
        settings.save(path, state, relative=relative)
        assert settings.load(path)[0] == state
    settings.save(path, settings.defaults())
    assert settings.load(path)[0] == settings.defaults()
    off = {**state, "portal": settings.default_portal(False, "hsr_d5"), "georef": GeoReference(1.0, 2.0, 3.0, 4.0)}
    settings.save(path, off)
    assert settings.load(path)[0] == off


def test_every_tunnel_kind_round_trips(tmp_path):
    for kind in PortalSpec.KINDS:
        state = {**settings.defaults(), "portal": settings.default_portal(kind=kind)}
        settings.save(tmp_path / "s.json", state)
        assert settings.load(tmp_path / "s.json")[0]["portal"] == state["portal"]


def test_route_folder_can_move(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    settings.save(old / "s.json", _custom(old))
    text = (old / "s.json").read_text(encoding="utf-8")
    assert str(tmp_path) not in text and config.ASSETS_DIR not in text
    shutil.move(old, new)
    state, _ = settings.load(new / "s.json")
    assert state["coord"] == str(new / "정렬.txt") and state["bridge"].detail_path == str(new / "세부.xlsx")
    assert settings.missing_files(state) == []
    os.remove(new / "세부.xlsx")
    assert settings.missing_files(state) == [("구조물 세부 xlsx", str(new / "세부.xlsx"))]


def test_missing_and_unknown_items(tmp_path, caplog):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"app": settings.APP_NAME, "version": 1, "section": {"cut_ratio": 2, "새항목": 1}}),
                    encoding="utf-8")
    state, _ = settings.load(path)
    assert state == {**settings.defaults(), "section": replace(CrossSectionSpec(), cut_ratio=2.0)}
    assert "새항목" in caplog.text


@pytest.mark.parametrize("change", [
    {"app": "other"}, {"version": 99}, {"version": None}, {"track_type": "삼선"}, {"track_width": 0},
    {"track_width": "8"}, {"track_width": True}, {"elevation_offset": float("nan")}, {"coord": 3},
    {"section": {"cut_ratio": -1}}, {"section": []}, {"bridge": {"span": 0}}, {"bridge": {"abutment": "yes"}},
    {"portal": {"kind": "없음"}}, {"portal": {"slope_ratio": 0}}, {"placement": {"mode": "x"}},
    {"georef": {"x": 1.0}}, {"georef": {"x": 1.0, "y": 2.0, "azimuth": None}},
])
def test_invalid_file_is_rejected(tmp_path, change):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"app": settings.APP_NAME, "version": 1, **change}), encoding="utf-8")
    with pytest.raises(ValueError):
        settings.load(path)


def test_not_json(tmp_path):
    for content in (b"{", b"\xff\xfe\x00", b"[]"):
        (tmp_path / "s.json").write_bytes(content)
        with pytest.raises(ValueError):
            settings.load(tmp_path / "s.json")
    with pytest.raises(ValueError):
        settings.load(tmp_path / "none.json")
