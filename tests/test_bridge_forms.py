"""교량 상부형식 (교량 정의 xlsx `교량구간` 시트): PSC / STBOX / 아치 구간과 경간 구성"""
import numpy as np
import pandas as pd
import pytest

import config
from structure.bridge import (BridgeBuilder, BridgeSection, BridgeSpec, TrackPath, match_sections, parse_form,
                              parse_spans)
from structure.structure_io import parse_bridge_detail


def _path(offset=0.0, length=700.0, z=50.0):
    s = np.arange(0.0, length + 1, 25.0)
    return TrackPath(s, np.c_[s, -np.full_like(s, offset), np.full_like(s, z)])


@pytest.fixture(scope="module")
def hsr():
    spec = BridgeSpec(kind="hsr").validate()
    return spec, spec.load_variants()


_ROWS = [("A", 100, 200, "PSC", 25), ("A", 200, 340, "STBOX", "40+60+40"), ("A", 340, 460, "아치", 120)]


def _builder(hsr, rows=_ROWS, bridge=(100, 560), **spec_kw):
    spec, variants = hsr
    if spec_kw:
        from dataclasses import replace
        spec = replace(spec, **spec_kw)
    sl = {"bridge": [("A", *bridge)]}
    return BridgeBuilder(variants["left"], spec, _path(), sl, lambda xy: np.full(len(xy), 20.0), 4.0,
                         variants=variants, track_paths={1: _path(4.8)}, labels={1: 1},
                         sections=match_sections(sl["bridge"], rows))


def test_parse_form_and_spans():
    assert parse_form("STBOX") == parse_form("강박스") == parse_form("st box") == "stbox"
    assert parse_form("닐슨 아치") == parse_form("Arch") == "arch"
    assert parse_form(None) == parse_form("") == "psc"
    assert parse_form("트러스") is None
    assert parse_spans("40+3@50+40") == [40, 50, 50, 50, 40]
    assert parse_spans(30) == 30.0 and parse_spans("25") == 25.0 and parse_spans(None) is None
    with pytest.raises(ValueError):
        parse_spans("40+-5")


def test_section_joints_scale_to_length():
    sec = BridgeSection("A", 0, 150, "stbox", [40, 60, 40])   # 합 140 → 150 으로 비율대로
    js = sec.joints(0, 150, 25)
    assert js == pytest.approx([0, 150 * 40 / 140, 150 * 100 / 140, 150])
    assert BridgeSection("A", 0, 100).joints(0, 100, 30) == pytest.approx([0, 100 / 3, 200 / 3, 100])


def test_match_sections_by_name_then_overlap_and_clip():
    bridges = [("A", 100, 300), ("B", 400, 500)]
    out = match_sections(bridges, [("A", 50, 250, "STBOX", "50+100+50"), ("?", 420, 480, "아치", None),
                                   ("C", 900, 950, "PSC", None)])
    (a,), (b,) = out["A"], out["B"]
    # 교량 범위로 자르면서 원래 경간 이음(100, 200)은 유지
    assert (a.start, a.end, a.form) == (100, 250, "stbox") and a.spans == pytest.approx([100, 50])
    assert (b.start, b.end, b.form) == (420, 480, "arch")


def test_layout_forms_spans_and_piers(hsr):
    b = _builder(hsr)
    decks = sorted({(round(p.start, 1), round(p.end, 1), p.form) for p in b.pieces if p.kind == "deck"})
    assert [d for d in decks if d[2] == "stbox"] == [(200, 240, "stbox"), (240, 300, "stbox"), (300, 340, "stbox")]
    assert [d for d in decks if d[2] == "arch"] == [(340, 460, "arch")]
    assert sum(d[2] == "psc" for d in decks) == 8   # 100~200, 460~560 표준 경간 25 m
    pier = next(p for p in b.pieces if p.kind == "pier" and p.station == pytest.approx(340))
    assert [f for f, _ in pier.adj] == ["stbox", "arch"]
    assert b.form_summary() == ["교량 A: PSC 100~200 (4@25), STBOX 200~340 (40+60+40), 아치 340~460 (120), "
                                "PSC 460~560 (4@25)"]


def test_slab_is_cut_above_template_girder(hsr):
    spec, variants = hsr
    t = variants["double"]
    parts, xl, xr = t.slab()
    v = np.vstack([p.vertices for p in parts])
    assert v[:, 1].min() == pytest.approx(t.slab_cut)
    assert xl < -4.0 and xr > 8.5          # 캔틸레버 끝까지
    assert t.mirrored().slab()[1] == pytest.approx(-xr)


def test_stbox_geometry_and_pier_seat(hsr):
    b = _builder(hsr)
    t = b.templates["double"]
    deck = next(p for p in b.pieces if p.kind == "deck" and p.form == "stbox" and p.start == pytest.approx(240))
    steel = b._form_deck(deck)[-1]
    z = steel.vertices[:, 2]
    rail = 50 + b.height
    depth = 60 / config.STBOX_DEPTH_RATIO
    assert z.max() == pytest.approx(rail + t.slab_cut)
    assert z.min() == pytest.approx(rail + t.slab_cut - depth - config.BEARING_M)
    assert steel.texture is None and steel.color == config.STEEL_COLOR
    # 박스 2개 (복선 슬래브 폭 13.5 m / 5.5 m)
    mid = steel.vertices[np.abs(steel.vertices[:, 0] - 270) < 1.2]
    bottom = mid[np.abs(mid[:, 2] - (rail + t.slab_cut - depth)) < 1e-6]
    assert len(np.unique(np.round(-bottom[:, 1]))) == 4   # 박스 2개의 바닥 양 끝
    # 60 m(깊음)·40 m 사이 교각: 코핑 윗면 = 깊은 쪽 받침면, 얕은 쪽에 받침대
    pier = next(p for p in b.pieces if p.kind == "pier" and p.station == pytest.approx(300))
    dy, need, pedestals = b._pier_adjust(pier, t)
    assert dy == pytest.approx(t.slab_cut - depth - config.BEARING_M - t.deck_bottom)
    assert len(pedestals) == 1 and need[0] < -1.5


def test_arch_geometry(hsr):
    b = _builder(hsr)
    deck = next(p for p in b.pieces if p.kind == "deck" and p.form == "arch")
    steel = b._form_deck(deck)[-1]
    v = steel.vertices
    rail = 50 + b.height
    rib = 1.3 * b.spec.arch_rib
    assert v[:, 2].max() == pytest.approx(rail + 0.8 - 0.3 * rib + 0.17 * 120 + rib / 2, abs=0.05)
    # 타이는 슬래브 바깥
    _, xl, xr = b.templates["double"].slab()
    lat = -v[:, 1]
    assert lat.min() == pytest.approx(xl - b.spec.arch_rib, abs=0.01)
    assert lat.max() == pytest.approx(xr + b.spec.arch_rib, abs=0.01)
    # 교대·교각 받침면 = 단부 가로보 아래 - 받침
    end = next(p for p in b.pieces if p.kind == "pier" and p.station == pytest.approx(460))
    assert b._seat(end, "arch", 120) == pytest.approx(0.8 - b.spec.arch_tie - 0.3 - config.BEARING_M)


def test_build_all_forms_and_single_template():
    spec = BridgeSpec(template_path=config.DEFAULT_BRIDGE_TEMPLATE).validate()
    from structure.bridge import BridgeTemplate
    sl = {"bridge": [("A", 100, 560)]}
    b = BridgeBuilder(BridgeTemplate.load(spec.template_path), spec, _path(), sl,
                      lambda xy: np.full(len(xy), 20.0), 4.0, sections=match_sections(sl["bridge"], _ROWS))
    parts = b.build(b.pieces)
    assert parts and all(np.isfinite(p.vertices).all() for _, p in parts)
    ab = next(p for p in b.pieces if p.kind == "abutment" and p.direction > 0)
    assert ab.form == "psc"


def test_parse_bridge_detail(tmp_path):
    path = tmp_path / "bridge.xlsx"
    rows = [["교량이름", "시작측점", "끝측점", "상부형식", "경간구성"], ["A", 100, 200, "STBOX", "40+60"],
            ["A", 200, 320, "아치", 120], ["A", 320, 400, None, None]]
    with pd.ExcelWriter(path) as w:
        pd.DataFrame(rows).to_excel(w, sheet_name="교량구간", header=False, index=False)
    out = parse_bridge_detail(str(path))
    assert out == [("A", 100.0, 200.0, "STBOX", "40+60"), ("A", 200.0, 320.0, "아치", 120),
                   ("A", 320.0, 400.0, None, None)]


def test_form_spec_validation(tmp_path):
    with pytest.raises(ValueError):
        BridgeSpec(kind="hsr", arch_rise=0).validate()
    with pytest.raises(ValueError):
        BridgeSpec(kind="hsr", stbox_depth=-1).validate()
    with pytest.raises(ValueError):
        BridgeSpec(kind="hsr", detail_path=str(tmp_path / "none.xlsx")).validate()
