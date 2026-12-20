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


def _multi(hsr, rows):
    spec, variants = hsr
    sl = {"bridge": [("A", 100, 560)]}
    return BridgeBuilder(variants["left"], spec, _path(), sl, lambda xy: np.full(len(xy), 20.0), 4.0,
                         variants=variants, track_paths={1: _path(4.8), 2: _path(30.0)}, labels={1: 11, 2: 12},
                         sections=match_sections(sl["bridge"], rows))


def _forms(b, track):
    return sorted((round(p.start), round(p.end), p.form) for p in b.pieces
                  if p.kind == "deck" and track in b._members(p) and p.form != "psc")


def test_track_specific_rows_apply_to_that_track_group_only(hsr):
    rows = [("A", 200, 340, "STBOX", "40+60+40"), ("A", 340, 460, "아치", 120, 12)]
    b = _multi(hsr, rows)
    assert _forms(b, 0) == [(200, 240, "stbox"), (240, 300, "stbox"), (300, 340, "stbox")]   # 복선교 0·11
    assert _forms(b, 2) == _forms(b, 0) + [(340, 460, "arch")]
    # 선로 12 묶음 밖은 아치 구간 경계(340·460) 교각이 없음 → 공통 배치 그대로 (340~460 PSC 25 m 근처 등분)
    piers0 = sorted(round(p.station) for p in b.pieces if p.kind == "pier" and 0 in b._members(p))
    assert 460 not in piers0 and 340 in piers0
    piers2 = sorted(round(p.station) for p in b.pieces if p.kind == "pier" and 2 in b._members(p))
    assert 460 in piers2
    assert {p.layout for p in b.pieces if p.kind == "deck" and 2 in b._members(p)} == {12}
    assert b.form_summary() == [
        "교량 A (공통): PSC 100~200 (4@25), STBOX 200~340 (40+60+40), PSC 340~560 (9@24.4)",
        "교량 A (선로 12 묶음): PSC 100~200 (4@25), STBOX 200~340 (40+60+40), 아치 340~460 (120), "
        "PSC 460~560 (4@25)"]
    # 교대는 묶음마다 하나씩 그대로
    assert sum(p.kind == "abutment" for p in b.pieces) == 4


def test_track_row_on_double_bridge_partner_and_unknown_rail(hsr, caplog):
    b = _multi(hsr, [("A", 340, 460, "아치", 120, 11), ("A", 200, 300, "STBOX", None, 99)])
    assert _forms(b, 0) == [(340, 460, "arch")]     # 선로 11 은 본선과 복선교 → 그 복선교가 아치
    assert _forms(b, 2) == []
    assert "선로 번호 99" in caplog.text


def test_parse_bridge_detail_rail_column(tmp_path):
    path = tmp_path / "bridge.xlsx"
    rows = [["교량이름", "시작측점", "끝측점", "상부형식", "경간구성", "선로 번호"], ["A", 100, 200, "STBOX", "40+60", 3],
            ["A", 200, 320, "아치", 120, None]]
    with pd.ExcelWriter(path) as w:
        pd.DataFrame(rows).to_excel(w, sheet_name="교량구간", header=False, index=False)
    out = parse_bridge_detail(str(path))
    assert out[0][5] == 3 and len(out[1]) == 5
    (a, b), = match_sections([("A", 0, 400)], out).values()
    assert a.rail == 3 and b.rail is None


def test_rail_number_covers_all_fragments_of_that_rail(hsr):
    # 선로 번호 12 가 조각 둘(2 = 교량 밖 먼 곳, 3 = 교량 위 +30 m)
    spec, variants = hsr
    sl = {"bridge": [("A", 100, 560)]}
    b = BridgeBuilder(variants["left"], spec, _path(), sl, lambda xy: np.full(len(xy), 20.0), 4.0,
                      variants=variants, track_paths={1: _path(4.8), 2: _path(3000.0), 3: _path(30.0)},
                      labels={1: 11, 2: 12, 3: 12},
                      sections=match_sections(sl["bridge"], [("A", 340, 460, "아치", 120, 12)]))
    assert _forms(b, 3) == [(340, 460, "arch")] and _forms(b, 0) == []


def _solid_volumes(part):
    """정점을 1 mm 로 용접한 닫힌 덩어리별 부호 있는 부피 (저장 감기 = 세계 좌표 규칙)"""
    from out.winding import to_world_winding
    v = np.asarray(part.vertices)
    f = to_world_winding(np.asarray(part.faces))
    _, inv = np.unique(np.round(v * 1000).astype(np.int64), axis=0, return_inverse=True)
    w = inv.ravel()[f]
    parent = list(range(int(w.max()) + 1))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b, c in w:
        parent[find(b)] = find(a)
        parent[find(c)] = find(a)
    root = np.array([find(int(t[0])) for t in w])
    out = []
    for r in np.unique(root):
        t = v[f[root == r]]
        cen = t.reshape(-1, 3).mean(axis=0)
        out.append(float(np.einsum("ij,ij->i", t[:, 0] - cen, np.cross(t[:, 1] - cen, t[:, 2] - cen)).sum() / 6))
    return out


def test_generated_parts_face_outward(hsr):
    """코드로 만든 강재(STBOX·아치)·교대·받침대는 저장 후 바깥이 앞면 (OpenBVE 에서 뒤집혀 보이던 문제)"""
    b = _builder(hsr)
    parts = [p for kind, p in b.build(b.pieces) if p.face2.all()]  # 코드 생성 부재 = 양면
    vols = [x for p in parts for x in _solid_volumes(p) if abs(x) > 1e-4]
    assert len(vols) > 50 and all(x > 0 for x in vols)
    # 슬래브 아래 막음 판은 아래가 앞면 (BVE 국소좌표: (b-a)×(c-a) 의 y < 0)
    spec, variants = hsr
    quad = variants["double"].slab()[0][-1]
    t = quad.vertices[quad.faces]
    assert (np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 1] < 0).all()
