"""고속철도 복선 교량 (복선교 / 단선교 L·R) 형식 선택, 넓힘, 교대 폭"""
import numpy as np
import pytest

import config
from structure.bridge import BridgeBuilder, BridgePairing, BridgeSpec, TrackPath


def _path(offset=0.0, length=600.0, z=50.0):
    """+x 방향 직선 (오른쪽 = -y). offset: 오른쪽(+) 횡거, 측점마다 함수 가능"""
    s = np.arange(0.0, length + 1, 25.0)
    off = offset(s) if callable(offset) else np.full_like(s, offset)
    return TrackPath(s, np.c_[s, -off, np.full_like(s, z)])


@pytest.fixture(scope="module")
def hsr():
    spec = BridgeSpec(kind="hsr").validate()
    return spec, spec.load_variants()


def _builder(hsr, lateral_fn, bridge=(100, 500), formation_half_width=4.0):
    spec, variants = hsr
    main = _path()
    other = _path(lateral_fn)
    st = main.s
    lat = lateral_fn(st)
    pairing = BridgePairing(st, np.ones(len(st), dtype=int), lat, {1: other},
                            group_limit=8.0 + config.TRACK_GROUP_GAP_M)
    return BridgeBuilder(variants["left"], spec, main, {"bridge": [("A", *bridge)]}, None, formation_half_width,
                         variants=variants, pairing=pairing)


def test_hsr_templates_split_deck_and_piers(hsr):
    _, t = hsr
    # 단선교 L: 블록 경계(z=-0.04~25.04)에 걸친 난간 기둥은 상판, 교각·받침은 하부구조
    left = t["left"]
    deck_v = np.vstack([p.vertices for p in left.deck])
    assert deck_v[:, 1].max() > 0.9  # 난간
    assert all(p.vertices[:, 1].max() < -0.5 for p in left.pier)
    assert left.pier_foot_y == pytest.approx(-37.79, abs=0.01)
    assert left.deck_left == pytest.approx(4.5, abs=0.01) and left.deck_right == pytest.approx(2.71, abs=0.01)
    right = t["right"]
    assert right.deck_left == pytest.approx(2.71, abs=0.01) and right.deck_right == pytest.approx(4.5, abs=0.01)
    double = t["double"]
    assert double.deck_left == pytest.approx(4.33, abs=0.01) and double.deck_right == pytest.approx(9.13, abs=0.01)
    m = double.mirrored()
    assert m.deck_left == pytest.approx(9.13, abs=0.01) and m.deck_right == pytest.approx(4.33, abs=0.01)
    assert np.allclose(m.deck[0].vertices[:, 0], -double.deck[0].vertices[:, 0])


def test_double_bridge_when_single_bridges_would_overlap(hsr):
    b = _builder(hsr, lambda s: np.full_like(np.asarray(s, dtype=float), 4.8))
    assert b.overlap_spacing == pytest.approx(5.42, abs=0.01)
    decks = [p for p in b.pieces if p.kind == "deck"]
    assert decks and {p.variant for p in decks} == {"double"} and {p.track for p in decks} == {0}
    # 교대: 두 선로를 덮는 폭 = 복선교 상판 폭과 노반 폭(상대 선로 4.8 + 반폭 4) 중 넓은 쪽
    ab = [p for p in b.pieces if p.kind == "abutment"]
    assert len(ab) == 2
    assert ab[0].left == pytest.approx(4.33, abs=0.01) and ab[0].right == pytest.approx(9.13, abs=0.01)


def test_abutment_covers_wide_formation(hsr):
    b = _builder(hsr, lambda s: np.full_like(np.asarray(s, dtype=float), 4.8), formation_half_width=6.0)
    ab = next(p for p in b.pieces if p.kind == "abutment")
    assert ab.left == pytest.approx(6.0) and ab.right == pytest.approx(4.8 + 6.0)


def test_double_bridge_widens_to_actual_spacing(hsr):
    b = _builder(hsr, lambda s: np.full_like(np.asarray(s, dtype=float), 5.2))
    deck = next(p for p in b.pieces if p.kind == "deck")
    parts = b._deck(deck)
    y = np.concatenate([p.vertices[:, 1] for p in parts])
    # 오른쪽 끝(-y) = 9.13 + (5.2 - 4.8), 왼쪽 끝은 그대로
    assert -y.min() == pytest.approx(9.13 + 0.4, abs=0.02) and y.max() == pytest.approx(4.33, abs=0.02)


def test_main_on_right_uses_mirrored_double(hsr):
    b = _builder(hsr, lambda s: np.full_like(np.asarray(s, dtype=float), -4.8))
    decks = [p for p in b.pieces if p.kind == "deck"]
    assert {p.variant for p in decks} == {"double_m"}
    y = np.concatenate([p.vertices[:, 1] for p in b._deck(decks[0])])
    assert y.max() == pytest.approx(9.13, abs=0.02) and -y.min() == pytest.approx(4.33, abs=0.02)


def test_single_left_right_where_tracks_diverge(hsr):
    # 0~250 m 간격 4.8, 그 뒤로 벌어짐 (250 m 이후 1 m 당 0.05 m)
    def lat(s):
        s = np.asarray(s, dtype=float)
        return 4.8 + np.clip(s - 250, 0, None) * 0.05
    b = _builder(hsr, lat)
    decks = sorted((p for p in b.pieces if p.kind == "deck"), key=lambda p: (p.start, p.track))
    early = [p for p in decks if p.end <= 250]
    late = [p for p in decks if p.start >= 300]
    assert {p.variant for p in early} == {"double"}
    assert {(p.variant, p.track) for p in late} == {("left", 0), ("right", 1)}
    # 단선교 R 은 상대 선로 선형 위에 놓임
    r = next(p for p in late if p.variant == "right")
    y = np.concatenate([q.vertices[:, 1] for q in b._deck(r)])
    off = lat([r.start, r.end])
    assert -y.max() > off.min() - 2.71 - 0.05 and -y.min() < off.max() + 4.5 + 0.05
    # 종점 교대(간격 12.3 m 넘음 → 묶음 밖): 선로마다 따로
    end = [p for p in b.pieces if p.kind == "abutment" and p.direction < 0]
    assert {(p.variant, p.track) for p in end} == {("left", 0), ("right", 1)}


def test_no_partner_falls_back_to_single(hsr):
    b = _builder(hsr, lambda s: np.full_like(np.asarray(s, dtype=float), np.nan))
    assert {p.variant for p in b.pieces if p.kind == "deck"} == {"single"}
    assert {p.track for p in b.pieces} == {0}


def test_build_merges_hsr_parts(hsr):
    b = _builder(hsr, lambda s: np.full_like(np.asarray(s, dtype=float), 4.8))
    parts = b.build(b.pieces)
    kinds = {k for k, _ in parts}
    assert kinds == {"deck", "pier", "abutment"}
    textures = {p.texture for _, p in parts}
    assert {"concrete.bmp", "이미지 210.png"} <= textures
    files = {f.split("/")[-1] for f in b.texture_files()}
    assert {"concrete.bmp", "이미지 210.png", "Blacktop Old 01.jpg", "Metal_Corrogated_Shiny.jpg"} <= files


# ── 일반철도 복선 (PSC 거더 복선교 4.3 m + 단선교 L / 반전 R) ──
@pytest.fixture(scope="module")
def gen():
    spec = BridgeSpec(kind="gen").validate()
    return spec, spec.load_variants()


def test_gen_templates(gen):
    spec, t = gen
    assert spec.track_spacing == pytest.approx(4.3)
    assert "일반철도 복선" in spec.describe()
    double = t["double"]
    assert double.deck_left == pytest.approx(3.3, abs=0.01) and double.deck_right == pytest.approx(7.6, abs=0.01)
    assert double.pier and double.pier_foot_y == pytest.approx(-29.6, abs=0.01)
    # R = 단선 템플릿(L) 반전
    assert t["right"].deck_left == pytest.approx(t["left"].deck_right)
    assert t["right"].deck_right == pytest.approx(t["left"].deck_left)


def test_gen_double_and_widening(gen):
    b = _builder(gen, lambda s: np.full_like(np.asarray(s, dtype=float), 4.3))
    assert b.overlap_spacing == pytest.approx(2 * gen[1]["left"].deck_right)
    decks = [p for p in b.pieces if p.kind == "deck"]
    assert {p.variant for p in decks} == {"double"}
    ab = next(p for p in b.pieces if p.kind == "abutment")
    assert ab.left == pytest.approx(4.0) and ab.right == pytest.approx(4.3 + 4.0)
    b = _builder(gen, lambda s: np.full_like(np.asarray(s, dtype=float), 5.0))
    y = np.concatenate([p.vertices[:, 1] for p in b._deck(next(p for p in b.pieces if p.kind == "deck"))])
    assert -y.min() == pytest.approx(7.6 + 0.7, abs=0.02) and y.max() == pytest.approx(3.3, abs=0.02)


def test_gen_single_left_right_where_tracks_diverge(gen):
    b = _builder(gen, lambda s: np.full_like(np.asarray(s, dtype=float), 12.0))
    decks = [p for p in b.pieces if p.kind == "deck"]
    assert {(p.variant, p.track) for p in decks} == {("left", 0), ("right", 1)}
    files = {f.split("/")[-1] for f in b.texture_files()}
    assert {"프로젝트 교량배치2.png", "이미지 222.png", "Polished Concrete New.jpg"} <= files
