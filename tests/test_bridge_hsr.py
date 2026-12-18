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


# ── 여러 선로 교량: 선로 묶음별 교량 + 확폭교 ──
def _multi(kind_set, paths, bridge=(100, 300), ground=20.0):
    spec, variants = kind_set
    return BridgeBuilder(variants["left"], spec, _path(), {"bridge": [("A", *bridge)]},
                         lambda xy: np.full(len(xy), ground), 4.0, variants=variants,
                         track_paths=paths, labels={1: 11, 2: 12, 3: 13})


def _converging(spacing):
    """선로 1 = +간격, 2 = +간격+5 → +간격, 3 = -5 → 0 (250 에서 1·본선과 합쳐짐)"""
    k = lambda s: np.clip((250 - np.asarray(s, dtype=float)) / 100, 0, 1) * 5.0
    return {1: _path(lambda s: np.full_like(s, spacing)), 2: _path(lambda s: spacing + k(s)),
            3: _path(lambda s: -k(s))}


def test_station_tracks_get_widened_bridge(hsr):
    b = _multi(hsr, _converging(4.8))
    decks = sorted((p for p in b.pieces if p.kind == "deck"), key=lambda p: p.start)
    # 4선이 겹치는 곳은 확폭교 하나 (본선 기준), 두 선로가 본선·선로1 과 합쳐진 뒤는 복선교
    assert {p.track for p in decks} == {0}
    assert [p.variant for p in decks] == ["wide"] * 6 + ["double"] * 2
    w = b.wides[decks[0].wide]
    assert w.left[0] == pytest.approx(-5.0) and w.right[0] == pytest.approx(9.8)
    assert set(w.members) == {0, 1, 2, 3}
    # 상판: 바깥 선로 밖으로 복선교 상판 끝(왼쪽 4.33 / 오른쪽 9.13 - 4.8)까지
    y = np.concatenate([q.vertices[:, 1] for q in b._deck(decks[0])])
    assert y.max() == pytest.approx(5.0 + 4.33, abs=0.05)
    assert -y.min() == pytest.approx(9.8 + 4.33, abs=0.05)
    assert b.wide_summary() == ["교량 A: 확폭교 100~250 (6경간, 선로 0, 11, 12, 13, 바깥 선로 간격 최대 14.8 m)"]
    # 교대: 확폭교 전체 폭
    ab = next(p for p in b.pieces if p.kind == "abutment" and p.direction > 0)
    assert ab.variant == "wide" and ab.left == pytest.approx(5.0 + 4.33) and ab.right == pytest.approx(9.8 + 4.33)


def _columns(parts):
    """교각 부재 중 지반까지 내려가는 기둥 부재(기둥 묶음 하나씩)의 횡 범위 (오른쪽 +)"""
    foot = min(p.vertices[:, 2].min() for p in parts)
    return sorted((-p.vertices[:, 1].max(), -p.vertices[:, 1].min()) for p in parts
                  if p.vertices[:, 2].min() < foot + 0.01)


def test_widened_pier_has_column_per_track_pair(hsr):
    b = _multi(hsr, _converging(4.8))
    pier = next(p for p in b.pieces if p.kind == "pier" and p.station == pytest.approx(125))
    assert pier.variant == "wide"
    parts = b._pier(pier)
    cols = _columns(parts)
    # 선로 -5, 0 / 4.8, 9.8 → 두 쌍 가운데 -2.5, 7.3 을 코핑 아래 끝(늘린 뒤 -4.1 ~ 9.0) 안으로 당김, 기둥 폭 4 m
    assert len(cols) == 2
    centers = [(a + b) / 2 for a, b in cols]
    assert centers[0] == pytest.approx(-2.08, abs=0.05) and centers[1] == pytest.approx(6.88, abs=0.05)
    assert all(b - a == pytest.approx(4.0, abs=0.01) for a, b in cols)
    foot = min(p.vertices[:, 2].min() for p in parts)
    assert foot == pytest.approx(20 - config.BRIDGE_FOOTING_EMBED_M, abs=0.01)
    # 넓힌 코핑 아래 면
    assert any(len(p.faces) == 2 for p in parts)


def test_gen_widened_pier_repeats_column_pairs(gen):
    b = _multi(gen, _converging(4.3))
    pier = next(p for p in b.pieces if p.kind == "pier" and p.station == pytest.approx(125))
    cols = _columns(b._pier(pier))
    # 일반철도 복선교 기둥은 선로마다 하나(두 기둥이 한 묶음) → 선로 쌍마다 묶음 → 기둥 4개
    assert len(cols) == 2
    # 선로 -5, 0 / 4.3, 9.3 → 묶음 가운데 -2.5, 6.8, 묶음 폭 6.7 m (기둥 -1.2 ~ 5.5)
    assert cols[0][0] == pytest.approx(-2.5 - 3.35, abs=0.05) and cols[1][1] == pytest.approx(6.8 + 3.35, abs=0.05)


def test_separate_track_group_gets_own_bridge(hsr):
    # 본선·선로1 복선 + 40 m 옆 같은 높이 복선(선로 2·3): 묶음마다 복선교, 교대도 따로
    paths = {1: _path(4.8), 2: _path(40.0), 3: _path(44.8)}
    b = _multi(hsr, paths)
    decks = {(p.variant, p.track, p.partner) for p in b.pieces if p.kind == "deck"}
    assert decks == {("double", 0, 1), ("double", 2, 3)}
    ab = {(p.track, p.direction) for p in b.pieces if p.kind == "abutment"}
    assert ab == {(0, 1), (0, -1), (2, 1), (2, -1)}
    assert b.partner_tracks == [1, 2, 3]
    assert len(b.abutment_crests(2)) == 2


def test_far_or_other_level_tracks_are_not_bridged(hsr):
    # 같은 측점 범위라도 멀리 있는 다른 노선, 늘 높이가 다른 선로는 교량에 넣지 않음
    paths = {1: _path(4.8), 2: _path(2700.0), 3: _path(30.0, z=60.0)}
    b = _multi(hsr, paths)
    assert {p.track for p in b.pieces} == {0}
    assert {p.variant for p in b.pieces if p.kind == "deck"} == {"double"}


# ── 라멘 정거장 (구조물표 `라멘` 시트) ──
def _rahmen(kind_set, paths, rahmen, bridge=(100, 300), **spec_kw):
    spec, variants = kind_set
    from dataclasses import replace as _replace
    spec = _replace(spec, **spec_kw)
    return BridgeBuilder(variants["left"], spec, _path(), {"bridge": [("A", *bridge)], "rahmen": rahmen},
                         lambda xy: np.full(len(xy), 20.0), 4.0, variants=variants, track_paths=paths,
                         labels={1: 11, 2: 12, 3: 13})


def test_rahmen_replaces_bridge_of_station_tracks(hsr):
    # 본선 0, 4.8, 15 m 정거장 선로 + 80 m 옆 다른 선로(묶음 밖): 150~250 라멘
    paths = {1: _path(4.8), 2: _path(15.0), 3: _path(80.0)}
    b = _rahmen(hsr, paths, [("R", 150, 250, 0)])
    blocks = sorted((p for p in b.pieces if p.kind == "rahmen"), key=lambda p: p.start)
    assert [(round(p.start, 1), round(p.end, 1)) for p in blocks] == [(150, 183.3), (183.3, 216.7), (216.7, 250)]
    assert b.rahmen_tracks[("R", 150, 250)] == {0, 1, 2}
    w = b.wides[blocks[0].wide]
    assert (w.left[0], w.right[0]) == (0.0, 15.0)
    # 라멘 구간 안에는 묶음 밖 선로 3 의 교량만, 밖에는 모든 선로
    inside = [p for p in b.pieces if p.kind in ("deck", "pier") and 150 < p.station < 250]
    assert inside and {p.track for p in inside} == {3}
    outside = {p.track for p in b.pieces if p.kind == "deck" and p.end <= 150}
    assert outside == {0, 2, 3}  # 0 = 복선교(0·1), 2 = 단선교, 3 = 단선교
    assert any(p.kind == "pier" and p.station == pytest.approx(150) and p.track == 3 for p in b.pieces)
    assert b.rahmen_summary() == ["라멘 R: 150~250 블록 3개, 선로 0, 11, 12, 슬래브 폭 23.7~23.7 m"]


def test_rahmen_geometry(hsr):
    paths = {1: _path(4.8), 2: _path(15.0)}
    b = _rahmen(hsr, paths, [("R", 150, 250, 0)])
    block = next(p for p in b.pieces if p.kind == "rahmen")
    (part,) = b._rahmen(block)
    v = part.vertices
    lat = -v[:, 1]
    # 슬래브 폭 = 바깥 선로 ± 복선교 상판 끝 (4.33), 방호벽 위 = 노반면 + 1 m, 기둥 바닥 = 지반 - 근입
    # (세계 좌표 z 는 세그먼트 객체를 노반 높이만큼 내려 놓는 만큼 올라가 있음: 노반면 = 레일면)
    assert lat.min() == pytest.approx(-4.33, abs=0.01) and lat.max() == pytest.approx(15 + 4.33, abs=0.01)
    assert v[:, 2].max() == pytest.approx(50 + 1.0)
    assert v[:, 2].min() == pytest.approx(20 - config.BRIDGE_FOOTING_EMBED_M)
    # 기둥: 가로 0~15 m 를 10 m 이하 간격 → 3열, 블록 33.3 m 를 10 m 에 가까운 등분 → 3줄
    low = v[v[:, 2] < 25]
    xs = np.unique(np.round(-low[:, 1], 1))
    assert sorted({round(float(x)) for x in xs}) == [-1, 1, 7, 8, 14, 16]
    rows = np.unique(np.round(low[:, 0], 1))
    assert len(rows) == 6 and rows.min() == pytest.approx(150 + 33.33 / 6 - 0.6, abs=0.05)
    assert part.texture == "concrete.bmp" and part.uv is not None


def test_rahmen_at_bridge_end_gets_wide_abutment(hsr):
    b = _rahmen(hsr, {1: _path(4.8), 2: _path(15.0)}, [("R", 100, 160, 0)], rahmen_edge=2.0)
    ab = next(p for p in b.pieces if p.kind == "abutment" and p.direction > 0)
    assert ab.variant == "rahmen" and ab.left == pytest.approx(4.0) and ab.right == pytest.approx(19.0)
    parts = b._abutment(ab)
    # 받침부 윗면 = 슬래브 아래
    assert max(p.vertices[:, 2].max() for p in parts) < 50
    end = next(p for p in b.pieces if p.kind == "abutment" and p.direction < 0)
    assert end.variant != "rahmen"


def test_merge_rahmen_into_bridges():
    from structure.bridge import merge_rahmen
    sl = {"bridge": [("A", 100, 300)], "tunnel": [], "rahmen": [("R1", 250, 400, 0), ("R2", 900, 1000, 0)]}
    out = merge_rahmen(sl)
    assert out["bridge"] == [("A", 100, 400), ("R2", 900, 1000)]
    assert merge_rahmen({"bridge": [("A", 1, 2)]}) == {"bridge": [("A", 1, 2)]}


def test_rahmen_spec_validation():
    with pytest.raises(ValueError):
        BridgeSpec(kind="hsr", rahmen_col=0).validate()
    with pytest.raises(ValueError):
        BridgeSpec(kind="hsr", rahmen_beam=-1).validate()
