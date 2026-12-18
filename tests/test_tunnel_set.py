"""터널 세트 (고속철도 복선 D=5.0): 텍스처 덮어쓰기, 라이닝 블록, 복선 갱문 반전·넓힘"""
import logging
import os

import numpy as np
import pytest

from corridor.cross_section import CrossSectionSpec
from structure.bridge import BridgePairing, TrackPath
from structure.csv_object import MeshPart, retexture
from structure.portal import TUNNEL_SETS, PortalBuilder, PortalSpec, PortalTemplate, _clip_triangles, bevel_portal
from structure.tunnel_lining import LiningTemplate, place_blocks

SET = TUNNEL_SETS["hsr_d5"]
LINING = os.path.join(SET["dir"], SET["lining"])


def _straight_path(length=700.0, z=100.0):
    st = np.arange(0.0, length + 1, 25.0)
    return TrackPath(st, np.column_stack([st, np.zeros_like(st), np.full_like(st, z)]))


def _part(vertices, faces):
    faces = np.asarray(faces)
    return MeshPart(np.asarray(vertices, dtype=np.float64), faces, np.zeros(len(faces), dtype=bool),
                    None, (10, 20, 30, 255), "old.png")


def test_retexture_projects_on_dominant_axis():
    # 바닥(법선 +y)과 옆벽(법선 -x) 사각형
    floor = _part([(0, 0, 0), (0, 0, 2), (2, 0, 2), (2, 0, 0)], [(0, 1, 2), (0, 2, 3)])
    out = retexture(floor, "new.jpg", 0.5)
    assert out.texture == "new.jpg" and out.color == (255, 255, 255, 255)
    np.testing.assert_allclose(out.uv, floor.vertices[:, [0, 2]] * 0.5)
    wall = _part([(0, 0, 0), (0, 3, 0), (0, 3, 4), (0, 0, 4)], [(0, 1, 2), (0, 2, 3)])
    np.testing.assert_allclose(retexture(wall, "new.jpg", 1.0).uv, wall.vertices[:, [2, 1]])


def test_lining_template_drops_caps_and_outer_shell():
    # 단면 가운데(0, 0) 둘레 사각 관: 안쪽 면(법선이 가운데로)만 남고, 바깥 면·블록 끝 면은 버림
    L = 10.0

    def wall(x, inward):
        v = [(x, -1, 0), (x, 1, 0), (x, 1, L), (x, -1, L)]
        f = [(0, 1, 2), (0, 2, 3)]
        # (0,1,2) 법선 = (+1)·sign(x) 방향 → 가운데를 보게 하려면 x > 0 에서 반대로 감음
        if (x > 0) == inward:
            f = [t[::-1] for t in f]
        return v, f

    verts, faces = [], []
    for x, inward in ((2, True), (-2, True), (3, False), (-3, False)):
        v, f = wall(x, inward)
        faces += [tuple(i + len(verts) for i in t) for t in f]
        verts += v
    cap = [(2, -1, 0), (3, -1, 0), (3, 1, 0)]
    faces.append(tuple(range(len(verts), len(verts) + 3)))
    verts += cap
    t = LiningTemplate([_part(verts, faces)], block_length=L)
    kept = t.parts[0].vertices[t.parts[0].faces]
    assert len(kept) == 4
    assert np.allclose(np.abs(kept[:, :, 0]), 2)


def test_bundled_lining_block():
    t = LiningTemplate.load(LINING)
    assert t.block_length == 25.0 and len(t.parts) == 2
    raw = np.vstack([p.vertices for p in t.parts])
    assert raw[:, 0].min() == pytest.approx(-5.01, abs=0.05) and raw[:, 0].max() == pytest.approx(10.02, abs=0.05)
    # 남은 면은 라이닝 안쪽 (바깥 껍질 버림): 원래 단면보다 좁음
    v = np.vstack([p.vertices[p.faces].reshape(-1, 3) for p in t.parts])
    assert v[:, 0].min() > raw[:, 0].min() + 0.3 and v[:, 0].max() < raw[:, 0].max() - 0.3
    for p in t.parts:
        z = p.vertices[p.faces][:, :, 2]
        assert not ((np.abs(z) < 0.01).all(axis=1) | (np.abs(z - 25) < 0.01).all(axis=1)).any()
    r = t.retextured("Polished Concrete New.jpg", 0.4)
    assert {p.texture for p in r.parts} == {"Polished Concrete New.jpg"}
    assert all(p.uv is not None for p in r.parts)


def test_place_blocks_fills_range_with_whole_blocks():
    t = LiningTemplate.load(LINING)
    parts = place_blocks(t, _straight_path(), 100.0, 210.0, height=0.0)
    assert len(parts) == len(t.parts)
    for p, src in zip(parts, t.parts):
        assert len(p.vertices) == 4 * len(src.vertices)  # round(110 / 25) = 4 블록
        assert len(p.faces) == 4 * len(src.faces)
    allv = np.vstack([p.vertices for p in parts])
    assert allv[:, 0].min() == pytest.approx(100.0, abs=1e-6) and allv[:, 0].max() == pytest.approx(210.0, abs=1e-6)
    assert place_blocks(t, _straight_path(), 100.0, 100.2, 0.0) == []


def test_from_set():
    s = PortalSpec.from_set("hsr_d5", cover=2.0, start_template="ignored.csv")
    assert s.kind == "hsr_d5" and s.enabled and s.mirror_end and s.cover == 2.0
    assert s.start_template == s.end_template == os.path.join(SET["dir"], SET["portal"])
    assert s.track_spacing == 5.0 and os.path.basename(s.texture) == "Polished Concrete New.jpg"
    s.validate()
    assert "고속철도 복선" in s.describe()
    assert PortalSpec.from_set("single", cover=3.0) == PortalSpec(cover=3.0)
    with pytest.raises(ValueError):
        PortalSpec.from_set("nope")


def _set_builder(lateral, caplog=None):
    spec = PortalSpec.from_set("hsr_d5")
    start = PortalTemplate.load(spec.start_template)
    path = _straight_path()
    st = path.s
    lat = np.full(len(st), float(lateral))
    pairing = BridgePairing(st, np.where(np.isfinite(lat), 1, -1), lat, {1: path}, group_limit=12.0)
    return PortalBuilder(spec, start, start.mirrored(), path, {"tunnel": [("T1", 200.0, 500.0)]},
                         CrossSectionSpec(), 4.0, pairing=pairing, lining_template=LiningTemplate.load(LINING))


def _portal(b, sign):
    return next(p for p in b.portals if p.sign == sign)


def test_bundled_portal_drops_terrain():
    t = PortalTemplate.load(os.path.join(SET["dir"], SET["portal"]))
    v = np.vstack([p.vertices for p in t.parts])
    assert v[:, 0].min() == pytest.approx(-5.35, abs=0.05) and v[:, 0].max() == pytest.approx(10.35, abs=0.05)
    assert t.hood_length == pytest.approx(23.25, abs=0.05)


def test_double_portal_follows_partner_side_and_spacing():
    hw = 4.0
    # 상대 선로 오른쪽 5.0 m (템플릿 그대로)
    b = _set_builder(5.0)
    t, ext = b._variant(_portal(b, 1))
    assert t.x_left == pytest.approx(-5.35, abs=0.05) and t.x_right == pytest.approx(10.35, abs=0.05)
    assert ext == {-1: hw, 1: hw + 5.0}
    # 종점 갱문(터널 쪽을 보는 좌표)은 좌우가 바뀜
    t, ext = b._variant(_portal(b, -1))
    assert t.x_left == pytest.approx(-10.35, abs=0.05) and t.x_right == pytest.approx(5.35, abs=0.05)
    assert ext == {-1: hw + 5.0, 1: hw}
    # 상대 선로 왼쪽: 좌우 반전
    b = _set_builder(-5.0)
    t, ext = b._variant(_portal(b, 1))
    assert t.x_left == pytest.approx(-10.35, abs=0.05) and t.x_right == pytest.approx(5.35, abs=0.05)
    assert ext == {-1: hw + 5.0, 1: hw}
    # 간격 7 m: 상대 선로 쪽 절반만 2 m 넓힘
    b = _set_builder(7.0)
    t, _ = b._variant(_portal(b, 1))
    assert t.x_left == pytest.approx(-5.35, abs=0.05) and t.x_right == pytest.approx(12.35, abs=0.05)
    lining = np.vstack([p.vertices for p in b.build_lining(("T1", 200.0, 300.0))])
    assert -lining[:, 1].max() == pytest.approx(-5.01, abs=0.05)   # 왼쪽 끝 (오른쪽 = -y)
    assert -lining[:, 1].min() == pytest.approx(12.02, abs=0.05)


def test_double_portal_without_partner_warns(caplog):
    b = _set_builder(np.nan)
    with caplog.at_level(logging.WARNING):
        t, ext = b._variant(_portal(b, 1))
    assert ext == {-1: 4.0, 1: 4.0}
    assert t.x_right == pytest.approx(10.35, abs=0.05)
    assert "상대 선로가 없어" in caplog.text


def test_honam_set_reuses_fitted_gyeongbu_portal():
    s = PortalSpec.from_set("hsr_d48").validate()
    assert s.track_spacing == 4.8 and s.start_template == os.path.join(SET["dir"], SET["portal"])
    assert os.path.dirname(s.lining_template).endswith("hsr_d48")
    x_src, levels, y_scale = s.portal_fit
    raw = PortalTemplate.load(s.start_template)
    fit = raw.fitted(x_src, levels, y_scale)
    # 대응점: 왼쪽 선로 0 고정, 오른쪽 선로 5.0 → 4.8, 안쪽 벽 -4.6 / 9.6 → -4.23 / 9.03
    v0, v1 = np.vstack([p.vertices for p in raw.parts]), np.vstack([p.vertices for p in fit.parts])
    for a, b in ((0.0, 0.0), (5.0, 4.8), (-4.6, -4.23), (9.6, 9.03)):
        m = np.abs(v0[:, 0] - a) < 1e-6
        if m.any():
            assert np.allclose(v1[m, 0], b)
    assert fit.top == pytest.approx(raw.top * 8.75 / 9.09)
    assert fit.hood_length == pytest.approx(raw.hood_length)
    assert fit.x_left > raw.x_left and fit.x_right < raw.x_right  # 바깥 벽도 끝 구간 기울기로 줄어듦
    lining = LiningTemplate.load(s.lining_template)
    v = np.vstack([p.vertices[p.faces].reshape(-1, 3) for p in lining.parts])
    assert v[:, 0].min() == pytest.approx(-4.23, abs=0.01) and v[:, 0].max() == pytest.approx(9.03, abs=0.01)
    assert v[:, 1].max() == pytest.approx(8.75, abs=0.01)
    with pytest.raises(ValueError):
        raw.fitted((0, 1), ((0.0, (1, 0)),), 1.0)


SINGLE = TUNNEL_SETS["hsr_single"]


def test_fitted_interpolates_targets_by_height():
    part = _part([(-1, 0, 0), (-1, 2, 0), (1, 1, 0), (3, 4, 0)], [(0, 1, 2), (1, 2, 3)])
    t = PortalTemplate([part])
    f = t.fitted((-1, 1), ((0.0, (-2, 2)), (2.0, (-4, 4))), 0.5)
    v = f.parts[0].vertices
    np.testing.assert_allclose(v[:, 1], [0, 1, 0.5, 2])
    # 높이 0 → -2/2, 1 → -3/3, 0.5 → -2.5/2.5, 2 이상 → -4/4 (대응점 바깥은 끝 구간 기울기로 연장)
    np.testing.assert_allclose(v[:, 0], [-2, -3, 2.5, 12])  # 3 → 4 + (3 - 1) × 4


def test_single_bore_set():
    s = PortalSpec.from_set("hsr_single").validate()
    assert s.single_bore and s.portal_bevel and s.track_spacing == 0.0
    assert s.start_template == s.lining_template  # 갱문 = 라이닝 블록을 경사 절단
    lining = LiningTemplate.load(s.lining_template)
    lv = np.vstack([p.vertices[p.faces].reshape(-1, 3) for p in lining.parts])
    assert lv[:, 0].min() == pytest.approx(-4.55, abs=0.01) and lv[:, 0].max() == pytest.approx(2.95, abs=0.01)


def test_bevel_portal_cuts_lining_block_on_slope():
    s = PortalSpec.from_set("hsr_single")
    t = bevel_portal(s.lining_template, slope=1.5, crown_overhang=1.0)
    assert len(t.parts) == 2  # 벽 부착물(블록 일부 길이) 제외
    v = np.vstack([p.vertices for p in t.parts])
    top, bottom = t.top, v[:, 1].min()
    assert top == pytest.approx(8.807, abs=0.01) and bottom == pytest.approx(-1.142, abs=0.01)
    assert t.hood_length == pytest.approx(1.0 + 1.5 * (top - bottom), abs=0.01)
    assert v[:, 2].max() == pytest.approx(0.0, abs=1e-6)
    # 모든 정점이 경사면 안쪽(터널 쪽): z >= -1 - 1.5 × (top - y)
    assert (v[:, 2] >= -1.0 - 1.5 * (top - v[:, 1]) - 1e-6).all()
    # 갱구면 단면은 라이닝 블록 단면 그대로
    assert (t.x_left, t.x_right) == pytest.approx((-4.9, 3.3), abs=0.01)
    # 테두리 면은 경사면 바깥(위·터널 밖)을 향함
    tri = np.vstack([p.vertices[p.faces] for p in t.parts])
    z, y = tri[:, :, 2], tri[:, :, 1]
    on_rim = (np.abs(z - (-1.0 - 1.5 * (top - y))) < 1e-6).all(axis=1)
    n = np.cross(tri[on_rim, 1] - tri[on_rim, 0], tri[on_rim, 2] - tri[on_rim, 0])
    assert on_rim.sum() > 50 and (n @ np.array([0.0, 1.5, -1.0]) > 0).all()


def test_clip_triangles():
    v = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], dtype=float)
    cv, cf = _clip_triangles(v, np.array([[0, 1, 2]]), lambda q: 1.0 - q[:, 0])  # x <= 1
    assert len(cf) == 2 and cv[:, 0].max() == pytest.approx(1.0)
    area = sum(np.linalg.norm(np.cross(cv[f[1]] - cv[f[0]], cv[f[2]] - cv[f[0]])) / 2 for f in cf)
    assert area == pytest.approx(1.5)


def _single_builder(lateral):
    spec = PortalSpec.from_set("hsr_single")
    start = bevel_portal(spec.start_template, spec.slope_ratio)
    path = _straight_path()
    st = path.s
    lat = np.full(len(st), float(lateral))
    pairing = BridgePairing(st, np.where(np.isfinite(lat), 1, -1), lat, {1: path}, group_limit=12.0)
    return PortalBuilder(spec, start, start.mirrored(), path, {"tunnel": [("T1", 200.0, 500.0)]},
                         CrossSectionSpec(), 4.0, pairing=pairing, lining_template=LiningTemplate.load(
                             spec.lining_template))


def test_single_bore_mirrors_by_partner_side(caplog):
    base = _single_builder(np.nan)
    with caplog.at_level(logging.WARNING):
        t0, ext = base._variant(_portal(base, 1))
    assert ext == {-1: 4.0, 1: 4.0} and not caplog.text  # 상대 선로 없음: L 그대로, 경고 없음
    # 상대 선로가 멀리(30 m) 오른쪽: L, 넓힘 없음
    b = _single_builder(30.0)
    t, ext = b._variant(_portal(b, 1))
    assert (t.x_left, t.x_right) == pytest.approx((t0.x_left, t0.x_right)) and ext == {-1: 4.0, 1: 4.0}
    # 왼쪽: R (반전), 라이닝도 반전 (오른쪽 = -y)
    b = _single_builder(-30.0)
    t, _ = b._variant(_portal(b, 1))
    assert (t.x_left, t.x_right) == pytest.approx((-t0.x_right, -t0.x_left))
    lv = np.vstack([p.vertices for p in b.build_lining(("T1", 200.0, 300.0))])
    assert -lv[:, 1].max() == pytest.approx(-3.3, abs=0.01) and -lv[:, 1].min() == pytest.approx(4.9, abs=0.01)
    hv = np.vstack([p.vertices for p in b.build_hood(_portal(b, 1))])
    assert -hv[:, 1].max() == pytest.approx(-3.3, abs=0.01) and -hv[:, 1].min() == pytest.approx(4.9, abs=0.01)
    # 상대 선로가 단면 폭보다 가까우면 경고
    b = _single_builder(4.8)
    with caplog.at_level(logging.WARNING):
        b._variant(_portal(b, 1))
    assert "겹칩니다" in caplog.text


def test_general_double_set():
    s = PortalSpec.from_set("gen_d43").validate()
    assert s.track_spacing == 4.3 and not s.single_bore and not s.portal_bevel
    t = PortalTemplate.load(s.start_template)
    assert len(t.parts) == 2  # 지형(grass) 메쉬 제거
    assert all("grass" not in (p.texture or "") for p in t.parts)
    assert t.hood_length == pytest.approx(10.0) and (t.x_left, t.x_right) == pytest.approx((-3.77, 8.07))
    lining = LiningTemplate.load(s.lining_template)
    lv = np.vstack([p.vertices[p.faces].reshape(-1, 3) for p in lining.parts])
    # 두 선로 가운데(2.15)에 대칭인 안쪽 단면
    assert (lv[:, 0].min() + lv[:, 0].max()) / 2 == pytest.approx(2.15, abs=0.01)


def test_joined_tunnel_ends_get_no_portal():
    from structure.portal import joined_ends
    tunnels = [("A", 100.0, 500.0), ("B", 500.0, 900.0), ("C", 1500.0, 1800.0)]
    assert joined_ends(tunnels) == [500.0]
    assert joined_ends([("A", 100.0, 500.0), ("B", 503.0, 900.0)]) == [500.0, 503.0]
    assert joined_ends([("A", 100.0, 500.0), ("B", 520.0, 900.0)]) == []


def test_general_single_set_is_default_portal():
    import config
    s = PortalSpec.from_set("gen_single").validate()
    assert s.single_bore and not s.portal_bevel and s.track_spacing == 0.0
    assert s.start_template == os.path.normpath(config.DEFAULT_PORTAL_START_TEMPLATE)
    assert s.lining_template == "" and s.texture == ""  # 라이닝은 갱문 단면을 늘림, 원본 텍스처
    assert PortalSpec.from_set("gen_d43").single_set == "gen_single"
