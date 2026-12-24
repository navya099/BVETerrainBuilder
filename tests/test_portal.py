"""터널 갱문 배치와 갱구부 사면"""
import numpy as np
import pytest

import config
from corridor.cross_section import CrossSectionSpec
from corridor.track_corridor import classify_ranges
from structure.bridge import TrackPath
from structure.csv_object import MeshPart
from structure.portal import (PortalBuilder, PortalSpec, PortalTemplate, _portal_profile, _upper_hull,
                              create_portal_builder)
from structure.tunnel_lining import lining_pieces, tunnel_section

START, END = config.DEFAULT_PORTAL_START_TEMPLATE, config.DEFAULT_PORTAL_END_TEMPLATE


def _straight_path(z=100.0):
    st = np.arange(0.0, 701.0, 25.0)
    return TrackPath(st, np.column_stack([st, np.zeros_like(st), np.full_like(st, z)]))


def _builder(tunnels=(("T1", 200.0, 500.0),), section=CrossSectionSpec(), **spec):
    s = PortalSpec(START, END, **spec)
    return PortalBuilder(s, PortalTemplate.load(START), PortalTemplate.load(END), _straight_path(),
                         {"tunnel": list(tunnels)}, section, formation_half_width=4.0)


def test_bundled_templates_drop_terrain():
    for path in (START, END):
        t = PortalTemplate.load(path)
        assert len(t.parts) == 2  # 갱문 콘크리트 + 라이닝 (grass 사면 덩어리 제거)
        assert all("grass" not in (p.texture or "").lower() for p in t.parts)
        assert t.hood_length == pytest.approx(12.5, abs=0.01)
        assert t.top == pytest.approx(7.41, abs=0.01)
        assert t.toe_y == pytest.approx(0.16, abs=0.01)
    start, end = PortalTemplate.load(START), PortalTemplate.load(END)
    # 종점용은 시점용의 좌우 반전
    assert start.x_left == pytest.approx(-end.x_right) and start.x_right == pytest.approx(-end.x_left)
    assert start.top_at(0.0) == pytest.approx(7.4, abs=0.05)
    assert np.isnan(start.top_at(5.0))
    assert set(map(lambda f: f.split("/")[-1], start.texture_files())) == {
        "Polished Concrete New.jpg", "0011-concrete-bare-clean-texture-seamless_tone.bmp"}


def test_upper_hull_keeps_highest_per_x():
    hull = _upper_hull([(-1, 0), (-1, 2), (0, 3), (1, 2), (1, 0), (0, 0)])
    assert hull.tolist() == [[-1, 2], [0, 3], [1, 2]]


def test_backfill_plane_is_set_back_from_hood_slope():
    """갱문 경사면(테두리)보다 되메우기 평면이 터널 쪽으로 1 m 뒤: 같은 높이에서 수평 1 m 차이"""
    b = _builder()
    t = b.templates[1]
    portal = b.portals[0]
    # 갱문 끝 윗면(0.16) 높이에서 평면 위치 = 갱문 끝 + 1 m
    d_toe_height = (t.toe_y - b.edge_y) * 1.5
    station = portal.station - b.face_distance(1) + d_toe_height
    assert station == pytest.approx(portal.station - t.hood_length + 1.0, abs=1e-6)
    # 갱문 꼭대기는 평면보다 1 m 앞(진행 반대쪽)으로 나옴: 갱문 꼭대기 높이에서 평면 측점
    hv = np.vstack([p.vertices for p in b.build_hood(portal)])
    crown_station = hv[hv[:, 2] > hv[:, 2].max() - 0.01, 0].min()
    plane_station = portal.station - b.face_distance(1) + (t.top - b.edge_y) * 1.5
    assert plane_station - crown_station == pytest.approx(1.0, abs=0.05)


def test_spec_validation(tmp_path):
    assert not PortalSpec().enabled and PortalSpec().validate()
    assert PortalSpec(START, END).enabled
    with pytest.raises(ValueError):
        PortalSpec(slope_ratio=0).validate()
    with pytest.raises(ValueError):
        PortalSpec(cover=float("nan")).validate()
    with pytest.raises(ValueError):
        PortalSpec(setback=-1).validate()
    with pytest.raises(ValueError):
        PortalSpec(str(tmp_path / "x.csv"), END).validate()
    assert "1:1.5" in PortalSpec(START, END).describe()


def test_portals_and_corridor_extension():
    b = _builder(tunnels=(("T1", 200.0, 500.0), ("T0", -50.0, 100.0)))
    # 노선 시작 전에 시작하는 터널은 종점 갱문만
    assert [(p.tunnel, p.station, p.sign) for p in b.portals] == [
        ("T1", 200.0, 1), ("T1", 500.0, -1), ("T0", 100.0, -1)]
    d = b.face_distance(1)
    # 갱문 경사 시점(갱문 끝 윗면 0.16)에서 1 m 물린 1:1.5 되메우기 평면이 노반 끝 높이(-0.68 - 4 * 3%)와 만나는 곳
    assert d == pytest.approx(12.5 - 1.0 + (0.156 + 0.68 + 0.12) * 1.5, abs=0.01)
    # 갱구면에서 평면 높이 = 갱문 꼭대기 + 토피 1 m 가 되도록 꼭대기 선은 갱구면보다 터널 쪽
    assert b.crest_distance(1) == pytest.approx((7.407 + 1.0 + 0.68 + 0.12) * 1.5, abs=0.01)
    assert b.crest_distance(1) > d
    assert _builder(setback=0.0).face_distance(1) == pytest.approx(d + 1.0)
    sl = b.corridor_structures({"tunnel": [("T1", 200.0, 500.0), ("T0", -50.0, 100.0)], "bridge": [("B", 1, 2)]})
    name, s0, e0 = sl["tunnel"][0]
    assert name == "T1" and s0 == pytest.approx(200.0 - d) and e0 == pytest.approx(500.0 + d)
    assert sl["tunnel"][1][1] == -50.0 and sl["tunnel"][1][2] == pytest.approx(100.0 + d)
    assert sl["bridge"] == [("B", 1, 2)]
    kinds = classify_ranges(150.0, 250.0, sl)
    assert kinds[0].end == pytest.approx(200.0 - d)  # 토공은 힌지에서 끝남


def test_hood_placement_start_and_end():
    b = _builder()
    start, end = b.portals
    v = np.vstack([p.vertices for p in b.build_hood(start)])
    # 시점: 갱문은 갱구면(200) 앞쪽 12.5 m, 레일면(100 + 0.68) 기준 높이
    assert v[:, 0].min() == pytest.approx(187.5, abs=0.01) and v[:, 0].max() == pytest.approx(200.0, abs=0.01)
    assert v[:, 2].max() == pytest.approx(100.68 + 7.41, abs=0.01)
    # 오른쪽(진행 방향 오른쪽 = -y) 으로 더 넓은 템플릿 그대로
    assert -v[:, 1].min() == pytest.approx(3.975, abs=0.01)
    v = np.vstack([p.vertices for p in b.build_hood(end)])
    # 종점: 좌우 반전 템플릿을 180° 돌려 갱구면(500) 뒤쪽, 진행 방향 오른쪽으로 더 넓음 (시점과 같은 쪽)
    assert v[:, 0].min() == pytest.approx(500.0, abs=0.01) and v[:, 0].max() == pytest.approx(512.5, abs=0.01)
    assert -v[:, 1].min() == pytest.approx(3.975, abs=0.01)


def _normals(part):
    v = part.vertices[part.faces]
    return np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), v.mean(axis=1)


def test_tunnel_section_from_template():
    t = PortalTemplate.load(START)
    concrete, lining = tunnel_section(t, formation_half_width=2.0)
    assert "Polished" in concrete.texture and "0011" in lining.texture
    # 라이닝: 측면 통로 높이(0.156)부터 아치 꼭대기(6.91)까지 전체
    assert lining.segments[:, :, 1].min() == pytest.approx(0.156, abs=0.01)
    assert lining.segments[:, :, 1].max() == pytest.approx(6.908, abs=0.01)
    assert len(lining.segments) < 40  # 템플릿 110개 선분을 2 cm 오차로 단순화
    # 콘크리트: 바깥 껍질·슬래브는 빼고 통로 윗면·연석, 노반(±2 m) 밖 궤도 바닥만
    x, y = concrete.segments[:, :, 0], concrete.segments[:, :, 1]
    assert y.max() <= 0.16 and y.min() >= -0.75
    assert x.min() >= -2.6 and x.max() <= 3.13
    bed = y.max(axis=1) < -0.5
    assert bed.any() and (np.abs(x[bed]) >= 2.0 - 1e-9).all()
    # 노반 폭을 주지 않으면 궤도 바닥은 없음
    concrete, _ = tunnel_section(t)
    assert (concrete.segments[:, :, 1].max(axis=1) >= -0.5).all()


def test_lining_uses_full_track_bed_and_track_structures():
    b = _builder()
    concrete = [sp for sp in b.lining_section if "Polished" in sp.texture][0]
    bed = concrete.segments[concrete.segments[:, :, 1].max(axis=1) < -0.5]
    # 터널 안은 트랙이 없으므로 궤도 바닥 전체(연석 사이)를 씀
    assert bed[:, :, 0].min() == pytest.approx(-2.125, abs=0.01) and bed[:, :, 0].max() == pytest.approx(2.125, abs=0.01)
    # 트랙 없는 구간 = 터널 + 갱문 길이 (갱문 바닥이 트랙을 대신함)
    assert b.track_structures({"tunnel": [("T1", 200.0, 500.0)]})["tunnel"] == [("T1", 187.5, 512.5)]
    b = _builder(tunnels=(("T1", -50.0, 500.0),))  # 시점 갱문은 노선 밖 → 시점은 늘리지 않음
    assert b.track_structures({"tunnel": [("T1", -50.0, 500.0)]})["tunnel"] == [("T1", -50.0, 512.5)]


def test_lining_pieces_split():
    assert lining_pieces("T", 0.0, 200.0) == [("T", 0.0, 100.0), ("T", 100.0, 200.0)]
    assert len(lining_pieces("T", 0.0, 250.0)) == 3  # 100 m 이하로 고르게
    assert lining_pieces("T", 10.0, 10.2) == []


def test_lining_sweep_between_portals():
    b = _builder()
    assert b.lining == [("T1", 200.0, 300.0), ("T1", 300.0, 400.0), ("T1", 400.0, 500.0)]
    parts = b.build_lining(b.lining[0])
    v = np.vstack([p.vertices for p in parts])
    assert v[:, 0].min() == pytest.approx(200.0) and v[:, 0].max() == pytest.approx(300.0)
    # 진행 방향 오른쪽(-y) 이 넓은 시점 템플릿 단면, 레일면(100.68) 기준 높이
    assert -v[:, 1].min() == pytest.approx(3.475, abs=0.01) and v[:, 1].max() == pytest.approx(2.925, abs=0.01)
    assert v[:, 2].max() == pytest.approx(100.68 + 6.908, abs=0.01)
    # 면 방향은 갱문 안쪽 면과 같음 (아치 꼭대기 면 법선 방향 비교)
    hood = [p for p in b.build_hood(b.portals[0]) if "0011" in p.texture][0]
    lin = [p for p in parts if "0011" in p.texture][0]
    n, c = _normals(hood)
    crown = (c[:, 2] > 100.68 + 6.7) & (c[:, 2] < 100.68 + 6.95) & (np.abs(c[:, 1]) < 0.5)
    n2, c2 = _normals(lin)
    crown2 = (c2[:, 2] > 100.68 + 6.7) & (np.abs(c2[:, 1]) < 0.5)
    assert crown.any() and crown2.any()
    assert set(np.sign(n[crown, 2])) == set(np.sign(n2[crown2, 2])) == {1.0}
    # 텍스처는 진행 방향으로 템플릿 축척대로 반복
    assert lin.uv[:, 1].max() == pytest.approx(100.0 * tunnel_section(b.templates[1])[1].uv_per_m)


def test_lining_clipped_to_path_and_optional():
    b = _builder(tunnels=(("T1", -100.0, 150.0), ("T2", 600.0, 900.0)))
    assert [p for p in b.lining if p[0] == "T1"][0][1] == 0.0
    assert max(p[2] for p in b.lining if p[0] == "T2") == 700.0
    assert b.portals == [] or all(0 < p.station < 700 for p in b.portals)
    assert _builder(lining=False).lining == []
    owners = _builder().assign_lining([(150, -50, 320, 50), (320, -50, 600, 50)], [(250, 0, 0), (475, 0, 0)])
    assert [p[1] for p in owners[1]] == [200.0] and [p[1] for p in owners[2]] == [300.0, 400.0]


def test_portal_profile_cut_backfills_then_cuts():
    spec = CrossSectionSpec(cut_ratio=1.5, fill_ratio=1.5, bench_width=0.0)
    rising = [((0.0, 1.0), (100.0, 1.0 + 100 / 1.5 * 0.9))]  # 지반이 힌지보다 높음
    pts, flat = _portal_profile(spec, rising, flat=5.0)
    assert flat == 5.0 and pts[1] == (5.0, 0.0)
    assert (pts[2][1] - pts[1][1]) / (pts[2][0] - pts[1][0]) == pytest.approx(1 / 1.5)
    falling = [((0.0, -1.0), (100.0, -20.0))]
    pts, flat = _portal_profile(spec, falling, flat=5.0)
    assert flat == 0.0 and pts[-1][1] < 0  # 성토는 바로 내려감
    low_bump = [((0.0, 0.5), (2.0, 0.5)), ((2.0, 0.5), (3.0, -1.0)), ((3.0, -1.0), (50.0, -1.0))]
    pts, flat = _portal_profile(spec, low_bump, flat=5.0)
    assert len(pts) == 2 and 2.0 < flat < 3.0  # 되메움 윗면에서 지반과 만남


@pytest.mark.parametrize("ground_z,cut", [(lambda x: 99.5 + np.clip(x - 180, 0, None) * 0.5, True),
                                          (lambda x: 97.0 + 0 * x, False)])
def test_slopes_meet_ground_and_cover_hood(ground_z, cut):
    b = _builder()
    ground = lambda xy: ground_z(np.asarray(xy, float)[:, 0])  # noqa: E731
    portal = b.portals[0]
    face, outer, poly = b.build_slopes(portal, ground)
    assert outer is not None and poly is not None and poly.is_valid
    pts = np.asarray(outer.points)
    col = np.asarray(outer.point_data["slope_col"])
    day = pts[col == col.max()]
    assert np.allclose(day[:, 2], ground(day[:, :2]), atol=0.05)  # 사면 끝은 지반 위
    # 평면 꼭대기 선은 갱문 꼭대기 + 토피 이상
    rail = 100.68
    assert np.asarray(face.points)[:, 2].max() >= rail + b.templates[1].top + 1.0 - 1e-6
    # 평면은 갱문 단면 안쪽을 비움: 궤도 중심 ±2 m, 레일면 위 1~6 m 에는 면이 없음
    fp = np.asarray(face.points)
    tri = fp[face.cells[0].data].mean(axis=1)
    inside = (np.abs(tri[:, 1]) < 2.0) & (tri[:, 2] > rail + 1.0) & (tri[:, 2] < rail + 6.0)
    assert not inside.any()
    # 클리핑 범위는 힌지부터 갱구면 너머까지
    hinge_x = 200.0 - b.face_distance(1)
    assert poly.bounds[0] == pytest.approx(hinge_x, abs=0.5) or poly.bounds[0] < hinge_x
    assert poly.bounds[2] > 200.0
    if cut:  # 절토: 갱문 옆이 평면 높이까지 되메워져 토공 절토 사면보다 넓게 깎임
        assert poly.bounds[3] - poly.bounds[1] > 2 * 4.0 + 2 * b.face_distance(1)


def test_create_builder_needs_tunnels_and_enabled():
    class Rail:
        def __init__(self, s):
            self.station = s
            self.coord = type("C", (), {"x": s, "y": 0.0, "z": 100.0})()

    al = type("A", (), {"raildata": [Rail(s) for s in range(0, 701, 25)]})()
    sec = CrossSectionSpec()
    assert create_portal_builder(PortalSpec(), al, {"tunnel": [("T", 100, 200)]}, sec) is None
    assert create_portal_builder(PortalSpec(START, END), al, {"tunnel": []}, sec) is None
    b = create_portal_builder(PortalSpec(START, END), al, {"tunnel": [("T", 100, 200)]}, sec)
    assert len(b.portals) == 2
    merged = PortalBuilder.merge(b.build_hood(b.portals[0]) + b.build_hood(b.portals[1]))
    assert len(merged) == 2 and all(isinstance(m, MeshPart) for m in merged)


def test_pipeline_generates_portals(pipeline_workspace):
    from app import MainAPP
    ws = pipeline_workspace
    MainAPP()._process({
        'coord_path': str(ws["coord"]), 'rail': '', 'struct': str(ws["struct"]),
        'segs': [2, 3], 'is_visible': False, 'track_width': 8.0, 'track_type': '단선', 'track_distance': 0.0,
        'portal': PortalSpec(START, END),
    })
    texts = "".join((ws["out"] / "csv" / f"segment_{i}.csv").read_text(encoding="utf-8") for i in (2, 3))
    # 합성 노선 터널(3000~3200): 시·종점 갱문 2개와 갱구부 사면
    assert texts.count("Tunnel portal") >= 2 and "Slope Portal" in texts
    assert "Tunnel lining" in texts  # 갱구면 사이 터널 내부
    assert "LoadTexture, Polished Concrete New.jpg" in texts
    for name in ("Polished Concrete New.jpg", "0011-concrete-bare-clean-texture-seamless_tone.bmp"):
        assert (ws["out"] / "csv" / name).exists() and (ws["out"] / "obj" / name).exists()


def test_widened_tunnel_arch_grows_with_width():
    """확폭 터널: 스프링라인 위 아치를 폭 비율대로 키우고(닮음꼴), 최대 천장 높이로 세로만 제한"""
    from structure.portal import PortalSpec, TunnelEnvelope, _arch_profile, _load_set
    spec = PortalSpec.from_set("hsr_d48")
    _, _, lining = _load_set(spec)
    spring, half, top = _arch_profile(lining, 4.8)
    assert spring == pytest.approx(2.12, abs=0.05) and top == pytest.approx(8.75, abs=0.05)
    st = np.array([0.0, 100.0])
    runs = [(0.0, 100.0, st, np.array([-5.0, -5.0]), np.array([9.8, 9.8]))]  # 폭 4.8 → 14.8
    env = TunnelEnvelope(runs, [], 4.8, (spring, half, top))
    k = (14.8 + 2 * half - 4.8) / (2 * half)
    assert env.crown(14.8) == pytest.approx(spring + (top - spring) * k)
    pts = np.array([[2.4, top, 0.0], [-half + 2.4, spring, 0.0], [0.0, 1.0, 0.0], [4.8, 1.0, 0.0]])
    out, flip = env.transform(0.0, 100.0)(pts, np.array([50.0] * 4))
    assert not flip
    assert out[0, 0] == pytest.approx(2.4) and out[0, 1] == pytest.approx(env.crown(14.8))  # 꼭대기: 가운데, 높아짐
    assert out[1, 0] == pytest.approx(-5.0 + 2.4 - half)  # 스프링라인 안쪽 = 벽 위치 (옆으로만 이동)
    assert out[2].tolist() == [-5.0, 1.0, 0.0] and out[3].tolist() == [9.8, 1.0, 0.0]  # 벽 아래는 높이 그대로
    capped = TunnelEnvelope(runs, [], 4.8, (spring, half, top), crown_max=10.0)
    assert capped.crown(14.8) == pytest.approx(10.0)
    assert TunnelEnvelope(runs, [], 4.8, (spring, half, top)).crown(4.8) == pytest.approx(top)  # 보통 폭은 그대로


def _cross_section(template, z, above):
    """라이닝 블록을 z 평면으로 자른 선분 중 above 위 (n, 2, 2)"""
    from structure.tunnel_lining import _cut
    segs = np.concatenate([_cut(p, z) for p in template.parts])
    return segs[(segs[:, :, 1] > above - 1e-6).all(axis=1)]


@pytest.mark.parametrize("kind, D", [("hsr_d48", 4.8), ("hsr_d5", 5.0), ("gen_d43", 4.3)])
def test_widened_arch_is_rounded(kind, D):
    """확폭용 라이닝: 아치 꺾임이 작고(뾰족한 천장 없음) 원래 꼭짓점·면 방향·스프링라인 아래는 그대로, 빈틈 없음"""
    from structure.portal import PortalSpec, _arch_profile, _load_set
    from structure.tunnel_lining import _arch_faces, _chains
    lining = _load_set(PortalSpec.from_set(kind))[2]
    spring, half, top = _arch_profile(lining, D)
    round_ = lining.rounded_arch(D / 2, spring)
    kinks = {}
    for name, t in (("old", lining), ("new", round_)):
        chains = _chains(_cross_section(t, 7.0, spring), eps=2e-3)
        assert len(chains) == 1, name  # 스프링라인에서 스프링라인까지 끊기지 않는 한 줄
        c = chains[0]
        assert np.ptp(c[[0, -1], 0]) == pytest.approx(2 * half, abs=0.01)
        d = np.diff(c, axis=0)
        d = d[np.hypot(*d.T) > 1e-3]
        a = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        kinks[name] = np.degrees(np.abs(np.diff(a)).max())
    assert kinks["new"] < 10.0 and kinks["new"] < kinks["old"]
    assert _arch_profile(round_, D) == pytest.approx((spring, half, top), abs=1e-3)
    for p, q in zip(lining.parts, round_.parts):
        lo, new_lo = ~_arch_faces(p, spring), ~_arch_faces(q, spring)
        assert np.allclose(p.vertices[p.faces[lo]], q.vertices[q.faces[new_lo]])
        tri = q.vertices[q.faces[~new_lo]]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, :2]
        assert np.all(np.hypot(*n.T) > 0.1)  # 넓이 0 인 면 없음
        assert np.all(np.einsum("ij,ij->i", n, tri.mean(axis=1)[:, :2] - [D / 2, spring]) <= 1e-6)  # 안쪽을 봄
        # 아치는 밖으로만 밀려남 (선로 쪽으로 줄지 않음), 텍스처 좌표 개수 유지
        assert q.uv is None or len(q.uv) == len(q.vertices)


def test_stepped_widening_blocks_cover_tracks():
    """계단식 확폭(a선 기준): 폭 = D + 단계 폭 배수, 같은 폭이 이어지는 곳이 일정 단면 블록, 블록은 선로를 덮음"""
    from structure.portal import _ref_blocks
    st = np.arange(4000.0, 4101.0, 5.0)
    p = 4.8 + (st - 4000.0) * 0.06  # 상대선이 4.8 → 10.8 m 로 벌어짐
    blocks = _ref_blocks(4000.0, 4100.0, st, np.zeros(len(st)), p, p, 4.8, 2.0, "a")
    assert blocks[0][0] == 4000.0 and blocks[-1][1] == 4100.0
    assert all(b1[1] == b2[0] for b1, b2 in zip(blocks[:-1], blocks[1:]))  # 빈틈 없이 이어짐
    widths = [b[4][0] - b[3][0] for b in blocks]
    assert widths == pytest.approx([6.8, 8.8, 10.8])  # 시작 측점의 4.8 m 단(10 m 미만)은 다음 블록에 붙음
    for s, e, ss, l, r in blocks:
        assert np.all(l == 0.0) and np.ptp(r) == 0  # 선로0 쪽 벽 고정, 블록 안 일정 단면
        assert r[0] >= np.interp(e, st, p) - 1e-9  # 블록 끝까지 상대선을 덮음
    # 경계 = 상대선이 작은 블록 폭에 닿는 측점
    assert [b[0] for b in blocks[1:]] == pytest.approx([4033.3, 4066.7], abs=0.1)


@pytest.mark.parametrize("case, expected", [("b_diverges", "a"), ("a_diverges", "b"), ("both", "c")])
def test_widening_reference_is_chosen_from_geometry(case, expected):
    """확폭 기준선 자동 선택: a·b·가운데 c 중 실제 좌표에서 가장 곧은 선"""
    from structure.portal import _choose_ref
    s = np.arange(0.0, 201.0, 5.0)
    bend = np.maximum(0.0, s - 50.0) ** 2 / 2000.0  # 50 m 부터 휘어 나감 (200 m 에서 11 m)
    ya, yb = {"b_diverges": (0 * s, 4.8 + bend), "a_diverges": (-bend, 4.8 + 0 * s),
              "both": (-bend / 2, 4.8 + bend / 2)}[case]
    a = TrackPath(s, np.column_stack([s, ya, 0 * s]))
    b = TrackPath(s, np.column_stack([s, yb, 0 * s]))
    ref, devs = _choose_ref(20.0, 200.0, a, b)
    assert ref == expected, devs
    assert _choose_ref(20.0, 200.0, a, None) == ("a", None)


def _diverging_pairing(lateral, step=5.0, end=2000.0, track=None):
    from structure.bridge import BridgePairing
    st = np.arange(0.0, end + step / 2, step)
    lat = np.array([lateral(s) for s in st], dtype=float)
    tr = np.where(np.isfinite(lat), 1, -1) if track is None else np.array([track(s) for s in st])
    return BridgePairing(st, tr, lat, {}, 12.0)


def test_split_diverging_cuts_tunnel_where_bores_separate():
    from structure.portal import split_diverging
    # 1000 까지 4.8 m, 그 뒤 1 m 당 0.05 m 씩 벌어짐 → 9 m 넘는 1084 부터 단선
    pairing = _diverging_pairing(lambda s: 4.8 + max(0.0, s - 1000.0) * 0.05)
    tunnels, cuts = split_diverging([("T", 500.0, 1800.0)], pairing, 9.0)
    assert [t[0] for t in tunnels] == ["T", "T-단선"]
    assert tunnels[0][1] == 500.0 and tunnels[-1][2] == 1800.0
    assert tunnels[0][2] == tunnels[1][1] == cuts[0]
    assert 1080.0 <= cuts[0] <= 1090.0


def test_split_diverging_ignores_missing_partner_and_short_runs():
    from structure.portal import split_diverging
    # 벌어진 구간 가운데 상대 선로를 못 찾는 곳(nan)은 복선으로 보지 않음
    lat = lambda s: np.nan if 1300 <= s <= 1380 else (4.8 if s < 1100 else 30.0)
    tunnels, _ = split_diverging([("T", 500.0, 1800.0)], _diverging_pairing(lat), 9.0)
    assert [(t[0], t[1], t[2]) for t in tunnels] == [("T", 500.0, 1100.0), ("T-단선", 1100.0, 1800.0)]
    # 50 m 미만 벌어짐은 나누지 않음, 상대 선로 없으면 그대로
    lat2 = lambda s: 30.0 if 1000 <= s < 1030 else 4.8
    assert split_diverging([("T", 500.0, 1800.0)], _diverging_pairing(lat2), 9.0)[0] == [("T", 500.0, 1800.0)]
    none = _diverging_pairing(lambda s: np.nan)
    assert split_diverging([("T", 500.0, 1800.0)], none, 9.0)[0] == [("T", 500.0, 1800.0)]
