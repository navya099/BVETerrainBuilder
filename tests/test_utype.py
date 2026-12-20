"""U형 구조물 (structure/utype.py): 하부 헌치부 단면, 벽체, 배치, 구조물표 시트"""
import numpy as np
import pytest

from structure.bridge import TrackPath
from structure.portal import PortalSpec
from structure.tunnel_lining import SectionPart
from structure.utype import (BOX_KIND, HAUNCH_TOP_M, U_KIND, UTypeBuilder, UTypeSpec, _section_specs,
                             _load_section, _smooth, box_cap_polygon, end_cap_polygons, haunch_section,
                             tunnel_joins, wall_segments)


def _normals(segs):
    """선분 p→q 를 진행 방향으로 늘린 면의 (템플릿 기준) 법선 = (q_y, -q_x)"""
    q = segs[..., 1, :] - segs[..., 0, :]
    return np.stack([q[..., 1], -q[..., 0]], axis=-1)


def _box_section():
    """폭 8 m 사각 터널 단면 (바닥 -0.5, 벽 x = ±4, 높이 6) — 면은 안쪽을 봄"""
    pts = [(4.0, -0.5), (-4.0, -0.5)]
    floor = [(pts[0], pts[1])]                     # q = (-8, 0) → 법선 (0, 8) 위
    left = [((-4.0, -0.5), (-4.0, 6.0))]          # 법선 (+, 0) 안쪽
    right = [((4.0, 6.0), (4.0, -0.5))]           # 법선 (-, 0) 안쪽
    segs = np.array(floor + left + right, dtype=np.float64)
    return [SectionPart(segs, "concrete.jpg", (255, 255, 255, 255), 0.5)]


def test_haunch_section_cuts_lower_part():
    sec = haunch_section(_box_section(), top=1.0)
    assert sec.x_left == pytest.approx(-4.0) and sec.x_right == pytest.approx(4.0)
    assert sec.top == 1.0 and sec.bottom == pytest.approx(-0.5)
    segs = np.concatenate([p.segments for p in sec.parts])
    assert segs[:, :, 1].max() == pytest.approx(1.0)
    # 벽 안쪽 윤곽: 위에서 바닥까지 x = -4
    outline = sec.outline(-1)
    assert outline[0] == pytest.approx((-4.0, 1.0)) and all(x == pytest.approx(-4.0) for x, _ in outline)


@pytest.mark.parametrize("kind", ["single", "hsr_d48", "hsr_single", "gen_d43"])
def test_tunnel_set_sections_have_haunch(kind):
    double, single = _section_specs(PortalSpec.from_set(kind) if kind != "single" else None)
    for spec in (double, single):
        if spec is None:
            continue
        sec, textures = _load_section(spec)
        assert sec.x_left < -2.0 and sec.x_right > 2.0 and sec.top == HAUNCH_TOP_M
        assert -1.5 < sec.bottom < 0.0
        assert sec.texture and textures


def test_wall_segments_face_inside_and_out():
    sec = haunch_section(_box_section(), top=1.0)
    walls = wall_segments(sec, 0.5, [3.0], [4.0])[0]
    n = _normals(walls)
    # 왼쪽 벽: 안쪽 면 +x, 꼭대기 +y, 바깥 면 -x / 오른쪽 벽: 바깥 면 +x, 꼭대기 +y, 안쪽 면 -x
    assert np.sign(n[:, 0]).tolist() == [1, 0, -1, 1, 0, -1]
    assert n[1, 1] > 0 and n[4, 1] > 0
    assert walls[1, :, 1].tolist() == [3.0, 3.0] and walls[4, :, 1].tolist() == [4.0, 4.0]
    assert walls[2, 0, 0] == pytest.approx(-4.5) and walls[3, 0, 0] == pytest.approx(4.5)
    # 개착 박스: 천장 아래 면은 아래, 슬래브 윗면은 위
    box = _normals(wall_segments(sec, 0.5, [3.0], [3.0], roof=(6.5, 0.8))[0])
    assert box[1, 1] > 0 and box[3, 1] < 0


def test_end_caps_cover_wall_and_walkway():
    sec = haunch_section(_box_section(), top=1.0)
    caps = dict(end_cap_polygons(sec, 0.5, 3.0, 3.0))
    assert set(caps) == {-1, 1}
    minx, miny, maxx, maxy = caps[-1].bounds
    assert minx == pytest.approx(-4.5) and maxx == pytest.approx(-4.0) and maxy == pytest.approx(3.0)
    assert caps[-1].area == pytest.approx(0.5 * (3.0 + 0.5) + 0.0 + 0.5 * 0.5, rel=0.05)


def test_builder_walls_follow_ground_and_footprint():
    sec = haunch_section(_box_section(), top=1.0)
    path = TrackPath([0.0, 100.0], [(0.0, 0.0, 10.0), (0.0, 100.0, 10.0)])  # 북쪽으로, 노반 10 m → 레일 10.68

    def ground(xy):  # 측점(= y)을 따라 레일 아래 1 m 에서 레일 위 9 m 까지 오르는 지반
        return 9.68 + 0.1 * np.asarray(xy)[:, 1]
    spec = UTypeSpec(wall_thickness=0.5, protrusion=1.0)
    b = UTypeBuilder(spec, [("U", 0.0, 100.0, 0)], lambda *_: (sec, None, path), ground)
    plan = b.plans[0]
    assert len(b.pieces) == 1
    # 끝: 지반 + 1 m (이동 평균으로 끝은 조금 안쪽 값), 시작: 최소 헌치 위끝 + 0.3
    assert plan.tops[0, 0] == pytest.approx(1.3)
    assert plan.tops[-1, 0] == pytest.approx(9.0 + 1.0 - 0.5, abs=0.6)
    # 지반이 단면 바닥보다 낮은 곳은 바깥 면이 지반 아래까지 내려감
    assert plan.feet[0, 0] == pytest.approx(-1.5)
    assert plan.feet[-1, 0] == pytest.approx(-1.0)
    # 평면: 벽 바깥 면 사이 (x = ±4.5), 측점 0~100
    assert plan.footprint.bounds == pytest.approx((-4.5, 0.0, 4.5, 100.0))
    parts = b.build(b.pieces[0])
    assert len(parts) >= 4  # 헌치부 + 벽 + 양 끝 막음
    allv = np.vstack([p.vertices for p in parts])
    assert allv[:, 0].min() == pytest.approx(-4.5) and allv[:, 0].max() == pytest.approx(4.5)
    assert allv[:, 2].max() == pytest.approx(10.68 + plan.tops[:, 0].max(), abs=0.01)
    # 측점 0 (북쪽 진행)에서 x 오른쪽 = 동쪽: 오른쪽 벽 안쪽 면 x = +4
    assert b.footprints(__import__("shapely").box(-1, 40, 1, 60))


def test_smooth_fills_nan_and_floors():
    st = np.arange(0.0, 50.0, 5.0)
    v = np.array([np.nan, 1, 1, 1, 9, 1, 1, 1, 1, np.nan])
    out = _smooth(st, v, 0.5)
    assert np.isfinite(out).all() and out.max() < 9 and out.min() >= 0.5
    assert (_smooth(st, np.full(len(st), np.nan), 2.0) == 2.0).all()


def test_tunnel_joins():
    sl = {"tunnel": [("T", 1000, 2000)], "utype": [("U1", 900, 1002, 0), ("U2", 2003, 2200, 1),
                                                   ("U3", 3000, 3100, 0)]}
    assert tunnel_joins(sl) == [1000.0, 2000.0]
    assert tunnel_joins({"tunnel": [("T", 1000, 2000)]}) == []
    # 개착 박스도 맞붙은 터널 끝에 갱문을 만들지 않음
    assert tunnel_joins({"tunnel": [("T", 1000, 2000)], "box": [("B", 2000, 2500, 0)]}) == [2000.0]


def test_structure_io_utype_sheet(tmp_path, caplog):
    """U형·개착은 구조물 세부 xlsx `터널구간` 시트로 받고, 구조물표의 옛 U형·개착박스 시트는 읽지 않음 (경고)"""
    import logging

    pd = pytest.importorskip("pandas")
    pytest.importorskip("openpyxl")
    from structure.structure_io import StructureLoader, StructureWriter, parse_tunnel_detail
    from structure.tunnel_detail import apply_tunnel_detail
    path = tmp_path / "s.xlsx"
    with pd.ExcelWriter(path) as w:
        pd.DataFrame([["1교", 500, 700, 200]]).to_excel(w, sheet_name="교량", header=False, index=False)
        pd.DataFrame([["1터널", 2500, 3300, 800]]).to_excel(w, sheet_name="터널", header=False, index=False)
        pd.DataFrame([["U1", 2900, 3000, 100, None]]).to_excel(w, sheet_name="U형", header=False, index=False)
        pd.DataFrame([["R1", 400, 800, 400, 3]]).to_excel(w, sheet_name="라멘", header=False, index=False)
    caplog.set_level(logging.WARNING)
    sl = StructureLoader().load(str(path))
    assert sl["rahmen"] == [("R1", 400.0, 800.0, 3)]
    assert "utype" not in sl and "box" not in sl
    assert any("`U형` 시트는 더 이상 읽지 않습니다" in r.message for r in caplog.records)
    detail = tmp_path / "d.xlsx"
    with pd.ExcelWriter(detail) as w:
        pd.DataFrame([["터널이름", "시점", "종점", "형식", "옵션", "선로 번호"],
                      ["1터널", 2500, 2700, "개착", 7.8, None], ["1터널", 2700, 2900, "개착박스", None, 0],
                      ["U1", 3200, 3300, "U형", None, 19], ["1터널", 2900, 3000, "확폭", None, None],
                      ["1터널", 3000, 3100, "모르는형식", None, None]]).to_excel(w, sheet_name="터널구간", header=False, index=False)
    secs = parse_tunnel_detail(str(detail))
    assert [x.form for x in secs] == ["box", "box", "utype", "widen"]
    out = apply_tunnel_detail(sl, secs)
    assert out["box"] == [("1터널", 2500.0, 2700.0, 0, 7.8), ("1터널", 2700.0, 2900.0, 0)]
    assert out["utype"] == [("U1", 3200.0, 3300.0, 19)]
    # 본선 개착 구간은 터널에서 빠지고 (선로 19 U형은 그대로), 확폭 행은 남은 조각 이름으로
    assert out["tunnel"] == [("1터널", 2900.0, 3300.0)]
    assert [(x.tunnel, x.start, x.end, x.form) for x in out["tunnel_detail"]] == [("1터널", 2900.0, 3000.0, "widen")]
    # 내보내는 구조물표에는 U형·개착 시트를 쓰지 않음
    back = StructureLoader().load(StructureWriter().save(out, str(tmp_path / "o.xlsx")))
    assert back["rahmen"] == sl["rahmen"] and "utype" not in back


def test_spec_validation():
    with pytest.raises(ValueError):
        UTypeSpec(wall_thickness=0.0).validate()
    with pytest.raises(ValueError):
        UTypeSpec(protrusion=-1.0).validate()
    assert "0.6" in UTypeSpec().describe() and "안 함" in UTypeSpec(enabled=False).describe()


def test_end_wall_closes_cut_beyond_open_end():
    """토공(깎기)과 이어지는 끝: 깎기 횡단과 지반 사이, U형 바깥 단면을 뺀 곳을 날개벽으로 막음"""
    sec = haunch_section(_box_section(), top=1.0)
    path = TrackPath([0.0, 100.0], [(0.0, 0.0, 10.0), (0.0, 100.0, 10.0)])  # 노반 10, 레일 10.68

    def ground(xy):
        return np.full(len(xy), 20.0)
    b = UTypeBuilder(UTypeSpec(wall_thickness=0.5, protrusion=1.0), [("U", 0.0, 100.0, 0)],
                     lambda *_: (sec, None, path), ground)
    # 측점 100 너머 깎기: 노반 x = ±4 (표고 10), 1:1.5 사면이 x = ±19 에서 지반 20 에 닿음
    prof = [(-19.0, 20.0), (-4.0, 10.0), (4.0, 10.0), (19.0, 20.0)]
    pts = np.array([(x, y, z) for y in (100.0, 110.0) for x, z in prof])
    n = len(prof)
    faces = np.array([f for k in range(n - 1) for f in ((k, k + 1, n + k), (k + 1, n + k + 1, n + k))])
    assert b.open_ends(b.pieces[0]) == [(0.0, -1), (100.0, 1)]
    walls = b.end_walls(b.pieces[0], [(pts, faces)])
    assert len(walls) == 1  # 시점(0) 쪽은 토공 단면이 없음
    v = walls[0].vertices
    assert v[:, 1] == pytest.approx(100.0)
    assert v[:, 0].min() == pytest.approx(-19.0, abs=0.3) and v[:, 0].max() == pytest.approx(19.0, abs=0.3)
    tri = v[walls[0].faces]
    a, c = tri[:, 1, [0, 2]] - tri[:, 0, [0, 2]], tri[:, 2, [0, 2]] - tri[:, 0, [0, 2]]
    area = 0.5 * np.abs(a[:, 0] * c[:, 1] - a[:, 1] * c[:, 0]).sum()
    # 깎기 단면 230 m² - U형 바깥(x = ±4.5) 안쪽 89.8 m²
    assert area == pytest.approx(140.2, rel=0.03)
    # U형 바깥 면 안쪽에는 벽 없음
    centers = tri.mean(axis=1)
    assert (np.abs(centers[:, 0]) > 4.5 - 1e-6).all()


def test_box_cap_and_walls():
    """개착 박스: 벽은 천장까지, 천장 아래 면·슬래브, 끝 막음은 바깥 사각형 - 안쪽 빈 공간"""
    sec = haunch_section(_box_section(), top=1.0)
    assert sec.crown == pytest.approx(6.0)
    cap = box_cap_polygon(sec, 0.5, 6.0, 0.8)
    minx, miny, maxx, maxy = cap.bounds
    assert (minx, maxx, maxy) == pytest.approx((-4.5, 4.5, 6.8)) and miny == pytest.approx(-1.0)
    # 바깥 9 x 7.8 - 안쪽 8 x 6.5
    assert cap.area == pytest.approx(9 * 7.8 - 8 * 6.5, abs=0.5)  # 윤곽 표본 간격 0.05 m


def _box_builder(items, ground=20.0, **kw):
    sec = haunch_section(_box_section(), top=1.0)
    path = TrackPath([0.0, 300.0], [(0.0, 0.0, 10.0), (0.0, 300.0, 10.0)])  # 노반 10, 레일 10.68
    return UTypeBuilder(UTypeSpec(wall_thickness=0.5, protrusion=1.0, **kw), items, lambda *_: (sec, None, path),
                        lambda xy: np.full(len(xy), ground))


def test_box_plan_build_and_join_with_u():
    b = _box_builder([("B", 0.0, 100.0, 0, BOX_KIND), ("U", 100.0, 200.0, 0, U_KIND)], box_ceiling=0.0,
                     box_slab=0.8, box_wall=0.5)
    box, u = b.plans
    assert box.kind == BOX_KIND and box.ceiling == pytest.approx(6.0)  # 내공 0 = 터널 단면 꼭대기
    assert np.allclose(box.tops, 6.8)
    # 박스는 지형을 자르지 않음, U형만
    assert b.footprints(__import__("shapely").box(-50, -1, 50, 300)) == [u.footprint]
    # 맞붙은 끝(100)은 열린 끝이 아님
    assert b.open_ends(b.pieces[0]) == [(0.0, -1)]
    assert b.box_joins == [(1, 100.0, 0)]
    parts = b.build(b.pieces[0])
    v = np.vstack([p.vertices for p in parts])
    assert v[:, 2].max() == pytest.approx(10.68 + 6.8, abs=0.01)
    # U형 쪽 전면 벽: U 안쪽(벽 꼭대기 = 지반 20 + 1 - 레일 10.68) 중 박스 안쪽(천장 6) 위
    walls = b.box_join_walls(1, 100.0, 0)
    assert len(walls) == 1
    w = walls[0].vertices
    assert w[:, 1] == pytest.approx(100.0)
    assert w[:, 2].min() == pytest.approx(10.68 + 6.0 - 0.4, abs=0.01)  # 천장 헌치(0.4) 모서리까지
    # 지반(레일 위 9.32)이 박스(6.8)보다 높으면 지반 + 0.2 까지 올림
    assert u.tops[0] == pytest.approx([9.52, 9.52])
    # 지반이 낮으면 U형 벽 꼭대기는 맞붙은 박스 슬래브 윗면에서 시작해 끝(지반 + 1)까지 직선
    low = _box_builder([("B", 0.0, 100.0, 0, BOX_KIND), ("U", 100.0, 200.0, 0, U_KIND)], ground=12.0,
                       box_ceiling=0.0, box_slab=0.8).plans[1]
    assert low.tops[0] == pytest.approx([6.8, 6.8]) and low.tops[-1] == pytest.approx([2.32, 2.32])
    assert w[:, 0].min() == pytest.approx(-4.0) and w[:, 0].max() == pytest.approx(4.0)


def test_box_ceiling_option_and_validation():
    b = _box_builder([("B", 0.0, 100.0, 0, BOX_KIND)], box_ceiling=7.5, box_slab=1.0, box_wall=1.3)
    assert b.plans[0].ceiling == 7.5 and np.allclose(b.plans[0].tops, 8.5)
    # 박스 벽 두께는 U형과 따로 (평면 = 벽 바깥 면 x = ±(4 + 1.3))
    assert b.plans[0].footprint.bounds[0] == pytest.approx(-5.3) and b.plans[0].footprint.bounds[2] == pytest.approx(5.3)
    # 구조물표 값(6번째 열)이 옵션보다 우선, 비우면(None) 옵션 값
    b = _box_builder([("B1", 0.0, 100.0, 0, BOX_KIND, 7.8), ("B2", 100.0, 200.0, 0, BOX_KIND, None)],
                     box_ceiling=7.53)
    assert [p.ceiling for p in b.plans] == [7.8, 7.53]
    with pytest.raises(ValueError):
        _box_builder([("B", 0.0, 100.0, 0, BOX_KIND)], box_ceiling=0.5)  # 헌치부보다 낮음
    with pytest.raises(ValueError):
        UTypeSpec(box_slab=0.0).validate()


def test_track_ranges_only_tracks_inside_main_structure():
    """본선 U형은 벽 바깥 면 안에 있는 선로(복선 상대 선로 등)에만, 떨어진·높이 다른 선로에는 넣지 않음"""
    b = _box_builder([("U", 100.0, 200.0, 0, U_KIND)])
    near = TrackPath([0.0, 300.0], [(2.0, 0.0, 10.0), (2.0, 300.0, 10.0)])      # 안쪽, 같은 높이
    far = TrackPath([0.0, 300.0], [(40.0, 0.0, 10.0), (40.0, 300.0, 10.0)])     # 40 m 옆
    above = TrackPath([0.0, 300.0], [(2.0, 0.0, 25.0), (2.0, 300.0, 25.0)])     # 위를 지나는 선로
    assert b.track_ranges(0) == [("U", 100.0, 200.0, U_KIND)]
    (name, s, e, kind), = b.track_ranges(1, near)
    assert (name, kind) == ("U", U_KIND) and s == pytest.approx(100.0) and e == pytest.approx(200.0)
    assert b.track_ranges(2, far) == [] and b.track_ranges(3, above) == []


def test_box_haunch_segments_and_cap():
    sec = haunch_section(_box_section(), top=1.0)
    plain = wall_segments(sec, 0.5, [0.0], [0.0], roof=(6.0, 0.8))[0]
    chamfer = wall_segments(sec, 0.5, [0.0], [0.0], roof=(6.0, 0.8, 0.4, 0.4))[0]
    assert len(plain) == 6 and len(chamfer) == 8
    n = _normals(chamfer)
    # 헌치 면: 왼쪽은 오른쪽 아래, 오른쪽은 왼쪽 아래 (안쪽)를 봄
    assert n[6, 0] > 0 and n[6, 1] < 0 and n[7, 0] < 0 and n[7, 1] < 0
    with_h = box_cap_polygon(sec, 0.5, 6.0, 0.8, haunch=(0.4, 0.4))
    without = box_cap_polygon(sec, 0.5, 6.0, 0.8)
    assert with_h.area - without.area == pytest.approx(2 * 0.5 * 0.4 * 0.4, abs=0.01)


def test_box_pillars_only_for_double_section():
    from dataclasses import replace
    sec = haunch_section(_box_section(), top=1.0)
    path = TrackPath([0.0, 300.0], [(0.0, 0.0, 10.0), (0.0, 300.0, 10.0)])
    for double, expect in ((True, 10), (False, 0)):
        sc = replace(sec, double=double)
        b = UTypeBuilder(UTypeSpec(box_ceiling=6.0), [("B", 0.0, 30.0, 0, BOX_KIND)],
                         lambda *_: (sc, None, path), lambda xy: np.full(len(xy), 25.0))
        plan = b.plans[0]
        if not double:
            assert not any(len(p.faces) == expect * 8 for p in b.build(b.pieces[0])[2:3])
            continue
        parts = b.pillars(plan, 0.0, 30.0)
        pillar, beam = parts
        assert len(pillar.faces) == expect * 8  # 기둥 10개 × 4면 × 2삼각형
        v = pillar.vertices
        assert v[:, 0].min() == pytest.approx(-0.2) and v[:, 0].max() == pytest.approx(0.2)  # 두 벽 가운데
        assert v[:, 2].max() == pytest.approx(10.68 + 6.0 - 0.7)  # 천장 보 아래까지
        assert beam.vertices[:, 2].max() == pytest.approx(10.68 + 6.0)
        # 조각을 나눠도 기둥이 겹치거나 빠지지 않음
        split = [b.pillars(plan, 0.0, 14.0)[0], b.pillars(plan, 14.0, 30.0)[0]]
        assert sum(len(p.faces) for p in split) == expect * 8


def test_u_wall_top_linear_like_drawing():
    """직선 형식: 양 끝 높이 사이 직선 (DEM 굴곡 무시), 지반이 더 높은 곳만 지반 + 0.2 까지"""
    sec = haunch_section(_box_section(), top=1.0)
    path = TrackPath([0.0, 200.0], [(0.0, 0.0, 10.0), (0.0, 200.0, 10.0)])

    def ground(xy):  # 레일 위 8 m 에서 2 m 로 내려가는 지반 + 가운데 -3 m 움푹 (DEM 오차)
        y = np.asarray(xy)[:, 1]
        return 10.68 + 8 - 0.03 * y - 3 * np.exp(-((y - 100) / 15) ** 2)
    items = [("U", 0.0, 200.0, 0)]
    lin = UTypeBuilder(UTypeSpec(), items, lambda *_: (sec, None, path), ground).plans[0]
    grd = UTypeBuilder(UTypeSpec(u_linear=False), items, lambda *_: (sec, None, path), ground).plans[0]
    mid = np.argmin(np.abs(lin.stations - 100))
    # 지반 형식은 움푹한 곳을 따라 내려가고, 직선 형식은 양 끝 사이 직선
    assert grd.tops[mid, 0] < lin.tops[mid, 0] - 1.5
    expect = lin.tops[0, 0] + (lin.tops[-1, 0] - lin.tops[0, 0]) * 0.5
    assert lin.tops[mid, 0] == pytest.approx(expect, abs=0.05)
    assert np.all(np.diff(lin.tops[:, 0]) <= 1e-9)  # 고르게 줄어듦


def test_runs_merge_short_pieces():
    from structure.utype import _runs
    st = np.arange(0, 100.1, 5.0)
    vals = ["d"] * 8 + ["s"] * 2 + ["d"] * 3 + ["s"] * 8  # 10 m 짜리 단선은 앞 구간에 붙음
    runs = _runs(vals, st, 20.0)
    assert [r[0] for r in runs] == ["d", "s"]
    assert runs[1][1] == 13 and runs[-1][2] == len(st) - 1
    assert _runs(["s"] * 5, st[:5], 20.0) == [("s", 0, 4)]
