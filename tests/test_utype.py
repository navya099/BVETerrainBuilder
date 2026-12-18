"""U형 구조물 (structure/utype.py): 하부 헌치부 단면, 벽체, 배치, 구조물표 시트"""
import numpy as np
import pytest

from structure.bridge import TrackPath
from structure.portal import PortalSpec
from structure.tunnel_lining import SectionPart
from structure.utype import (HAUNCH_TOP_M, UTypeBuilder, UTypeSpec, _section_specs, _load_section, _smooth,
                             end_cap_polygons, haunch_section, tunnel_joins, wall_segments)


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


def test_structure_io_utype_sheet(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("openpyxl")
    from structure.structure_io import StructureLoader, StructureWriter
    path = tmp_path / "s.xlsx"
    with pd.ExcelWriter(path) as w:
        pd.DataFrame([["1교", 500, 700, 200]]).to_excel(w, sheet_name="교량", header=False, index=False)
        pd.DataFrame([["1터널", 3000, 3200, 200]]).to_excel(w, sheet_name="터널", header=False, index=False)
        pd.DataFrame([["이름", "시점", "종점", "연장", "선로"], ["U1", 2900, 3000, 100, None],
                      ["U2", 3200, 3300, 100, 19]]).to_excel(w, sheet_name="U형", header=False, index=False)
    sl = StructureLoader().load(str(path))
    assert sl["utype"] == [("U1", 2900.0, 3000.0, 0), ("U2", 3200.0, 3300.0, 19)]
    out = StructureWriter().save(sl, str(tmp_path / "o.xlsx"))
    assert StructureLoader().load(out)["utype"] == sl["utype"]
    # U형 시트가 없으면 키도 없음
    plain = StructureWriter().save({"bridge": [], "tunnel": [("T", 1, 2)]}, str(tmp_path / "p.xlsx"))
    assert "utype" not in StructureLoader().load(plain)


def test_spec_validation():
    with pytest.raises(ValueError):
        UTypeSpec(wall_thickness=0.0).validate()
    with pytest.raises(ValueError):
        UTypeSpec(protrusion=-1.0).validate()
    assert "0.6" in UTypeSpec().describe() and "안 함" in UTypeSpec(enabled=False).describe()
