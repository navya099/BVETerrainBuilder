"""교량·터널 시/종점 위치 판별 (structure/placement.py)"""
import csv
import math
from types import SimpleNamespace

import numpy as np
import pytest

from structure.placement import GroundProfile, PlacementSpec, StructurePlacer


def _profile(*features, length=3000.0, step=5.0):
    """평지(h=0)에 사다리꼴 계곡/산을 더한 종단. feature = (중심, 윗폭/2, 경사폭, 높이) 높이<0 = 계곡"""
    s = np.arange(0.0, length + step / 2, step)
    h = np.zeros_like(s)
    for c, half, ramp, height in features:
        d = np.abs(s - c)
        h += height * np.clip((half + ramp - d) / ramp, 0.0, 1.0)
    return GroundProfile(s, h)


# 계곡: 900~1100 바닥(성토 20m), 경사 200m → 성토고 10m 지점은 800, 1200
VALLEY = (1000.0, 100.0, 200.0, -20.0)
# 산: 2200~2400 정상(절토 40m), 경사 200m → 절토고 20m 지점은 2100, 2500
HILL = (2300.0, 100.0, 200.0, 40.0)


def _place(structures, profile=None, **kw):
    placer = StructurePlacer(PlacementSpec(**kw).validate(), profile or _profile(VALLEY, HILL))
    return placer.place(structures), placer


def test_xlsx_mode_keeps_structures():
    sl = {"bridge": [("Bridge 1", 600, 1400)], "tunnel": [("Tunnel 1", 2000, 2600)]}
    out, placer = _place(sl, mode="xlsx")
    assert out == sl and placer.changes == []


def test_adjust_moves_unsuitable_ends_to_criterion():
    # 교량 양 끝이 평지(성토 0), 터널 양 끝이 정상부(절토 40m) → 기준 지점으로 이동
    sl = {"bridge": [("Bridge 1", 650, 1350)], "tunnel": [("Tunnel 1", 2250, 2350)]}
    out, placer = _place(sl, mode="adjust")
    assert out["bridge"] == [("Bridge 1", 800.0, 1200.0)]
    assert out["tunnel"] == [("Tunnel 1", 2100.0, 2500.0)]
    assert {c.status for c in placer.changes} == {"이동"}


def test_adjust_keeps_suitable_ends():
    # 성토고 7.5m / 12.5m 지점은 기준(10m)의 0.5~1.5배 → 그대로
    sl = {"bridge": [("Bridge 1", 750, 1250)], "tunnel": []}
    out, placer = _place(sl, mode="adjust")
    assert out["bridge"] == [("Bridge 1", 750.0, 1250.0)]
    assert placer.changes[0].status == "유지"


def test_adjust_limits_shift_and_warns():
    sl = {"bridge": [("Bridge 1", 650, 1350)], "tunnel": []}
    out, placer = _place(sl, mode="adjust", max_shift=100.0)
    assert out["bridge"] == [("Bridge 1", 650.0, 1350.0)]  # 150m 이동이 필요하지만 한도 100m
    assert placer.changes[0].status == "경고" and "100m 이내" in placer.changes[0].note


def test_adjust_does_not_cross_neighbour():
    # 교량 종점이 이동할 곳(1200)보다 앞에 터널이 있으면 넘어가지 않음
    sl = {"bridge": [("Bridge 1", 800, 1350)], "tunnel": [("Tunnel 1", 1300, 1320)]}
    prof = _profile(VALLEY, (1310.0, 5.0, 5.0, 25.0))
    out, placer = _place(sl, prof, mode="adjust")
    assert out["bridge"][0][2] <= 1300.0


def test_adjust_joins_structures_with_high_fill_between():
    sl = {"bridge": [("Bridge 1", 800, 950), ("Bridge 2", 1050, 1200)], "tunnel": []}
    out, placer = _place(sl, mode="adjust")
    assert out["bridge"] == [("Bridge 1", 800.0, 1200.0)]
    status = {c.name: c.status for c in placer.changes}
    assert status == {"Bridge 1": "이동", "Bridge 2": "연결"}


def test_adjust_ignores_structure_with_no_criterion_nearby():
    # 평지 위 소교량: 기준 지점이 없으므로 원래 위치 유지 + 경고
    sl = {"bridge": [("Bridge 1", 1500, 1550)], "tunnel": []}
    out, placer = _place(sl, mode="adjust")
    assert out["bridge"] == [("Bridge 1", 1500.0, 1550.0)]
    assert placer.changes[0].status == "경고"


def test_auto_finds_bridges_and_tunnels():
    out, placer = _place(None, mode="auto")
    assert out == {"bridge": [("Bridge 1", 800.0, 1200.0)], "tunnel": [("Tunnel 1", 2100.0, 2500.0)]}
    assert [c.status for c in placer.changes] == ["생성", "생성"]
    assert "최대 성토고 20.0m" in placer.changes[0].note


def test_auto_merges_short_gaps_and_drops_short_structures():
    # 두 계곡 사이 성토고 10m 미만 토공 20m → 하나의 교량, 폭 10m짜리 얕은 계곡은 교량 안 만듦
    prof = _profile((500.0, 50.0, 10.0, -15.0), (630.0, 50.0, 10.0, -15.0), (1500.0, 0.0, 10.0, -12.0))
    out, _ = _place(None, prof, mode="auto", merge_gap=50.0, min_bridge=25.0)
    assert len(out["bridge"]) == 1
    _, s, e = out["bridge"][0]
    assert s == pytest.approx(447, abs=1) and e == pytest.approx(683, abs=1)


def test_auto_does_not_merge_across_other_structure():
    # 계곡-산-계곡이 붙어 있으면 교량을 합치지 않음
    prof = _profile((400.0, 20.0, 5.0, -15.0), (450.0, 10.0, 5.0, 30.0), (500.0, 20.0, 5.0, -15.0))
    out, _ = _place(None, prof, mode="auto", merge_gap=100.0, min_bridge=10.0, min_tunnel=10.0)
    assert len(out["bridge"]) == 2 and len(out["tunnel"]) == 1


def test_report_csv(tmp_path):
    sl = {"bridge": [("Bridge 1", 650, 1350)], "tunnel": []}
    _, placer = _place(sl, mode="adjust")
    path = placer.save_report(str(tmp_path / "report.csv"))
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    assert rows[0][:2] == ["종류", "이름"]
    assert rows[1][:8] == ["교량", "Bridge 1", "650", "1350", "800", "1200", "400", "이동"]


def test_profile_from_alignment_interpolates_and_fills_nan():
    rails = [SimpleNamespace(station=s, coord=SimpleNamespace(x=s, y=0.0, z=100.0)) for s in range(0, 101, 25)]
    al = SimpleNamespace(raildata=rails)

    def ground(xy):
        g = 100.0 + xy[:, 0] / 10.0
        g[(xy[:, 0] > 40) & (xy[:, 0] < 60)] = np.nan
        return g

    prof = GroundProfile.from_alignment(al, ground, step=5.0)
    assert prof.s[0] == 0 and prof.s[-1] == 100 and len(prof.s) == 21
    assert np.all(np.isfinite(prof.h))
    assert prof.at("tunnel", 80) == pytest.approx(8.0)
    assert prof.at("bridge", 80) == pytest.approx(-8.0)


@pytest.mark.parametrize("field, value", [("mode", "x"), ("bridge_fill", 0), ("tunnel_cut", -1), ("max_shift", -5)])
def test_spec_validation(field, value):
    with pytest.raises(ValueError):
        PlacementSpec(**{field: value}).validate()


def test_spec_describe():
    assert "xlsx 그대로" in PlacementSpec(mode="xlsx").describe()
    assert "최대 이동 200m" in PlacementSpec().describe()
    assert "최대 이동" not in PlacementSpec(mode="auto").describe()
    assert not math.isnan(PlacementSpec().bridge_fill)


def test_adjust_keeps_touching_structures_separate():
    # 맞붙은 터널(복선 → 단선 등)은 구조물표가 일부러 나눈 것 → 사이 토공이 없어도 합치지 않음
    sl = {"bridge": [], "tunnel": [("Tunnel 1", 2150, 2300), ("Tunnel 2", 2300, 2450)]}
    out, placer = _place(sl, mode="adjust")
    names = [t[0] for t in out["tunnel"]]
    assert names == ["Tunnel 1", "Tunnel 2"]
    assert "연결" not in {c.status for c in placer.changes}


def test_adjust_does_not_join_or_move_across_fixed_structures():
    # 두 터널 사이 개착 박스: 사이 절토고가 기준 이상이어도 합치지 않고, 박스와 맞붙은 끝은 그대로
    sl = {"bridge": [], "tunnel": [("T1", 2210, 2250), ("T2", 2350, 2390)], "box": [("B", 2250, 2350, 0)]}
    out, placer = _place(sl, mode="adjust")
    assert out["tunnel"] == [("T1", 2100.0, 2250.0), ("T2", 2350.0, 2500.0)]
    assert "연결" not in {c.status for c in placer.changes}
    assert any("맞붙어 그대로" in c.note for c in placer.changes)
    # 다른 선로의 박스는 본선 터널 연결을 막지 않음
    sl["box"] = [("B", 2250, 2350, 1)]
    out, _ = _place(sl, mode="adjust")
    assert [t[0] for t in out["tunnel"]] == ["T1"]


def test_auto_tunnels_exclude_fixed_structures():
    sl = {"bridge": [], "tunnel": [], "utype": [("U", 2280, 2320, 0)]}
    out, _ = _place(sl, mode="auto")
    assert out["tunnel"] == [("Tunnel 1", 2100.0, 2280.0), ("Tunnel 2", 2320.0, 2500.0)]
