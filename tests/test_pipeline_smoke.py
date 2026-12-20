"""합성 DEM/좌표/구조물 파일로 전체 파이프라인을 끝까지 실행해보는 스모크 테스트"""
import logging
import pytest

from app import MainAPP


def test_full_pipeline_runs_and_writes_outputs(pipeline_workspace):
    ws = pipeline_workspace
    out = ws["out"]
    MainAPP()._process({
        'coord_path': str(ws["coord"]), 'rail': str(ws["rail"]), 'struct': str(ws["struct"]),
        'segs': [1, 2], 'is_visible': False,
        'track_width': 8.0, 'track_type': '복선-하선', 'track_distance': 4.3,
    })

    for idx in (1, 2):
        assert (out / "obj" / f"segment_{idx}.obj").stat().st_size > 0
        csv_text = (out / "csv" / f"segment_{idx}.csv").read_text(encoding="utf-8")
        assert "AddFace2" in csv_text and "Track 자선" in csv_text and "Slope Left" in csv_text
        # 우측 4.3 m 병행 선로는 본선 노반에 묶여 따로 트랙/사면을 만들지 않음
        assert "Track 선로1" not in csv_text
        assert (out / "DEM" / f"terrain_part_{idx}.tif").exists()
    assert (out / "shp" / "segment_1.shp").exists()
    freeobj = (out / "obj" / "freeobjfile.txt").read_text(encoding="utf-8").splitlines()
    assert freeobj[0].startswith("0.0, .freeobj 0; 3001; 0.00; -0.68;")


def test_elevation_offset_mismatch_is_warned(pipeline_workspace, caplog):
    """합성 노선은 선로가 지반보다 약 100m 높음 → 보정 0이면 경고, 기본 100이면 경고 없음"""
    ws = pipeline_workspace
    base = {'coord_path': str(ws["coord"]), 'rail': '', 'struct': str(ws["struct"]),
            'segs': [1], 'is_visible': False,
            'track_width': 8.0, 'track_type': '단선', 'track_distance': 0.0}

    caplog.set_level(logging.INFO)
    MainAPP()._process({**base, 'elevation_offset': 0.0})
    assert any("표고 보정값(0.0m)" in r.message and r.levelno == logging.WARNING for r in caplog.records)

    caplog.clear()
    MainAPP()._process(base)  # elevation_offset 생략 시 기본값 100
    assert not any("표고 보정값" in r.message for r in caplog.records)
    assert any(r.message.startswith("표고 보정: 설정 100.0m") for r in caplog.records)


def _hairpin_coords(path, x0, y0):
    """동쪽 1500m 직진 → 반경 400m 180° 회전 → 서쪽으로 복귀.
    세그먼트 1(시점 ±1000m) 범위를 x=+1000에서 나갔다가 북쪽 800m 위치로 다시 들어옴."""
    import math
    pts, s = [], 0.0
    while s <= 1500:
        pts.append((s, x0 + s, y0)); s += 25
    arc_len = math.pi * 400
    while s <= 1500 + arc_len:
        a = (s - 1500) / 400  # 0 → π
        pts.append((s, x0 + 1500 + 400 * math.sin(a), y0 + 400 - 400 * math.cos(a))); s += 25
    while s <= 1500 + arc_len + 2500:
        pts.append((s, x0 + 1500 - (s - 1500 - arc_len), y0 + 800)); s += 25
    path.write_text("".join(f"{s},{x:.4f},{y:.4f},{155.0:.4f}\n" for s, x, y in pts), encoding="utf-8")


def test_track_reentering_segment_is_split(pipeline_workspace, tmp_path):
    import re
    import numpy as np
    from util.coordinate_utils import convert_coordinates

    ws = pipeline_workspace
    x0, y0 = convert_coordinates((127.5, 37.5), 4326, 5186)
    coord = tmp_path / "hairpin.txt"
    _hairpin_coords(coord, x0, y0)
    MainAPP()._process({
        'coord_path': str(coord), 'rail': '', 'struct': str(ws["struct"]),
        'segs': [1], 'is_visible': False,
        'track_width': 8.0, 'track_type': '단선', 'track_distance': 0.0,
    })

    text = (ws["out"] / "csv" / "segment_1.csv").read_text(encoding="utf-8")
    groups = re.split(r"; ─── GROUP: (.*) ───\n", text)[1:]
    tracks = {name: body for name, body in zip(groups[::2], groups[1::2]) if name.startswith("Track")}
    assert set(tracks) == {"Track 자선 #1", "Track 자선 #2"}

    # 트랙 면이 범위 밖 구간을 가로지르면 변 길이가 수백 m가 됨 → 모든 변이 블록 길이 수준이어야 함
    for name, body in tracks.items():
        verts = np.array([[float(v) for v in line.split(",")[1:4]]
                          for line in body.splitlines() if line.startswith("AddVertex")])
        faces = [[int(v) for v in line.split(",")[1:4]] for line in body.splitlines() if line.startswith("AddFace2")]
        longest = max(np.linalg.norm(verts[a] - verts[b]) for f in faces for a, b in ((f[0], f[1]), (f[1], f[2]), (f[0], f[2])))
        assert longest < 40, f"{name}: 가장 긴 변 {longest:.0f}m"


def test_short_earthwork_between_structures_gets_slopes(pipeline_workspace, tmp_path, caplog):
    """교량과 터널 사이 40 m 토공(측점 1개)도 사면이 생겨야 함 (기존: 4점 미만이라 스킵)"""
    import re
    pd = __import__("pandas")
    ws = pipeline_workspace
    struct = tmp_path / "short_earth.xlsx"
    with pd.ExcelWriter(struct) as writer:
        pd.DataFrame([["1교", 500, 700, 200]]).to_excel(writer, sheet_name="교량", header=False, index=False)
        pd.DataFrame([["1터널", 740, 900, 160]]).to_excel(writer, sheet_name="터널", header=False, index=False)

    caplog.set_level(logging.INFO)
    MainAPP()._process({
        'coord_path': str(ws["coord"]), 'rail': '', 'struct': str(struct),
        'segs': [1], 'is_visible': False,
        'track_width': 8.0, 'track_type': '단선', 'track_distance': 0.0,
    })
    assert not any("좌표 부족" in r.message for r in caplog.records)
    text = (ws["out"] / "csv" / "segment_1.csv").read_text(encoding="utf-8")
    names = re.findall(r"; ─── GROUP: (.*) ───", text)
    # 0~500, 700~740, 900~ 세 토공 구간
    assert sum(n.startswith("Slope Left") for n in names) == 3


def test_pipeline_with_bveparser_outputs(pipeline_workspace, tmp_path):
    """BVEParser 산출물(bve_alignment.txt + rail_info.txt)로 전체 파이프라인 실행"""
    import math
    import re
    import numpy as np

    ws = pipeline_workspace
    coords = [tuple(map(float, l.split(","))) for l in ws["coord"].read_text(encoding="utf-8").splitlines()]
    align = tmp_path / "bve_alignment.txt"
    align.write_text("측점,X,Y,Z,Bearing,Radius,Cant,Pitch,height\n" + "".join(
        f"{s},{x},{y},{z},0,0,0,0,0\n" for s, x, y, z in coords), encoding="utf-8")

    # 우측 4.3m 병행 선로(1번): 0~1000 m 그려지고 1025가 끝점
    lines = []
    for i, (s, x, y, z) in enumerate(coords):
        j = min(i, len(coords) - 2)
        dx, dy = coords[j + 1][1] - coords[j][1], coords[j + 1][2] - coords[j][2]
        n = math.hypot(dx, dy)
        lines.append(f"{s},0,{x},{y},{z},1,1")
        lines.append(f"{s},1,{x + dy / n * 4.3},{y - dx / n * 4.3},{z},{1 if s <= 1000 else 0},1")
    rail = tmp_path / "rail_info.txt"
    rail.write_text("\n".join(lines) + "\n", encoding="utf-8")

    MainAPP()._process({
        'coord_path': str(align), 'rail': str(rail), 'struct': str(ws["struct"]),
        'segs': [1], 'is_visible': False,
        'track_width': 8.0, 'track_type': '단선', 'track_distance': 0.0,
    })
    text = (ws["out"] / "csv" / "segment_1.csv").read_text(encoding="utf-8")
    groups = re.split(r"; ─── GROUP: (.*) ───\n", text)[1:]
    tracks = {name: body for name, body in zip(groups[::2], groups[1::2]) if name.startswith("Track")}
    # 4.3 m 병행 선로는 본선 노반에 묶여 자체 트랙이 없음
    assert set(tracks) == {"Track 자선"}

    v = np.array([[float(t) for t in l.split(",")[1:4]] for l in tracks["Track 자선"].splitlines()
                  if l.startswith("AddVertex")])
    cols = v.reshape(5, -1, 3)  # 왼쪽 끝 · 중심 · 마루 · 선로1 · 오른쪽 끝
    side = np.linalg.norm(cols[3][:, [0, 2]] - cols[1][:, [0, 2]], axis=1)
    edge = np.linalg.norm(cols[4][:, [0, 2]] - cols[3][:, [0, 2]], axis=1)
    # 선로1 이 그려진 곳은 중심에서 4.3 m (좌표 그대로), 끝난 곳은 중심으로 접힘. 바깥 노반 끝은 반폭 4 m
    assert np.all(np.isclose(side, 4.3, atol=0.3) | (side < 1e-6)) and (side > 4).sum() > len(side) / 2
    assert np.allclose(edge, 4.0, atol=0.05)


def test_structure_placement_modes(pipeline_workspace, caplog):
    """자동 판별은 구조물 파일 없이, 보정은 구조물표를 고쳐 보고서를 남김"""
    from structure.placement import PlacementSpec

    ws = pipeline_workspace
    base = {'coord_path': str(ws["coord"]), 'rail': '', 'segs': [1], 'is_visible': False,
            'track_width': 8.0, 'track_type': '단선', 'track_distance': 0.0}
    report = ws["out"] / "structure_placement.csv"

    caplog.set_level(logging.INFO)
    MainAPP()._process({**base, 'struct': '', 'placement': PlacementSpec(mode="auto")})
    assert report.exists()
    # 판별 결과 구조물표를 입력 형식 xlsx로 내보내고, 그대로 다시 읽을 수 있음
    from structure.structure_io import StructureLoader
    exported = ws["out"] / "structure_auto.xlsx"
    assert set(StructureLoader().load(str(exported))) == {"bridge", "tunnel"}
    assert any(r.message.startswith("구조물 위치: 자동 판별") for r in caplog.records)

    report.unlink()
    MainAPP()._process({**base, 'struct': str(ws["struct"]), 'placement': PlacementSpec(mode="adjust")})
    text = report.read_text(encoding="utf-8-sig")
    assert "1교" in text and "1터널" in text
    names = StructureLoader().load(str(ws["out"] / "structure_adjust.xlsx"))
    assert [n for n, _, _ in names["bridge"]] == ["1교"] and [n for n, _, _ in names["tunnel"]] == ["1터널"]

    report.unlink()
    (ws["out"] / "structure_adjust.xlsx").unlink()
    MainAPP()._process({**base, 'struct': str(ws["struct"]), 'placement': PlacementSpec(mode="xlsx")})
    assert not report.exists() and not (ws["out"] / "structure_adjust.xlsx").exists()


def _obj_vertices(path):
    import numpy as np
    return np.array([[float(v) for v in line.split()[1:4]]
                     for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("v ")])


def test_local_coordinates_with_georeference_match_world(pipeline_workspace, tmp_path, caplog):
    """BVE 로컬 좌표 + 시점 좌표·방위각 → 실제 좌표로 돌린 결과와 같은 지형"""
    import math
    import shutil
    import numpy as np
    import pytest
    from alignment.track_input import GeoReference

    ws = pipeline_workspace
    base = {'rail': '', 'struct': str(ws["struct"]), 'segs': [1], 'is_visible': False,
            'track_width': 8.0, 'track_type': '단선', 'track_distance': 0.0}
    MainAPP()._process({**base, 'coord_path': str(ws["coord"])})
    world = _obj_vertices(ws["out"] / "obj" / "segment_1.obj")
    shutil.rmtree(ws["out"])

    rows = [[float(v) for v in line.split(",")] for line in ws["coord"].read_text(encoding="utf-8").splitlines()]
    pts = np.array(rows)
    p0, b = pts[0, 1:3], math.atan2(pts[1, 2] - pts[0, 2], pts[1, 1] - pts[0, 1])
    rot = math.pi / 2 - b  # 로컬: (0,0)에서 +Y 방향
    c, s = math.cos(rot), math.sin(rot)
    local = tmp_path / "local.txt"
    local.write_text("".join(
        f"{r[0]},{c * (r[1] - p0[0]) - s * (r[2] - p0[1]):.6f},{s * (r[1] - p0[0]) + c * (r[2] - p0[1]):.6f},"
        f"{r[3] - 50.0}\n" for r in rows), encoding="utf-8")

    # 기준점 없이 로컬 좌표를 쓰면 경고 (DEM 범위를 벗어나 실패)
    caplog.set_level(logging.WARNING)
    with pytest.raises(Exception):
        MainAPP()._process({**base, 'coord_path': str(local)})
    assert any("로컬 좌표로 보입니다" in r.message for r in caplog.records)

    georef = GeoReference(x=p0[0], y=p0[1], azimuth=math.degrees(b), z=rows[0][3])
    MainAPP()._process({**base, 'coord_path': str(local), 'georef': georef})
    restored = _obj_vertices(ws["out"] / "obj" / "segment_1.obj")
    assert restored.shape == world.shape
    assert np.abs(restored - world).max() < 1e-3


def test_double_track_virtual_counterpart(pipeline_workspace, caplog):
    """복선-하선, rail_info 없음 → 선로0 오른쪽에 가상 상대선 트랙 생성 (본선 노반에 묶임)"""
    ws = pipeline_workspace
    caplog.set_level(logging.INFO)
    MainAPP()._process({'coord_path': str(ws["coord"]), 'rail': '', 'struct': str(ws["struct"]),
                        'segs': [1], 'is_visible': False,
                        'track_width': 4.0, 'track_type': '복선-하선', 'track_distance': 4.3})
    text = (ws["out"] / "csv" / "segment_1.csv").read_text(encoding="utf-8")
    # 가상 상대선(4.3 m)은 본선 노반에 묶임 → 노반은 하나
    assert "Track 자선" in text and "Track 선로1" not in text
    assert any("복선 노반 묶음" in r.message for r in caplog.records)


@pytest.mark.parametrize("kind, single_label, bridge", [("hsr_d48", "고속철도 단선", "hsr"),
                                                       ("gen_d43", "일반철도 단선", "gen"),
                                                       ("single", "기본 템플릿", "single")])
def test_diverged_tunnel_gets_single_bore_per_track(pipeline_workspace, caplog, kind, single_label, bridge):
    """상·하선이 30 m 벌어진 터널: 복선 세트(호남·일반철도)는 짝 단선 세트로, 기본 템플릿은 같은 갱문으로
    선로마다 갱문·라이닝"""
    import math

    import config
    from structure.bridge import BridgeSpec
    from structure.portal import PortalSpec
    ws = pipeline_workspace
    rows = [line.split(",") for line in ws["rail"].read_text(encoding="utf-8").split()]
    main = {r[0]: r for r in rows if r[1] == "0"}
    out = []
    for r in rows:
        if r[1] == "1":  # 4.3 m → 30 m (본선 쪽에서 바깥으로 늘림)
            m = main[r[0]]
            mx, my, x, y = float(m[2]), float(m[3]), float(r[2]), float(r[3])
            k = 30.0 / math.hypot(x - mx, y - my)
            r = r[:2] + [f"{mx + (x - mx) * k:.4f}", f"{my + (y - my) * k:.4f}"] + r[4:]
        out.append(",".join(r))
    ws["rail"].write_text("\n".join(out) + "\n", encoding="utf-8")
    caplog.set_level(logging.INFO)
    MainAPP()._process({'coord_path': str(ws["coord"]), 'rail': str(ws["rail"]), 'struct': str(ws["struct"]),
                        'segs': None, 'is_visible': False, 'track_width': 8.0, 'track_type': '단선',
                        'track_distance': 0.0, 'portal': PortalSpec.from_set(
                            kind, start_template=config.DEFAULT_PORTAL_START_TEMPLATE,
                            end_template=config.DEFAULT_PORTAL_END_TEMPLATE),
                        'bridge': BridgeSpec(kind=bridge)})
    msgs = [r.message for r in caplog.records]
    assert any("상·하선이 벌어진 터널 1개 (1터널)" in m and "선로 1" in m and single_label in m for m in msgs)
    assert any("갱문: 터널 1개, 갱문 4개" in m for m in msgs)  # 선로마다 시점·종점
    import re
    owned = sum(int(m.group(1)) for x in msgs for m in [re.search(r"Segment \d+ 갱문 (\d+)개", x)] if m)
    lining = sum(float(m.group(1)) for x in msgs for m in [re.search(r"Segment \d+ 터널 내부 (\d+) m", x)] if m)
    assert owned == 4 and lining == 400  # 두 선로 × (갱문 2개, 라이닝 200 m)
    # 상대 선로 코리더도 힌지에서 끝남 (터널 시점 3000 보다 앞)
    assert any(re.search(r"\[선로1\] 코리더 구간: .*터널 29\d\d~", x) for x in msgs)
    # 벌어진 교량(복선 교량 종류): 상대 선로도 교대 뒤 꼭대기 선에서 토공이 끝나고 원추형 사면 (교대 2개 × 선로 2개)
    if bridge != "single":
        assert any(re.search(r"\[선로1\] 코리더 구간: 토공 0~49\d, 교량 49\d~70\d", x) for x in msgs)
        assert any("Segment 1 교대 원추형 사면 4개" in x for x in msgs)
    text = "".join(p.read_text(encoding="utf-8") for p in (ws["out"] / "csv").glob("segment_*.csv"))
    assert "Tunnel portal" in text and "Tunnel lining" in text and "Track 선로1" in text


def test_double_to_single_bore_joint_gets_transition_wall(pipeline_workspace, caplog):
    """땅속에서 복선 터널(3000~3100)이 상·하선 단선 터널(3100~3200)로 이어지는 곳: 갱문 대신 전이 벽체"""
    import math
    import re

    import pandas as pd

    from structure.portal import PortalSpec
    ws = pipeline_workspace
    rows = [line.split(",") for line in ws["rail"].read_text(encoding="utf-8").split()]
    main = {r[0]: r for r in rows if r[1] == "0"}

    def lateral(s):  # 3050 까지 4.8 m, 그 뒤 1 m 당 0.1 m 씩 벌어짐 (3100 에서 9.8 m)
        return 4.8 + max(0.0, s - 3050.0) * 0.1
    out = []
    for r in rows:
        if r[1] == "1":
            m = main[r[0]]
            mx, my, x, y = float(m[2]), float(m[3]), float(r[2]), float(r[3])
            k = lateral(float(r[0])) / math.hypot(x - mx, y - my)
            r = r[:2] + [f"{mx + (x - mx) * k:.4f}", f"{my + (y - my) * k:.4f}"] + r[4:]
        out.append(",".join(r))
    ws["rail"].write_text("\n".join(out) + "\n", encoding="utf-8")
    with pd.ExcelWriter(ws["struct"]) as writer:
        pd.DataFrame([["1교", 500, 700, 200]]).to_excel(writer, sheet_name="교량", header=False, index=False)
        pd.DataFrame([["복선터널", 3000, 3100, 100], ["단선터널", 3100, 3200, 100]]).to_excel(
            writer, sheet_name="터널", header=False, index=False)
    caplog.set_level(logging.INFO)
    MainAPP()._process({'coord_path': str(ws["coord"]), 'rail': str(ws["rail"]), 'struct': str(ws["struct"]),
                        'segs': None, 'is_visible': False, 'track_width': 8.0, 'track_type': '단선',
                        'track_distance': 0.0, 'portal': PortalSpec.from_set("hsr_d48")})
    msgs = [r.message for r in caplog.records]
    assert any("맞붙은 터널 끝 1곳" in m and "3100" in m for m in msgs)
    assert any("상·하선이 벌어진 터널 1개 (단선터널)" in m for m in msgs)
    assert any("갱문: 터널 2개, 갱문 3개" in m for m in msgs)  # 복선 시점 1 + 단선 종점 2
    # 상·하선 단선 짝 선로도 앞 복선 터널 안에서는 확폭 대상 (예전엔 모든 터널에서 빠져 확폭 없음)
    assert any(m.startswith("터널 복선터널: 확폭") and "안 선로 0, 1" in m for m in msgs)
    walls = [m for m in msgs if m.startswith("터널 전이 벽체 (3100)")]
    assert len(walls) == 1
    front, back = map(float, re.search(r"앞 단면 ([\d.]+) m², 뒤 단면 ([\d.]+) m²", walls[0]).groups())
    assert front > 80 and back > 2 * 40  # 복선(넓힘) 단면, 단선 두 개


def test_branch_track_in_tunnel_gets_single_bore_then_widened(pipeline_workspace, caplog):
    """복선 터널(3000~3200) 안으로 같은 높이 분기 선로가 왼쪽 20 m 에서 들어와 본선에 합류:
    떨어진 곳은 그 선로 단선 터널, 단면이 겹치는 곳부터는 복선 라이닝을 넓힘(확폭), 경계는 전이 벽체"""
    import math
    import re

    from structure.portal import PortalSpec
    ws = pipeline_workspace
    rows = [line.split(",") for line in ws["rail"].read_text(encoding="utf-8").split()]
    main = {r[0]: r for r in rows if r[1] == "0"}
    side = {r[0]: r for r in rows if r[1] == "1"}

    def lateral(s):  # 3025 에서 -20 m, 1 m 당 0.1 m 씩 다가와 3200 에서 -2.5 m
        return -20.0 + (s - 3025.0) * 0.1
    out = [",".join(r) for r in rows]
    for st, m in main.items():
        if not 3025.0 <= float(st) <= 3200.0 or st not in side:
            continue
        mx, my, x, y = float(m[2]), float(m[3]), float(side[st][2]), float(side[st][3])
        k = lateral(float(st)) / math.hypot(x - mx, y - my)
        out.append(",".join([st, "2", f"{mx + (x - mx) * k:.4f}", f"{my + (y - my) * k:.4f}"] + m[4:]))
    ws["rail"].write_text("\n".join(out) + "\n", encoding="utf-8")
    caplog.set_level(logging.INFO)
    MainAPP()._process({'coord_path': str(ws["coord"]), 'rail': str(ws["rail"]), 'struct': str(ws["struct"]),
                        'segs': None, 'is_visible': False, 'track_width': 8.0, 'track_type': '단선',
                        'track_distance': 0.0, 'portal': PortalSpec.from_set("hsr_d48")})
    msgs = [r.message for r in caplog.records]
    bore = next(m for m in msgs if "분기 선로 2 단선 터널" in m)
    a, b = map(float, re.search(r"단선 터널 (\d+)~(\d+)", bore).groups())
    assert a <= 3030 and 3100 < b < 3170  # 단선 단면이 복선 단면과 겹치기 시작하는 곳까지
    wide = next(m for m in msgs if "확폭" in m)
    w0, w1 = map(float, re.search(r"확폭 (\d+)~(\d+)", wide).groups())
    assert w0 == b and w1 >= 3190 and "선로 0, 1, 2" in wide
    assert "계단식" in wide  # 기본: 단계 폭 2 m 마다 일정 단면 블록
    walls = [m for m in msgs if m.startswith("터널 전이 벽체")]
    assert any(f"({b:.0f})" in m for m in walls)  # 단선 + 복선 → 확폭
    assert any(f"({a:.0f})" in m for m in walls)  # 분기 선로 시작: 단선 터널 끝을 막음
    assert any("갱문: 터널 1개, 갱문 2개" in m for m in msgs)  # 분기 선로는 갱문 없음
    tall = next(m for m in msgs if "아치를 폭 비율대로 키움" in m)
    crown = float(re.search(r"최대 ([\d.]+) m", tall).group(1))
    assert crown > 9.5  # 복선 천장 8.75 m 보다 높음
    text = "".join(p.read_text(encoding="utf-8") for p in (ws["out"] / "csv").glob("segment_*.csv"))
    assert "Tunnel lining" in text


@pytest.mark.parametrize("ref", ["a", "b", "c"])
def test_widening_reference_line(pipeline_workspace, caplog, ref):
    """복선 터널(3000~3200) 안에서 상대선이 4.3 m → 9.9 m 로 벌어짐: 기준선별 계단식 확폭
    a = 선로0 쪽 벽 고정, b = 상대선 쪽 벽이 상대선을 따라감, c = 두 선로 가운데 기준 양측 대칭"""
    import math
    import re

    from structure.portal import PortalSpec
    ws = pipeline_workspace
    rows = [line.split(",") for line in ws["rail"].read_text(encoding="utf-8").split()]
    main = {r[0]: r for r in rows if r[1] == "0"}

    def lateral(s):
        return 4.3 + max(0.0, s - 3060.0) * 0.04
    out = []
    for r in rows:
        if r[1] == "1":
            m = main[r[0]]
            mx, my, x, y = float(m[2]), float(m[3]), float(r[2]), float(r[3])
            k = lateral(float(r[0])) / math.hypot(x - mx, y - my)
            r = r[:2] + [f"{mx + (x - mx) * k:.4f}", f"{my + (y - my) * k:.4f}"] + r[4:]
        out.append(",".join(r))
    ws["rail"].write_text("\n".join(out) + "\n", encoding="utf-8")
    caplog.set_level(logging.INFO)
    MainAPP()._process({'coord_path': str(ws["coord"]), 'rail': str(ws["rail"]), 'struct': str(ws["struct"]),
                        'segs': None, 'is_visible': False, 'track_width': 8.0, 'track_type': '단선',
                        'track_distance': 0.0, 'portal': PortalSpec.from_set("hsr_d48", widen_ref=ref)})
    msgs = [r.message for r in caplog.records]
    wide = next(m for m in msgs if "확폭" in m and "계단식" in m)
    assert PortalSpec.WIDEN_REFS[ref] in wide
    if ref == "a":  # 자동: 선로0 은 곧고 상대선만 벌어지므로 a선 기준
        import shutil
        caplog.clear()
        shutil.rmtree(ws["out"], ignore_errors=True)
        MainAPP()._process({'coord_path': str(ws["coord"]), 'rail': str(ws["rail"]), 'struct': str(ws["struct"]),
                            'segs': None, 'is_visible': False, 'track_width': 8.0, 'track_type': '단선',
                            'track_distance': 0.0, 'portal': PortalSpec.from_set("hsr_d48")})
        auto = next(r.message for r in caplog.records if "확폭" in r.message and "계단식" in r.message)
        assert "기준선 " + PortalSpec.WIDEN_REFS["a"] in auto and "벗어난 양" in auto
    blocks = []
    for m in msgs:
        g = re.search(r"터널 확폭 (\d+)~(\d+): 왼쪽 선로 ([-+\d.]+)→([-+\d.]+), 오른쪽 선로 ([-+\d.]+)→([-+\d.]+)", m)
        if g:
            blocks.append([float(x) for x in g.groups()])
    assert len(blocks) >= 2
    widths = [r0 - l0 for _, _, l0, _, r0, _ in blocks]
    assert widths == sorted(widths) and widths[-1] > widths[0]  # 벌어질수록 한 단씩 넓어짐
    for s, e, l0, l1, r0, r1 in blocks:
        assert l0 <= 0.0 + 1e-6 and r1 >= lateral(e) - 0.05  # 두 선로를 덮음
        if ref == "a":
            assert l0 == l1 == 0.0  # 선로0 쪽 벽 고정
        elif ref == "b":
            assert r0 == pytest.approx(lateral(s), abs=0.1) and r1 == pytest.approx(lateral(e), abs=0.1)
        else:
            assert (l0 + r0) / 2 == pytest.approx(lateral(s) / 2, abs=0.1)  # 가운데 = 두 선로 가운데
    walls = [m for m in msgs if m.startswith("터널 전이 벽체")]
    assert len(walls) >= len(blocks) - 1


def test_utype_next_to_tunnel_replaces_portals(pipeline_workspace, caplog):
    """터널(3000~3200) 양 끝에 맞붙은 U형 구조물: 갱문 대신 전면 벽, 코리더는 U형 구간(사면·노반 없음)"""
    import re

    import pandas as pd

    from structure.portal import PortalSpec
    from structure.utype import UTypeSpec
    ws = pipeline_workspace
    with pd.ExcelWriter(ws["struct"]) as writer:
        pd.DataFrame([["1교", 500, 700, 200]]).to_excel(writer, sheet_name="교량", header=False, index=False)
        pd.DataFrame([["1터널", 3000, 3200, 200]]).to_excel(writer, sheet_name="터널", header=False, index=False)
    detail = _tunnel_detail(ws, [["U1", 2850, 3000, "U형"], ["U2", 3200, 3330, "U형", None, 0]])
    caplog.set_level(logging.INFO)
    MainAPP()._process({'coord_path': str(ws["coord"]), 'rail': '', 'struct': str(ws["struct"]),
                        'segs': None, 'is_visible': False, 'track_width': 8.0, 'track_type': '단선',
                        'track_distance': 0.0, 'portal': PortalSpec.from_set("hsr_single"),
                        'utype': UTypeSpec(wall_thickness=0.5, protrusion=1.5), 'bridge': detail})
    msgs = [r.message for r in caplog.records]
    assert any("U형 구조물과 맞붙은 터널 끝 2곳" in m for m in msgs)
    assert any("갱문: 터널 1개, 갱문 0개" in m for m in msgs)
    assert any("U형 구조물: 2개" in m for m in msgs)
    assert sum(m.startswith("U형 전면 벽") for m in msgs) == 2
    assert any(re.search(r"\[자선\] 코리더 구간: .*토공 \d+~2850, U형 2850~3000, 터널 3000~", m) for m in msgs)
    assert any(re.search(r"\[자선\] 코리더 구간: .*터널 \d+~3200, U형 3200~3330, 토공 3330~", m) for m in msgs)
    built = sum(float(m.group(1)) for x in msgs for m in [re.search(r"Segment \d+ U형 구조물 (\d+) m", x)] if m)
    assert built == pytest.approx(280)
    text = "".join(p.read_text(encoding="utf-8") for p in (ws["out"] / "csv").glob("segment_*.csv"))
    assert "U-type" in text and "Tunnel lining" in text and "Tunnel portal" not in text

    # 끄면 U형 없이 갱문
    caplog.clear()
    MainAPP()._process({'coord_path': str(ws["coord"]), 'rail': '', 'struct': str(ws["struct"]),
                        'segs': None, 'is_visible': False, 'track_width': 8.0, 'track_type': '단선',
                        'track_distance': 0.0, 'portal': PortalSpec.from_set("hsr_single"),
                        'utype': UTypeSpec(enabled=False), 'bridge': detail})
    msgs = [r.message for r in caplog.records]
    assert any("갱문: 터널 1개, 갱문 2개" in m for m in msgs)
    assert not any("U형 2850" in m for m in msgs)


def test_cut_and_cover_box_between_tunnel_and_utype(pipeline_workspace, caplog):
    """터널(3000~3200) → 개착 박스(3200~3330) → U형(3330~3450): 터널 끝 갱문 없음, 코리더 구간 종류"""
    import re

    import pandas as pd

    from structure.portal import PortalSpec
    from structure.utype import UTypeSpec
    ws = pipeline_workspace
    with pd.ExcelWriter(ws["struct"]) as writer:
        pd.DataFrame([["1교", 500, 700, 200]]).to_excel(writer, sheet_name="교량", header=False, index=False)
        pd.DataFrame([["1터널", 2800, 3200, 400]]).to_excel(writer, sheet_name="터널", header=False, index=False)
    detail = _tunnel_detail(ws, [["B1", 3200, 3330, "개착"], ["U1", 3330, 3450, "U형"]])
    caplog.set_level(logging.INFO)
    MainAPP()._process({'coord_path': str(ws["coord"]), 'rail': '', 'struct': str(ws["struct"]),
                        'segs': None, 'is_visible': False, 'track_width': 8.0, 'track_type': '단선',
                        'track_distance': 0.0, 'portal': PortalSpec.from_set("hsr_single"),
                        'utype': UTypeSpec(box_ceiling=7.0, box_slab=0.8), 'bridge': detail})
    msgs = [r.message for r in caplog.records]
    assert any("U형 구조물: 1개, 개착 박스 1개" in m for m in msgs)
    assert any("갱문: 터널 1개, 갱문 1개" in m for m in msgs)  # 시점만, 종점(3200)은 박스와 맞붙음
    assert any(m.startswith("개착 박스 B1 (3200~3330") and "내공 7.00 m" in m for m in msgs)
    assert any(m.startswith("개착박스 전면 벽 (3200)") for m in msgs)
    assert any(re.search(r"\[자선\] 코리더 구간: .*터널 \d+~3200, 개착박스 3200~3330, U형 3330~3450, 토공 3450~", m)
               for m in msgs)
    text = "".join(p.read_text(encoding="utf-8") for p in (ws["out"] / "csv").glob("segment_*.csv"))
    assert "U-type" in text


def test_utype_switches_double_to_single_when_tracks_diverge(pipeline_workspace, caplog):
    """복선 U형(3000~3200) 안에서 상·하선이 벌어짐: 복선 → 단선 단면 자동 전환, 상대 선로에 단선 U형, 단차 벽"""
    import math
    import re

    import pandas as pd

    from structure.portal import PortalSpec
    from structure.utype import UTypeSpec
    ws = pipeline_workspace
    rows = [line.split(",") for line in ws["rail"].read_text(encoding="utf-8").split()]
    main = {r[0]: r for r in rows if r[1] == "0"}

    def lateral(s):  # 3050 까지 4.8 m, 그 뒤 1 m 당 0.1 m 씩 벌어짐 (3200 에서 19.8 m)
        return 4.8 + min(max(0.0, s - 3050.0), 150.0) * 0.1
    out = []
    for r in rows:
        if r[1] == "1":
            m = main[r[0]]
            mx, my, x, y = float(m[2]), float(m[3]), float(r[2]), float(r[3])
            k = lateral(float(r[0])) / math.hypot(x - mx, y - my)
            r = r[:2] + [f"{mx + (x - mx) * k:.4f}", f"{my + (y - my) * k:.4f}"] + r[4:]
        out.append(",".join(r))
    ws["rail"].write_text("\n".join(out) + "\n", encoding="utf-8")
    with pd.ExcelWriter(ws["struct"]) as writer:
        pd.DataFrame([["1교", 500, 700, 200]]).to_excel(writer, sheet_name="교량", header=False, index=False)
        pd.DataFrame([["1터널", 2500, 2700, 200]]).to_excel(writer, sheet_name="터널", header=False, index=False)
    detail = _tunnel_detail(ws, [["U1", 3000, 3200, "U형"]])
    caplog.set_level(logging.INFO)
    MainAPP()._process({'coord_path': str(ws["coord"]), 'rail': str(ws["rail"]), 'struct': str(ws["struct"]),
                        'segs': None, 'is_visible': False, 'track_width': 8.0, 'track_type': '단선',
                        'track_distance': 0.0, 'portal': PortalSpec.from_set("hsr_d48"), 'utype': UTypeSpec(),
                        'bridge': detail})
    msgs = [r.message for r in caplog.records]
    switch = [m for m in msgs if "단면 자동 전환" in m]
    assert len(switch) == 1
    double, single, partner = map(int, re.search(
        r"복선 3000~(\d+), 단선 (\d+)~3200, 선로 인덱스 1 단선 (\d+)~3200", switch[0]).groups())
    assert double == single == partner and 3060 <= double <= 3110  # 간격 = 단선 U형 바깥 폭 (약 8 m) 근처
    assert any("U형 구조물: 3개" in m for m in msgs)
    walls = [m for m in msgs if "단면 단차 벽" in m]
    assert len(walls) == 1 and f"({double})" in walls[0]
    assert not any("끝 날개벽" in m and f"({double})" in m for m in msgs)  # 전환 측점은 열린 끝이 아님
    assert any(re.search(r"\[선로1\] 코리더 구간: U형 \d+~3200, 토공 3200~", m) for m in msgs)

    # 처음부터 벌어진 구간(3120~3200): 본선 단선 + 상대 선로 단선 U형 (단차 벽 없음)
    with pd.ExcelWriter(ws["struct"]) as writer:
        pd.DataFrame([["1교", 500, 700, 200]]).to_excel(writer, sheet_name="교량", header=False, index=False)
        pd.DataFrame([["1터널", 2500, 2700, 200]]).to_excel(writer, sheet_name="터널", header=False, index=False)
    detail = _tunnel_detail(ws, [["U2", 3120, 3200, "U형"]])
    caplog.clear()
    MainAPP()._process({'coord_path': str(ws["coord"]), 'rail': str(ws["rail"]), 'struct': str(ws["struct"]),
                        'segs': None, 'is_visible': False, 'track_width': 8.0, 'track_type': '단선',
                        'track_distance': 0.0, 'portal': PortalSpec.from_set("hsr_d48"), 'utype': UTypeSpec(),
                        'bridge': detail})
    msgs = [r.message for r in caplog.records]
    assert any("단선 3120~3200, 선로 인덱스 1 단선 3120~3200" in m for m in msgs)
    assert any("U형 구조물: 2개" in m for m in msgs)
    assert not any("단차 벽" in m for m in msgs)


def test_multi_track_station_box_envelope(pipeline_workspace, caplog):
    """지하 정거장(개착 박스 2900~3400) 안에 선로 0·1 + 왼쪽 선로 2개: 다선(외곽 포락) 박스, 선로 사이 기둥,
    박스 안 선로는 토공 대신 박스 구간"""
    import math
    import re

    import pandas as pd

    from structure.portal import PortalSpec
    from structure.utype import UTypeSpec
    ws = pipeline_workspace
    rows = [line.split(",") for line in ws["rail"].read_text(encoding="utf-8").split()]
    main = {r[0]: r for r in rows if r[1] == "0"}
    out = [",".join(r) for r in rows]
    for no, offset in ((2, -8.0), (3, -20.0)):  # 왼쪽 선로 (승강장 건너편 선로 등), 3000~3300
        for r in rows:
            if r[1] != "1" or not 3000 <= float(r[0]) <= 3300:
                continue
            m = main[r[0]]
            mx, my, x, y = float(m[2]), float(m[3]), float(r[2]), float(r[3])
            k = offset / math.hypot(x - mx, y - my)
            out.append(",".join([r[0], str(no), f"{mx + (x - mx) * k:.4f}", f"{my + (y - my) * k:.4f}"] + r[4:]))
    ws["rail"].write_text("\n".join(out) + "\n", encoding="utf-8")
    with pd.ExcelWriter(ws["struct"]) as writer:
        pd.DataFrame([["1교", 500, 700, 200]]).to_excel(writer, sheet_name="교량", header=False, index=False)
        pd.DataFrame([["1터널", 1500, 1700, 200]]).to_excel(writer, sheet_name="터널", header=False, index=False)
    detail = _tunnel_detail(ws, [["정거장", 2900, 3300, "개착"], ["본선박스", 3300, 3450, "개착박스"]])
    caplog.set_level(logging.INFO)
    MainAPP()._process({'coord_path': str(ws["coord"]), 'rail': str(ws["rail"]), 'struct': str(ws["struct"]),
                        'segs': None, 'is_visible': False, 'track_width': 8.0, 'track_type': '단선',
                        'track_distance': 0.0, 'portal': PortalSpec.from_set("hsr_d48"), 'utype': UTypeSpec(),
                        'bridge': detail})
    msgs = [r.message for r in caplog.records]
    wide = [m for m in msgs if "다선 박스" in m]
    assert len(wide) == 1 and "선로 최대 4개" in wide[0]
    left, right = map(float, re.search(r"폭 (-[\d.]+) ~ \+([\d.]+) m", wide[0]).groups())
    assert left == pytest.approx(-20.0, abs=0.3) and right == pytest.approx(4.3, abs=0.3)
    assert int(re.search(r"직각 끝벽 (\d+)곳", wide[0]).group(1)) >= 1  # 선로 2·3 시작(3000)에서 폭이 꺾임
    # 선로2(-8 m)는 본선 노반 묶음 안, 선로3(-20 m)은 자기 코리더가 전부 박스 구간 (지하에 깎기 사면 없음)
    corridors = [m for m in msgs if "[선로3] 코리더 구간" in m]
    assert corridors and all(re.search(r"코리더 구간: 개착박스 \d+~\d+$", m) for m in corridors)
    assert any("개착박스 3000~" in m for m in corridors)
    assert not any(re.search(r"\[선로[23]\] 토공 사면 [1-9]", m) for m in msgs)
    assert not any("단면 자동 전환" in m for m in msgs)
    # 다선 박스 끝(3300)과 복선 박스가 맞붙은 곳: 끝 막음 대신 단차 벽
    steps = [m for m in msgs if "단면 단차 벽 (3300)" in m]
    assert len(steps) == 1 and float(re.search(r"([\d.]+) m²", steps[0]).group(1)) > 50


def _tunnel_detail(ws, rows):
    """구조물 세부 xlsx `터널구간` 시트 (터널이름, 시점, 종점, 형식, 옵션, 선로 번호) → BridgeSpec(detail_path)"""
    import pandas as pd

    from structure.bridge import BridgeSpec
    path = ws["struct"].parent / "detail.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame([["터널이름", "시점", "종점", "형식", "옵션", "선로 번호"]] + [list(r) + [None] * (6 - len(r)) for r in rows]
                     ).to_excel(writer, sheet_name="터널구간", header=False, index=False)
    return BridgeSpec(detail_path=str(path))


def _diverge_rail1(ws, lateral):
    import math
    rows = [line.split(",") for line in ws["rail"].read_text(encoding="utf-8").split()]
    main = {r[0]: r for r in rows if r[1] == "0"}
    out = []
    for r in rows:
        if r[1] == "1":
            m = main[r[0]]
            mx, my, x, y = float(m[2]), float(m[3]), float(r[2]), float(r[3])
            k = lateral(float(r[0])) / math.hypot(x - mx, y - my)
            r = r[:2] + [f"{mx + (x - mx) * k:.4f}", f"{my + (y - my) * k:.4f}"] + r[4:]
        out.append(",".join(r))
    ws["rail"].write_text("\n".join(out) + "\n", encoding="utf-8")


def test_tunnel_detail_forms_double_widen_parallel(pipeline_workspace, caplog):
    """터널구간 세부: 복선 3000~3050, 확폭 3050~3100, 단선병렬 3100~3200 (구조물표는 터널 한 줄)"""
    from structure.portal import PortalSpec
    ws = pipeline_workspace
    _diverge_rail1(ws, lambda s: 4.8 + max(0.0, s - 3050.0) * 0.1)  # 3050 뒤 벌어짐 (3100 9.8 m, 3200 19.8 m)
    detail = _tunnel_detail(ws, [["1터널", 3000, 3050, "복선"], ["1터널", 3050, 3100, "확폭"],
                                 ["1터널", 3100, 3200, "단선병렬"]])
    caplog.set_level(logging.INFO)
    MainAPP()._process({'coord_path': str(ws["coord"]), 'rail': str(ws["rail"]), 'struct': str(ws["struct"]),
                        'segs': None, 'is_visible': False, 'track_width': 8.0, 'track_type': '단선',
                        'track_distance': 0.0, 'portal': PortalSpec.from_set("hsr_d48"), 'bridge': detail})
    msgs = [r.message for r in caplog.records]
    assert any("터널구간: 복선 1줄, 확폭 1줄, 단선병렬 1줄" in m for m in msgs)
    assert any(m.startswith("터널 1터널-확폭: 확폭 3050~3100") and "안 선로 0, 1" in m for m in msgs)
    assert any("터널구간 1터널 3100~3200 단선병렬: 선로0·선로 1 에 단선 터널" in m for m in msgs)
    assert any("맞붙은 터널 끝" in m and "3050" in m and "3100" in m for m in msgs)
    assert not any("안에서 상·하선이 벌어져 나눔" in m for m in msgs)  # 명시 구간은 자동 분할 안 함
    walls = [m for m in msgs if m.startswith("터널 전이 벽체 (3100)")]
    assert len(walls) == 1


def test_tunnel_detail_double_disables_auto_and_branch_row(pipeline_workspace, caplog):
    """복선 행은 자동 확폭·분할을 끄고, 분기단선 행(선로 2)만 그 구간에 단선 터널"""
    import math
    import re

    from structure.portal import PortalSpec
    ws = pipeline_workspace
    rows = [line.split(",") for line in ws["rail"].read_text(encoding="utf-8").split()]
    main = {r[0]: r for r in rows if r[1] == "0"}
    side = {r[0]: r for r in rows if r[1] == "1"}
    out = [",".join(r) for r in rows]
    for st, m in main.items():  # 선로 2: 3025 에서 -20 m, 3200 에서 -2.5 m (자동이면 단선 + 확폭)
        if not 3025.0 <= float(st) <= 3200.0 or st not in side:
            continue
        mx, my, x, y = float(m[2]), float(m[3]), float(side[st][2]), float(side[st][3])
        k = (-20.0 + (float(st) - 3025.0) * 0.1) / math.hypot(x - mx, y - my)
        out.append(",".join([st, "2", f"{mx + (x - mx) * k:.4f}", f"{my + (y - my) * k:.4f}"] + m[4:]))
    ws["rail"].write_text("\n".join(out) + "\n", encoding="utf-8")
    detail = _tunnel_detail(ws, [["1터널", 3000, 3200, "복선"], ["1터널", 3025, 3100, "분기단선", None, 2]])
    caplog.set_level(logging.INFO)
    MainAPP()._process({'coord_path': str(ws["coord"]), 'rail': str(ws["rail"]), 'struct': str(ws["struct"]),
                        'segs': None, 'is_visible': False, 'track_width': 8.0, 'track_type': '단선',
                        'track_distance': 0.0, 'portal': PortalSpec.from_set("hsr_d48"), 'bridge': detail})
    msgs = [r.message for r in caplog.records]
    assert not any(re.search(r"확폭 \d+~\d+", m) for m in msgs)
    assert any("분기 선로 2 단선 터널 3025~3100" in m for m in msgs)
    assert any(m.startswith("터널 전이 벽체 (3025)") for m in msgs)
    assert any(m.startswith("터널 전이 벽체 (3100)") for m in msgs)
