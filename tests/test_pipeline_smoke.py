"""합성 DEM/좌표/구조물 파일로 전체 파이프라인을 끝까지 실행해보는 스모크 테스트"""
import logging

from app import MainAPP


def test_full_pipeline_runs_and_writes_outputs(pipeline_workspace):
    ws = pipeline_workspace
    out = ws["out"]
    MainAPP()._process({
        'coord_path': str(ws["coord"]), 'rail': str(ws["rail"]), 'struct': str(ws["struct"]),
        'segs': [1, 2], 'is_visible': False,
        'track_width': 8.0, 'slope_ratio': 1.5, 'track_type': '복선-하선', 'track_distance': 4.3,
    })

    for idx in (1, 2):
        assert (out / "obj" / f"segment_{idx}.obj").stat().st_size > 0
        csv_text = (out / "csv" / f"segment_{idx}.csv").read_text(encoding="utf-8")
        assert "AddFace2" in csv_text and "Track 선로1" in csv_text and "Slope Left" in csv_text
        assert (out / "DEM" / f"terrain_part_{idx}.tif").exists()
    assert (out / "shp" / "segment_1.shp").exists()
    freeobj = (out / "obj" / "freeobjfile.txt").read_text(encoding="utf-8").splitlines()
    assert freeobj[0].startswith("0.0, .freeobj 0; 3001; -2.15; -0.68;")


def test_elevation_offset_mismatch_is_warned(pipeline_workspace, caplog):
    """합성 노선은 선로가 지반보다 약 100m 높음 → 보정 0이면 경고, 기본 100이면 경고 없음"""
    ws = pipeline_workspace
    base = {'coord_path': str(ws["coord"]), 'rail': '', 'struct': str(ws["struct"]),
            'segs': [1], 'is_visible': False,
            'track_width': 8.0, 'slope_ratio': 1.5, 'track_type': '단선', 'track_distance': 0.0}

    caplog.set_level(logging.INFO)
    MainAPP()._process({**base, 'elevation_offset': 0.0})
    assert any("표고 보정값(0.0m)" in r.message and r.levelno == logging.WARNING for r in caplog.records)

    caplog.clear()
    MainAPP()._process(base)  # elevation_offset 생략 시 기본값 100
    assert not any("표고 보정값" in r.message for r in caplog.records)
    assert any(r.message.startswith("표고 보정: 설정 100.0m") for r in caplog.records)
