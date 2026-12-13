"""합성 DEM/좌표/구조물 파일로 전체 파이프라인을 끝까지 실행해보는 스모크 테스트"""
import math
import os

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("geopandas")
pd = pytest.importorskip("pandas")
pytest.importorskip("openpyxl")

import config
from app import MainAPP
from util.coordinate_utils import convert_coordinates


def _write_synthetic_srtm(folder):
    """lat 37~38, lon 127~128 범위의 완만한 언덕 지형 타일 생성"""
    from rasterio.transform import from_origin
    res = 0.0005
    n = int(1 / res)
    lon = 127 + (np.arange(n) + 0.5) * res
    lat = 38 - (np.arange(n) + 0.5) * res
    lon_g, lat_g = np.meshgrid(lon, lat)
    elev = (50 + 15 * np.sin(lon_g * 400) * np.cos(lat_g * 300)).astype(np.float32)
    path = os.path.join(folder, "n37_e127_1arc_v3.tif")
    with rasterio.open(path, "w", driver="GTiff", height=n, width=n, count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(127, 38, res, res)) as dst:
        dst.write(elev, 1)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    out = tmp_path / "out"
    dem = tmp_path / "dem"
    dem.mkdir()
    _write_synthetic_srtm(str(dem))
    monkeypatch.setattr(config, "OUTPUT_ROOT", str(out))
    monkeypatch.setattr(config, "OBJ_DIR", str(out / "obj"))
    monkeypatch.setattr(config, "CSV_DIR", str(out / "csv"))
    monkeypatch.setattr(config, "DEM_DIR", str(out / "DEM"))
    monkeypatch.setattr(config, "SHP_DIR", str(out / "shp"))
    monkeypatch.setattr(config, "LOG_FILE", str(out / "log.txt"))
    monkeypatch.setattr(config, "DEM_FOLDER", str(dem))

    # 좌표 파일: 약 4.5km 완만한 곡선 노선 (EPSG:5186)
    x0, y0 = convert_coordinates((127.5, 37.5), 4326, 5186)
    lines = []
    for i in range(181):
        s = i * 25.0
        ang = math.radians(30 + s / 150)
        x = x0 + s * math.cos(ang)
        y = y0 + s * math.sin(ang)
        lines.append(f"{s},{x:.4f},{y:.4f},{155 + 0.002 * s:.4f}\n")
    coord_path = tmp_path / "coords.txt"
    coord_path.write_text("".join(lines), encoding="utf-8")

    # 구조물 파일: 교량 1개, 터널 1개
    struct_path = tmp_path / "structure.xlsx"
    with pd.ExcelWriter(struct_path) as writer:
        pd.DataFrame([["1교", 500, 700, 200]]).to_excel(writer, sheet_name="교량", header=False, index=False)
        pd.DataFrame([["1터널", 3000, 3200, 200]]).to_excel(writer, sheet_name="터널", header=False, index=False)

    # 배선 파일: 우측 4.3m 병행 선로
    rail_path = tmp_path / "rail.txt"
    rail_path.write_text(",;선로1\n" + "".join(f"{s},.rail 1;4.3;0;0\n" for s in range(0, 4501, 25)),
                         encoding="utf-8")
    return tmp_path, out, coord_path, struct_path, rail_path


def test_full_pipeline_runs_and_writes_outputs(workspace):
    _, out, coord_path, struct_path, rail_path = workspace
    app = MainAPP()
    app._process({
        'coord_path': str(coord_path), 'rail': str(rail_path), 'struct': str(struct_path),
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
