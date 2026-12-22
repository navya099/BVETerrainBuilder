import logging
import math
import os
import sys

import pytest

# 프로젝트 루트를 import 경로에 추가 (패키지 __init__.py가 없는 폴더 구조 대응)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


@pytest.fixture(autouse=True)
def _isolated_settings(tmp_path, monkeypatch):
    """GUI 자동 저장이 개발자의 실제 마지막 설정을 읽거나 덮어쓰지 않게 함"""
    import config
    monkeypatch.setattr(config, "SETTINGS_FILE", str(tmp_path / "_user" / "last_settings.json"))


@pytest.fixture(autouse=True)
def _restore_root_logger():
    """테스트가 등록한 로그 핸들러/레벨을 원래대로 되돌림 (테스트 간 간섭 방지)"""
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    for h in list(root.handlers):
        if h not in handlers:
            root.removeHandler(h)
            h.close()
    root.setLevel(level)


def _write_synthetic_srtm(folder):
    """lat 37~38, lon 127~128 범위의 완만한 언덕 지형 SRTM 타일 생성"""
    import numpy as np
    import rasterio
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
def pipeline_workspace(tmp_path, monkeypatch):
    """합성 DEM/좌표/구조물/배선 파일과 임시 출력 폴더를 준비

    반환: dict(out, coord, struct, rail) - 모두 pathlib.Path
    """
    pytest.importorskip("rasterio")
    pytest.importorskip("geopandas")
    pd = pytest.importorskip("pandas")
    pytest.importorskip("openpyxl")

    import config
    from util.coordinate_utils import convert_coordinates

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
    lines, pts = [], []
    for i in range(181):
        s = i * 25.0
        ang = math.radians(30 + s / 150)
        pts.append((s, x0 + s * math.cos(ang), y0 + s * math.sin(ang), 155 + 0.002 * s))
        lines.append(f"{s},{pts[-1][1]:.4f},{pts[-1][2]:.4f},{pts[-1][3]:.4f}\n")
    coord_path = tmp_path / "coords.txt"
    coord_path.write_text("".join(lines), encoding="utf-8")

    # 구조물 파일: 교량 1개, 터널 1개
    struct_path = tmp_path / "structure.xlsx"
    with pd.ExcelWriter(struct_path) as writer:
        pd.DataFrame([["1교", 500, 700, 200]]).to_excel(writer, sheet_name="교량", header=False, index=False)
        pd.DataFrame([["1터널", 3000, 3200, 200]]).to_excel(writer, sheet_name="터널", header=False, index=False)

    # 선로 정보(BVEParser rail_info.txt 형식): 우측 4.3m 병행 선로 1번
    rail_lines = []
    for i, (s, x, y, z) in enumerate(pts):
        j = min(i, len(pts) - 2)
        dx, dy = pts[j + 1][1] - pts[j][1], pts[j + 1][2] - pts[j][2]
        n = math.hypot(dx, dy)
        rail_lines.append(f"{s},0,{x:.4f},{y:.4f},{z:.4f},1,1")
        rail_lines.append(f"{s},1,{x + dy / n * 4.3:.4f},{y - dx / n * 4.3:.4f},{z:.4f},1,1")
    rail_path = tmp_path / "rail_info.txt"
    rail_path.write_text("\n".join(rail_lines) + "\n", encoding="utf-8")
    return {"out": out, "coord": coord_path, "struct": struct_path, "rail": rail_path}
