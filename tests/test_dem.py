"""DEM 타일 선택 / 빈 값(nodata) 처리 테스트 (실제 SRTM과 같은 int16, nodata=-32767 합성 타일 사용)"""
import logging
import os

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402

import config  # noqa: E402
from dem.dem import DEMProcessor  # noqa: E402
from util.coordinate_utils import convert_coordinates  # noqa: E402

NODATA = -32767
RES = 0.002  # 테스트 속도를 위해 실제(1/3600°)보다 거칠게


def write_tile(folder, lat, lon, void=None, srtm_overlap=True):
    """(lat, lon) 1°x1° 타일 생성. void=(lon0, lat0, lon1, lat1) 범위는 빈 값.

    srtm_overlap=True면 실제 SRTM처럼 1/RES+1 픽셀로 경계를 ±0.5픽셀 넘겨 이웃 타일과 1픽셀 겹침.
    """
    n = int(round(1 / RES)) + (1 if srtm_overlap else 0)
    origin_lon = lon - (RES / 2 if srtm_overlap else 0)
    origin_lat = lat + 1 + (RES / 2 if srtm_overlap else 0)
    lons = origin_lon + (np.arange(n) + 0.5) * RES
    lats = origin_lat - (np.arange(n) + 0.5) * RES
    lon_g, lat_g = np.meshgrid(lons, lats)
    elev = (100 + 50 * np.sin(lon_g * 60) * np.cos(lat_g * 45)).astype(np.int16)
    if void:
        lon0, lat0, lon1, lat1 = void
        elev[(lon_g >= lon0) & (lon_g <= lon1) & (lat_g >= lat0) & (lat_g <= lat1)] = NODATA
    path = os.path.join(folder, f"n{lat:02d}_e{lon:03d}_1arc_v3.tif")
    with rasterio.open(path, "w", driver="GTiff", height=n, width=n, count=1, dtype="int16", nodata=NODATA,
                       crs="EPSG:4326", transform=from_origin(origin_lon, origin_lat, RES, RES)) as dst:
        dst.write(elev, 1)


def segment_around(lon, lat, half_m=1000):
    x, y = convert_coordinates((lon, lat), config.DEM_EPSG, config.SRC_EPSG)
    return (x - half_m, y - half_m, x + half_m, y + half_m)


@pytest.fixture
def dem_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DEM_FOLDER", str(tmp_path))
    return tmp_path


def test_missing_tile_is_reported_by_name(dem_dir):
    write_tile(str(dem_dir), 37, 127)
    # 경도 127.004°: 세그먼트 반경 1km(약 0.011°) 안에 서쪽 타일(e126)이 걸림
    with pytest.raises(FileNotFoundError, match="n37_e126_1arc_v3.tif"):
        DEMProcessor([(127.004, 37.5), (127.2, 37.5)])


def test_route_inside_single_tile_needs_no_neighbor(dem_dir):
    write_tile(str(dem_dir), 37, 127)
    dem = DEMProcessor([(127.4, 37.4), (127.6, 37.6)])
    dem.close()


@pytest.mark.parametrize("srtm_overlap", [True, False])
@pytest.mark.parametrize("center_lon", [126.9995, 127.0, 127.0003, 127.0011])
def test_segment_across_tile_boundary_has_no_nodata(dem_dir, caplog, srtm_overlap, center_lon):
    """타일 경계에 걸친 세그먼트: 병합 결과에 빈 칸이 생기지 않아야 함 (보간 경고도 없어야 함)"""
    write_tile(str(dem_dir), 37, 126, srtm_overlap=srtm_overlap)
    write_tile(str(dem_dir), 37, 127, srtm_overlap=srtm_overlap)
    dem = DEMProcessor([(center_lon, 37.5)])
    caplog.set_level(logging.WARNING)
    mosaic, _ = dem.extract_segment(segment_around(center_lon, 37.5))
    dem.close()
    assert mosaic.dtype == np.float32
    assert mosaic.min() > 0
    assert not any("빈 값" in r.message for r in caplog.records)


def test_snap_to_grid_expands_outward():
    t = from_origin(126.0, 38.0, 0.5, 0.25)
    assert DEMProcessor._snap_to_grid((126.3, 37.1, 126.6, 37.6), t) == (126.0, 37.0, 127.0, 37.75)


def test_void_inside_tile_is_interpolated(dem_dir, caplog):
    write_tile(str(dem_dir), 37, 127, void=(127.49, 37.49, 127.51, 37.51))
    dem = DEMProcessor([(127.5, 37.5)])
    caplog.set_level(logging.WARNING)
    mosaic, _ = dem.extract_segment(segment_around(127.5, 37.5))
    dem.close()
    assert not (mosaic == NODATA).any()
    # 보간값은 합성 지형의 값 범위(50~150) 안에 있어야 함
    assert 50 <= mosaic.min() and mosaic.max() <= 150
    assert any("빈 값" in r.message and "보간" in r.message for r in caplog.records)


def test_segment_fully_void_raises(dem_dir):
    write_tile(str(dem_dir), 37, 127, void=(127.3, 37.3, 127.7, 37.7))
    dem = DEMProcessor([(127.5, 37.5)])
    try:
        with pytest.raises(ValueError, match="모두 빈 값"):
            dem.extract_segment(segment_around(127.5, 37.5))
    finally:
        dem.close()


def test_sample_elevations_skips_nodata_and_outside(dem_dir):
    write_tile(str(dem_dir), 37, 127, void=(127.49, 37.49, 127.51, 37.51))
    dem = DEMProcessor([(127.4, 37.4)])
    values = dem.sample_elevations([(127.2, 37.2), (127.5, 37.5), (126.5, 37.5)])
    dem.close()
    assert values[0] is not None and values[1] is None and values[2] is None
