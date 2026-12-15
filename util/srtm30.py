import glob
import logging
import math
import os

import rasterio
from rasterio.windows import Window

import config

class SrtmDEM30:
    def __init__(self, coords: list, dem_folder: str = None, buffer_m: float = 0.0):
        self.selected_files = []
        self.selected_datasets = []  # ✅ dataset 객체를 직접 저장
        self.max_lat = 0.0
        self.min_lat = 0.0
        self.max_lon = 0.0
        self.min_lon = 0.0
        self.dem_folder = dem_folder or config.DEM_FOLDER
        # os.path.join으로 OS 독립적인 경로 사용 (기존: 백슬래시 하드코딩)
        self.dem_files = sorted(glob.glob(os.path.join(self.dem_folder, "n*_e*_1arc_v3*.tif")))
        if not self.dem_files:
            raise FileNotFoundError(
                f"DEM 폴더에서 SRTM 타일(n*_e*_1arc_v3*.tif)을 찾을 수 없습니다: {self.dem_folder}\n"
                f"환경변수 BVE_DEM_DIR로 DEM 폴더를 지정할 수 있습니다.")
        self.datasets = []
        self.coords = coords
        self.buffer_m = buffer_m  # 노선 좌표 주변으로 DEM이 필요한 거리 (세그먼트 반경)
        self._init()

    #초기화 메소드
    def _init(self):
        """초기화 메소드"""
        self._find_boundary()
        self._check_required_tiles()
        self._set_selected_files()
        # 범위 내 타일만 열어서 파일 핸들/메모리 사용 최소화 (기존: 폴더 내 전체 타일 오픈)
        self.datasets = [rasterio.open(f) for f in self.selected_files]
        self._set_selected_datases()
        logging.info(f"DEM 타일 {len(self.selected_datasets)}개 선택 (폴더 내 전체 {len(self.dem_files)}개)")

    def _find_boundary(self):
        """최소 최대 범위선택"""
        self.min_lon = min(lon for lon, lat in self.coords)
        self.max_lon = max(lon for lon, lat in self.coords)
        self.min_lat = min(lat for lon, lat in self.coords)
        self.max_lat = max(lat for lon, lat in self.coords)

    @staticmethod
    def tile_name(lat_tile: int, lon_tile: int) -> str:
        """SRTM 1초 타일 파일명 (북위/동경 전용, 예: n36_e127_1arc_v3.tif)"""
        return f"n{lat_tile:02d}_e{lon_tile:03d}_1arc_v3.tif"

    def required_tiles(self):
        """노선 범위(+버퍼)를 덮는 데 필요한 타일 (lat, lon) 목록"""
        lat_buf = self.buffer_m / 110574.0
        lon_buf = self.buffer_m / (111320.0 * math.cos(math.radians(max(abs(self.min_lat), abs(self.max_lat)))))
        lats = range(math.floor(self.min_lat - lat_buf), math.floor(self.max_lat + lat_buf) + 1)
        lons = range(math.floor(self.min_lon - lon_buf), math.floor(self.max_lon + lon_buf) + 1)
        return [(lat, lon) for lat in lats for lon in lons]

    def _check_required_tiles(self):
        """필요한 타일이 폴더에 없으면 파일명을 알려주는 오류 발생"""
        available = {os.path.basename(f).lower()[:8] for f in self.dem_files}  # 예: 'n36_e127'
        missing = [self.tile_name(lat, lon) for lat, lon in self.required_tiles()
                   if self.tile_name(lat, lon)[:8] not in available]
        if missing:
            raise FileNotFoundError(
                f"노선 범위를 덮는 DEM 타일이 없습니다: {', '.join(missing)}\n"
                f"DEM 폴더({self.dem_folder})에 위 타일을 추가하세요.")

    #공개 API
    def get_elevations(self):
        """표고 리스트 반환용 API"""
        elevations = []
        for lon, lat in self.coords:
            ele = 0
            for ds in self.datasets:
                if ds.bounds.left <= lon <= ds.bounds.right and ds.bounds.bottom <= lat <= ds.bounds.top:
                    row, col = ds.index(lon, lat)
                    ele = float(ds.read(1, window=Window(col, row, 1, 1))[0, 0])
                    break
            elevations.append(ele)
        return elevations

    def get_elevation(self, lon, lat):
        """단일 표고 반환용 API
        Argumnets:
            lon: 경도
            lat: 위도
        """

        ele = 0
        for ds in self.datasets:
            if ds.bounds.left <= lon <= ds.bounds.right and ds.bounds.bottom <= lat <= ds.bounds.top:
                row, col = ds.index(lon, lat)
                ele = float(ds.read(1, window=Window(col, row, 1, 1))[0, 0])
                break
        return ele

    def sample_elevations(self, lonlat_list):
        """여러 (경도, 위도) 지점의 표고를 한 번에 조회. DEM 밖이거나 빈 값이면 None."""
        result = [None] * len(lonlat_list)
        for ds in self.selected_datasets:
            b = ds.bounds
            idx = [i for i, (lon, lat) in enumerate(lonlat_list)
                   if result[i] is None and b.left <= lon < b.right and b.bottom <= lat < b.top]
            if not idx:
                continue
            for i, value in zip(idx, ds.sample([lonlat_list[i] for i in idx], indexes=1)):
                v = float(value[0])
                if ds.nodata is None or v != ds.nodata:
                    result[i] = v
        return result

    def _set_selected_files(self):
        """노선 범위(+세그먼트 반경)를 덮는 타일 파일만 선택

        필요한 타일 목록(required_tiles)과 같은 기준을 사용합니다.
        (기존: 타일 남서쪽 모서리를 '노선 범위 ±1°'와 비교해, 노선이 경도/위도 정수선 바로
        동쪽/북쪽에 있으면 세그먼트가 걸치는 서쪽/남쪽 타일을 빠뜨려 지형 절반이 빈 값이 됨)
        """
        required = {self.tile_name(lat, lon)[:8] for lat, lon in self.required_tiles()}
        self.selected_files = [f for f in self.dem_files if os.path.basename(f).lower()[:8] in required]
        if not self.selected_files:
            raise FileNotFoundError(f"노선 범위에 맞는 DEM 파일을 찾을 수 없습니다: {self.dem_folder}")

    def _set_selected_datases(self):
        """선택된 타일의 dataset 목록"""
        self.selected_datasets = list(self.datasets)

    def close(self):
        for ds in self.datasets:
            ds.close()
        self.datasets = []
        self.selected_datasets = []