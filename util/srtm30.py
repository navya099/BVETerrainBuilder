import glob
import logging
import os

import rasterio
from rasterio.windows import Window

import config

class SrtmDEM30:
    def __init__(self, coords: list, dem_folder: str = None):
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
        self._init()

    #초기화 메소드
    def _init(self):
        """초기화 메소드"""
        self._find_boundary()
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

    def _set_selected_files(self):
        """범위내 dem파일 선택"""
        selected_files = []

        for f in self.dem_files:
            name = os.path.basename(f)
            try:
                lat_tile = int(name[1:3])
                lon_tile = int(name[5:8])
            except ValueError:
                continue  # 파일명 형식 안 맞으면 무시
            # KML 범위에 포함되거나 주변 1도 버퍼 포함
            if self.min_lat - 1 <= lat_tile <= self.max_lat + 1 and self.min_lon - 1 <= lon_tile <= self.max_lon + 1:
                selected_files.append(f)
        #print(f"선택된 DEM 타일 수: {len(selected_files)}")
        self.selected_files = selected_files
        if not selected_files:
            raise ValueError("KML 범위에 맞는 DEM 파일을 찾을 수 없습니다.")

    def _set_selected_datases(self):
        """범위내 dem dataset 선택"""
        selected = []
        for ds in self.datasets:
            b = ds.bounds
            if (self.min_lat - 1 <= b.top and self.max_lat + 1 >= b.bottom and
                    self.min_lon - 1 <= b.right and self.max_lon + 1 >= b.left):
                selected.append(ds)
        self.selected_datasets = selected
        if not selected:
            raise ValueError("KML 범위에 맞는 DEM 파일을 찾을 수 없습니다.")

    def close(self):
        for ds in self.datasets:
            ds.close()
        self.datasets = []
        self.selected_datasets = []