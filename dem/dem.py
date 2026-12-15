import logging
import math

import numpy as np
from rasterio.fill import fillnodata
from rasterio.merge import merge

import config
from util.coordinate_utils import convert_coordinates
from util.srtm30 import SrtmDEM30


class DEMProcessor:
    """DEM 처리 클래스"""
    # TM 사각형을 경위도로 바꾸면 약간 비틀리므로 세그먼트 반경에 10% 여유
    def __init__(self, coords, buffer_m=config.SEGMENT_BUFFER_M * 1.1):
        self.strm = SrtmDEM30(coords, buffer_m=buffer_m)

    def close(self):
        """DEM 닫기"""
        self.strm.close()

    def sample_elevations(self, lonlat_list):
        """(경도, 위도) 목록의 DEM 지반고 반환. DEM 밖이거나 빈 값이면 None."""
        return self.strm.sample_elevations(lonlat_list)

    def extract_by_segments(self, segments):
        """전체 세그먼트 처리"""
        results = []
        for idx, segment in enumerate(segments, start=1):
            mosaic, out_transform = self.extract_segment(segment)
            if mosaic is None:
                logging.warning(f"Segment {idx}: DEM 없음, 건너뜀")
                continue
            results.append((idx, mosaic, out_transform))
        return results

    def extract_segment(self, segment):
        """세그먼트별 DEM 추출

        반환되는 mosaic은 float32이며 빈 값(nodata)이 없습니다.
        SRTM 공백(void) 등으로 빈 칸이 있으면 주변 값으로 보간해 채웁니다.
        (기존: -32767 같은 빈 값이 그대로 지형 높이로 들어가 지형이 수 km 아래로 꺼짐)
        """
        minx, miny, maxx, maxy = segment
        bounds_4326 = convert_coordinates([(minx, miny), (maxx, maxy)], config.SRC_EPSG, config.DEM_EPSG)
        minx, miny = bounds_4326[0]
        maxx, maxy = bounds_4326[1]

        datasets = self.strm.selected_datasets
        if not datasets:
            return None, None
        # 요청 범위를 타일들의 공통 픽셀 격자에 맞춤. 격자와 어긋난 범위로 merge하면
        # 타일 경계(예: 경도 127°)에서 한 열이 통째로 빈 값으로 남는 문제가 있음.
        bounds = self._snap_to_grid((minx, miny, maxx, maxy), datasets[0].transform)
        mosaic, out_transform = merge(datasets, bounds=bounds)
        nodata = datasets[0].nodata
        return self._fill_nodata(mosaic, nodata), out_transform

    @staticmethod
    def _snap_to_grid(bounds, transform):
        """(minx, miny, maxx, maxy)를 래스터 픽셀 격자에 맞춰 바깥쪽으로 확장"""
        minx, miny, maxx, maxy = bounds
        x0, y0, rx, ry = transform.c, transform.f, transform.a, -transform.e
        return (x0 + math.floor((minx - x0) / rx) * rx,
                y0 - math.ceil((y0 - miny) / ry) * ry,
                x0 + math.ceil((maxx - x0) / rx) * rx,
                y0 - math.floor((y0 - maxy) / ry) * ry)

    @staticmethod
    def _fill_nodata(mosaic, nodata):
        """mosaic(밴드, 행, 열)의 빈 값을 주변 값으로 보간해 채운 float32 배열 반환"""
        filled = mosaic.astype(np.float32)
        for band in filled:
            invalid = ~np.isfinite(band)
            if nodata is not None:
                invalid |= band == nodata
            if not invalid.any():
                continue
            if invalid.all():
                raise ValueError("세그먼트 범위의 DEM이 모두 빈 값입니다. DEM 타일이 노선 범위를 덮는지 확인하세요.")
            ratio = invalid.mean() * 100
            logging.warning(f"DEM 빈 값 {int(invalid.sum())}칸({ratio:.1f}%)을 주변 값으로 보간했습니다.")
            band[:] = fillnodata(band, mask=(~invalid).astype(np.uint8),
                                 max_search_distance=float(max(band.shape)), smoothing_iterations=0)
        return filled
