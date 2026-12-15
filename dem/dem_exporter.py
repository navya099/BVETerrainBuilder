import meshio
import numpy as np
import rasterio
from rasterio.crs import CRS
from util.coordinate_utils import convert_coordinates

class DEMExporter:
    """DEM 출력 모듈"""
    @staticmethod
    def export_as_geotiff(mosaic, out_transform, filename):
        # mosaic은 (bands, rows, cols) 형태
        band = mosaic[0]
        rows, cols = band.shape


        with rasterio.open(
                filename,
                'w',
                driver='GTiff',
                height=rows,
                width=cols,
                count=1,
                dtype=band.dtype,
                crs=CRS.from_epsg(4326),  # 좌표계 WGS84 (EPSG:4326)
                transform=out_transform,
        ) as dst:
            dst.write(band, 1)

    @staticmethod
    def export_as_mesh(band, transform):
        rows, cols = band.shape
        jj, ii = np.meshgrid(np.arange(cols), np.arange(rows))
        lon, lat = rasterio.transform.xy(transform, ii, jj, offset='center')
        lon = np.array(lon).flatten()
        lat = np.array(lat).flatten()
        coords = list(zip(lon, lat))
        xy = np.array(convert_coordinates(coords, 4326, 5186))
        z = band.flatten()
        vertices = np.column_stack((xy[:, 0], xy[:, 1], z))
        faces = DEMExporter.grid_faces(rows, cols)
        mesh = meshio.Mesh(points=vertices, cells=[("triangle", faces)])
        return mesh

    @staticmethod
    def grid_faces(rows, cols):
        """격자(rows x cols) 정점에 대한 삼각형 인덱스를 numpy로 한 번에 생성합니다.

        셀마다 [v1, v2, v3], [v2, v4, v3] 순서로 기존 이중 for문과 동일한 결과를 반환합니다.
        """
        if rows < 2 or cols < 2:
            return np.empty((0, 3), dtype=np.int64)
        i, j = np.meshgrid(np.arange(rows - 1), np.arange(cols - 1), indexing='ij')
        v1 = (i * cols + j).ravel()
        v2 = v1 + 1
        v3 = v1 + cols
        v4 = v3 + 1
        tri_a = np.column_stack((v1, v2, v3))
        tri_b = np.column_stack((v2, v4, v3))
        # 셀 순서대로 [tri_a, tri_b]가 번갈아 나오도록 교차 배치
        return np.stack((tri_a, tri_b), axis=1).reshape(-1, 3)
