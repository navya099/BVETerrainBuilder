import logging
import os

import config
from dem.dem_exporter import DEMExporter

class TerrainBuilder:
    """지형 빌더"""
    def __init__(self, dem_processor, seg_coords):
        self.dem_processor = dem_processor
        self.seg_coords = seg_coords

    def build(self, idx):
        """메쉬 빌드"""
        dem_mosaic, dem_out_transform = self.dem_processor.extract_segment(self.seg_coords)
        if dem_mosaic is None:
            raise ValueError(f"Segment {idx}: 해당 구간의 DEM 데이터를 찾을 수 없습니다.")
        tif_path = os.path.join(config.DEM_DIR, f'terrain_part_{idx}.tif')
        DEMExporter.export_as_geotiff(dem_mosaic, dem_out_transform, tif_path)
        logging.debug(f"Segment {idx} DEM 저장: {tif_path}")
        terrain_mesh = DEMExporter.export_as_mesh(dem_mosaic[0] + 100, dem_out_transform)

        return terrain_mesh