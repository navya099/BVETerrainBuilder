from mesh.uvmapper import MeshUVMapper


class MeshUVPipeline:
    """UV 매핑 파이프라인 - is_new_track 분기 및 UV 적용 캡슐화"""

    def __init__(self, is_new_track: bool):
        self.is_new_track = is_new_track

    def apply(self, terrain, slope_lefts, slope_rights, track_meshes):
        """
        지형 UV를 먼저 생성하고, 사면/트랙에 모드별로 UV 적용.
        반환: (terrain, slope_lefts, slope_rights, track_meshes)
        """
        terrain, terrain_bbox = MeshUVMapper(terrain).generate_planar_uv()

        if not self.is_new_track:
            # 기존 노선: 위성 텍스처 공유
            slope_lefts  = [MeshUVMapper(sl).generate_planar_uv(target_bbox=terrain_bbox)[0] for sl in slope_lefts]
            slope_rights = [MeshUVMapper(sr).generate_planar_uv(target_bbox=terrain_bbox)[0] for sr in slope_rights]
            track_meshes = [MeshUVMapper(tm).generate_planar_uv(target_bbox=terrain_bbox)[0] for tm in track_meshes]
        else:
            # 신규 노선: 타일링 UV
            slope_lefts  = [MeshUVMapper(sl).generate_tiling_uv(tile_size_meters=1) for sl in slope_lefts]
            slope_rights = [MeshUVMapper(sr).generate_tiling_uv(tile_size_meters=1) for sr in slope_rights]
            track_meshes = [MeshUVMapper(tm).generate_tiling_uv(tile_size_meters=1) for tm in track_meshes]

        return terrain, slope_lefts, slope_rights, track_meshes
