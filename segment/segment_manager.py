import logging

from coord.coord_sampler import CoordinateProcessor
from mesh.transform_pipeline import MeshTransformPipeline
from mesh.uv_pipeline import MeshUVPipeline
from out.segment_exporter import SegmentExporter
from plot.plot import MeshPlotter
from slope.slope_manager import SlopeManager
from terrain.terrain_assembler import TerrainAssembler
from terrain.terrain_builder import TerrainBuilder
from track.processor import TrackProcessor
from util.util import get_earthwork_sections


class SegmentProcessor:
    def __init__(self, dem_processor, xyz_list, structure_list, tracks, read_coords,
                 track_width, slope_ratio, track_type, track_distance):
        self.dem_processor  = dem_processor
        self.xyz_list       = xyz_list
        self.structure_list = structure_list
        self.tracks         = tracks
        self.read_coords    = read_coords
        self.track_width    = track_width
        self.slope_ratio    = slope_ratio
        self.track_type     = track_type
        self.track_distance = track_distance

    # ── 오케스트레이터 (10~15줄) ─────────────────────────────────
    def process_segment(self, idx, seg, is_visible=False, is_new_track=True):
        """세그먼트 처리: 지형 생성 → 사면 → UV → 변환 → 저장 → 시각화"""

        terrain, slope_lefts, slope_rights, track_meshes, track_names = self._build_meshes(idx, seg)

        terrain, slope_lefts, slope_rights, track_meshes = (
            MeshUVPipeline(is_new_track).apply(terrain, slope_lefts, slope_rights, track_meshes)
        )

        terrain, slope_lefts, slope_rights, track_meshes = (
            MeshTransformPipeline(self.xyz_list, self.read_coords)
            .apply(idx, terrain, slope_lefts, slope_rights, track_meshes)
        )

        SegmentExporter().export(idx, terrain, slope_lefts, slope_rights, track_meshes, track_names)
        logging.info(f"Segment {idx} 저장 완료")

        if is_visible:
            save_items = SegmentExporter()._build_save_items(
                terrain, slope_lefts, slope_rights, track_meshes, track_names)
            MeshPlotter.plot_multiple_meshes(save_items)

        logging.info(f"Segment {idx} 모든 작업 완료!")

    # ── 지형/사면 빌드 ────────────────────────────────────────────
    def _build_meshes(self, idx, seg):
        """지형 1회 생성 + 전체 트랙 사면 누적 → (terrain, slope_lefts, slope_rights, track_meshes, track_names)"""
        terrain_mesh  = TerrainBuilder(self.dem_processor, seg).build(idx)
        slope_manager = SlopeManager(self.dem_processor, terrain_mesh)

        all_slope_lefts, all_slope_rights, track_meshes, track_names = [], [], [], []

        for alignment in (self.tracks or []):
            track_name  = alignment.name
            track_rails = [(r.station, r.coord.x, r.coord.y, r.coord.z) for r in alignment.raildata]
            seg_coords  = CoordinateProcessor.filter_coords_by_segment(track_rails, seg)
            track_names.append(track_name)

            if len(seg_coords) < 2:
                continue

            coords   = [(x, y, z) for (_, x, y, z) in seg_coords]
            stations = [sta        for (sta, _, _, _) in seg_coords]
            logging.info(f"트랙 [{track_name}] 작업 시작")

            track_mesh, slope_lefts, slope_rights = self._build_slopes_for_track(
                idx, track_name, stations, coords, slope_manager)

            if track_mesh:
                track_meshes.append(track_mesh)
            all_slope_lefts.extend(slope_lefts)
            all_slope_rights.extend(slope_rights)

        if not all_slope_lefts:
            logging.warning(f"Segment {idx}: 사면 없음 → 클리핑 없이 진행")
            return terrain_mesh, [], [], track_meshes, track_names

        terrain, fixed_lefts, fixed_rights = TerrainAssembler(
            self.dem_processor, slope_manager
        ).build(idx, all_slope_lefts, all_slope_rights, terrain_mesh)

        return terrain, fixed_lefts, fixed_rights, track_meshes, track_names

    def _build_slopes_for_track(self, idx, label, stations, seg_coords, slope_manager):
        """단일 트랙의 토공 구간별 사면 생성. 반환: (track_mesh, slope_lefts, slope_rights)"""
        logging.info(f"Segment {idx} [{label}] 사면 생성 시작")

        track_manager = TrackProcessor(seg_coords, track_width=self.track_width)
        track_mesh, track_edges = track_manager.build_track()
        earth_list = get_earthwork_sections(seg_coords, stations, self.structure_list)

        slope_lefts, slope_rights = [], []
        for corridor_idx, corridor in enumerate(earth_list, start=1):
            earth_left  = [track_edges[0][i] for i in corridor["indices"]]
            earth_right = [track_edges[1][i] for i in corridor["indices"]]
            if len(earth_left) < 4 or len(earth_right) < 4:
                logging.warning(f"Segment {idx} Corridor {corridor_idx}: 좌표 부족 → 스킵")
                continue
            sl, sr = slope_manager.build_slopes(
                (earth_left, earth_right), slope_ratio=self.slope_ratio)
            slope_lefts.append(sl)
            slope_rights.append(sr)

        return track_mesh, slope_lefts, slope_rights