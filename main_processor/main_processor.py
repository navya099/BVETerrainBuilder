import logging

import config
from alignment.calculoatr import AlignmentCalculator
from coord.coord_sampler import CoordinateProcessor
from out.bve_exporter import BVEExporter
from util.coordinate_utils import convert_coordinates
from dem.dem import DEMProcessor
from out.output_manger import OutputExporter
from segment.segment_manager import SegmentProcessor


class MainProcessor:
    def __init__(self, read_coords, structure_list, tracks, track_width, slope_ratio, track_type, track_distance):
        self.xyz_list = None  # 이후에 할당되는 속성
        self.xy_list = None  # 이후에 할당되는 속성
        self.dem_processor = None  # 이후에 할당되는 속성
        self.read_coords = read_coords
        self.structure_list = structure_list
        self.tracks = tracks
        self.coord_processor = CoordinateProcessor()
        self.track_width = track_width
        self.slope_ratio = slope_ratio
        self.track_type = track_type
        self.track_distance = track_distance

    def execute(self, selected_segments=None, is_visible=False):
        logging.debug("MainProcessor 실행 시작")
        if not self.read_coords:
            raise ValueError("좌표 파일에서 읽은 좌표가 없습니다.")

        # 출력 폴더 준비 (없으면 생성, 기존 텍스처 등은 유지)
        config.ensure_output_dirs()

        # 좌표 샘플링
        self.xy_list, self.xyz_list = self.coord_processor.sample(read_coords=self.read_coords)
        # 구간 리스트 생성
        segments = self.coord_processor.create_segments(self.xy_list, config.SEGMENT_BUFFER_M)
        logging.info(f"전체 세그먼트 수: {len(segments)}")

        if selected_segments:
            invalid = [s for s in selected_segments if not 1 <= s <= len(segments)]
            if invalid:
                logging.warning(f"존재하지 않는 세그먼트 번호 무시: {invalid} (유효 범위 1~{len(segments)})")

        # 선형 생성
        al_cal_pm = AlignmentCalculator()
        main_al = al_cal_pm.create_mainline(self.read_coords)
        self.tracks.insert(0, main_al)
        # 다른 트랙들 선형 생성
        al_cal_pm.calculate_otherline_coordinates(self.tracks)
        # option=1: raildata 내부에 저장된 가장 가까운 측점들이 리스트로 반환됩니다.
        stations = [main_al.get_station_by_coord(x, y, option=1) for x, y in self.xy_list]

        # DEM 클래스 호출
        self.dem_processor = DEMProcessor(convert_coordinates(self.xy_list, config.SRC_EPSG, config.DEM_EPSG))
        try:
            # 메인 파이프 실행
            for idx, seg in enumerate(segments, start=1):
                if selected_segments and idx not in selected_segments:
                    logging.debug(f"Segment {idx} 건너뜀 (선택 구간 아님)")
                    continue
                self._process_segment(idx, seg, is_visible)
        except Exception as e:
            logging.error('작업 도중 실패')
            logging.critical(e)
            raise
        finally:
            # 예외가 발생해도 DEM 파일 핸들은 반드시 닫음
            self.dem_processor.close()

        # 구간별 Shapefile 저장
        logging.info('Shapefile 저장중')
        OutputExporter.save_shapefile(segments)

        logging.info('QML 저장중')
        OutputExporter.save_qml(segments)

        logging.info('BVE 저장중')
        BVEExporter.save_index_file(segments)
        BVEExporter.save_track_file(segments, stations, self.track_type, self.track_distance)
        logging.info('전체 작업 완료')

    def _process_segment(self, idx, seg, is_visible=False):
        processor = SegmentProcessor(
            dem_processor=self.dem_processor,
            xyz_list=self.xyz_list,
            structure_list=self.structure_list,
            tracks=self.tracks,
            read_coords=self.read_coords,
            track_width=self.track_width,
            slope_ratio=self.slope_ratio,
            track_type=self.track_type,
            track_distance=self.track_distance
        )
        processor.process_segment(idx, seg, is_visible=is_visible)
