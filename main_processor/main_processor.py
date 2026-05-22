import logging

from alignment.calculoatr import AlignmentCalculator
from coord.coord_sampler import CoordinateProcessor
from out.bve_exporter import BVEExporter
from util.coordinate_utils import convert_coordinates
from dem.dem import DEMProcessor
from folder_manger.foleder_manger import FolderManager
from out.output_manger import OutputExporter
from segment.segment_manager import SegmentProcessor


class MainProcessor:
    def __init__(self, read_coords, structure_list, tracks, track_width, slope_ratio, track_type, track_distance):
        self.xyz_list = None #이후에 할당되는 속성
        self.xy_list = None #이후에 할당되는 속성
        self.dem_processor = None #이후에 할당되는 속성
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
        # 전체 파이프라인 실행
        try:
            #기본 폴더 준비
            obj_path = 'C:/temp/OBJ/'
            dem_path = 'C:/temp/DEM/'
            shp_path = 'C:/temp/SHP/'

            #좌표 샘플링
            self.xy_list, self.xyz_list = self.coord_processor.sample(read_coords=self.read_coords)
            #구간 리스트 생성
            segments = self.coord_processor.create_segments(self.xy_list,1000)
            # DEM 클래스 호출
            self.dem_processor = DEMProcessor(convert_coordinates(self.xy_list, 5186, 4326))

            #선형 생성
            al_cal_pm = AlignmentCalculator()
            main_al = al_cal_pm.create_mainline(self.read_coords)
            self.tracks.insert(0, main_al)
            #다른 트랙들 선형 생성
            al_cal_pm.calculate_otherline_coordinates(self.tracks)
            # option=1 이므로 raildata 내부에 저장된 가장 가까운 25단위 측점(정수)들이 리스트로 반환됩니다.
            stations = [main_al.get_station_by_coord(x, y, option=1) for x, y in self.xy_list]
            #메인파이프실행
            for idx, seg in enumerate(segments, start=1):
                if selected_segments and idx not in selected_segments:
                    logging.info(f"Segment {idx} 건너뜀 (선택 구간 아님)")
                    continue
                self._process_segment(idx, seg, is_visible)
            #파이프 실행 후 외부 파일로 저장
            self.dem_processor.close()  # ✅ 프로그램 종료 직전에 닫기

            # 구간별 Shapefile 저장
            logging.info('Shapefile 저장중')
            OutputExporter.save_shapefile(segments)

            logging.info('QML 저장중')
            OutputExporter.save_qml(segments)

            logging.info('BVE 저장중')
            BVEExporter.save_index_file(segments)
            BVEExporter.save_track_file(segments, stations, self.track_type, self.track_distance)
            logging.info(f'전체 작업 완료')

        except Exception as e:
            logging.info(f'작업 도중 실패')
            logging.critical(e)
            raise e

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
