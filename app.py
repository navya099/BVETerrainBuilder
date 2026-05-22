
import logging
from tkinter.filedialog import askopenfilename

from alignment.parser import AlignmentParser
from coord.coord_io import CoordinateLoader
from file_manager.file_controller import FileController
from main_processor.main_processor import MainProcessor
from structure.structure_io import StructureLoader
from track.railloader import RailLoader
from ui.main_ui import MainGUI


class MainAPP:
    def __init__(self, is_cui=False, debug=False):
        self.is_cui = is_cui
        self.debug = debug
        # 역할 클래스 초기화
        self.coord_loader = CoordinateLoader()
        self.structure_loader = StructureLoader()
        self.rail_loader = AlignmentParser()
        self.file_loader = FileController()

    def setup_logging(self):
        level = logging.DEBUG if self.debug else logging.INFO
        logging.basicConfig(
            level=level,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            handlers=[
                logging.FileHandler(r"c:/temp/bve_terrain_builder.log", encoding="utf-8", mode='w'),
                logging.StreamHandler()
            ]
        )

    def run(self):
        # GUI 인스턴스 생성 및 실행
        self.gui = MainGUI(self._process_callback)
        self.gui.run()

    def _process_callback(self, inputdata: dict):
        # GUI에서 넘겨받은 파라미터로 실제 프로세스 실행
        self._process(inputdata)

    def _process(self, inputdata: dict):
        self.setup_logging()  # 로그 설정 적용
        try:
            #입력 데이터 언팩
            coord_file = inputdata['coord_path']
            structurefilepath = inputdata['struct']
            rail_info_path = inputdata['rail']

            selected_segs = inputdata['segs']
            is_visible = inputdata['is_visible']

            read_coords = self.coord_loader.load(coord_file)
            structure_list = self.structure_loader.load(structurefilepath)

            # rail_info_path가 있을 때만 파싱
            tracks = []
            if rail_info_path:
                content = self.file_loader.read_file(rail_info_path)
                tracks.append(self.rail_loader.process_lines_to_alginment_data(content))

            # 2. MainProcessor 인스턴스 생성 (설정값들을 명시적으로 전달)
            # 생성자(__init__)에서 연산에 필요한 하드웨어/기하학 옵션들을 미리 받아둡니다.
            mp = MainProcessor(
                read_coords=read_coords,
                structure_list=structure_list,
                tracks=tracks,
                track_width=inputdata['track_width'],
                slope_ratio=inputdata['slope_ratio'],
                track_type=inputdata['track_type'],
                track_distance=inputdata['track_distance']
            )
            # GUI에서 선택한 세그먼트와 시각화 여부 적용
            mp.execute(selected_segments=selected_segs, is_visible=is_visible)

        except Exception as e:
            logging.error(f"프로세스 실행 중 치명적 오류: {e}")
            raise e


