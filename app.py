import logging

import config
from alignment.rail_info_loader import RailInfoLoader
from coord.coord_io import CoordinateLoader
from file_manager.file_controller import FileController
from main_processor.main_processor import MainProcessor
from structure.structure_io import StructureLoader


class MainAPP:
    def __init__(self, is_cui=False, debug=False):
        self.is_cui = is_cui
        self.debug = debug
        # 역할 클래스 초기화
        self.coord_loader = CoordinateLoader()
        self.structure_loader = StructureLoader()
        self.file_loader = FileController()
        self.gui = None

    def setup_logging(self):
        """루트 로거 설정 (중복 등록 방지)

        GUI 핸들러는 MainGUI에서 별도로 등록합니다. 여기서는 파일/콘솔 핸들러만
        한 번 등록하며, 실행 버튼을 여러 번 눌러도 핸들러가 중복되지 않습니다.
        """
        config.ensure_output_dirs()
        root = logging.getLogger()
        root.setLevel(logging.DEBUG if self.debug else logging.INFO)

        formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        has_file = any(isinstance(h, logging.FileHandler) for h in root.handlers)
        has_stream = any(type(h) is logging.StreamHandler for h in root.handlers)

        if not has_file:
            file_handler = logging.FileHandler(config.LOG_FILE, encoding="utf-8", mode='w')
            file_handler.setFormatter(formatter)
            root.addHandler(file_handler)
        if not has_stream:
            stream_handler = logging.StreamHandler()
            stream_handler.setFormatter(formatter)
            root.addHandler(stream_handler)

    def run(self):
        self.setup_logging()
        # GUI 인스턴스 생성 및 실행 (tkinter는 GUI 실행 시에만 import)
        from ui.main_ui import MainGUI
        self.gui = MainGUI(self._process_callback)
        self.gui.run()

    def _process_callback(self, inputdata: dict):
        # GUI에서 넘겨받은 파라미터로 실제 프로세스 실행
        self._process(inputdata)

    def _process(self, inputdata: dict):
        self.setup_logging()  # GUI 없이 호출되는 경우 대비 (중복 등록되지 않음)
        try:
            # 입력 데이터 언팩
            coord_file = inputdata['coord_path']
            structurefilepath = inputdata['struct']
            rail_info_path = inputdata['rail']

            selected_segs = inputdata['segs']
            is_visible = inputdata['is_visible']

            read_coords = self.coord_loader.load(coord_file)
            placement = inputdata.get('placement')
            if structurefilepath:
                structure_list = self.structure_loader.load(structurefilepath)
            elif placement is not None and placement.mode == "auto":
                structure_list = {'bridge': [], 'tunnel': []}  # 자동 판별은 구조물표 없이 가능
            else:
                raise ValueError("구조물 파일이 없습니다 (자동 판별 모드에서만 생략 가능)")

            # rail_info_path가 있을 때만 파싱
            tracks = []
            if rail_info_path:
                content = self.file_loader.read_file(rail_info_path)
                # 파서는 Alignment 리스트를 반환하므로 extend로 평탄하게 추가해야 함
                # (기존 append는 [자선, [선로1, 선로2]] 형태의 중첩 리스트를 만들어 오류 발생)
                # BVEParser 산출물 rail_info.txt: 선로 좌표가 이미 계산되어 있음
                tracks.extend(RailInfoLoader().parse(content))

            # MainProcessor 인스턴스 생성 (설정값들을 명시적으로 전달)
            mp = MainProcessor(
                read_coords=read_coords,
                structure_list=structure_list,
                tracks=tracks,
                track_width=inputdata['track_width'],
                section=inputdata.get('section'),
                track_type=inputdata['track_type'],
                track_distance=inputdata['track_distance'],
                elevation_offset=inputdata.get('elevation_offset', config.DEFAULT_ELEVATION_OFFSET),
                bridge=inputdata.get('bridge'),
                portal=inputdata.get('portal'),
                placement=placement,
            )
            # GUI에서 선택한 세그먼트와 시각화 여부 적용
            mp.execute(selected_segments=selected_segs, is_visible=is_visible,
                       on_visualize=inputdata.get('on_visualize'))

        except Exception as e:
            logging.exception(f"프로세스 실행 중 치명적 오류: {e}")
            raise
