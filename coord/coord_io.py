import logging

from file_manager.file_controller import FileController


class CoordinateLoader:
    """좌표 로더

    지원 형식 (쉼표 구분, 한 줄에 한 점):
        x, y, z
        sta, x, y, z
        BVEParser bve_alignment.txt: 측점,X,Y,Z,Bearing,Radius,Cant,Pitch,height (앞 4열 사용)
    빈 줄, 주석(#, ;), 헤더 등 숫자로 해석할 수 없는 줄은 건너뜁니다.
    """
    def load(self, coord_file):
        logging.debug("좌표 파일 읽기")
        return self.read_coordinates(coord_file)

    @staticmethod
    def read_start_bearing(file_path):
        """bve_alignment.txt 첫 점의 진행 방위(라디안, 수학 각도). 다른 형식이면 None"""
        for line in FileController().read_file(file_path):
            parts = [p.strip() for p in line.strip().split(',')]
            if len(parts) != 9:
                continue
            try:
                return float(parts[4])
            except ValueError:
                continue  # 헤더
        return None

    def read_coordinates(self, file_path):
        # UTF-8 / CP949(EUC-KR) 자동 대응
        lines = FileController().read_file(file_path)
        coordinates = []
        skipped = 0
        first_data_line = True
        for line_no, line in enumerate(lines, start=1):
            line = line.strip()
            if not line or line.startswith(('#', ';')):
                continue
            is_first, first_data_line = first_data_line, False
            parts = [p.strip() for p in line.split(',')]
            if len(parts) == 9:
                parts = parts[:4]  # bve_alignment.txt: 측점, X, Y, Z 만 사용
            if len(parts) not in (3, 4):
                skipped += 1
                continue
            try:
                values = tuple(float(p) for p in parts)
            except ValueError:
                if is_first:
                    continue  # 헤더 행 (예: bve_alignment.txt 의 "측점,X,Y,Z,...")
                skipped += 1
                logging.debug(f"좌표 파일 {line_no}행 숫자 변환 실패 → 건너뜀: {line}")
                continue
            coordinates.append(values)

        if skipped:
            logging.warning(f"좌표 파일에서 해석할 수 없는 {skipped}개 행을 건너뛰었습니다.")
        if coordinates and len({len(c) for c in coordinates}) > 1:
            logging.warning("좌표 파일에 3열/4열 형식이 섞여 있습니다. 측점 계산이 부정확할 수 있습니다.")
        logging.info(f"좌표 {len(coordinates)}개 로드 완료")
        return coordinates
