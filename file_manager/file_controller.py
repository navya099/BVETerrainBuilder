import logging


class FileController:
    ENCODINGS = ('utf-8-sig', 'cp949')  # cp949는 euc-kr의 상위 호환

    def __init__(self):
        self.filepath: str = ''

    # 파일 읽기 함수
    def read_file(self, filepath):
        self.filepath = filepath
        for encoding in self.ENCODINGS:
            try:
                with open(self.filepath, 'r', encoding=encoding) as file:
                    return file.readlines()
            except UnicodeDecodeError:
                logging.debug(f"{filepath}: {encoding} 디코딩 실패, 다른 인코딩 시도")
        raise UnicodeDecodeError(
            'unknown', b'', 0, 1, f"지원하지 않는 파일 인코딩입니다: {filepath}")
