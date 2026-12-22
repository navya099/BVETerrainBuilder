import logging
import queue

# 1. 특정 모듈의 로그를 걸러내는 필터 클래스 추가
class ExcludeModuleFilter(logging.Filter):
    def __init__(self, exclude_names):
        super().__init__()
        # 거르고 싶은 모듈 이름들의 리스트 (예: ['raster', 'rasterio'])
        self.exclude_names = exclude_names

    def filter(self, record):
        # 로그를 발생시킨 모듈 이름(record.name)이 제외 목록에 포함되어 있는지 확인
        # raster로 시작하거나 rasterio 등으로 시작하는 모든 로그를 차단합니다.
        for name in self.exclude_names:
            if record.name.startswith(name):
                return False  # False를 반환하면 로그 창에 전달되지 않고 버려짐
        return True  # True는 정상 통과


class TkinterLogHandler(logging.Handler):
    def __init__(self, text_widget):
        super().__init__()
        self.text_widget = text_widget
        self.queue = queue.Queue()
        text_widget.tag_configure("warning", foreground="#b35c00")
        text_widget.tag_configure("error", foreground="#c00000")

        # 2. 여기에 필터 등록 ('raster'라는 이름으로 시작하는 모듈 제외)
        # 만약 라이브러리인 rasterio도 끄고 싶다면 ['raster', 'rasterio'] 형식으로 확장 가능합니다.
        self.addFilter(ExcludeModuleFilter(['raster', 'geopandas', 'gpd', 'fiona', 'fiona.env', 'pyogrio']))

        self._poll_log_queue()

    def emit(self, record):
        try:
            msg = self.format(record) + "\n"
            tag = "error" if record.levelno >= logging.ERROR else \
                "warning" if record.levelno >= logging.WARNING else ""
            self.queue.put((msg, tag))
        except Exception:
            self.handleError(record)

    def _poll_log_queue(self):
        try:
            if self.queue.empty():
                return
            at_end = self.text_widget.yview()[1] >= 0.999  # 위로 올려 읽는 중이면 따라 내려가지 않음
            self.text_widget.config(state="normal")
            try:
                while True:
                    self.text_widget.insert("end", *self.queue.get_nowait())
                    self.queue.task_done()
            except queue.Empty:
                pass
            self.text_widget.config(state="disabled")
            if at_end:
                self.text_widget.see("end")
        finally:
            self.text_widget.after(100, self._poll_log_queue)
