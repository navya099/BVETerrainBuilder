import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import logging

from alignment.calculoatr import AlignmentCalculator
from coord.coord_io import CoordinateLoader
from coord.coord_sampler import CoordinateProcessor
from log.tklogging import TkinterLogHandler


class MainGUI:
    def __init__(self, process_callback):
        self.process_callback = process_callback
        self.root = tk.Tk()
        self.root.title("Railway Terrain Builder v1.0")
        self.root.geometry("600x500")

        self.paths = {
            "coord": tk.StringVar(),
            "struct": tk.StringVar(),
            "rail": tk.StringVar()
        }
        # 파일 경로가 바뀌면 자동으로 km 정보를 업데이트하도록 추적(Trace) 등록
        self.paths["rail"].trace_add("write", lambda *args: self._update_km_info())

        self._setup_ui()
        self._setup_logging()  # 2. 로깅 연동 설정 함수 호출
    def _setup_ui(self):
        # ── 파일 선택 영역 ──
        frame = ttk.LabelFrame(self.root, text="파일 경로 설정", padding=10)
        frame.pack(fill="x", padx=10, pady=5)

        for i, (key, label) in enumerate([("coord", "좌표 파일"), ("struct", "구조물 파일"), ("rail", "선로 정보")]):
            ttk.Label(frame, text=label).grid(row=i, column=0, sticky="w")
            ttk.Entry(frame, textvariable=self.paths[key]).grid(row=i, column=1, sticky="ew", padx=5)
            ttk.Button(frame, text="찾기", command=lambda k=key: self._browse(k)).grid(row=i, column=2)

        frame.columnconfigure(1, weight=1)

        # ── 옵션 영역 ──
        opt_frame = ttk.LabelFrame(self.root, text="실행 옵션", padding=10)
        opt_frame.pack(fill="x", padx=10, pady=5)

        self.seg_input = tk.StringVar(value="16")  # 기본값
        ttk.Label(opt_frame, text="세그먼트 번호 (쉼표 구분):").pack(side="left")
        ttk.Entry(opt_frame, textvariable=self.seg_input, width=15).pack(side="left", padx=5)
        self.seg_input.trace_add("write", lambda *args: self._update_km_info())
        # ── 🌟 [추가] 예상 km 구간 표시 라벨 ──
        self.lbl_km_info = ttk.Label(self.root, text="선로 정보 파일을 선택하면 예상 km 구간이 표시됩니다.", font=("맑은 고딕", 10, "bold"),
                                     foreground="blue")
        self.lbl_km_info.pack(anchor="w", padx=15, pady=2)

        self.is_visible = tk.BooleanVar(value=True)
        ttk.Checkbutton(opt_frame, text="시각화(PyVista) 표시", variable=self.is_visible).pack(side="left", padx=10)

        # ── 로그 창 ──
        self.log_text = tk.Text(self.root, height=10, state="disabled", background="#f0f0f0")
        self.log_text.pack(fill="both", expand=True, padx=10, pady=5)

        # ── 실행 버튼 ──
        self.btn_run = ttk.Button(self.root, text="엔진 가동 (Run Process)", command=self._start_thread)
        self.btn_run.pack(pady=10)

    def _update_km_info(self):
        """🌟 사용자가 입력한 세그먼트 번호의 실제 정밀 m(Station) 범위를 계산해서 라벨에 표시"""
        coord_path = self.paths["coord"].get()
        seg_str = self.seg_input.get()

        # 필수 경로 및 입력값이 없거나 파일이 실제로 존재하지 않으면 리턴
        if not coord_path or not os.path.exists(coord_path) or not seg_str:
            return

        try:
            # 1. 입력된 세그먼트 번호들 파싱 (예: "16" -> [16])
            segs = [int(s.strip()) for s in seg_str.split(",") if s.strip().isdigit()]
            if not segs:
                self.lbl_km_info.config(text="올바른 세그먼트 번호를 입력해주세요.", foreground="red")
                return

            # 2. 백엔드 핵심 파이프라인 연산 구동
            # 💡 (참고) 파일이 매우 크다면 이 3줄을 파일 로드 시점에 딱 한 번만 캐싱해두면 훨씬 빨라집니다.
            read_coords = CoordinateLoader().load(coord_path)
            alignment = AlignmentCalculator().create_mainline(read_coords)
            track_rails = [(rail.station, rail.coord.x, rail.coord.y, rail.coord.z) for rail in alignment.raildata]

            xy_list, _ = CoordinateProcessor().sample(read_coords)
            segments = CoordinateProcessor().create_segments(xy_list, 1000)

            # 3. 각 세그먼트별로 순회하며 정확한 범위 문자열 리스트 구축
            km_ranges_list = []
            for seg_num in segs:
                # segments 리스트 범위 체크 (인덱스 안전장치)
                # 1번 세그먼트가 보통 리스트의 0번 인덱스일 수 있으므로 상황에 맞게 조정 (여기선 1-based 가정)
                seg_idx = seg_num - 1
                if seg_idx < 0 or seg_idx >= len(segments):
                    continue

                # 해당 세그먼트 좌표 필터링
                target_segment = segments[seg_idx]
                seg_coords = CoordinateProcessor.filter_coords_by_segment(track_rails, target_segment)

                if seg_coords and len(seg_coords) >= 2:
                    track_stations = [station for (station, x, y, z) in seg_coords]
                    seg_start_sta = track_stations[0]
                    seg_end_sta = track_stations[-1]

                    # 4. 가독성 좋게 미터(m) 단위를 km 포맷으로 변환 (예: 15200 -> 15.2k)
                    km_ranges_list.append(
                        f"Seg {seg_num} ({seg_start_sta / 1000.0:.3f}k ~ {seg_end_sta / 1000.0:.3f}k)")
                else:
                    km_ranges_list.append(f"Seg {seg_num} (데이터 없음)")

            if not km_ranges_list:
                self.lbl_km_info.config(text="해당 세그먼트의 선로 범위를 찾을 수 없습니다.", foreground="red")
                return

            # 5. 화면 라벨 최종 업데이트
            display_text = "▶ 선택 구간 위치: " + ", ".join(km_ranges_list)
            self.lbl_km_info.config(text=display_text, foreground="green")

        except Exception as e:
            # 어떤 에러인지 개발 시 확인할 수 있도록 로그에 슬쩍 기록
            logging.debug(f"km 예측 라벨 업데이트 중 오류: {e}")
            self.lbl_km_info.config(text="구간 연장 계산 중 오류 발생", foreground="red")

    def _setup_logging(self):
        # 3. 루트 로거(Root Logger)에 커스텀 핸들러 등록
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)  # 원하는 로그 레벨 설정

        # UI 핸들러 생성 및 포맷 설정
        ui_handler = TkinterLogHandler(self.log_text)
        formatter = logging.Formatter('[%(asctime)s] [%(levelname)s] %(message)s', '%H:%M:%S')
        ui_handler.setFormatter(formatter)

        logger.addHandler(ui_handler)

        # 6. 【핸들러 2】 실제 텍스트 파일 저장용 핸들러 등록 ★ (이 부분이 빠져있었음)
        # 'railway_builder.log' 대신 원하시는 파일 경로/이름을 적으시면 됩니다.
        file_handler = logging.FileHandler('c:/temp/bve_terrain_builder.log', encoding='utf-8')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    def _browse(self, key):
        path = filedialog.askopenfilename()
        if path: self.paths[key].set(path)

    def _start_thread(self):
        # GUI가 얼지 않도록 별도 쓰레드에서 실행
        thread = threading.Thread(target=self._execute_process, daemon=True)
        thread.start()
        self.btn_run.config(state="disabled")

    def _execute_process(self):
        try:
            # 입력값 정리
            segs = [int(s.strip()) for s in self.seg_input.get().split(",") if s.strip()]
            self.process_callback(
                self.paths["coord"].get(),
                self.paths["struct"].get(),
                self.paths["rail"].get(),
                segs,
                self.is_visible.get()
            )
            messagebox.showinfo("완료", "모든 작업이 성공적으로 끝났습니다.")
        except Exception as e:
            messagebox.showerror("오류", f"작업 중 에러 발생: {e}")
        finally:
            self.btn_run.config(state="normal")

    def run(self):
        self.root.mainloop()