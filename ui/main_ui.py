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
        self.track_distance = 4.3
        self.slope_ratio = 1.5
        self.track_width = 8.0
        self.track_type = '단선'
        self.process_callback = process_callback
        self.root = tk.Tk()
        self.root.title("Railway Terrain Builder v2.0")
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

        ttk.Button(opt_frame, text='옵션', command=self.show_option).pack(side="left", padx=10)

        # ── 로그 창 ──
        self.log_text = tk.Text(self.root, height=10, state="disabled", background="#f0f0f0")
        self.log_text.pack(fill="both", expand=True, padx=10, pady=5)

        # ── 실행 버튼 ──
        self.btn_run = ttk.Button(self.root, text="엔진 가동 (Run Process)", command=self._start_thread)
        self.btn_run.pack(pady=10)

        ttk.Button(self.root, text='종료', command=self.root.destroy).pack()

    def show_option(self):
        """트랙 폭, 사면 기울기, 선로 종류(콤보박스) 및 중심간격을 설정하는 팝업 창"""
        option_win = tk.Toplevel(self.root)
        option_win.title("설정 옵션")
        option_win.geometry("320x350")  # 컴포넌트 추가에 따라 세로폭 살짝 확장
        option_win.resizable(False, False)
        option_win.grab_set()

        # 현재 클래스에 저장된 기존 설정값 로드
        current_width = getattr(self, 'track_width', 8.0)
        current_ratio = getattr(self, 'slope_ratio', 1.5)
        current_track_distance = getattr(self, 'track_distance', 4.3)
        current_track_type = getattr(self, 'track_type', '단선')

        # 1. 트랙 폭 입력창
        tk.Label(option_win, text="트랙 폭 (m):", font=("맑은 고딕", 9, "bold")).pack(pady=(15, 0))
        ent_width = ttk.Entry(option_win, width=20)
        ent_width.insert(0, str(current_width))
        ent_width.pack(pady=3)

        # 2. 사면 기울기 입력창
        tk.Label(option_win, text="사면 기울기 (1:n):", font=("맑은 고딕", 9, "bold")).pack(pady=(10, 0))
        ent_ratio = ttk.Entry(option_win, width=20)
        ent_ratio.insert(0, str(current_ratio))
        ent_ratio.pack(pady=3)

        # 3. 선로타입 콤보박스 선택창
        tk.Label(option_win, text="선로 타입 T:", font=("맑은 고딕", 9, "bold")).pack(pady=(10, 0))

        # ttk.Combobox 배치 (사용자가 임의 타이핑 못 하도록 state='readonly' 강제)
        combo_track_type = ttk.Combobox(option_win, values=['단선', '복선-하선', '복선-상선'], width=18, state='readonly')
        combo_track_type.set(current_track_type)
        combo_track_type.pack(pady=3)

        # 4. 선로중심간격 입력창
        tk.Label(option_win, text="선로중심간격 D (m):", font=("맑은 고딕", 9, "bold")).pack(pady=(10, 0))
        ent_track_distance = ttk.Entry(option_win, width=20)
        ent_track_distance.insert(0, str(current_track_distance))
        ent_track_distance.pack(pady=3)

        # 💡 [UI 인터랙션 가드] 단선일 때는 중심간격 입력창을 막고, 복선일 때만 풀어주는 함수
        def toggle_distance_entry(event=None):
            if combo_track_type.get() == "단선":
                ent_track_distance.config(state='disabled')
            else:
                ent_track_distance.config(state='normal')

        # 콤보박스 선택이 바뀔 때마다 위 토글 함수가 실행되도록 이벤트 바인딩
        combo_track_type.bind("<<ComboboxSelected>>", toggle_distance_entry)

        # 팝업창이 처음 켜질 때도 현재 상태에 맞춰 초기 상태 세팅 (단선이면 처음부터 disabled)
        toggle_distance_entry()

        # 5. 저장 및 캐시 갱신 로직
        def save_and_close():
            try:
                self.track_width = float(ent_width.get())
                self.slope_ratio = float(ent_ratio.get())
                self.track_type = combo_track_type.get()

                # 복선 계열일 때만 입력된 중심간격을 파싱, 단선이면 기존값 유지 혹은 0.0 처리
                if self.track_type != "단선":
                    self.track_distance = float(ent_track_distance.get())
                else:
                    self.track_distance = 0.0

                logging.info(
                    f"옵션 변경 완료: 폭 {self.track_width}m, 기울기 1:{self.slope_ratio}, "
                    f"종류: {self.track_type}, 중심간격: {self.track_distance}m"
                )
                option_win.destroy()

            except ValueError:
                messagebox.showerror("입력 오류", "숫자 형식을 정확하게 입력해주세요.")

        # 적용 버튼 배치
        ttk.Button(option_win, text="적용", command=save_and_close).pack(pady=18)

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
            inputdata = {
                'coord_path': self.paths["coord"].get(), #선형좌표파일
                'rail':self.paths["rail"].get(), #정거장 배선 파일
                'struct' : self.paths["struct"].get(), #구조물 파일
                'segs': segs, # 세그먼트 번호 리스트
                'is_visible': self.is_visible.get(), # pyvista 시각화 여부
                'track_width': self.track_width, #선로폭
                'slope_ratio': self.slope_ratio, #사면 기울기
                'track_type': self.track_type, # 선로 타입 구분(단선,복선-하선,복선-상선)
                'track_distance': self.track_distance # 선로중심간격
            }

            self.process_callback(inputdata)

            messagebox.showinfo("완료", "모든 작업이 성공적으로 끝났습니다.")
        except Exception as e:
            messagebox.showerror("오류", f"작업 중 에러 발생: {e}")
        finally:
            self.btn_run.config(state="normal")

    def run(self):
        self.root.mainloop()