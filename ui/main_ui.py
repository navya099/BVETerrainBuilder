import os
import subprocess
import sys
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import queue
import logging

from alignment.calculoatr import AlignmentCalculator
from alignment.track_input import GeoReference, detect_yard_ranges, format_ranges, parse_exclude, parse_ranges
from coord.coord_io import CoordinateLoader
from coord.coord_sampler import CoordinateProcessor
from corridor.cross_section import CrossSectionSpec
from structure.bridge import BridgeSpec
from structure.building import BuildingSpec
from structure.placement import MODES as PLACEMENT_MODES, PlacementSpec
from structure.portal import PortalSpec
from structure.utype import UTypeSpec
import config
from file_manager.file_controller import FileController
from log.tklogging import TkinterLogHandler
from ui import settings


class MainGUI:
    TITLE = "Railway Terrain Builder v2.0"
    KM_HINT = "좌표 파일을 선택하면 예상 km 구간이 표시됩니다."
    # 설정 파일에 저장하는 옵션 (MainGUI 속성 이름 = settings 항목 이름)
    _OPTION_KEYS = ("track_width", "track_type", "track_distance", "elevation_offset", "section", "bridge",
                    "portal", "utype", "placement", "georef", "building")

    def __init__(self, process_callback):
        # 옵션 기본값: track_*, elevation_offset, section(토공 표준횡단·측구), bridge, portal(갱문·라이닝),
        # utype(U형·개착 박스), placement(구조물 위치 판별), georef(로컬 좌표 기준점, None = 이미 EPSG:5186),
        # building(OSM 건물)
        initial = settings.defaults()
        for key in self._OPTION_KEYS:
            setattr(self, key, initial[key])
        self.settings_path = ""  # 지금 열려 있는 노선 설정 파일 ([저장] 대상)
        self.process_callback = process_callback
        self.root = tk.Tk()
        self.root.title(self.TITLE)

        self.paths = {
            "coord": tk.StringVar(),
            "struct": tk.StringVar(),
            "rail": tk.StringVar()
        }
        # 좌표 파일 경로가 바뀌면 자동으로 km 정보를 업데이트하도록 추적(Trace) 등록
        # (km 계산은 좌표 파일만 사용하므로 coord 경로를 추적해야 함. 기존: rail 경로 추적)
        self.paths["coord"].trace_add("write", lambda *args: self._update_km_info())
        # 좌표 파일 파싱 결과 캐시: (경로, 수정시각) -> (track_rails, segments)
        self._km_cache_key = None
        self._km_cache = None

        self._setup_ui()
        self._setup_logging()  # 2. 로깅 연동 설정 함수 호출
        self._restore_last_settings()

    def _setup_ui(self):
        # 아래 막대(상태·버튼)를 먼저 배치해 창이 작아져도 실행 버튼이 잘리지 않고 로그만 줄어들게 함
        self._setup_action_bar()
        self._setup_menu()

        # ── 파일 선택 영역 ──
        frame = ttk.LabelFrame(self.root, text="파일 경로 설정", padding=10)
        frame.pack(fill="x", padx=10, pady=(8, 4))

        self.path_entries = {}
        for i, (key, label) in enumerate([("coord", "좌표 파일 (bve_alignment)"), ("struct", "구조물 파일"),
                                          ("rail", "선로 정보 (rail_info)")]):
            ttk.Label(frame, text=label).grid(row=i, column=0, sticky="w")
            entry = ttk.Entry(frame, textvariable=self.paths[key])
            self.path_entries[key] = entry
            entry.grid(row=i, column=1, sticky="ew", padx=5, pady=2)
            ttk.Button(frame, text="찾기", command=lambda k=key: self._browse(k)).grid(row=i, column=2)

        # 사면·터널 객체를 싣는 운반용 레일 등 노반을 만들지 않을 선로
        self.exclude_rails = tk.StringVar()
        ttk.Label(frame, text="제외 선로 번호").grid(row=3, column=0, sticky="w")
        ttk.Entry(frame, textvariable=self.exclude_rails).grid(row=3, column=1, sticky="ew", padx=5, pady=2)
        ttk.Label(frame, text="예: 110,200,201", foreground="gray").grid(row=3, column=2, sticky="w")

        # 정거장 구내: 승강장이 끼어 선로 간격이 벌어져도 같은 높이 선로는 노반 하나로 (비우면 끔)
        self.yard_ranges = tk.StringVar()
        ttk.Label(frame, text="구내 노반 묶음 측점").grid(row=4, column=0, sticky="w")
        ttk.Entry(frame, textvariable=self.yard_ranges).grid(row=4, column=1, sticky="ew", padx=5, pady=2)
        ttk.Button(frame, text="자동", command=self._auto_yard_ranges).grid(row=4, column=2)
        ttk.Label(frame, text="예: 0-1500, 23000-23800 (비우면 끔, '자동' = rail_info에서 찾기)",
                  foreground="gray").grid(row=5, column=1, columnspan=2, sticky="w", padx=5)

        frame.columnconfigure(1, weight=1)

        # ── 옵션 영역 ──
        opt_frame = ttk.LabelFrame(self.root, text="실행 옵션", padding=10)
        opt_frame.pack(fill="x", padx=10, pady=4)

        self.seg_input = tk.StringVar(value="16")  # 기본값
        ttk.Label(opt_frame, text="세그먼트 번호").grid(row=0, column=0, sticky="w")
        ttk.Entry(opt_frame, textvariable=self.seg_input, width=18).grid(row=0, column=1, sticky="w", padx=5)
        ttk.Label(opt_frame, text="쉼표 구분, 비우면 전체", foreground="gray").grid(row=0, column=2, sticky="w")
        self.seg_input.trace_add("write", lambda *args: self._update_km_info())
        self.is_visible = tk.BooleanVar(value=True)
        ttk.Checkbutton(opt_frame, text="3D 보기 (PyVista)", variable=self.is_visible).grid(
            row=0, column=3, sticky="e", padx=(10, 0))
        opt_frame.columnconfigure(2, weight=1)

        # 예상 km 구간 (세그먼트가 많으면 줄바꿈)
        self.lbl_km_info = ttk.Label(opt_frame, text=self.KM_HINT,
                                     foreground="blue")
        self.lbl_km_info.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(6, 4))

        # 옵션 창을 열지 않아도 보이는 현재 설정 요약
        self.lbl_options = ttk.Label(opt_frame, foreground="gray")
        self.lbl_options.grid(row=2, column=0, columnspan=3, sticky="ew")
        ttk.Button(opt_frame, text="상세 옵션...", command=self.show_option).grid(row=2, column=3, sticky="ne")
        self._update_option_summary()

        def wrap(event):
            self.lbl_km_info.config(wraplength=max(event.width - 24, 200))
            self.lbl_options.config(wraplength=max(event.width - 150, 200))
        opt_frame.bind("<Configure>", wrap)

        # ── 로그 창 ──
        log_frame = ttk.LabelFrame(self.root, text="로그", padding=(6, 2, 6, 6))
        log_frame.pack(fill="both", expand=True, padx=10, pady=4)
        self.log_text = tk.Text(log_frame, height=10, width=80, state="disabled", background="#f7f7f7",
                                relief="flat", wrap="word")
        scroll = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        self.log_text.config(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.log_text.pack(side="left", fill="both", expand=True)

        # 처음 크기 = 내용에 맞춤, 그보다 로그 몇 줄만큼만 더 줄일 수 있음
        self.root.update_idletasks()
        width, height = self.root.winfo_reqwidth(), self.root.winfo_reqheight()
        self.root.geometry(f"{width}x{height}")
        self.root.minsize(width, height - 100)

    def _setup_menu(self):
        menubar = tk.Menu(self.root)
        self.settings_menu = tk.Menu(menubar, tearoff=False)
        for label, key, command in (("불러오기...", "O", self._load_settings), ("저장", "S", self._save_settings),
                                    ("다른 이름으로 저장...", None, self._save_settings_as)):
            self.settings_menu.add_command(label=label, command=command, accelerator=f"Ctrl+{key}" if key else "")
            if key:
                self.root.bind(f"<Control-{key.lower()}>", lambda _e, c=command: c())
        self.settings_menu.add_separator()
        self.settings_menu.add_command(label="기본값으로 되돌리기", command=self._reset_settings)
        menubar.add_cascade(label="설정", menu=self.settings_menu)
        self.root.config(menu=menubar)

    # ── 설정 저장·불러오기 (ui/settings.py) ──
    _SETTINGS_TYPES = [("노선 설정", "*.json"), ("모든 파일", "*.*")]

    def _settings_state(self):
        return {**{k: v.get().strip() for k, v in self.paths.items()},
                "exclude_rails": self.exclude_rails.get(), "yard_ranges": self.yard_ranges.get(),
                "segments": self.seg_input.get(), "is_visible": self.is_visible.get(),
                **{k: getattr(self, k) for k in self._OPTION_KEYS}}

    def _apply_settings(self, state, path=""):
        """검증된 설정(settings.load / defaults)을 화면과 옵션에 반영"""
        for key in self._OPTION_KEYS:
            setattr(self, key, state[key])
        self.exclude_rails.set(state["exclude_rails"])
        self.yard_ranges.set(state["yard_ranges"])
        self.is_visible.set(state["is_visible"])
        self.seg_input.set(state["segments"])
        for key, var in self.paths.items():
            var.set(state[key])
            self.path_entries[key].xview_moveto(1)
        # 좌표 파일이 없으면 이전 노선의 km 구간이 남지 않게
        if not os.path.isfile(state["coord"]) or not state["segments"]:
            self.lbl_km_info.config(text=self.KM_HINT, foreground="blue")
        self._update_option_summary()
        self._set_settings_path(path)
        missing = settings.missing_files(state)
        for name, p in missing:
            logging.warning(f"설정에 있는 {name}이(가) 없습니다: {p}")
        return missing

    def _set_settings_path(self, path):
        self.settings_path = path
        self.root.title(f"{self.TITLE} - {os.path.basename(path)}" if path else self.TITLE)

    def _load_settings(self):
        path = filedialog.askopenfilename(filetypes=self._SETTINGS_TYPES)
        if not path:
            return
        try:
            state, _ = settings.load(path)
        except ValueError as e:
            messagebox.showerror("설정 불러오기", str(e))
            return
        missing = self._apply_settings(state, path)
        logging.info(f"설정 불러옴: {path}")
        self._save_last_settings()
        if missing:
            messagebox.showwarning("설정 불러오기", "설정은 불러왔지만 다음 파일이 없습니다. 다시 선택해주세요.\n\n"
                                   + "\n".join(f"{name}: {p}" for name, p in missing))

    def _save_settings(self):
        if self.settings_path:
            self._write_settings(self.settings_path)
        else:
            self._save_settings_as()

    def _save_settings_as(self):
        folder = os.path.dirname(self.settings_path or self.paths["coord"].get())
        path = filedialog.asksaveasfilename(
            filetypes=self._SETTINGS_TYPES, defaultextension=".json", initialdir=folder or None,
            initialfile=os.path.basename(self.settings_path) or "노선설정.json")
        if path:
            self._write_settings(path)

    def _write_settings(self, path):
        try:
            settings.save(path, self._settings_state())
        except OSError as e:
            messagebox.showerror("설정 저장", f"저장할 수 없습니다: {e}")
            return
        self._set_settings_path(path)
        logging.info(f"설정 저장: {path}")

    def _reset_settings(self):
        if messagebox.askyesno("기본값으로 되돌리기", "입력한 파일 경로와 모든 옵션을 기본값으로 되돌릴까요?\n"
                                                "(저장된 노선 설정 파일은 바뀌지 않습니다)"):
            self._apply_settings(settings.defaults())

    def _save_last_settings(self):
        """마지막 상태 자동 저장 (다음 실행 때 복원). 실패해도 작업에는 영향 없음"""
        try:
            settings.save(config.SETTINGS_FILE, self._settings_state(), relative=False,
                          extra={"settings_path": self.settings_path})
        except OSError as e:
            logging.warning(f"마지막 설정 자동 저장 실패: {e}")

    def _restore_last_settings(self):
        if not os.path.isfile(config.SETTINGS_FILE):
            return
        try:
            state, data = settings.load(config.SETTINGS_FILE)
        except ValueError as e:
            logging.warning(f"마지막 설정을 복원하지 못해 기본값으로 시작합니다: {e}")
            return
        path = data.get("settings_path")
        self._apply_settings(state, path if isinstance(path, str) and os.path.isfile(path) else "")
        logging.info("마지막 설정을 복원했습니다. (기본값: 메뉴 설정 > 기본값으로 되돌리기)")

    def _setup_action_bar(self):
        """아래 막대: 진행률·상태, 로그 지우기 / 출력 폴더 / 종료 / 실행"""
        bar = ttk.Frame(self.root, padding=(10, 4, 10, 10))
        bar.pack(side="bottom", fill="x")
        self.lbl_status = ttk.Label(bar, text="대기 중")
        self.lbl_status.pack(anchor="w")
        self.progress = ttk.Progressbar(bar, mode="determinate", maximum=1)
        self.progress.pack(fill="x", pady=(2, 8))
        ttk.Button(bar, text="로그 지우기", command=self._clear_log).pack(side="left")
        ttk.Button(bar, text="출력 폴더 열기", command=self._open_output_dir).pack(side="left", padx=5)
        self.btn_run = ttk.Button(bar, text="▶ 실행", command=self._start_thread, width=14)
        self.btn_run.pack(side="right")
        ttk.Button(bar, text="종료", command=self._quit).pack(side="right", padx=5)
        self.root.protocol("WM_DELETE_WINDOW", self._quit)
        self._running = False

    def _update_option_summary(self):
        track = self.track_type if self.track_type == "단선" else f"{self.track_type} D={self.track_distance:g} m"
        bridge = BridgeSpec.KINDS[self.bridge.kind] if self.bridge.enabled else "없음"
        tunnel = PortalSpec.KINDS.get(self.portal.kind, self.portal.kind) if self.portal.enabled else "없음"
        self.lbl_options.config(text=(
            f"{track} · 트랙 폭 {self.track_width:g} m · 표고 보정 {self.elevation_offset:+g} m · "
            f"좌표 변환 {'사용' if self.georef else '안 함'}\n"
            f"교량: {bridge} · 터널: {tunnel} · 구조물 위치: {PLACEMENT_MODES[self.placement.mode]} · "
            f"건물: {'생성' if self.building.enabled else '없음'}"))

    def _clear_log(self):
        self.log_text.config(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.config(state="disabled")

    @staticmethod
    def _open_output_dir():
        path = os.path.abspath(config.OUTPUT_ROOT)
        try:
            os.makedirs(path, exist_ok=True)
            if sys.platform == "win32":
                os.startfile(path)
            else:
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", path])
        except OSError as e:
            messagebox.showerror("오류", f"출력 폴더를 열 수 없습니다: {path}\n{e}")

    def _quit(self):
        if self._running and not messagebox.askyesno("종료", "작업이 진행 중입니다. 중단하고 종료할까요?"):
            return
        self._save_last_settings()
        self.root.destroy()

    def _set_status(self, text, color="black"):
        self.lbl_status.config(text=text, foreground=color)

    def _show_progress(self, done, total, idx):
        """세그먼트 진행 상황 (idx = 지금 처리할 세그먼트, None = 세그먼트 처리 끝)"""
        self.progress.stop()
        self.progress.config(mode="determinate", maximum=max(total, 1), value=done)
        if idx is None:
            self._set_status("마무리 저장 중...")
        else:
            self._set_status(f"세그먼트 {idx} 처리 중 ({done + 1}/{total})")

    # 측구 입력 칸: (CrossSectionSpec 필드, 라벨)
    _DITCH_FIELDS = [
        ("ditch_offset", "노반 끝–측구 거리 (m)"),
        ("ditch_offset_slope", "  그 사이 기울기 (%)"),
        ("ditch_inner_wall", "안쪽(선로 쪽) 벽 두께 (m)"),
        ("ditch_width", "수로 폭 (m)"),
        ("ditch_outer_wall", "바깥(사면 쪽) 벽 두께 (m)"),
        ("ditch_depth", "수로 깊이 H3 (m)"),
        ("ditch_outer_rise", "바깥 벽 추가 높이 H1-H2 (m)"),
        ("ditch_berm_width", "측구–사면 시작점 거리 (m)"),
        ("ditch_berm_slope", "  그 사이 기울기 (%, 측구 쪽 -)"),
    ]
    _SECTION_FIELDS = [
        ("cut_ratio", "절토 사면 기울기 (1:n)"),
        ("fill_ratio", "성토 사면 기울기 (1:n)"),
        ("bench_width", "소단 폭 (m, 0=없음)"),
        ("bench_height", "소단 설치 높이 (m)"),
    ]

    def show_option(self):
        """선로(트랙 폭, 선로 타입, 중심간격, 표고 보정, 노반 기울기), 토공 표준횡단, 측구, 교량 설정 팝업 창"""
        option_win = tk.Toplevel(self.root)
        option_win.title("설정 옵션")
        option_win.resizable(False, False)
        option_win.grab_set()
        option_win.entries = {}  # 이름 → 입력 위젯 (테스트/외부 접근용)

        sec = self.section
        # 탭: 선로설정 · 좌표기준점 · 토공 · 측구 · 교량 · 터널 · 건물 (해상도가 낮아도 잘리지 않게 한 탭씩)
        notebook = ttk.Notebook(option_win)
        notebook.grid(row=0, column=0, sticky="nsew", padx=8, pady=(8, 0))
        option_win.notebook = notebook

        def tab(title):
            page = ttk.Frame(notebook, padding=8)
            notebook.add(page, text=title)
            return page

        def column(page, col):
            f = ttk.Frame(page)
            f.grid(row=0, column=col, sticky="n", padx=(0 if col == 0 else 8, 0))
            return f

        track_page, geo_page, section_page = tab("선로설정"), tab("좌표기준점"), tab("토공")
        ditch_page, bridge_page, tunnel_page = tab("측구"), tab("교량"), tab("터널")
        building_page = tab("건물")
        track_frame = ttk.LabelFrame(track_page, text="선로", padding=8)
        track_frame.pack(fill="x")
        geo_frame = ttk.LabelFrame(geo_page, text="좌표 기준점 (로컬 좌표 노선)", padding=8)
        geo_frame.pack(fill="x")
        section_frame = ttk.LabelFrame(column(section_page, 0), text="토공 표준횡단", padding=8)
        section_frame.pack(fill="x")
        placement_frame = ttk.LabelFrame(column(section_page, 1), text="구조물 위치 (교량·터널 시/종점)", padding=8)
        placement_frame.pack(fill="x")
        ditch_frame = ttk.LabelFrame(ditch_page, text="측구 (절토 구간, 표준횡단도 상세 \"A\")", padding=8)
        ditch_frame.pack(fill="x")
        bridge_left, bridge_right = column(bridge_page, 0), column(bridge_page, 1)
        bridge_frame = ttk.LabelFrame(bridge_left, text="교량 (OpenBVE 교량 CSV 객체)", padding=8)
        bridge_frame.pack(fill="x")
        form_frame = ttk.LabelFrame(bridge_right, text="상부형식 (STBOX·아치)", padding=8)
        form_frame.pack(fill="x")
        rahmen_frame = ttk.LabelFrame(bridge_right, text="라멘 정거장 (구조물표 `라멘` 시트)", padding=8)
        rahmen_frame.pack(fill="x", pady=(8, 0))
        portal_frame = ttk.LabelFrame(column(tunnel_page, 0), text="터널 갱문·라이닝", padding=8)
        portal_frame.pack(fill="x")
        utype_frame = ttk.LabelFrame(column(tunnel_page, 1), text="U형·개착 박스", padding=8)
        utype_frame.pack(fill="x")

        building_frame = ttk.LabelFrame(building_page, text="건물 (OpenStreetMap)", padding=8)
        building_frame.pack(fill="x")

        def add_entry(frame, key, label, value):
            row = len(frame.grid_slaves(column=0))
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", pady=2)
            entry = ttk.Entry(frame, width=8)
            entry.insert(0, str(value))
            entry.grid(row=row, column=1, sticky="e", padx=(8, 0), pady=2)
            option_win.entries[key] = entry
            return entry

        # ── 선로 ──
        add_entry(track_frame, "track_width", "트랙 폭 (m)", self.track_width)
        ttk.Label(track_frame, text="선로 타입").grid(row=1, column=0, sticky="w", pady=2)
        # 사용자가 임의 타이핑 못 하도록 readonly
        combo_track_type = ttk.Combobox(track_frame, values=['단선', '복선-하선', '복선-상선'], width=8,
                                        state='readonly')
        combo_track_type.set(self.track_type)
        combo_track_type.grid(row=1, column=1, sticky="e", padx=(8, 0), pady=2)
        option_win.combo_track_type = combo_track_type
        ent_track_distance = add_entry(track_frame, "track_distance", "선로중심간격 D (m)", self.track_distance)
        # DEM 지반고에 더해 노선 표고 기준에 맞춤
        add_entry(track_frame, "elevation_offset", "지형 표고 보정 (m)", self.elevation_offset)
        add_entry(track_frame, "formation_slope", "노반 횡단 기울기 (%)", sec.formation_slope)
        ttk.Label(track_frame, text="  중심→바깥, 음수 = 내리막", foreground="gray").grid(
            row=5, column=0, columnspan=2, sticky="w")
        ttk.Label(track_frame, text="  복선-하선: 상대선이 진행 방향 오른쪽 +D\n  복선-상선: 왼쪽 -D"
                                    "\n  (rail_info에 상대선이 없는 구간만 생성)", foreground="gray").grid(
            row=6, column=0, columnspan=2, sticky="w")

        # ── 토공 표준횡단 ──
        for key, label in self._SECTION_FIELDS:
            add_entry(section_frame, key, label, getattr(sec, key))

        # ── 측구 ──
        ditch_var = tk.BooleanVar(value=sec.ditch)
        option_win.ditch_var = ditch_var
        ttk.Checkbutton(ditch_frame, text="측구 생성", variable=ditch_var).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))
        ditch_entries = [add_entry(ditch_frame, key, label, getattr(sec, key)) for key, label in self._DITCH_FIELDS]

        # ── 교량 ──
        ttk.Label(bridge_frame, text="템플릿 CSV (비우면 미생성)").grid(row=0, column=0, columnspan=2, sticky="w")
        bridge_path = tk.StringVar(value=self.bridge.template_path)
        option_win.bridge_path = bridge_path
        path_row = ttk.Frame(bridge_frame)
        path_row.grid(row=1, column=0, columnspan=2, sticky="ew", pady=2)
        ttk.Entry(path_row, textvariable=bridge_path, width=24).pack(side="left", fill="x", expand=True)

        def browse_bridge():
            path = filedialog.askopenfilename(parent=option_win,
                                              filetypes=[("OpenBVE CSV 객체", "*.csv"), ("모든 파일", "*.*")])
            if path:
                bridge_path.set(path)

        ttk.Button(path_row, text="찾기", command=browse_bridge).pack(side="left", padx=(4, 0))
        add_entry(bridge_frame, "bridge_span", "표준 경간 길이 (m)", self.bridge.span)
        abutment_var = tk.BooleanVar(value=self.bridge.abutment)
        option_win.abutment_var = abutment_var
        ttk.Checkbutton(bridge_frame, text="교대 생성", variable=abutment_var).grid(
            row=3, column=0, columnspan=2, sticky="w", pady=(2, 0))
        # 교량 형식: 단선 템플릿(위 CSV) / 고속철도 복선(내장 복선교·단선교 L·R, 상대 선로 간격으로 선택)
        bridge_kinds = list(BridgeSpec.KINDS)
        ttk.Label(bridge_frame, text="교량 형식").grid(row=4, column=0, sticky="w", pady=2)
        combo_bridge = ttk.Combobox(bridge_frame, values=[BridgeSpec.KINDS[k] for k in bridge_kinds],
                                    state="readonly", width=14)
        combo_bridge.set(BridgeSpec.KINDS[self.bridge.kind])
        combo_bridge.grid(row=4, column=1, sticky="e", padx=(8, 0), pady=2)
        option_win.combo_bridge = combo_bridge
        ttk.Label(bridge_frame, text="복선 형식: 상·하선 간격이 좁으면 복선교,\n"
                                     "벌어지면 단선교 L·R (템플릿 CSV 안 씀)",
                  foreground="gray").grid(row=5, column=0, columnspan=2, sticky="w")
        # 라멘 정거장 (구조물표 `라멘` 시트 구간): 코드로 만드는 라멘고가 치수
        rahmen_keys = [("rahmen_block", "라멘 블록 길이 (m)"), ("rahmen_col_long", "기둥 진행 방향 간격 (m)"),
                       ("rahmen_col_cross", "기둥 가로 최대 간격 (m)"), ("rahmen_col", "기둥 단면 (m)"),
                       ("rahmen_slab", "슬래브 두께 (m)"), ("rahmen_beam", "보 높이 (m, 0=없음)"),
                       ("rahmen_edge", "선로~슬래브 끝 (m, 0=교량)"),
                       ("rahmen_parapet", "방호벽 높이 (m, 0=없음)")]
        for key, label in rahmen_keys:
            add_entry(rahmen_frame, key, label, getattr(self.bridge, key))
        # 구조물 세부 xlsx: `교량구간` 시트(상부형식·경간구성) + `터널구간` 시트(터널 안 복선·확폭·단선병렬·분기단선·개착·U형)
        row = len(bridge_frame.grid_slaves(column=0))
        ttk.Label(bridge_frame, text="구조물 세부 xlsx (`교량구간`·`터널구간` 시트)").grid(
            row=row, column=0, columnspan=2, sticky="w", pady=(6, 0))
        detail_path = tk.StringVar(value=self.bridge.detail_path)
        option_win.bridge_detail_path = detail_path
        detail_row = ttk.Frame(bridge_frame)
        detail_row.grid(row=row + 1, column=0, columnspan=2, sticky="ew", pady=2)
        ttk.Entry(detail_row, textvariable=detail_path, width=24).pack(side="left", fill="x", expand=True)

        def browse_detail():
            path = filedialog.askopenfilename(parent=option_win,
                                              filetypes=[("Excel", "*.xlsx"), ("모든 파일", "*.*")])
            if path:
                detail_path.set(path)

        ttk.Button(detail_row, text="찾기", command=browse_detail).pack(side="left", padx=(4, 0))
        ttk.Label(bridge_frame, text="비우면 교량 PSC·터널 자동 판별\n"
                                     "교량구간: 이름, 시점, 종점, 상부형식,\n  경간구성(40+3@50+40), 선로 번호\n"
                                     "터널구간: 이름, 시점, 종점, 형식, 옵션, 선로 번호\n  (터널 탭 형식 참고)",
                  foreground="gray").grid(row=row + 2, column=0, columnspan=2, sticky="w")
        form_keys = [("stbox_depth", "STBOX 높이 (m, 0=경간/18)"), ("stbox_width", "STBOX 박스 폭 (m)"),
                     ("arch_rise", "아치 높이 / 경간"), ("arch_rib", "아치 리브·타이 폭 (m)"),
                     ("arch_tie", "아치 타이 높이 (m)"), ("arch_panel", "아치 행어 격점 간격 (m)"),
                     ("arch_clear", "브레이싱 최소 높이 (m)")]
        for key, label in form_keys:
            add_entry(form_frame, key, label, getattr(self.bridge, key))

        # ── 터널 갱문 ──
        portal_var = tk.BooleanVar(value=self.portal.enabled)
        option_win.portal_var = portal_var
        ttk.Checkbutton(portal_frame, text="갱문·갱구부 사면 생성", variable=portal_var).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))
        add_entry(portal_frame, "portal_cover", "갱문 위 토피 (m)", self.portal.cover)
        add_entry(portal_frame, "portal_slope", "갱구부 사면 1:n", self.portal.slope_ratio)
        add_entry(portal_frame, "portal_setback", "되메우기 이격 (m)", self.portal.setback)
        add_entry(portal_frame, "portal_widen_crown", "확폭 천장 최대 (m, 0=무제한)",
                  self.portal.widen_crown_max)
        add_entry(portal_frame, "portal_widen_step", "확폭 단계 폭 (m, 0=연속)", self.portal.widen_step)
        lining_var = tk.BooleanVar(value=self.portal.lining)
        option_win.lining_var = lining_var
        ttk.Checkbutton(portal_frame, text="터널 내부(라이닝) 생성", variable=lining_var).grid(
            row=len(portal_frame.grid_slaves(column=0)), column=0, columnspan=2, sticky="w", pady=(2, 0))
        # 터널 형식: 기본 템플릿(시/종점 갱문 + 단면 늘림) / 내장 터널 세트(갱문 + 라이닝 블록)
        tunnel_kinds = list(PortalSpec.KINDS)
        tunnel_row = len(portal_frame.grid_slaves(column=0))
        ttk.Label(portal_frame, text="터널 형식").grid(row=tunnel_row, column=0, sticky="w", pady=2)
        combo_tunnel = ttk.Combobox(portal_frame, values=[PortalSpec.KINDS[k] for k in tunnel_kinds],
                                    state="readonly", width=22)
        combo_tunnel.set(PortalSpec.KINDS.get(self.portal.kind, PortalSpec.KINDS["single"]))
        combo_tunnel.grid(row=tunnel_row + 1, column=0, columnspan=2, sticky="ew", pady=2)
        option_win.combo_tunnel = combo_tunnel
        ttk.Label(portal_frame, text="  터널구간 형식: 복선·확폭·단선병렬·분기단선\n"
                                     "  (구조물 세부 xlsx 는 교량 탭에서 지정)", foreground="gray").grid(
            row=tunnel_row + 2, column=0, columnspan=2, sticky="w")

        # ── U형 구조물 ──
        utype_var = tk.BooleanVar(value=self.utype.enabled)
        option_win.utype_var = utype_var
        ttk.Checkbutton(utype_frame, text="U형 구조물·개착 박스 생성", variable=utype_var).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))
        add_entry(utype_frame, "utype_wall", "벽체 두께 (m)", self.utype.wall_thickness)
        add_entry(utype_frame, "utype_protrusion", "지상 돌출 높이 (m)", self.utype.protrusion)
        add_entry(utype_frame, "box_wall", "박스 벽체 두께 (m)", self.utype.box_wall)
        add_entry(utype_frame, "box_slab", "박스 슬래브 두께 (m)", self.utype.box_slab)
        add_entry(utype_frame, "box_ceiling", "박스 내공 (m, 0=터널 단면)", self.utype.box_ceiling)
        add_entry(utype_frame, "box_haunch_w", "천장 헌치 가로 (m, 0=없음)", self.utype.box_haunch_w)
        add_entry(utype_frame, "box_haunch_h", "천장 헌치 세로 (m)", self.utype.box_haunch_h)
        add_entry(utype_frame, "pillar_width", "가운데 기둥 폭 (m, 0=없음)", self.utype.pillar_width)
        add_entry(utype_frame, "pillar_length", "가운데 기둥 길이 (m)", self.utype.pillar_length)
        add_entry(utype_frame, "pillar_spacing", "가운데 기둥 간격 (m)", self.utype.pillar_spacing)
        u_linear_var = tk.BooleanVar(value=self.utype.u_linear)
        option_win.u_linear_var = u_linear_var
        ttk.Checkbutton(utype_frame, text="U형 벽 높이 직선 변화",
                        variable=u_linear_var).grid(row=len(utype_frame.grid_slaves(column=0)), column=0,
                                                    columnspan=2, sticky="w", pady=2)
        ttk.Label(utype_frame, text="  끄면 벽 꼭대기 = 지반 + 돌출\n"
                                    "  단면: 터널 하부 헌치부 + 연직 벽\n"
                                    "  위치: 구조물 세부 xlsx `터널구간` 시트 형식\n"
                                    "  개착(옵션 = 내공)·U형",
                  foreground="gray").grid(row=len(utype_frame.grid_slaves(column=0)), column=0, columnspan=2, sticky="w")

        # ── 건물 ──
        building_var = tk.BooleanVar(value=self.building.active)
        option_win.building_var = building_var
        ttk.Checkbutton(building_frame, text="건물 생성", variable=building_var).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))
        ttk.Label(building_frame, text="OSM 파일 (.osm.pbf, 비우면 미생성)").grid(
            row=1, column=0, columnspan=2, sticky="w")
        building_path = tk.StringVar(value=self.building.path)
        option_win.building_path = building_path
        building_row = ttk.Frame(building_frame)
        building_row.grid(row=2, column=0, columnspan=2, sticky="ew", pady=2)
        ttk.Entry(building_row, textvariable=building_path, width=36).pack(side="left", fill="x", expand=True)

        def browse_building():
            path = filedialog.askopenfilename(parent=option_win, filetypes=[
                ("OpenStreetMap", "*.pbf *.osm *.osm.bz2 *.osm.gz"), ("모든 파일", "*.*")])
            if path:
                building_path.set(path)

        ttk.Button(building_row, text="찾기", command=browse_building).pack(side="left", padx=(4, 0))
        add_entry(building_frame, "building_distance", "본선에서 거리 (m, 최대 1000)", self.building.distance)
        add_entry(building_frame, "building_height", "기본 높이 (m, 높이·층수·종류를 모를 때)",
                  self.building.default_height)
        add_entry(building_frame, "building_level", "층고 (m, 층수 → 높이)", self.building.level_height)
        stations_var = tk.BooleanVar(value=self.building.stations)
        roofs_var = tk.BooleanVar(value=self.building.platform_roofs)
        option_win.stations_var, option_win.roofs_var = stations_var, roofs_var
        ttk.Checkbutton(building_frame, text="역사 건물 포함", variable=stations_var).grid(
            row=6, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(building_frame, text="승강장 지붕 포함", variable=roofs_var).grid(
            row=7, column=0, columnspan=2, sticky="w")
        ttk.Label(building_frame, text="전국 파일(south-korea-latest.osm.pbf)을 그대로 지정하면 됩니다.\n"
                                       "노선에 역 객체가 이미 있으면 역사·승강장 지붕은 끄세요.\n"
                                       "노반·사면·교량과 겹치는 건물은 만들지 않습니다.",
                  foreground="gray").grid(row=8, column=0, columnspan=2, sticky="w", pady=(4, 0))

        # ── 구조물 위치 ──
        ttk.Label(placement_frame, text="판별 방식").grid(row=0, column=0, sticky="w", pady=2)
        mode_keys = list(PLACEMENT_MODES)
        combo_placement = ttk.Combobox(placement_frame, values=[PLACEMENT_MODES[k] for k in mode_keys],
                                       width=10, state='readonly')
        combo_placement.set(PLACEMENT_MODES[self.placement.mode])
        combo_placement.grid(row=0, column=1, sticky="e", padx=(8, 0), pady=2)
        option_win.combo_placement = combo_placement
        placement_entries = [
            add_entry(placement_frame, "placement_bridge_fill", "교량 시/종점 성토고 (m)", self.placement.bridge_fill),
            add_entry(placement_frame, "placement_tunnel_cut", "터널 시/종점 절토고 (m)", self.placement.tunnel_cut),
        ]
        ent_max_shift = add_entry(placement_frame, "placement_max_shift", "보정 최대 이동 (m)",
                                  self.placement.max_shift)
        ttk.Label(placement_frame, text="  보정: 기준에 안 맞는 시/종점만 이동\n  자동: 구조물 파일 없이 새로 판별",
                  foreground="gray").grid(row=4, column=0, columnspan=2, sticky="w")

        # ── 좌표 기준점 ──
        geo = self.georef
        geo_var = tk.BooleanVar(value=geo is not None)
        option_win.geo_var = geo_var
        ttk.Checkbutton(geo_frame, text="BVE 로컬 좌표 → EPSG:5186 변환", variable=geo_var).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))
        option_win.geo_entries = {}
        for row, (key, label, value) in enumerate([
                ("x", "시점 X (m)", "" if geo is None else geo.x),
                ("y", "시점 Y (m)", "" if geo is None else geo.y),
                ("z", "시점 Z (m, 비우면 그대로)", "" if geo is None or geo.z is None else geo.z),
                ("azimuth", "진행 방위각 (도, 동=0 반시계)", "" if geo is None else geo.azimuth)], start=1):
            ttk.Label(geo_frame, text=label).grid(row=row, column=0, sticky="w", pady=2)
            entry = ttk.Entry(geo_frame, width=12)
            entry.insert(0, str(value))
            entry.grid(row=row, column=1, sticky="e", padx=(8, 0), pady=2)
            option_win.geo_entries[key] = entry

        # 단선이면 중심간격, 측구 미생성이면 측구 치수 입력을 막음
        def refresh_states(*_):
            ent_track_distance.config(state='disabled' if combo_track_type.get() == "단선" else 'normal')
            for e in ditch_entries:
                e.config(state='normal' if ditch_var.get() else 'disabled')
            mode = mode_keys[combo_placement.current()]
            for e in placement_entries:
                e.config(state='disabled' if mode == "xlsx" else 'normal')
            ent_max_shift.config(state='normal' if mode == "adjust" else 'disabled')
            for e in option_win.geo_entries.values():
                e.config(state='normal' if geo_var.get() else 'disabled')

        combo_track_type.bind("<<ComboboxSelected>>", refresh_states)
        combo_placement.bind("<<ComboboxSelected>>", refresh_states)
        geo_var.trace_add("write", refresh_states)
        ditch_var.trace_add("write", refresh_states)
        refresh_states()

        # 모든 값을 먼저 검증한 뒤 한꺼번에 반영 (일부만 바뀌는 것 방지)
        def save_and_close():
            e = option_win.entries
            ditch = ditch_var.get()
            ditch_keys = {k for k, _ in self._DITCH_FIELDS}
            track_type = combo_track_type.get()
            try:
                values = {k: float(e[k].get()) for k in e if k not in ditch_keys and k != "track_distance"}
                # 측구를 끄면 측구 칸은 이전 값을 유지 (비활성 칸은 검사하지 않음)
                values.update({k: float(e[k].get()) if ditch else getattr(sec, k) for k in ditch_keys})
                # 복선 계열일 때만 입력된 중심간격을 파싱, 단선이면 0.0
                track_distance = float(e["track_distance"].get()) if track_type != "단선" else 0.0
            except ValueError:
                messagebox.showerror("입력 오류", "숫자 형식을 정확하게 입력해주세요.")
                return
            if values["track_width"] <= 0 or (track_type != "단선" and track_distance <= 0):
                messagebox.showerror("입력 오류", "트랙 폭, 선로중심간격은 0보다 커야 합니다.")
                return
            section_keys = [k for k, _ in self._SECTION_FIELDS + self._DITCH_FIELDS] + ["formation_slope"]
            try:
                section = CrossSectionSpec(ditch=ditch, **{k: values[k] for k in section_keys}).validate()
            except ValueError as err:
                messagebox.showerror("입력 오류", str(err))
                return
            try:
                bridge = BridgeSpec(template_path=bridge_path.get().strip(), span=values["bridge_span"],
                                    abutment=abutment_var.get(),
                                    kind=bridge_kinds[combo_bridge.current()],
                                    detail_path=detail_path.get().strip(),
                                    **{k: values[k] for k, _ in rahmen_keys + form_keys}).validate()
            except ValueError as err:
                messagebox.showerror("입력 오류", str(err))
                return

            try:
                portal = settings.default_portal(portal_var.get(), cover=values["portal_cover"],
                                              slope_ratio=values["portal_slope"],
                                              setback=values["portal_setback"],
                                              widen_crown_max=values["portal_widen_crown"],
                                              widen_step=values["portal_widen_step"],
                                              lining=lining_var.get(),
                                              kind=tunnel_kinds[combo_tunnel.current()]).validate()
            except ValueError as err:
                messagebox.showerror("입력 오류", str(err))
                return

            try:
                utype = UTypeSpec(enabled=utype_var.get(), wall_thickness=values["utype_wall"],
                                  protrusion=values["utype_protrusion"], box_wall=values["box_wall"],
                                  box_slab=values["box_slab"], box_haunch_w=values["box_haunch_w"],
                                  box_haunch_h=values["box_haunch_h"], pillar_width=values["pillar_width"],
                                  pillar_length=values["pillar_length"], pillar_spacing=values["pillar_spacing"],
                                  u_linear=u_linear_var.get(),
                                  box_ceiling=values["box_ceiling"]).validate()
            except ValueError as err:
                messagebox.showerror("입력 오류", str(err))
                return

            try:
                placement = PlacementSpec(mode=mode_keys[combo_placement.current()],
                                          bridge_fill=values["placement_bridge_fill"],
                                          tunnel_cut=values["placement_tunnel_cut"],
                                          max_shift=values["placement_max_shift"]).validate()
            except ValueError as err:
                messagebox.showerror("입력 오류", str(err))
                return

            try:
                building = BuildingSpec(path=building_path.get().strip(), active=building_var.get(),
                                        distance=values["building_distance"],
                                        default_height=values["building_height"],
                                        level_height=values["building_level"], stations=stations_var.get(),
                                        platform_roofs=roofs_var.get()).validate()
            except ValueError as err:
                messagebox.showerror("입력 오류", str(err))
                return

            georef = None
            if geo_var.get():
                g = {k: e.get().strip() for k, e in option_win.geo_entries.items()}
                try:
                    georef = GeoReference(x=float(g["x"]), y=float(g["y"]), azimuth=float(g["azimuth"]),
                                          z=float(g["z"]) if g["z"] else None).validate()
                except ValueError:
                    messagebox.showerror("입력 오류", "좌표 기준점의 X, Y, 방위각을 숫자로 입력해주세요.")
                    return

            self.track_width, self.section, self.bridge = values["track_width"], section, bridge
            self.georef = georef
            self.placement = placement
            self.portal = portal
            self.utype = utype
            self.building = building
            self.track_type, self.track_distance = track_type, track_distance
            self.elevation_offset = values["elevation_offset"]
            self._update_option_summary()
            self._save_last_settings()
            logging.info(
                f"옵션 변경 완료: 폭 {self.track_width}m, 종류: {self.track_type}, "
                f"중심간격: {self.track_distance}m, 표고 보정: {self.elevation_offset}m, "
                f"표준횡단: {self.section.describe()}, {self.bridge.describe()}, {self.portal.describe()}, {self.utype.describe()}, "
                f"{self.placement.describe()}, {self.building.describe()}, "
                f"{self.georef.describe() if self.georef else '좌표 기준점: 사용 안 함'}"
            )
            option_win.destroy()

        option_win.apply_button = ttk.Button(option_win, text="적용", command=save_and_close)
        option_win.apply_button.grid(row=1, column=0, pady=8)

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

            # 2. 좌표 파일 파싱 (파일 경로/수정시각이 같으면 캐시 재사용 → 키 입력마다 재계산 방지)
            track_rails, segments = self._load_km_source(coord_path)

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

    def _load_km_source(self, coord_path):
        """좌표 파일을 읽어 (track_rails, segments)를 반환. 파일이 바뀌지 않았으면 캐시 사용."""
        cache_key = (os.path.abspath(coord_path), os.path.getmtime(coord_path))
        if self._km_cache_key == cache_key:
            return self._km_cache

        read_coords = CoordinateLoader().load(coord_path)
        alignment = AlignmentCalculator().create_mainline(read_coords)
        track_rails = [(rail.station, rail.coord.x, rail.coord.y, rail.coord.z) for rail in alignment.raildata]

        processor = CoordinateProcessor()
        xy_list, _ = processor.sample(read_coords)
        segments = processor.create_segments(xy_list, config.SEGMENT_BUFFER_M)

        self._km_cache_key = cache_key
        self._km_cache = (track_rails, segments)
        return self._km_cache

    def _setup_logging(self):
        # 3. 루트 로거(Root Logger)에 커스텀 핸들러 등록
        # (로그 레벨과 파일 핸들러는 MainAPP.setup_logging에서 설정 → 중복 기록 방지)
        logger = logging.getLogger()

        # UI 핸들러 생성 및 포맷 설정
        ui_handler = TkinterLogHandler(self.log_text)
        formatter = logging.Formatter('[%(asctime)s] [%(levelname)s] %(message)s', '%H:%M:%S')
        ui_handler.setFormatter(formatter)

        ui_handler.setLevel(logging.INFO)  # 화면에는 INFO 이상만 표시
        logger.addHandler(ui_handler)

    # 찾기 대화상자 파일 형식: BVEParser 산출물(bve_alignment.txt, rail_info.txt)
    _FILETYPES = {
        "coord": [("BVEParser 선형/좌표", "*.txt"), ("모든 파일", "*.*")],
        "struct": [("엑셀", "*.xlsx *.xls"), ("모든 파일", "*.*")],
        "rail": [("BVEParser rail_info", "*.txt"), ("모든 파일", "*.*")],
    }

    def _auto_yard_ranges(self):
        """rail_info 에서 정거장 구내 측점 범위를 찾아 입력 칸에 채움 (실행 때는 칸의 값을 씀)"""
        rail_path = self.paths["rail"].get().strip()
        if not rail_path or not os.path.isfile(rail_path):
            messagebox.showerror("입력 오류", "선로 정보(rail_info) 파일을 먼저 선택해주세요.")
            return None
        try:
            exclude = parse_exclude(self.exclude_rails.get())
        except ValueError:
            exclude = set()
        ranges = detect_yard_ranges(FileController().read_file(rail_path), exclude)
        self.yard_ranges.set(format_ranges(ranges))
        logging.info(f"구내 노반 묶음 자동 판별: {len(ranges)}곳 ({format_ranges(ranges) or '없음'})")
        if not ranges:
            messagebox.showinfo("구내 노반 묶음", "선로가 여러 개 나란한 평탄 구내를 찾지 못했습니다.")
        return ranges

    def _browse(self, key):
        path = filedialog.askopenfilename(filetypes=self._FILETYPES.get(key, [("모든 파일", "*.*")]))
        if path:
            self.paths[key].set(path)
            self.path_entries[key].xview_moveto(1)  # 긴 경로는 파일 이름 쪽이 보이게

    def _collect_inputdata(self):
        """UI 입력값을 검증하고 inputdata dict로 반환. 오류 시 ValueError."""
        coord_path = self.paths["coord"].get().strip()
        struct_path = self.paths["struct"].get().strip()
        rail_path = self.paths["rail"].get().strip()

        if not coord_path or not os.path.isfile(coord_path):
            raise ValueError("좌표 파일을 선택해주세요.")
        if struct_path and not os.path.isfile(struct_path):
            raise ValueError(f"구조물 파일이 존재하지 않습니다: {struct_path}")
        if not struct_path and self.placement.mode != "auto":
            raise ValueError("구조물 파일(엑셀)을 선택해주세요. (옵션의 구조물 위치가 '자동 판별'이면 생략 가능)")
        if rail_path and not os.path.isfile(rail_path):
            raise ValueError(f"선로 정보 파일이 존재하지 않습니다: {rail_path}")
        try:
            exclude_rails = parse_exclude(self.exclude_rails.get())
        except ValueError as err:
            raise ValueError(f"제외 선로 번호는 쉼표로 구분한 1 이상의 정수로 입력해주세요. (예: 110,200) {err}")
        try:
            yard_ranges = parse_ranges(self.yard_ranges.get())
        except ValueError as err:
            raise ValueError(f"구내 노반 묶음 측점은 '시작-끝'을 쉼표로 구분해 입력해주세요. (예: 0-1500) {err}")

        # 불러온 설정의 교량 템플릿·구조물 세부 xlsx 가 없어졌으면 조용히 빠지지 않게 실행 전에 알림
        for name, path in settings.missing_files(self._settings_state()):
            raise ValueError(f"{name}이(가) 없습니다: {path}")
        try:
            segs = [int(s.strip()) for s in self.seg_input.get().split(",") if s.strip()]
        except ValueError:
            raise ValueError("세그먼트 번호는 쉼표로 구분된 정수로 입력해주세요. (예: 1,2,16)")

        return {
            'coord_path': coord_path,  # 선형좌표파일
            'rail': rail_path,  # 정거장 배선 파일
            'struct': struct_path,  # 구조물 파일
            'segs': segs,  # 세그먼트 번호 리스트 (빈 리스트면 전체 구간)
            'is_visible': self.is_visible.get(),  # pyvista 시각화 여부
            'track_width': self.track_width,  # 선로폭
            'section': self.section,  # 토공 표준횡단
            'bridge': self.bridge,  # 교량
            'portal': self.portal,  # 터널 갱문
            'utype': self.utype,  # U형 구조물
            'building': self.building,  # OSM 건물
            'placement': self.placement,  # 구조물 시/종점 위치 판별
            'georef': self.georef,  # 로컬 좌표 → EPSG:5186 (None이면 변환 안 함)
            'exclude_rails': exclude_rails,  # 노반을 만들지 않을 선로 번호
            'yard_ranges': yard_ranges,  # 구내 노반 묶음 측점 범위 (빈 리스트면 끔)
            'track_type': self.track_type,  # 선로 타입 구분(단선,복선-하선,복선-상선)
            'track_distance': self.track_distance,  # 선로중심간격
            'elevation_offset': self.elevation_offset  # 지형 표고 보정
        }

    def _start_thread(self):
        # tkinter 변수 읽기/검증은 메인 스레드에서 수행
        try:
            inputdata = self._collect_inputdata()
        except ValueError as e:
            messagebox.showerror("입력 오류", str(e))
            return

        if not inputdata['segs'] and not messagebox.askyesno(
                "전체 구간 실행", "세그먼트 번호가 비어 있습니다. 전체 구간을 처리할까요?"):
            return

        self._save_last_settings()
        self.btn_run.config(state="disabled")
        self._running = True
        self._started = time.monotonic()
        self._set_status("준비 중 (좌표·DEM·구조물 배치)...")
        self.progress.config(mode="indeterminate")
        self.progress.start(15)
        # GUI가 얼지 않도록 별도 쓰레드에서 실행
        self._result_queue = queue.Queue()
        inputdata['on_progress'] = lambda *args: self._result_queue.put(("progress", args))
        if inputdata['is_visible']:
            # PyVista 창은 작업 스레드에서 열면 Windows에서 멈추거나 종료될 수 있어
            # 메시가 준비되면 큐로 넘겨 메인 스레드에서 띄움
            inputdata['on_visualize'] = lambda idx, items: self._result_queue.put(("plot", (idx, items)))
        thread = threading.Thread(target=self._execute_process, args=(inputdata,), daemon=True)
        thread.start()
        self.root.after(200, self._poll_result)

    def _execute_process(self, inputdata):
        # 작업 스레드: tkinter 위젯을 직접 건드리지 않고 결과만 큐로 전달
        # (tkinter는 스레드 안전하지 않아 다른 스레드에서 messagebox 호출 시 멈춤/크래시 가능)
        try:
            self.process_callback(inputdata)
            self._result_queue.put(("done", (True, None)))
        except Exception as e:
            self._result_queue.put(("done", (False, e)))

    def _poll_result(self):
        """메인 스레드에서 작업 결과/시각화 요청을 확인하고 UI를 갱신"""
        try:
            kind, payload = self._result_queue.get_nowait()
        except queue.Empty:
            self.root.after(200, self._poll_result)
            return

        if kind == "plot":
            self._show_plot(*payload)
            self.root.after(10, self._poll_result)
            return

        if kind == "progress":
            self._show_progress(*payload)
            self.root.after(10, self._poll_result)
            return

        ok, error = payload

        self.btn_run.config(state="normal")
        self._running = False
        minutes, seconds = divmod(int(time.monotonic() - self._started), 60)
        elapsed = f"{minutes}분 {seconds}초" if minutes else f"{seconds}초"
        self.progress.stop()
        self.progress.config(mode="determinate", maximum=1, value=1 if ok else 0)
        self._set_status(f"완료 ({elapsed})" if ok else f"실패 ({elapsed}) - 로그를 확인하세요",
                         "green" if ok else "red")
        if ok:
            messagebox.showinfo("완료", "모든 작업이 성공적으로 끝났습니다.")
        else:
            messagebox.showerror("오류", f"작업 중 에러 발생: {error}")

    @staticmethod
    def _show_plot(idx, items):
        """세그먼트 메쉬를 PyVista 창으로 표시 (메인 스레드). 실패해도 작업 결과에는 영향 없음"""
        try:
            from plot.plot import MeshPlotter  # pyvista는 시각화할 때만 import
            MeshPlotter.plot_multiple_meshes(items, title=f"Segment {idx}")
        except Exception as e:
            logging.exception(f"Segment {idx} 시각화 실패: {e}")

    def run(self):
        self.root.mainloop()