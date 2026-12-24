"""tkinter GUI 스모크 테스트

실제 MainGUI를 띄워 버튼을 누르고 이벤트 루프를 돌려가며 동작을 확인합니다.
messagebox는 대화상자가 테스트를 멈추지 않도록 기록용 함수로 바꿔 둡니다.

화면(DISPLAY)이 없는 리눅스에서는 가상 디스플레이로 실행하세요.
    xvfb-run -a python -m pytest tests/test_gui_smoke.py
디스플레이가 없거나 tkinter가 설치되지 않았으면 자동으로 skip 됩니다.
"""
import logging
import os
import threading
import time

import pytest

tk = pytest.importorskip("tkinter")

from corridor.cross_section import CrossSectionSpec  # noqa: E402
from structure.bridge import BridgeSpec  # noqa: E402
from structure.building import BuildingSpec  # noqa: E402
from structure.placement import PlacementSpec  # noqa: E402
from structure.portal import PortalSpec  # noqa: E402
from structure.utype import UTypeSpec  # noqa: E402
import config  # noqa: E402
from ui import main_ui  # noqa: E402


# ──────────────────────────────────────────────────────────────
# 헬퍼 / 픽스처
# ──────────────────────────────────────────────────────────────

def pump(gui, until, timeout=30.0):
    """조건이 참이 될 때까지 Tk 이벤트 루프를 돌림. 시간 초과 시 False."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        gui.root.update()
        if until():
            return True
        time.sleep(0.02)
    return False


class DialogRecorder:
    """messagebox 호출 기록 + askyesno 응답 지정"""
    def __init__(self):
        self.calls = []
        self.askyesno_answer = True

    def kinds(self):
        return [kind for kind, _ in self.calls]

    def last(self, kind):
        return next(msg for k, msg in reversed(self.calls) if k == kind)


@pytest.fixture
def dialogs(monkeypatch):
    rec = DialogRecorder()
    monkeypatch.setattr(main_ui.messagebox, "showinfo", lambda title, msg, **k: rec.calls.append(("info", msg)))
    monkeypatch.setattr(main_ui.messagebox, "showerror", lambda title, msg, **k: rec.calls.append(("error", msg)))

    def askyesno(title, msg, **k):
        rec.calls.append(("ask", msg))
        return rec.askyesno_answer
    monkeypatch.setattr(main_ui.messagebox, "askyesno", askyesno)
    return rec


@pytest.fixture
def make_gui(dialogs):
    created = []

    def factory(callback=lambda inputdata: None):
        try:
            gui = main_ui.MainGUI(callback)
        except tk.TclError as e:
            pytest.skip(f"GUI를 띄울 디스플레이가 없습니다: {e}")
        gui.root.withdraw()  # 개발 PC에서 창이 깜빡이지 않도록 숨김
        gui.is_visible.set(False)  # PyVista 창을 띄우지 않음
        created.append(gui)
        return gui

    yield factory
    for gui in created:
        try:
            gui.root.destroy()
        except tk.TclError:
            pass


@pytest.fixture
def coord_file(tmp_path):
    """DEM 없이 km 표시만 확인할 수 있는 직선 노선 좌표 (25m 간격, 4.5km)"""
    path = tmp_path / "coords.txt"
    path.write_text("".join(f"{i * 25.0},{200000 + i * 25.0},{500000.0},{100.0}\n" for i in range(181)),
                    encoding="utf-8")
    return path


@pytest.fixture
def struct_file(tmp_path):
    path = tmp_path / "structure.xlsx"
    path.write_bytes(b"")  # 입력 검증은 파일 존재 여부만 확인
    return path


def _fill_valid_paths(gui, coord_file, struct_file, segs="1"):
    gui.seg_input.set(segs)
    gui.paths["coord"].set(str(coord_file))
    gui.paths["struct"].set(str(struct_file))


# ──────────────────────────────────────────────────────────────
# 화면 구성
# ──────────────────────────────────────────────────────────────

def test_main_window_builds(make_gui):
    gui = make_gui()
    assert gui.root.title() == "Railway Terrain Builder v2.0"
    assert str(gui.btn_run.cget("state")) == "normal"
    assert gui.seg_input.get() == "16"
    assert "좌표 파일을 선택하면" in gui.lbl_km_info.cget("text")
    assert (gui.track_width, gui.track_type) == (8.0, "단선")
    assert gui.section == CrossSectionSpec(cut_ratio=1.5, fill_ratio=1.8, bench_width=1.0, bench_height=5.0,
                                           ditch=False)


# ──────────────────────────────────────────────────────────────
# 입력 검증
# ──────────────────────────────────────────────────────────────

def test_collect_inputdata_validates_required_files(make_gui, coord_file, struct_file):
    gui = make_gui()
    with pytest.raises(ValueError, match="좌표 파일"):
        gui._collect_inputdata()

    gui.paths["coord"].set(str(coord_file))
    with pytest.raises(ValueError, match="구조물 파일"):
        gui._collect_inputdata()

    gui.paths["struct"].set(str(struct_file))
    gui.paths["rail"].set(str(coord_file.parent / "없는파일.txt"))
    with pytest.raises(ValueError, match="선로 정보 파일"):
        gui._collect_inputdata()


def test_collect_inputdata_rejects_bad_segment_numbers(make_gui, coord_file, struct_file):
    gui = make_gui()
    _fill_valid_paths(gui, coord_file, struct_file, segs="1, a")
    with pytest.raises(ValueError, match="세그먼트 번호"):
        gui._collect_inputdata()


def test_collect_inputdata_returns_settings(make_gui, coord_file, struct_file):
    gui = make_gui()
    _fill_valid_paths(gui, coord_file, struct_file, segs=" 1, 3 ,")
    data = gui._collect_inputdata()
    assert data == {
        'coord_path': str(coord_file), 'rail': '', 'struct': str(struct_file),
        'segs': [1, 3], 'is_visible': False,
        'track_width': 8.0, 'section': CrossSectionSpec(), 'track_type': '단선', 'track_distance': 4.3,
        'elevation_offset': 100.0, 'bridge': BridgeSpec(template_path=config.DEFAULT_BRIDGE_TEMPLATE),
        'portal': PortalSpec(start_template=config.DEFAULT_PORTAL_START_TEMPLATE,
                             end_template=config.DEFAULT_PORTAL_END_TEMPLATE),
        'placement': PlacementSpec(),
        'georef': None, 'exclude_rails': set(), 'yard_ranges': [], 'utype': UTypeSpec(), 'building': BuildingSpec(),
    }


def test_collect_inputdata_exclude_rails(make_gui, coord_file, struct_file):
    gui = make_gui()
    _fill_valid_paths(gui, coord_file, struct_file)
    gui.exclude_rails.set("110, 200,201")
    assert gui._collect_inputdata()['exclude_rails'] == {110, 200, 201}
    gui.exclude_rails.set("1,a")
    with pytest.raises(ValueError, match="제외 선로 번호"):
        gui._collect_inputdata()


def test_collect_inputdata_yard_ranges(make_gui, coord_file, struct_file):
    gui = make_gui()
    _fill_valid_paths(gui, coord_file, struct_file)
    gui.yard_ranges.set("23000~23800, 0-1500")
    assert gui._collect_inputdata()['yard_ranges'] == [(0.0, 1500.0), (23000.0, 23800.0)]
    gui.yard_ranges.set("1500-0")
    with pytest.raises(ValueError, match="구내 노반 묶음"):
        gui._collect_inputdata()


def test_struct_file_optional_only_in_auto_mode(make_gui, coord_file):
    gui = make_gui()
    gui.paths["coord"].set(str(coord_file))
    with pytest.raises(ValueError, match="자동 판별"):
        gui._collect_inputdata()
    gui.placement = PlacementSpec(mode="auto")
    data = gui._collect_inputdata()
    assert data['struct'] == '' and data['placement'].mode == "auto"


def test_run_with_invalid_input_shows_error_and_does_not_start(make_gui, dialogs):
    called = []
    gui = make_gui(called.append)
    gui.btn_run.invoke()
    gui.root.update()
    assert dialogs.kinds() == ["error"]
    assert "좌표 파일" in dialogs.last("error")
    assert called == []
    assert str(gui.btn_run.cget("state")) == "normal"


def test_empty_segments_requires_confirmation(make_gui, dialogs, coord_file, struct_file):
    called = []
    gui = make_gui(called.append)
    _fill_valid_paths(gui, coord_file, struct_file, segs="")

    dialogs.askyesno_answer = False
    gui.btn_run.invoke()
    gui.root.update()
    assert dialogs.kinds() == ["ask"]
    assert called == []
    assert str(gui.btn_run.cget("state")) == "normal"

    dialogs.askyesno_answer = True
    gui.btn_run.invoke()
    assert pump(gui, lambda: "info" in dialogs.kinds())
    assert called and called[0]["segs"] == []


# ──────────────────────────────────────────────────────────────
# 예상 km 구간 표시
# ──────────────────────────────────────────────────────────────

def test_km_info_shows_segment_range(make_gui, coord_file):
    gui = make_gui()
    gui.seg_input.set("1")
    gui.paths["coord"].set(str(coord_file))  # trace로 자동 갱신
    text = gui.lbl_km_info.cget("text")
    # 세그먼트 1 = 시점 좌표 중심 ±1000m → 0.000k ~ 1.000k
    assert text == "▶ 선택 구간 위치: Seg 1 (0.000k ~ 1.000k)"
    assert str(gui.lbl_km_info.cget("foreground")) == "green"

    gui.seg_input.set("1,2")
    assert "Seg 2 (1.000k ~ 3.000k)" in gui.lbl_km_info.cget("text")


def test_km_info_reports_invalid_input(make_gui, coord_file):
    gui = make_gui()
    gui.paths["coord"].set(str(coord_file))

    gui.seg_input.set("abc")
    assert gui.lbl_km_info.cget("text") == "올바른 세그먼트 번호를 입력해주세요."
    assert str(gui.lbl_km_info.cget("foreground")) == "red"

    gui.seg_input.set("99")
    assert gui.lbl_km_info.cget("text") == "해당 세그먼트의 선로 범위를 찾을 수 없습니다."


def test_km_info_caches_coordinate_file(make_gui, coord_file, monkeypatch):
    loads = []
    original_load = main_ui.CoordinateLoader.load

    def counting_load(self, path):
        loads.append(path)
        return original_load(self, path)
    monkeypatch.setattr(main_ui.CoordinateLoader, "load", counting_load)

    gui = make_gui()
    gui.seg_input.set("1")
    gui.paths["coord"].set(str(coord_file))
    for segs in ("1,", "1,2", "2"):  # 키 입력마다 파일을 다시 읽지 않아야 함
        gui.seg_input.set(segs)
    assert len(loads) == 1

    # 파일이 수정되면(수정시각 변경) 다시 읽음
    st = os.stat(coord_file)
    os.utime(coord_file, (st.st_atime, st.st_mtime + 10))
    gui.seg_input.set("1")
    assert len(loads) == 2


# ──────────────────────────────────────────────────────────────
# 옵션 창
# ──────────────────────────────────────────────────────────────

def _open_option_window(gui):
    gui.show_option()
    gui.root.update()
    win = next(w for w in gui.root.winfo_children() if isinstance(w, tk.Toplevel))
    return win, win.entries, win.combo_track_type, win.apply_button


def _set_entry(entry, value):
    entry.delete(0, "end")
    entry.insert(0, value)


def test_option_dialog_updates_settings(make_gui):
    gui = make_gui()
    win, e, combo, apply_btn = _open_option_window(gui)
    assert e["elevation_offset"].get() == "100.0"
    assert e["formation_slope"].get() == "-3.0"
    assert (e["cut_ratio"].get(), e["fill_ratio"].get(), e["bench_width"].get(), e["bench_height"].get()) == (
        "1.5", "1.8", "1.0", "5.0")

    # 단선이면 중심간격 입력 비활성
    assert e["track_distance"].instate(["disabled"])
    combo.set("복선-상선")
    combo.event_generate("<<ComboboxSelected>>")
    gui.root.update()
    assert not e["track_distance"].instate(["disabled"])

    _set_entry(e["track_width"], "10.5")
    _set_entry(e["track_distance"], "5.0")
    _set_entry(e["elevation_offset"], "95.5")
    _set_entry(e["cut_ratio"], "1.2")
    _set_entry(e["fill_ratio"], "2.0")
    _set_entry(e["bench_width"], "0")
    _set_entry(e["bench_height"], "6")
    apply_btn.invoke()

    assert (gui.track_width, gui.track_type, gui.track_distance) == (10.5, "복선-상선", 5.0)
    assert gui.elevation_offset == 95.5
    assert gui.section == CrossSectionSpec(cut_ratio=1.2, fill_ratio=2.0, bench_width=0.0, bench_height=6.0)
    assert not win.winfo_exists()


def test_option_dialog_ditch_toggle(make_gui):
    gui = make_gui()
    win, e, combo, apply_btn = _open_option_window(gui)
    ditch_keys = ["ditch_offset", "ditch_offset_slope", "ditch_inner_wall", "ditch_width", "ditch_outer_wall",
                  "ditch_depth", "ditch_outer_rise", "ditch_berm_width", "ditch_berm_slope"]
    # 기본값: 측구 미생성 → 치수 입력 비활성, 상세 "A" 기본 치수 표시
    assert all(e[k].instate(["disabled"]) for k in ditch_keys)
    assert [e[k].get() for k in ditch_keys] == ["0.0", "-3.0", "0.2", "0.6", "0.3", "0.5", "0.7", "1.0", "-5.0"]
    win.ditch_var.set(True)
    gui.root.update()
    assert not any(e[k].instate(["disabled"]) for k in ditch_keys)
    for k, v in zip(ditch_keys, ["0.5", "-4", "0.25", "0.8", "0.35", "0.4", "1.0", "1.5", "-4"]):
        _set_entry(e[k], v)
    _set_entry(e["formation_slope"], "-3")
    apply_btn.invoke()
    assert gui.section == CrossSectionSpec(
        formation_slope=-3.0, ditch=True, ditch_offset=0.5, ditch_offset_slope=-4.0, ditch_inner_wall=0.25,
        ditch_width=0.8, ditch_outer_wall=0.35, ditch_depth=0.4, ditch_outer_rise=1.0,
        ditch_berm_width=1.5, ditch_berm_slope=-4.0)


def test_option_dialog_rejects_bad_ditch_only_when_enabled(make_gui, dialogs):
    gui = make_gui()
    win, e, combo, apply_btn = _open_option_window(gui)
    win.ditch_var.set(True)
    gui.root.update()
    _set_entry(e["ditch_outer_wall"], "-0.3")
    apply_btn.invoke()
    assert dialogs.kinds() == ["error"] and win.winfo_exists()
    win.ditch_var.set(False)  # 측구를 끄면 측구 칸은 검사하지 않고 이전 값 유지
    gui.root.update()
    apply_btn.invoke()
    assert not win.winfo_exists()
    assert gui.section == CrossSectionSpec()


def test_option_dialog_placement_settings(make_gui, dialogs):
    gui = make_gui()
    win, e, combo, apply_btn = _open_option_window(gui)
    cp = win.combo_placement
    # 기본: xlsx 보정, 성토고 10m, 절토고 20m, 최대 이동 200m
    assert cp.get() == "xlsx 보정"
    assert (e["placement_bridge_fill"].get(), e["placement_tunnel_cut"].get(),
            e["placement_max_shift"].get()) == ("10.0", "20.0", "200.0")

    cp.set("자동 판별")
    cp.event_generate("<<ComboboxSelected>>")
    gui.root.update()
    assert str(e["placement_max_shift"].cget("state")) == "disabled"
    assert str(e["placement_bridge_fill"].cget("state")) == "normal"
    _set_entry(e["placement_bridge_fill"], "0")
    apply_btn.invoke()
    assert dialogs.kinds() == ["error"] and win.winfo_exists()

    _set_entry(e["placement_bridge_fill"], "12")
    _set_entry(e["placement_tunnel_cut"], "25")
    apply_btn.invoke()
    assert not win.winfo_exists()
    assert gui.placement == PlacementSpec(mode="auto", bridge_fill=12.0, tunnel_cut=25.0)


def test_option_dialog_placement_xlsx_disables_entries(make_gui):
    gui = make_gui()
    win, e, combo, apply_btn = _open_option_window(gui)
    win.combo_placement.set("xlsx 그대로")
    win.combo_placement.event_generate("<<ComboboxSelected>>")
    gui.root.update()
    for k in ("placement_bridge_fill", "placement_tunnel_cut", "placement_max_shift"):
        assert str(e[k].cget("state")) == "disabled"
    apply_btn.invoke()
    assert gui.placement.mode == "xlsx"


def test_option_dialog_georeference(make_gui, dialogs):
    from alignment.track_input import GeoReference
    gui = make_gui()
    win, e, combo, apply_btn = _open_option_window(gui)
    g = win.geo_entries
    assert not win.geo_var.get() and str(g["x"].cget("state")) == "disabled"
    win.geo_var.set(True)
    gui.root.update()
    assert str(g["x"].cget("state")) == "normal"
    _set_entry(g["x"], "229266.2832")
    _set_entry(g["y"], "abc")
    _set_entry(g["azimuth"], "312.2875")
    apply_btn.invoke()
    assert dialogs.kinds() == ["error"] and win.winfo_exists()
    _set_entry(g["y"], "446967.3307")
    apply_btn.invoke()
    assert not win.winfo_exists()
    assert gui.georef == GeoReference(x=229266.2832, y=446967.3307, azimuth=312.2875, z=None)

    # 다시 열면 값 유지, 끄면 None
    win, e, combo, apply_btn = _open_option_window(gui)
    assert win.geo_var.get() and win.geo_entries["azimuth"].get() == "312.2875"
    win.geo_var.set(False)
    apply_btn.invoke()
    assert gui.georef is None


def test_option_dialog_bridge_settings(make_gui, dialogs, tmp_path):
    gui = make_gui()
    win, e, combo, apply_btn = _open_option_window(gui)
    # 기본값: 저장소에 포함된 PSC 거더교 템플릿
    assert win.bridge_path.get() == config.DEFAULT_BRIDGE_TEMPLATE
    assert e["bridge_span"].get() == "25.0" and win.abutment_var.get()
    win.bridge_path.set(str(tmp_path / "없는파일.csv"))
    apply_btn.invoke()
    assert dialogs.kinds() == ["error"] and win.winfo_exists()

    template = tmp_path / "bridge.csv"
    template.write_text("CreateMeshBuilder\n", encoding="utf-8")
    win.bridge_path.set(str(template))
    _set_entry(e["bridge_span"], "30")
    win.abutment_var.set(False)
    apply_btn.invoke()
    assert not win.winfo_exists()
    assert gui.bridge == BridgeSpec(template_path=str(template), span=30.0, abutment=False)


def test_option_dialog_hsr_bridge_kind(make_gui):
    gui = make_gui()
    win, e, combo, apply_btn = _open_option_window(gui)
    assert win.combo_bridge.get() == BridgeSpec.KINDS["single"]
    win.combo_bridge.set(BridgeSpec.KINDS["hsr"])
    win.bridge_path.set("")  # 고속철도 복선은 내장 템플릿을 쓰므로 비워도 됨
    apply_btn.invoke()
    assert not win.winfo_exists()
    assert gui.bridge.kind == "hsr" and gui.bridge.enabled


def test_option_dialog_single_track_resets_distance(make_gui):
    gui = make_gui()
    gui.track_type, gui.track_distance = "복선-하선", 4.3
    win, e, combo, apply_btn = _open_option_window(gui)
    combo.set("단선")
    combo.event_generate("<<ComboboxSelected>>")
    apply_btn.invoke()
    assert (gui.track_type, gui.track_distance) == ("단선", 0.0)


def test_option_dialog_rejects_non_numeric(make_gui, dialogs):
    gui = make_gui()
    win, e, combo, apply_btn = _open_option_window(gui)
    _set_entry(e["track_width"], "넓게")
    apply_btn.invoke()
    assert dialogs.kinds() == ["error"]
    assert win.winfo_exists()  # 잘못된 입력이면 창이 닫히지 않음
    assert gui.track_width == 8.0


def test_option_dialog_invalid_later_field_changes_nothing(make_gui, dialogs):
    """뒤쪽 칸이 잘못되면 앞쪽 칸 값도 반영되지 않아야 함"""
    gui = make_gui()
    win, e, combo, apply_btn = _open_option_window(gui)
    _set_entry(e["track_width"], "12")
    _set_entry(e["bench_height"], "높게")
    apply_btn.invoke()
    assert dialogs.kinds() == ["error"]
    assert (gui.track_width, gui.section) == (8.0, CrossSectionSpec())


@pytest.mark.parametrize("field, value", [("track_width", "0"), ("cut_ratio", "-1.5"), ("fill_ratio", "0"),
                                          ("bench_width", "-1"), ("bench_height", "0"), ("formation_slope", "30")])
def test_option_dialog_rejects_non_positive(make_gui, dialogs, field, value):
    gui = make_gui()
    win, e, combo, apply_btn = _open_option_window(gui)
    _set_entry(e[field], value)
    apply_btn.invoke()
    assert dialogs.kinds() == ["error"]
    assert win.winfo_exists()
    assert (gui.track_width, gui.section) == (8.0, CrossSectionSpec())


def test_option_elevation_offset_reaches_inputdata(make_gui, coord_file, struct_file):
    gui = make_gui()
    win, e, combo, apply_btn = _open_option_window(gui)
    _set_entry(e["elevation_offset"], "-20")  # 음수 보정도 허용
    apply_btn.invoke()
    _fill_valid_paths(gui, coord_file, struct_file)
    assert gui._collect_inputdata()["elevation_offset"] == -20.0


# ──────────────────────────────────────────────────────────────
# 실행 버튼 / 작업 스레드
# ──────────────────────────────────────────────────────────────

def test_run_success_runs_in_worker_thread(make_gui, dialogs, coord_file, struct_file):
    release = threading.Event()
    seen = {}

    def callback(inputdata):
        seen["thread"] = threading.current_thread()
        seen["data"] = inputdata
        release.wait(10)

    gui = make_gui(callback)
    _fill_valid_paths(gui, coord_file, struct_file, segs="2")
    gui.btn_run.invoke()

    # 작업 중에는 버튼 비활성 + UI는 계속 응답
    assert pump(gui, lambda: "thread" in seen)
    assert str(gui.btn_run.cget("state")) == "disabled"
    assert seen["thread"] is not threading.main_thread()

    release.set()
    assert pump(gui, lambda: "info" in dialogs.kinds())
    assert dialogs.last("info") == "모든 작업이 성공적으로 끝났습니다."
    assert str(gui.btn_run.cget("state")) == "normal"
    assert seen["data"]["segs"] == [2]


def test_run_failure_shows_error_and_reenables_button(make_gui, dialogs, coord_file, struct_file):
    def callback(inputdata):
        raise RuntimeError("DEM 파일 없음")

    gui = make_gui(callback)
    _fill_valid_paths(gui, coord_file, struct_file)
    gui.btn_run.invoke()
    assert pump(gui, lambda: "error" in dialogs.kinds())
    assert dialogs.last("error") == "작업 중 에러 발생: DEM 파일 없음"
    assert str(gui.btn_run.cget("state")) == "normal"


# ──────────────────────────────────────────────────────────────
# 로그 창
# ──────────────────────────────────────────────────────────────

def _log_text(gui):
    return gui.log_text.get("1.0", "end")


def test_log_window_shows_messages_from_worker_thread(make_gui):
    gui = make_gui()
    logging.getLogger().setLevel(logging.DEBUG)

    t = threading.Thread(target=lambda: logging.info("작업 스레드 로그"))
    t.start()
    t.join()
    logging.getLogger("rasterio.env").info("라이브러리 로그")  # 필터로 제외되어야 함
    logging.debug("디버그 로그")  # 화면에는 INFO 이상만

    assert pump(gui, lambda: "작업 스레드 로그" in _log_text(gui), timeout=5)
    text = _log_text(gui)
    assert "라이브러리 로그" not in text
    assert "디버그 로그" not in text
    assert str(gui.log_text.cget("state")) == "disabled"  # 사용자가 편집할 수 없음


# ──────────────────────────────────────────────────────────────
# 전체 흐름: GUI → MainAPP → 파이프라인 → 결과 파일
# ──────────────────────────────────────────────────────────────

def test_gui_runs_full_pipeline(make_gui, dialogs, pipeline_workspace):
    from app import MainAPP

    ws = pipeline_workspace
    app = MainAPP()
    gui = make_gui(app._process_callback)
    app.gui = gui

    gui.paths["coord"].set(str(ws["coord"]))
    gui.paths["struct"].set(str(ws["struct"]))
    gui.paths["rail"].set(str(ws["rail"]))
    gui.seg_input.set("1")
    assert gui.lbl_km_info.cget("text").startswith("▶ 선택 구간 위치: Seg 1 (0.000k ~")

    gui.btn_run.invoke()
    assert pump(gui, lambda: dialogs.calls, timeout=120), "파이프라인이 시간 안에 끝나지 않음"
    assert dialogs.kinds() == ["info"], dialogs.calls

    out = ws["out"]
    assert (out / "obj" / "segment_1.obj").stat().st_size > 0
    assert (out / "csv" / "segment_1.csv").stat().st_size > 0
    assert not (out / "obj" / "segment_2.obj").exists()  # 선택하지 않은 구간은 건너뜀
    assert pump(gui, lambda: "전체 작업 완료" in _log_text(gui), timeout=5)
    assert "Segment 1 모든 작업 완료" in _log_text(gui)


def test_visualization_runs_on_main_thread(make_gui, dialogs, pipeline_workspace, monkeypatch):
    """시각화를 켜면 PyVista 창이 작업 스레드가 아닌 메인 스레드에서 세그먼트별로 열려야 함"""
    import sys
    import types
    from app import MainAPP

    shown = []

    class FakePlotter:
        @staticmethod
        def plot_multiple_meshes(items, title=None):
            shown.append((title, threading.current_thread() is threading.main_thread(),
                          [item[3] for item in items]))

    monkeypatch.setitem(sys.modules, "plot.plot", types.SimpleNamespace(MeshPlotter=FakePlotter))

    ws = pipeline_workspace
    app = MainAPP()
    gui = make_gui(app._process_callback)
    gui.paths["coord"].set(str(ws["coord"]))
    gui.paths["struct"].set(str(ws["struct"]))
    gui.seg_input.set("1, 2")
    gui.is_visible.set(True)

    gui.btn_run.invoke()
    assert pump(gui, lambda: dialogs.calls, timeout=120), "파이프라인이 시간 안에 끝나지 않음"
    assert dialogs.kinds() == ["info"], dialogs.calls
    assert [(t, main) for t, main, _ in shown] == [("Segment 1", True), ("Segment 2", True)]
    assert "Clipped Terrain" in shown[0][2]


def test_visualization_failure_does_not_break_run(make_gui, dialogs, monkeypatch):
    """시각화 창 오류는 로그만 남기고 작업 완료 처리는 계속"""
    import sys
    import types

    class BrokenPlotter:
        @staticmethod
        def plot_multiple_meshes(items, title=None):
            raise RuntimeError("no OpenGL")

    monkeypatch.setitem(sys.modules, "plot.plot", types.SimpleNamespace(MeshPlotter=BrokenPlotter))

    def fake_process(inputdata):
        inputdata['on_visualize'](1, [])

    gui = make_gui(fake_process)
    gui.is_visible.set(True)
    monkeypatch.setattr(gui, "_collect_inputdata", lambda: {'segs': [1], 'is_visible': True})
    gui.btn_run.invoke()
    assert pump(gui, lambda: dialogs.calls, timeout=10)
    assert dialogs.kinds() == ["info"]
    assert pump(gui, lambda: "Segment 1 시각화 실패" in _log_text(gui), timeout=5)


def test_option_dialog_portal_settings(make_gui, dialogs):
    gui = make_gui()
    win, e, combo, apply_btn = _open_option_window(gui)
    # 기본값: 저장소에 포함된 갱문 템플릿, 토피 1.0 m, 1:1.5
    assert win.portal_var.get()
    assert e["portal_cover"].get() == "1.0" and e["portal_slope"].get() == "1.5"
    assert e["portal_setback"].get() == "1.0"
    assert win.lining_var.get()
    _set_entry(e["portal_slope"], "0")
    apply_btn.invoke()
    assert dialogs.kinds() == ["error"] and win.winfo_exists()

    _set_entry(e["portal_slope"], "1.2")
    _set_entry(e["portal_cover"], "2")
    _set_entry(e["portal_setback"], "0.5")
    win.portal_var.set(False)
    win.lining_var.set(False)
    apply_btn.invoke()
    assert not win.winfo_exists()
    assert gui.portal == PortalSpec(cover=2.0, slope_ratio=1.2, setback=0.5, lining=False)
    assert not gui.portal.enabled


def test_option_dialog_tunnel_kind(make_gui, dialogs):
    gui = make_gui()
    win, e, combo, apply_btn = _open_option_window(gui)
    assert win.combo_tunnel.get() == PortalSpec.KINDS["single"]
    win.combo_tunnel.set(PortalSpec.KINDS["hsr_d5"])
    _set_entry(e["portal_cover"], "2")
    apply_btn.invoke()
    assert not win.winfo_exists()
    p = gui.portal
    assert p.kind == "hsr_d5" and p.enabled and p.cover == 2.0
    assert p.mirror_end and p.track_spacing == 5.0
    assert os.path.isfile(p.lining_template) and os.path.isfile(p.texture)

    # 다시 열면 형식 유지, 갱문을 끄면 형식만 기억
    win, e, combo, apply_btn = _open_option_window(gui)
    assert win.combo_tunnel.get() == PortalSpec.KINDS["hsr_d5"]
    win.portal_var.set(False)
    apply_btn.invoke()
    assert gui.portal.kind == "hsr_d5" and not gui.portal.enabled


def test_auto_yard_ranges_fills_entry(make_gui, tmp_path):
    from tests.test_track_input import _yard_rail_lines
    gui = make_gui()
    rail = tmp_path / "rail_info.txt"
    rail.write_text("\n".join(_yard_rail_lines()) + "\n", encoding="utf-8")
    gui.paths["rail"].set(str(rail))
    gui.exclude_rails.set("9")
    assert gui._auto_yard_ranges() == [(750.0, 1250.0)]
    assert gui.yard_ranges.get() == "750-1250"


def test_option_dialog_utype_settings(make_gui, dialogs):
    gui = make_gui()
    win, e, combo, apply_btn = _open_option_window(gui)
    assert (e["utype_wall"].get(), e["utype_protrusion"].get()) == ("0.6", "1.0")
    assert win.utype_var.get()
    _set_entry(e["utype_wall"], "0")
    apply_btn.invoke()
    assert dialogs.kinds() == ["error"] and win.winfo_exists()

    _set_entry(e["utype_wall"], "0.8")
    _set_entry(e["utype_protrusion"], "1.2")
    assert (e["box_haunch_w"].get(), e["pillar_width"].get(), e["pillar_spacing"].get()) == ("0.4", "0.4", "3.0")
    assert win.u_linear_var.get()
    _set_entry(e["box_haunch_w"], "1.2")
    _set_entry(e["pillar_width"], "0")
    win.u_linear_var.set(False)
    win.utype_var.set(False)
    apply_btn.invoke()
    assert not win.winfo_exists()
    assert gui.utype == UTypeSpec(enabled=False, wall_thickness=0.8, protrusion=1.2, box_haunch_w=1.2,
                                  pillar_width=0.0, u_linear=False)


def test_option_window_tabs_fit_small_screen(make_gui):
    """옵션 창은 탭 7개(선로설정·좌표기준점·토공·측구·교량·터널·건물)로 나뉘고 1366x768 화면에 들어가는 크기"""
    win, e, combo, apply_btn = _open_option_window(make_gui())
    nb = win.notebook
    assert [nb.tab(t, "text") for t in nb.tabs()] == ["선로설정", "좌표기준점", "토공", "측구", "교량", "터널", "건물"]
    win.update_idletasks()
    assert win.winfo_reqwidth() < 900 and win.winfo_reqheight() < 700
    # 다른 탭의 입력 칸도 그대로 접근·적용 가능
    assert {"track_width", "portal_cover", "box_wall", "rahmen_block", "stbox_width"} <= set(e)


def test_option_window_building(make_gui, monkeypatch):
    gui = make_gui()
    assert gui.building == BuildingSpec() and "건물: 없음" in gui.lbl_options.cget("text")
    win, e, _, apply_btn = _open_option_window(gui)
    win.building_path.set("korea.osm.pbf")
    for key, value in (("building_distance", "2000"), ("building_height", "10"), ("building_level", "2.8")):
        e[key].delete(0, "end")
        e[key].insert(0, value)
    win.stations_var.set(True)
    errors = []
    monkeypatch.setattr(main_ui.messagebox, "showerror", lambda *a, **k: errors.append(a))
    apply_btn.invoke()
    assert errors and win.winfo_exists() and gui.building == BuildingSpec()   # 거리 한도 초과
    e["building_distance"].delete(0, "end")
    e["building_distance"].insert(0, "400")
    apply_btn.invoke()
    assert gui.building == BuildingSpec("korea.osm.pbf", True, 400.0, 10.0, 2.8, stations=True)
    assert "건물: 생성" in gui.lbl_options.cget("text")


# ──────────────────────────────────────────────────────────────
# 메인 창: 배치, 진행률, 옵션 요약, 로그
# ──────────────────────────────────────────────────────────────

def test_main_window_keeps_run_button_visible_when_small(make_gui):
    gui = make_gui()
    gui.root.deiconify()
    gui.root.update()
    width, height = gui.root.minsize()
    assert gui.root.winfo_reqheight() < 700
    gui.root.geometry(f"{width}x{height}")
    assert pump(gui, lambda: gui.root.winfo_height() == height, timeout=5)
    bottom = gui.btn_run.winfo_rooty() - gui.root.winfo_rooty() + gui.btn_run.winfo_height()
    assert gui.btn_run.winfo_height() >= gui.btn_run.winfo_reqheight() and bottom <= height


def test_progress_and_status(make_gui, dialogs, coord_file, struct_file):
    step = threading.Event()

    def callback(inputdata):
        inputdata['on_progress'](1, 3, 7)
        step.wait(10)
        inputdata['on_progress'](3, 3, None)

    gui = make_gui(callback)
    _fill_valid_paths(gui, coord_file, struct_file)
    assert gui.lbl_status.cget("text") == "대기 중"
    gui.btn_run.invoke()
    assert pump(gui, lambda: gui.lbl_status.cget("text") == "세그먼트 7 처리 중 (2/3)", timeout=5)
    assert (float(gui.progress.cget("value")), float(gui.progress.cget("maximum"))) == (1, 3)
    # 작업 중 종료는 확인을 받고, 아니오면 창 유지
    dialogs.askyesno_answer = False
    gui._quit()
    assert dialogs.kinds() == ["ask"] and gui.root.winfo_exists()
    step.set()
    assert pump(gui, lambda: "info" in dialogs.kinds(), timeout=5)
    assert gui.lbl_status.cget("text").startswith("완료") and not gui._running


def test_failure_status(make_gui, dialogs, coord_file, struct_file):
    def callback(inputdata):
        raise RuntimeError("x")
    gui = make_gui(callback)
    _fill_valid_paths(gui, coord_file, struct_file)
    gui.btn_run.invoke()
    assert pump(gui, lambda: "error" in dialogs.kinds(), timeout=5)
    assert gui.lbl_status.cget("text").startswith("실패") and float(gui.progress.cget("value")) == 0


def test_option_summary_follows_option_window(make_gui):
    gui = make_gui()
    assert "단선 · 트랙 폭 8 m" in gui.lbl_options.cget("text")
    win, e, combo, apply_btn = _open_option_window(gui)
    combo.set("복선-하선")
    combo.event_generate("<<ComboboxSelected>>")
    e["track_distance"].config(state="normal")
    _set_entry(e["track_distance"], "4.8")
    win.portal_var.set(False)
    apply_btn.invoke()
    text = gui.lbl_options.cget("text")
    assert "복선-하선 D=4.8 m" in text and "터널: 없음" in text


def test_log_colors_and_clear(make_gui):
    gui = make_gui()
    logging.warning("경고 로그")
    logging.error("오류 로그")
    assert pump(gui, lambda: "오류 로그" in _log_text(gui), timeout=5)
    ranges = gui.log_text.tag_ranges
    assert "경고 로그" in gui.log_text.get(*ranges("warning")[:2])
    assert "오류 로그" in gui.log_text.get(*ranges("error")[:2])
    gui._clear_log()
    assert _log_text(gui).strip() == "" and str(gui.log_text.cget("state")) == "disabled"


# ──────────────────────────────────────────────────────────────
# 설정 저장·불러오기
# ──────────────────────────────────────────────────────────────

def test_last_settings_restored_on_next_start(make_gui, coord_file, struct_file):
    gui = make_gui()
    _fill_valid_paths(gui, coord_file, struct_file, segs="2")
    gui.exclude_rails.set("110")
    gui.track_type, gui.track_distance = "복선-하선", 4.8
    gui.bridge = BridgeSpec(kind="hsr")
    expected = gui._settings_state()
    gui._quit()

    again = make_gui()
    assert again._settings_state() == expected
    assert "Seg 2" in again.lbl_km_info.cget("text")
    assert "복선-하선 D=4.8 m" in again.lbl_options.cget("text")


def test_broken_last_settings_starts_with_defaults(make_gui):
    from ui import settings
    os.makedirs(os.path.dirname(config.SETTINGS_FILE))
    with open(config.SETTINGS_FILE, "w") as f:
        f.write("{broken")
    gui = make_gui()
    assert gui._settings_state() == {**settings.defaults(), "is_visible": False}
    assert pump(gui, lambda: "복원하지 못해" in _log_text(gui), timeout=5)


def test_save_load_and_reset_settings_file(make_gui, dialogs, monkeypatch, tmp_path, coord_file, struct_file):
    gui = make_gui()
    _fill_valid_paths(gui, coord_file, struct_file, segs="1")
    gui.track_width = 9.5
    path, asked = str(tmp_path / "노선.json"), []
    monkeypatch.setattr(main_ui.filedialog, "asksaveasfilename", lambda **k: asked.append(1) or path)
    monkeypatch.setattr(main_ui.filedialog, "askopenfilename", lambda **k: path)
    gui._save_settings()
    assert gui.root.title().endswith("- 노선.json")
    gui.track_width = 10.0
    gui._save_settings()  # 두 번째는 묻지 않고 같은 파일에
    assert len(asked) == 1
    expected = gui._settings_state()

    dialogs.askyesno_answer = True
    gui._reset_settings()
    assert gui.track_width == 8.0 and gui.paths["coord"].get() == "" and gui.settings_path == ""
    assert gui.lbl_km_info.cget("text") == gui.KM_HINT
    gui._load_settings()
    assert gui._settings_state() == expected and gui.settings_path == path

    # 잘못된 파일이면 지금 설정을 그대로 둠
    with open(path, "w") as f:
        f.write("{}")
    gui._load_settings()
    assert dialogs.kinds()[-1] == "error" and gui._settings_state() == expected


def test_loading_settings_warns_about_missing_files(make_gui, monkeypatch, tmp_path, coord_file, struct_file):
    from ui import settings
    detail = tmp_path / "세부.xlsx"
    gui = make_gui()
    _fill_valid_paths(gui, coord_file, struct_file)
    gui.bridge = BridgeSpec(detail_path=str(detail))
    settings.save(tmp_path / "s.json", gui._settings_state())
    warned = []
    monkeypatch.setattr(main_ui.messagebox, "showwarning", lambda title, msg, **k: warned.append(msg))
    monkeypatch.setattr(main_ui.filedialog, "askopenfilename", lambda **k: str(tmp_path / "s.json"))
    gui._load_settings()
    assert len(warned) == 1 and "세부.xlsx" in warned[0]
    with pytest.raises(ValueError, match="구조물 세부 xlsx"):  # 조용히 빠진 채 실행되지 않음
        gui._collect_inputdata()
