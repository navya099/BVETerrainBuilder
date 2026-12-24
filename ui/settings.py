"""메인 창·옵션 창 설정을 JSON 파일로 저장하고 읽기 (tkinter 와 무관)

파일 전체를 읽어 검증한 뒤 값을 돌려주므로, 잘못된 파일 때문에 설정이 일부만 바뀌지 않습니다.

- 없는 항목은 기본값, 모르는 항목은 경고 후 무시 (프로그램 버전이 달라도 읽을 수 있게)
- 저장소에 포함된 템플릿은 ``assets:`` 상대 경로 (프로그램 폴더를 옮겨도 유효)
- 설정 파일과 같은 폴더(아래)의 입력 파일은 ``./`` 상대 경로 (노선 폴더째 옮겨도 유효)
- 갱문은 옵션 창에서 고르는 값만 저장하고 템플릿 경로는 읽을 때 형식 이름으로 다시 정함
"""
import json
import logging
import math
import os
from dataclasses import MISSING, asdict, fields, replace

import config
from alignment.track_input import GeoReference
from corridor.cross_section import CrossSectionSpec
from structure.bridge import BridgeSpec
from structure.building import BuildingSpec
from structure.placement import PlacementSpec
from structure.portal import PortalSpec
from structure.utype import UTypeSpec

APP_NAME = "BVETerrainBuilder"
VERSION = 1
TRACK_TYPES = ("단선", "복선-하선", "복선-상선")
_ASSETS, _LOCAL = "assets:", "./"

INPUT_KEYS = ("coord", "struct", "rail")          # 파일 경로
TEXT_KEYS = ("exclude_rails", "yard_ranges", "segments")
_PORTAL_KEYS = ("cover", "slope_ratio", "setback", "widen_crown_max", "widen_step", "lining")


def default_portal(enabled=True, kind="single", **kwargs):
    """저장소 기본 갱문 템플릿 설정 (템플릿 파일이 없거나 끄면 미생성)

    kind 가 터널 세트 이름이면 그 세트의 갱문·라이닝을 쓴다 (끄면 형식만 기억).
    """
    if kind != "single":
        return PortalSpec.from_set(kind, **kwargs) if enabled else PortalSpec(kind=kind, **kwargs)
    start, end = config.DEFAULT_PORTAL_START_TEMPLATE, config.DEFAULT_PORTAL_END_TEMPLATE
    if enabled and os.path.isfile(start) and os.path.isfile(end):
        return PortalSpec(start_template=start, end_template=end, **kwargs)
    return PortalSpec(**kwargs)


def defaults():
    """프로그램 기본 설정 (메인 창 입력 + 옵션)"""
    template = config.DEFAULT_BRIDGE_TEMPLATE
    return {
        **{k: "" for k in INPUT_KEYS}, "exclude_rails": "", "yard_ranges": "", "segments": "16",
        "is_visible": True,
        "track_width": 8.0, "track_type": "단선", "track_distance": 4.3,
        "elevation_offset": config.DEFAULT_ELEVATION_OFFSET,
        "section": CrossSectionSpec(),
        "bridge": BridgeSpec(template_path=template if os.path.isfile(template) else ""),
        "portal": default_portal(), "utype": UTypeSpec(), "placement": PlacementSpec(), "georef": None,
        "building": BuildingSpec(),
    }


# ── 경로 ─────────────────────────────────────────────────────
def _relative(path, folder):
    """path 가 folder 안이면 '/' 구분 상대 경로, 아니면 None"""
    try:
        rel = os.path.relpath(os.path.abspath(path), os.path.abspath(folder))
    except ValueError:  # Windows: 드라이브가 다름
        return None
    if os.path.isabs(rel) or rel.split(os.sep)[0] == os.pardir:
        return None
    return rel.replace(os.sep, "/")


def _pack_path(path, base):
    if not path:
        return ""
    rel = _relative(path, config.ASSETS_DIR)
    if rel is not None:
        return _ASSETS + rel
    rel = _relative(path, base) if base else None
    return _LOCAL + rel if rel is not None else os.path.abspath(path)


def _unpack_path(text, base):
    for prefix, folder in ((_ASSETS, config.ASSETS_DIR), (_LOCAL, base)):
        if text.startswith(prefix):
            return os.path.normpath(os.path.join(folder, text[len(prefix):]))
    return text


# ── 저장 ─────────────────────────────────────────────────────
def save(path, state, relative=True, extra=None):
    """설정을 JSON 으로 저장. relative = 설정 파일 폴더 안의 입력 파일을 상대 경로로"""
    path = os.path.abspath(path)
    folder = os.path.dirname(path)
    base = folder if relative else None
    data = {"app": APP_NAME, "version": VERSION, **(extra or {})}
    for key, value in state.items():
        if key in INPUT_KEYS:
            value = _pack_path(value, base)
        elif key == "bridge":
            value = asdict(value)
            for k in ("template_path", "detail_path"):
                value[k] = _pack_path(value[k], base)
        elif key == "building":
            value = {**asdict(value), "path": _pack_path(value.path, base)}
        elif key == "portal":
            value = {"enabled": value.enabled, "kind": value.kind, **{k: getattr(value, k) for k in _PORTAL_KEYS}}
        elif hasattr(value, "__dataclass_fields__"):
            value = asdict(value)
        data[key] = value
    text = json.dumps(data, ensure_ascii=False, indent=2)
    os.makedirs(folder, exist_ok=True)
    tmp = path + ".tmp"  # 저장 도중 끊겨도 기존 파일이 깨지지 않게
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


# ── 읽기 ─────────────────────────────────────────────────────
def _check(name, value, like):
    """기본값 like 와 같은 종류인지 확인 (bool / 숫자 / 문자열)"""
    if isinstance(like, bool):
        ok = isinstance(value, bool)
    elif isinstance(like, (int, float)):
        ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        value = float(value) if ok else value
    else:
        ok = isinstance(value, str)
    if not ok:
        raise ValueError(f"'{name}' 값이 올바르지 않습니다: {value!r}")
    return value


def _values(name, data, like):
    """dict data 에서 like(이름 → 기본값)에 있는 항목만 검사해 꺼냄"""
    if not isinstance(data, dict):
        raise ValueError(f"'{name}' 항목이 올바르지 않습니다.")
    unknown = sorted(set(data) - set(like))
    if unknown:
        logging.warning(f"설정 파일: 모르는 항목 무시 ({name}: {', '.join(unknown)})")
    return {k: _check(f"{name}.{k}", v, like[k]) for k, v in data.items() if k in like}


def _spec(name, data, default):
    return replace(default, **_values(name, data, {f.name: getattr(default, f.name) for f in fields(default)}))


def _georef(data):
    if data is None:
        return None
    if not isinstance(data, dict):
        raise ValueError("'georef' 항목이 올바르지 않습니다.")
    data = {k: v for k, v in data.items() if not (k == "z" and v is None)}
    missing = [f.name for f in fields(GeoReference) if f.default is MISSING and f.name not in data]
    if missing:
        raise ValueError(f"좌표 기준점 값이 없습니다: {', '.join(missing)}")
    return GeoReference(**_values("georef", data, {f.name: 0.0 for f in fields(GeoReference)})).validate()


def load(path):
    """설정 파일을 읽어 (설정 dict, 원본 dict) 반환. 읽을 수 없거나 값이 잘못되면 ValueError

    입력·템플릿 파일이 없어진 것은 오류가 아님 → missing_files 로 확인
    """
    path = os.path.abspath(path)
    base = os.path.dirname(path)
    try:
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        raise ValueError(f"설정 파일을 읽을 수 없습니다: {e}") from e
    if not isinstance(data, dict) or data.get("app") != APP_NAME:
        raise ValueError("이 프로그램의 설정 파일이 아닙니다.")
    if not isinstance(data.get("version"), int) or data["version"] > VERSION:
        raise ValueError(f"지원하지 않는 설정 파일 버전입니다: {data.get('version')}")

    state = defaults()
    for key in (*INPUT_KEYS, *TEXT_KEYS, "is_visible", "track_width", "track_type", "track_distance",
                "elevation_offset"):
        if key in data:
            state[key] = _check(key, data[key], state[key])
    for key in INPUT_KEYS:
        state[key] = _unpack_path(state[key], base)
    if state["track_type"] not in TRACK_TYPES:
        raise ValueError(f"선로 타입이 올바르지 않습니다: {state['track_type']}")
    if state["track_width"] <= 0 or (state["track_type"] != "단선" and state["track_distance"] <= 0):
        raise ValueError("트랙 폭, 선로중심간격은 0보다 커야 합니다.")

    for key in ("section", "utype", "placement"):
        if key in data:
            state[key] = _spec(key, data[key], state[key]).validate()
    if "bridge" in data:
        b = _spec("bridge", data["bridge"], state["bridge"])
        b = replace(b, template_path=_unpack_path(b.template_path, base),
                    detail_path=_unpack_path(b.detail_path, base))
        # 파일 유무는 여기서 막지 않고 숫자·형식만 검사
        replace(b, template_path="", detail_path="").validate()
        state["bridge"] = b
    if "portal" in data:
        like = {"enabled": True, "kind": "", **{k: getattr(PortalSpec(), k) for k in _PORTAL_KEYS}}
        p = _values("portal", data["portal"], like)
        if p.get("kind", "single") not in PortalSpec.KINDS:
            raise ValueError(f"터널 형식이 올바르지 않습니다: {p['kind']}")
        state["portal"] = default_portal(**p).validate()
    if "building" in data:
        b = _spec("building", data["building"], state["building"])
        state["building"] = replace(b, path=_unpack_path(b.path, base)).validate()
    if "georef" in data:
        state["georef"] = _georef(data["georef"])
    return state, data


def missing_files(state):
    """설정에 적혀 있지만 지금은 없는 파일 [(이름, 경로)]"""
    b = state["bridge"]
    items = [("좌표 파일", state["coord"]), ("구조물 파일", state["struct"]), ("선로 정보", state["rail"]),
             ("교량 템플릿", "" if b.is_double else b.template_path), ("구조물 세부 xlsx", b.detail_path),
             ("건물 OSM 파일", state["building"].path if state["building"].enabled else "")]
    return [(name, p) for name, p in items if p and not os.path.isfile(p)]
