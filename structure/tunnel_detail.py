"""터널 세부 구간 (구조물 세부 xlsx `터널구간` 시트)

구조물표(구조물.xlsx)는 토공·교량·터널만 나누고, 터널 안 실제 구조는 세부 시트에 구간 행으로 적습니다.
  터널이름, 시작측점, 끝측점, 형식, 옵션, 선로 번호
형식:
  복선      — 복선 단면 (자동 확폭·분기 판별 안 함)
  확폭      — 복선 단면을 안쪽 선로 위치까지 넓힘 (폭·계단·기준선은 자동)
  단선병렬  — 본선과 상대 선로에 단선 터널 하나씩 (선로 번호 = 상대 선로, 비우면 자동)
  분기단선  — 그 선로(선로 번호, 필수)에 단선 터널 (본선 단면은 다른 행대로)
  개착      — 개착 박스 (옵션 = 내공 높이, 선로 번호 비우면 본선)
  U형       — U형 구조물 (선로 번호 비우면 본선)
세부 행이 없는 터널·행 사이 빈 구간은 자동 판별(벌어짐 분할·분기·확폭).
"""
import logging
import math
from dataclasses import dataclass

# 형식 → 내부 키
DOUBLE, WIDEN, PARALLEL, BRANCH, BOX, UTYPE = "double", "widen", "parallel", "branch", "box", "utype"
FORM_LABEL = {DOUBLE: "복선", WIDEN: "확폭", PARALLEL: "단선병렬", BRANCH: "분기단선", BOX: "개착", UTYPE: "U형"}
MAIN_FORMS = (DOUBLE, WIDEN, PARALLEL)  # 본선 터널 단면 (서로 겹치지 않음)
_ALIASES = {
    DOUBLE: ("복선", "복선터널", "double"),
    WIDEN: ("확폭", "확폭터널", "widen", "wide"),
    PARALLEL: ("단선병렬", "병렬단선", "단선", "단선2", "parallel", "single"),
    BRANCH: ("분기단선", "분기", "branch"),
    BOX: ("개착", "개착박스", "박스", "box"),
    UTYPE: ("u형", "u", "u타입", "u형구조물", "utype"),
}


def parse_tunnel_form(text):
    """형식 글자 → 내부 키 (모르면 None)"""
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return None
    key = str(text).strip().lower().replace(" ", "")
    return next((f for f, names in _ALIASES.items() if key in names), None)


@dataclass(frozen=True)
class TunnelSection:
    tunnel: str
    start: float
    end: float
    form: str
    rail: int = None      # 노선 .rail 번호 (단선병렬 = 상대 선로, 분기단선 = 그 선로, 개착·U형 = 놓을 선로)
    option: float = None  # 개착 내공 높이

    @property
    def label(self):
        rail = f" 선로 {self.rail}" if self.rail is not None else ""
        return f"{self.tunnel} {self.start:g}~{self.end:g} {FORM_LABEL[self.form]}{rail}"


def _int_or_none(v):
    if v is None or (isinstance(v, float) and math.isnan(v)) or str(v).strip() == "":
        return None
    return int(float(v))


def _float_or_none(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def sections_from_rows(rows):
    """`터널구간` 행 → [TunnelSection] (형식을 모르는 줄은 경고하고 뺌)"""
    out = []
    for row in rows:
        name, s, e, form_text, option, rail = (list(row) + [None] * 6)[:6]
        s, e = float(s), float(e)
        if e < s:
            s, e = e, s
        form = parse_tunnel_form(form_text)
        tag = f"터널구간 {name} {s:g}~{e:g}"
        if form is None:
            logging.warning(f"{tag}: 형식 '{form_text}' 를 몰라 뺍니다 "
                            f"(복선·확폭·단선병렬·분기단선·개착·U형).")
            continue
        try:
            rail = _int_or_none(rail)
        except (TypeError, ValueError):
            logging.warning(f"{tag}: 선로 번호 '{rail}' 가 숫자가 아니라 비웁니다.")
            rail = None
        if form == BRANCH and rail is None:
            logging.warning(f"{tag}: 분기단선은 선로 번호가 필요해 뺍니다.")
            continue
        if e - s < 1.0:
            continue
        out.append(TunnelSection(str(name).strip() if name is not None else "", s, e, form, rail,
                                 _float_or_none(option) if form == BOX else None))
    return out


def apply_tunnel_detail(structure_list, sections):
    """세부 구간을 구조물표에 반영한 새 구조물표

    - 개착·U형 행 → `box`·`utype` 목록 (본선 행은 그 구간을 터널에서 빼고, 남은 조각이 터널)
    - 복선·확폭·단선병렬·분기단선 행 → 터널 범위로 자른 `tunnel_detail` 목록 (갱문 빌더가 씀)
    행은 이름이 같은 터널, 없으면 행 가운데를 포함하는 터널에 붙임. 개착·U형은 터널 밖이어도 그대로 놓음."""
    tunnels = [(n, float(s), float(e)) for n, s, e in structure_list.get("tunnel", [])]
    out = {k: list(v) for k, v in structure_list.items()}
    box, utype, detail = [], [], []
    for sec in sections:
        hit = [t for t in tunnels if str(t[0]).strip() == sec.tunnel and t[1] < sec.end and t[2] > sec.start]
        if not hit:
            hit = [t for t in tunnels if t[1] <= (sec.start + sec.end) / 2 <= t[2]]
        if sec.form in (BOX, UTYPE):
            if hit:
                t = hit[0]
                a, b = max(sec.start, t[1]), min(sec.end, t[2])
                if a > sec.start + 0.5 or b < sec.end - 0.5:
                    logging.info(f"{sec.label}: 터널 {t[0]} 범위 밖 부분도 그대로 놓습니다.")
            item = (sec.tunnel or FORM_LABEL[sec.form], sec.start, sec.end, sec.rail or 0)
            if sec.form == BOX:
                box.append(item + ((sec.option,) if sec.option is not None else ()))
            else:
                utype.append(item)
            continue
        if not hit:
            logging.warning(f"{sec.label}: 구조물표에 맞는 터널이 없어 뺍니다.")
            continue
        t = hit[0]
        a, b = max(sec.start, t[1]), min(sec.end, t[2])
        if b - a < 1.0:
            continue
        if a > sec.start + 0.5 or b < sec.end - 0.5:
            logging.warning(f"{sec.label}: 터널 {t[0]} 범위({t[1]:g}~{t[2]:g})로 자릅니다.")
        detail.append(TunnelSection(t[0], a, b, sec.form, sec.rail, sec.option))
    # 본선 개착·U형 구간은 터널에서 뺌
    cuts = sorted((float(s), float(e)) for _, s, e, rail, *_ in box + utype if not rail)
    pieces = []
    for name, s, e in tunnels:
        parts = [(s, e)]
        for cs, ce in cuts:
            nxt = []
            for a, b in parts:
                if ce <= a or cs >= b:
                    nxt.append((a, b))
                    continue
                if cs - a >= 1.0:
                    nxt.append((a, cs))
                if b - ce >= 1.0:
                    nxt.append((ce, b))
            parts = nxt
        if parts != [(s, e)]:
            logging.info(f"터널 {name} {s:g}~{e:g}: 개착·U형 구간을 빼고 " +
                         (", ".join(f"{a:g}~{b:g}" for a, b in parts) or "남는 터널 없음"))
        pieces += [(name if len(parts) == 1 else f"{name}-{i}", a, b) for i, (a, b) in enumerate(parts, start=1)]
    # 터널 이름이 조각으로 나뉘었으면 세부 구간도 조각 이름으로 (조각 범위로 자름)
    clipped = []
    for sec in detail:
        for name, a, b in pieces:
            lo, hi = max(sec.start, a), min(sec.end, b)
            if hi - lo >= 1.0 and (name == sec.tunnel or name.startswith(f"{sec.tunnel}-")):
                clipped.append(TunnelSection(name, lo, hi, sec.form, sec.rail, sec.option))
    out["tunnel"] = pieces
    if box:
        out["box"] = sorted(box, key=lambda t: t[1])
    else:
        out.pop("box", None)
    if utype:
        out["utype"] = sorted(utype, key=lambda t: t[1])
    else:
        out.pop("utype", None)
    out["tunnel_detail"] = clipped
    counts = {}
    for sec in sections:
        counts[sec.form] = counts.get(sec.form, 0) + 1
    logging.info("터널구간: " + ", ".join(f"{FORM_LABEL[f]} {n}줄" for f, n in counts.items()))
    return out


def detailed_tunnels(structure_list, sections):
    """세부 행이 붙는 구조물표 터널 이름 (위치 보정에서 옮기거나 합치지 않음)"""
    tunnels = [(n, float(s), float(e)) for n, s, e in structure_list.get("tunnel", [])]
    names = set()
    for sec in sections:
        hit = [t for t in tunnels if str(t[0]).strip() == sec.tunnel and t[1] < sec.end and t[2] > sec.start]
        if not hit:
            hit = [t for t in tunnels if t[1] <= (sec.start + sec.end) / 2 <= t[2]]
        names |= {t[0] for t in hit}
    return names
