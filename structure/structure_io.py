import logging

import pandas as pd

# 시트 이름, 열 이름 접두사
_SHEETS = (("bridge", "교량", "br"), ("tunnel", "터널", "tn"))
# U형 구조물 (선택 시트): 이름, 시작측점, 끝측점, 연장, 선로 번호(비우면 0 = 본선)
UTYPE_SHEET = "U형"
# 개착 박스 (선택 시트): U형 시트와 같은 열 + 6번째 열 내공 높이(레일면 기준 m, 비우면 옵션 값)
BOX_SHEET = "개착박스"
# 라멘 정거장 (선택 시트): U형 시트와 같은 열 (선로 번호 = 그 선로를 포함하는 정거장 선로 묶음)
RAHMEN_SHEET = "라멘"
_SHEET_LABEL = {UTYPE_SHEET: "U형 구조물", BOX_SHEET: "개착 박스", RAHMEN_SHEET: "라멘 정거장"}


class StructureLoader:
    def load(self, structurefilepath):
        logging.debug("구조물 파일 읽기")
        return self.parse_structure(structurefilepath)

    def parse_structure(self, filepath):
        structure_list = {'bridge': [], 'tunnel': []}
        for key, sheet, p in _SHEETS:
            df = pd.read_excel(filepath, sheet_name=sheet, header=None)
            if df.empty:  # 구조물이 없는 시트
                continue
            df = df.iloc[:, :4]
            df.columns = [f'{p}_NAME', f'{p}_START_STA', f'{p}_END_STA', f'{p}_LENGTH'][:df.shape[1]]
            for _, row in df.iterrows():
                structure_list[key].append((row[f'{p}_NAME'], row[f'{p}_START_STA'], row[f'{p}_END_STA']))
        for key, sheet in (('utype', UTYPE_SHEET), ('box', BOX_SHEET), ('rahmen', RAHMEN_SHEET)):
            items = self.parse_utype(filepath, sheet)
            if items:
                structure_list[key] = items
        return structure_list

    @staticmethod
    def parse_utype(filepath, sheet=UTYPE_SHEET):
        """`U형`(또는 `개착박스`, `라멘`) 시트 (없으면 빈 목록): [(이름, 시점, 종점, 선로 번호)]

        개착박스 시트는 6번째 열(내공 높이)이 있는 줄만 (이름, 시점, 종점, 선로 번호, 내공 높이)"""
        try:
            df = pd.read_excel(filepath, sheet_name=sheet, header=None)
        except ValueError:  # 시트 없음
            return []
        out = []
        for row in df.itertuples(index=False):
            row = list(row)
            try:
                s, e = float(row[1]), float(row[2])
            except (IndexError, TypeError, ValueError):
                continue  # 머리글·빈 줄
            rail = row[4] if len(row) > 4 and pd.notna(row[4]) else 0
            item = (row[0], s, e, int(rail))
            if sheet == BOX_SHEET and len(row) > 5 and pd.notna(row[5]):
                try:
                    item += (float(row[5]),)
                except (TypeError, ValueError):
                    pass
            out.append(item)
        if out:
            logging.info(f"구조물표 {_SHEET_LABEL[sheet]} {len(out)}개")
        return out


# 교량 정의 xlsx (BridgeSpec.detail_path): 머리글 1줄 + 교량이름, 시작측점, 끝측점, 상부형식, 경간구성, 선로 번호(선택)
BRIDGE_DETAIL_SHEET = "교량구간"


def parse_bridge_detail(filepath, sheet=BRIDGE_DETAIL_SHEET):
    """교량 정의 `교량구간` 시트 → [(교량이름, 시점, 종점, 상부형식, 경간구성[, 선로 번호])] (시트가 없으면 첫 시트)"""
    try:
        df = pd.read_excel(filepath, sheet_name=sheet, header=None)
    except ValueError:
        df = pd.read_excel(filepath, sheet_name=0, header=None)
    out = []
    for row in df.itertuples(index=False):
        row = list(row) + [None] * 5
        try:
            s, e = float(row[1]), float(row[2])
        except (TypeError, ValueError):
            continue  # 머리글·빈 줄
        if pd.isna(s) or pd.isna(e):
            continue
        item = (row[0], s, e, None if pd.isna(row[3]) else row[3], None if pd.isna(row[4]) else row[4])
        if not pd.isna(row[5]):  # 선로 번호 (비우면 교량 안 모든 선로 묶음)
            item += (row[5],)
        out.append(item)
    logging.info(f"교량 정의 {len(out)}줄 ({filepath})")
    return out


def _number(v):
    """정수 측점은 정수로 (엑셀에서 1450.0 대신 1450)"""
    v = float(v)
    return int(v) if v.is_integer() else round(v, 3)


class StructureWriter:
    """구조물표를 입력과 같은 xlsx 형식으로 저장: `교량`/`터널` 시트, `이름, 시작측점, 끝측점, 연장` (헤더 없음)

    U형 구조물·개착 박스·라멘이 있으면 `U형`·`개착박스`·`라멘` 시트에 `이름, 시작측점, 끝측점, 연장, 선로 번호`"""

    def save(self, structure_list, path):
        with pd.ExcelWriter(path) as writer:
            for key, sheet, _ in _SHEETS:
                rows = [[name, _number(s), _number(e), _number(float(e) - float(s))]
                        for name, s, e in sorted(structure_list.get(key, []), key=lambda t: float(t[1]))]
                pd.DataFrame(rows).to_excel(writer, sheet_name=sheet, header=False, index=False)
            for key, sheet in (('utype', UTYPE_SHEET), ('box', BOX_SHEET), ('rahmen', RAHMEN_SHEET)):
                items = structure_list.get(key, [])
                if items:
                    rows = [[name, _number(s), _number(e), _number(float(e) - float(s)), int(rail), *extra]
                            for name, s, e, rail, *extra in sorted(items, key=lambda t: float(t[1]))]
                    width = max(len(r) for r in rows)
                    rows = [r + [None] * (width - len(r)) for r in rows]  # 내공 높이가 없는 줄은 빈 칸
                    pd.DataFrame(rows).to_excel(writer, sheet_name=sheet, header=False, index=False)
        return path
