import logging

import pandas as pd

# 시트 이름, 열 이름 접두사
_SHEETS = (("bridge", "교량", "br"), ("tunnel", "터널", "tn"))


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
        return structure_list


def _number(v):
    """정수 측점은 정수로 (엑셀에서 1450.0 대신 1450)"""
    v = float(v)
    return int(v) if v.is_integer() else round(v, 3)


class StructureWriter:
    """구조물표를 입력과 같은 xlsx 형식으로 저장: `교량`/`터널` 시트, `이름, 시작측점, 끝측점, 연장` (헤더 없음)"""

    def save(self, structure_list, path):
        with pd.ExcelWriter(path) as writer:
            for key, sheet, _ in _SHEETS:
                rows = [[name, _number(s), _number(e), _number(float(e) - float(s))]
                        for name, s, e in sorted(structure_list.get(key, []), key=lambda t: float(t[1]))]
                pd.DataFrame(rows).to_excel(writer, sheet_name=sheet, header=False, index=False)
        return path
