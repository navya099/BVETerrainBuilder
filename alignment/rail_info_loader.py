"""BVEParser 산출물 rail_info.txt 로더

한 줄 형식 (쉼표 구분):
    측점, 선로번호, x, y(평면), z(높이), visible, drawn
- visible: 이 블록에서 레일이 그려지는지 (.rail 시작 ~ .railend 전)
- drawn: 레일 오브젝트가 실제로 무언가를 그리는지 (빈 오브젝트면 0)

BVEParser가 선로 위치를 이미 절대좌표로 계산해 두었으므로
배선 스크립트를 다시 해석하거나 자선 기준으로 오프셋을 계산할 필요가 없습니다.
"""
import logging
from collections import defaultdict

from util.vector3 import Vector3
from .alignment import Alignment
from .rail import Rail


def is_rail_info(lines):
    """배선 파일이 rail_info.txt 형식인지 판별 (아니면 기존 BVE 배선 스크립트)"""
    for line in lines:
        line = line.strip()
        if not line or line.startswith(('#', ';')):
            continue
        if line.startswith(',;') or '.rail' in line.lower():
            return False
        parts = line.split(',')
        if len(parts) >= 5:
            try:
                [float(p) for p in parts[:5]]
                return True
            except ValueError:
                return False
    return False


class RailInfoLoader:
    """rail_info.txt → 선로번호별 Alignment 목록 (좌표 포함)"""

    # 다른 선로와 전 구간이 이 거리(m) 이내로 겹치면 같은 위치의 장식용 레일로 보고 제외
    DUPLICATE_TOL_M = 0.5

    def __init__(self, require_drawn=True):
        # drawn=0 인 레일은 벽·전주 배치용 등 보이지 않는 기준선이라 노반을 만들지 않음
        self.require_drawn = require_drawn

    def parse(self, lines):
        rows = defaultdict(list)
        occupied = defaultdict(list)  # 측점 → 이미 노반이 있는 선로 위치 [(x, y)]
        skipped = 0
        for line in lines:
            line = line.strip()
            if not line or line.startswith(('#', ';')):
                continue
            parts = [p.strip() for p in line.split(',')]
            try:
                station, rail_no = float(parts[0]), int(float(parts[1]))
                x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
                visible = int(float(parts[5])) if len(parts) > 5 else 1
                drawn = int(float(parts[6])) if len(parts) > 6 else 1
            except (ValueError, IndexError):
                skipped += 1
                continue
            if rail_no == 0:
                occupied[round(station, 3)].append((x, y))
                continue  # 0번 = 자선 (선형 파일에서 만듦)
            rows[rail_no].append((station, x, y, z, bool(visible) and (drawn or not self.require_drawn)))
        if skipped:
            logging.warning(f"rail_info에서 해석할 수 없는 {skipped}개 행을 건너뛰었습니다.")

        alignments = []
        duplicates = []
        for rail_no in sorted(rows):
            runs = self._split_runs(sorted(rows[rail_no], key=lambda r: r[0]))
            kept = []
            for run in runs:
                if self._overlaps_existing(run, occupied):
                    duplicates.append(f"{rail_no}번 {run[0][0]:.0f}~{run[-1][0]:.0f}")
                    continue
                kept.append(run)
                for station, x, y, _ in run:
                    occupied[round(station, 3)].append((x, y))
            runs = kept
            for k, run in enumerate(runs, start=1):
                name = f"선로{rail_no}" if len(runs) == 1 else f"선로{rail_no}-{k}"
                alignments.append(self._make_alignment(name, rail_no, run))
        if duplicates:
            logging.info(f"rail_info: 다른 선로와 같은 위치라 제외한 구간 {len(duplicates)}개 "
                         f"(통신·장식용 레일 등): {', '.join(duplicates[:5])}{' ...' if len(duplicates) > 5 else ''}")
        logging.info(f"rail_info: 선로 {len(rows)}개에서 연속 구간 {len(alignments)}개 로드")
        return alignments

    @classmethod
    def _overlaps_existing(cls, run, occupied):
        """구간의 모든 점이 같은 측점의 기존 선로 위치와 겹치는지"""
        for station, x, y, _ in run:
            others = occupied.get(round(station, 3), ())
            if not any((x - ox) ** 2 + (y - oy) ** 2 <= cls.DUPLICATE_TOL_M ** 2 for ox, oy in others):
                return False
        return True

    @staticmethod
    def _split_runs(rows):
        """그려지는 연속 블록을 하나의 구간으로 묶음

        그려지는 블록의 좌표는 그 블록 구간의 시작점이므로,
        마지막 그려지는 블록 다음 행(레일 끝점)까지 포함해야 끝 블록이 빠지지 않습니다.
        """
        runs, current = [], []
        for station, x, y, z, shown in rows:
            if shown:
                if current and station - current[-1][0] > 25.0 + 1e-6:
                    runs.append(current)  # 측점이 건너뛰면 끊음
                    current = []
                current.append((station, x, y, z))
            elif current:
                current.append((station, x, y, z))  # 끝점
                runs.append(current)
                current = []
        if current:
            runs.append(current)
        return [r for r in runs if len(r) >= 2]

    @staticmethod
    def _make_alignment(name, rail_no, run):
        raildata = []
        for station, x, y, z in run:
            rail = Rail(station=station, railindex=rail_no, rail_x=0.0, rail_y=0.0, object_index=0)
            rail.coord = Vector3(x, y, z)
            raildata.append(rail)
        al = Alignment.from_raildata(name, raildata)
        al.has_world_coords = True
        return al
