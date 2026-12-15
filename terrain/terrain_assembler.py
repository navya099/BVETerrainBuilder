import logging

import numpy as np
from shapely import Polygon
from shapely.validation import explain_validity

from corridor.track_corridor import slope_edge_and_daylight
from terrain.terrain_modifyer import TerrainModifier


def daylight_polygon(slope_left, slope_right):
    """좌/우 사면 끝점(daylight)을 이어 지형을 잘라낼 평면 폴리곤 생성

    사면 메쉬의 마지막 열 = 사면 끝 n개
    """
    l_day = slope_edge_and_daylight(slope_left)[1]
    r_day = slope_edge_and_daylight(slope_right)[1]
    poly = Polygon(np.concatenate([l_day[:, :2], r_day[::-1, :2]]))
    # 사면 끝점이 꼬이면(옆 트랙에 맞춰 줄인 사면 등) 자기교차 폴리곤이 되므로 보정
    return poly if poly.is_valid else poly.buffer(0)

class TerrainAssembler:
    """트랙과 사면을 조립해 최종 결과를 생성하는 클래스"""

    def build(self, idx, slope_left_list, slope_right_list, terrain_mesh):
        """
        여러 토공 구간의 사면 리스트를 받아서
        각각 클리핑 후 최종 병합 결과를 반환
        """
        logging.debug(f"[Segment {idx}] TerrainAssembler 시작 (multi-section)")

        fixed_slopes_left = []
        fixed_slopes_right = []

        # 현재 지형을 누적 갱신
        current_terrain = terrain_mesh

        for section_idx, (slope_left, slope_right) in enumerate(zip(slope_left_list, slope_right_list), start=1):
            logging.debug(f"[Segment {idx}] Section {section_idx} 처리 시작")

            # 1. Daylight Points → Polygon 생성
            clipping_poly = daylight_polygon(slope_left, slope_right)

            logging.debug(
                f"[Segment {idx}] Section {section_idx} polygon bounds: {clipping_poly.bounds}, area: {clipping_poly.area}")
            logging.debug(
                f"[Segment {idx}] Section {section_idx} polygon valid: {clipping_poly.is_valid}, validity: {explain_validity(clipping_poly)}")

            # 2. 현재 지형을 클리핑
            terrain_modifier = TerrainModifier(current_terrain)
            clipped_terrain = terrain_modifier.clip(clipping_poly)

            # 3. 사면 용접(NOTE1. **더이상 사용 안함**)
            #fixed_slope_l = terrain_modifier.weld(slope_left)
            #fixed_slope_r = terrain_modifier.weld(slope_right)
            #대신 그냥 사면을 리스트에 저장
            fixed_slopes_left.append(slope_left)
            fixed_slopes_right.append(slope_right)

            # 다음 섹션은 클리핑된 결과를 이어받음
            current_terrain = clipped_terrain

            logging.debug(f"[Segment {idx}] Section {section_idx} 완료")

        logging.debug(f"[Segment {idx}] TerrainAssembler 전체 클리핑 완료")

        logging.debug(f"[Segment {idx}] TerrainAssembler 전체 병합 완료")

        return clipped_terrain, fixed_slopes_left, fixed_slopes_right
