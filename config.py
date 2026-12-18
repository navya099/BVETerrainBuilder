"""전역 경로/설정 모듈

기존 코드 곳곳에 하드코딩되어 있던 경로(C:/temp/..., D:/도면/DEM/...)를 한 곳에 모았습니다.
기본값은 기존 동작과 동일하며, 환경변수로 덮어쓸 수 있습니다.

    BVE_OUTPUT_DIR : 결과물 루트 폴더 (기본값: C:/temp)
    BVE_DEM_DIR    : SRTM 30m DEM(.tif) 폴더 (기본값: D:/도면/DEM/stm30m)
"""
import os

OUTPUT_ROOT = os.environ.get("BVE_OUTPUT_DIR", "C:/temp")
DEM_FOLDER = os.environ.get("BVE_DEM_DIR", r"D:\도면\DEM\stm30m")

OBJ_DIR = os.path.join(OUTPUT_ROOT, "obj")
CSV_DIR = os.path.join(OUTPUT_ROOT, "csv")
DEM_DIR = os.path.join(OUTPUT_ROOT, "DEM")
SHP_DIR = os.path.join(OUTPUT_ROOT, "shp")
LOG_FILE = os.path.join(OUTPUT_ROOT, "bve_terrain_builder.log")

# 좌표계 (EPSG)
SRC_EPSG = 5186     # 입력 좌표 (Korea 2000 / Central Belt 2010)
DEM_EPSG = 4326     # DEM 좌표 (WGS84)

# 지형 표고 보정 (m): DEM 지반고에 더해 선로 표고 기준에 맞춤.
# 노선 표고를 실제 해발보다 높게(예: +100m) 설계한 경우 그 차이를 입력합니다.
DEFAULT_ELEVATION_OFFSET = 100.0
# 선로표고-DEM 차이의 추정값이 설정값과 이 이상 다르면 경고
ELEVATION_OFFSET_WARN_M = 30.0

# 샘플링 / 세그먼트 설정
BASE_INTERVAL_M = 25      # 원본 좌표 간격
SEGMENT_SPACING_M = 2000  # 세그먼트 중심점 간격
SEGMENT_BUFFER_M = 1000   # 세그먼트 중심점 기준 반경
# 세그먼트 안 트랙 점들의 측점 간격이 이보다 크면 서로 다른 구간으로 보고 끊어서 생성
# (곡선 노선이 세그먼트 범위를 나갔다 다시 들어오거나, 배선 선로가 끊겼다 다시 시작하는 경우)
MAX_TRACK_STATION_GAP_M = 100.0


def ensure_output_dirs():
    """출력 폴더가 없으면 생성합니다. (기존 파일은 삭제하지 않음)"""
    for path in (OUTPUT_ROOT, OBJ_DIR, CSV_DIR, DEM_DIR, SHP_DIR):
        os.makedirs(path, exist_ok=True)

# 옆 트랙과 겹치는 사면을 줄일 때 같은 노반으로 볼 높이 차이 (m). 이보다 높이가 다르면(입체교차 등) 사면을 그대로 둠
SLOPE_TRACK_LEVEL_TOL_M = 2.0
# 복선 노반 묶음: 본선과 옆 선로 노반 끝 사이 틈이 이 값 이하(선로 간격 <= 트랙 폭 + 이 값)면 노반 하나로 합침 (m)
TRACK_GROUP_GAP_M = 4.0
# 구내 노반 묶음 (옵션 측점 범위 안에서만): 승강장이 끼어 선로 간격이 벌어진 평탄한 정거장 구내도 노반 하나로.
# 바로 안쪽 선로와 높이 차가 YARD_LEVEL_TOL_M 이하이면 간격 YARD_GROUP_GAP_M 까지 묶음
YARD_GROUP_GAP_M = 30.0
YARD_LEVEL_TOL_M = 0.3
# 옆 선로를 찾는 최대 횡거 (m): 교량 형식 선택 등에서 상대 선로로 볼 범위
TRACK_PAIR_MAX_M = 200.0

# 코리더 사면 계산 시 측점마다 넘기는 지형 TIN 반경 (m). 가장 넓은 사면보다 커야 함
CORRIDOR_TIN_RADIUS_M = 200.0

# 세그먼트 객체(freeobj) 를 레일면 아래로 내리는 높이 (m). 트랙 좌표 z = 레일면, 노반면 = 레일면 - 이 값
RAIL_TO_FORMATION_M = 0.68

# 교량: 기본 표준 경간 (m), 교각·교대 기초를 지반 아래로 묻는 깊이 (m)
BRIDGE_DEFAULT_SPAN_M = 25.0
BRIDGE_FOOTING_EMBED_M = 1.0
# 기본 교량 템플릿 (저장소에 포함된 OpenBVE PSC 거더교 단선 CSV 객체, 텍스처는 같은 폴더)
ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
DEFAULT_BRIDGE_TEMPLATE = os.path.join(ASSETS_DIR, "bridge", "psc_girder_single.csv")
# 고속철도 복선 교량 템플릿 폴더 (복선교 / 단선교 L·R, 복선교 선로 간격 4.8 m)
HSR_BRIDGE_DIR = os.path.join(ASSETS_DIR, "bridge", "hsr")
HSR_BRIDGE_SPACING_M = 4.8
# 일반철도 복선 교량 (PSC 거더 복선교, 원점 = 왼쪽 선로, 선로 간격 4.3 m). 단선교는 기본 단선 템플릿(L)과 그 반전(R)
GEN_BRIDGE_DOUBLE_TEMPLATE = os.path.join(ASSETS_DIR, "bridge", "psc_girder_double.csv")
GEN_BRIDGE_SPACING_M = 4.3
# 라멘 정거장(라멘고가) 기본 치수 (m)
RAHMEN_BLOCK_M = 30.0       # 블록 길이
RAHMEN_COL_LONG_M = 10.0    # 기둥 진행 방향 간격
RAHMEN_COL_CROSS_M = 10.0   # 기둥 가로 방향 최대 간격
RAHMEN_COL_M = 1.2          # 기둥 단면 한 변
RAHMEN_SLAB_M = 1.0         # 슬래브 두께
RAHMEN_BEAM_M = 1.0         # 보 높이 (슬래브 아래)
RAHMEN_PARAPET_M = 1.0      # 방호벽 높이
RAHMEN_GROUP_GAP_M = 30.0   # 라멘 하나에 넣는 선로 사이 최대 간격 (승강장 포함)
# 터널 갱문 템플릿 (시점 / 좌우 반전된 종점용)
DEFAULT_PORTAL_START_TEMPLATE = os.path.join(ASSETS_DIR, "tunnel", "portal_start.csv")
DEFAULT_PORTAL_END_TEMPLATE = os.path.join(ASSETS_DIR, "tunnel", "portal_end.csv")
PORTAL_DEFAULT_COVER_M = 1.0
PORTAL_DEFAULT_SETBACK_M = 1.0  # 되메우기 사면을 갱문 경사 시점에서 터널 쪽으로 물린 거리
TUNNEL_WIDEN_STEP_M = 2.0  # 계단식 확폭: 확폭 터널 단면 폭이 이만큼 바뀔 때마다 단차 (0 = 연속 확폭)
PORTAL_SLOPE_REACH_M = 400.0  # 갱문에서 이 거리 안의 세그먼트만 갱구부 사면 클리핑 검사
