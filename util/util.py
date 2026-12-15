import numpy as np

def interpolate_z(orig_tri, p_2d):
    """원래 삼각형 평면 위의 (x, y)에 대응하는 정밀한 Z값을 계산"""
    p1, p2, p3 = orig_tri
    # 평면의 법선 벡터 (Normal Vector)
    v1 = p2 - p1
    v2 = p3 - p1
    n = np.cross(v1, v2)
    # 평면 방정식: a(x-x1) + b(y-y1) + c(z-z1) = 0
    # z = z1 - (a(x-x1) + b(y-y1)) / c
    if abs(n[2]) < 1e-9: return p1[2]  # 수직 평면 예외 처리
    z = p1[2] - (n[0] * (p_2d[0] - p1[0]) + n[1] * (p_2d[1] - p1[1])) / n[2]
    return z

def get_stations(all_coords, partitial_coords):
    """all_coords에서 partitial_coords 길이의 측점리스트 얻기"""
    stations = []
    for coord in partitial_coords:
        # 전체 all_coords에서 현재 partitial_coords 인덱스를 찾음
        idx = all_coords.index(coord)
        station = idx * 25  # 25m 간격
        stations.append(station)
    return stations

def get_earthwork_sections(seg_coords, stations, structure_list):
    """토공구간 섹션 반환 함수
    \n입력 예시
    seg_coords = [A,B,C,D,E,F]\n
    stations = [0,25,50,75,100,125]\n
    structure_list에 stations 50~75가 교량이라고 정의되어 있다면:\n
    \n출력:
        [\n{"name":"토공구간_2", "coords":[A,B]},{"name":"토공구간_last", "coords":[E,F]}\n]
    """

    sections = []
    current_section = []
    current_indices = []

    for i, (coord, station) in enumerate(zip(seg_coords, stations)):
        if is_bridge_tunnel(station, structure_list):
            if current_section:
                sections.append({
                    "name": f"토공구간_{i}",
                    "coords": current_section,
                    "indices": current_indices
                })
                current_section = []
                current_indices = []
        else:
            current_section.append(coord)
            current_indices.append(i)

    if current_section:
        sections.append({
            "name": "토공구간_last",
            "coords": current_section,
            "indices": current_indices
        })

    return sections



_MIN_GAP = 0.5  # 기존 측점과 이보다 가까운 경계점은 추가하지 않음 (퇴화 삼각형 방지)


def _structures(structure_list):
    return list(structure_list.get('bridge', [])) + list(structure_list.get('tunnel', []))


def earthwork_sample_params(stations, indices, structure_list):
    """토공 구간을 양옆 구조물(교량/터널) 경계까지 늘린 보간 파라미터를 반환

    토공 구간은 구조물에 속하지 않는 25 m 측점만으로 만들어지므로
    실제 토공 시작/끝(구조물 경계)보다 최대 25 m 짧고,
    짧은 토공 구간은 점이 1~3개뿐이라 사면을 만들 수 없었습니다.
    구조물 경계 측점의 위치를 앞뒤 측점 사이에서 선형 보간해 끝점으로 추가합니다.

    반환: [(i0, i1, t), ...]  → 점 = p[i0] + (p[i1] - p[i0]) * t
    """
    params = [(i, i, 0.0) for i in indices]
    if not indices:
        return params
    structures = _structures(structure_list)
    first, last = indices[0], indices[-1]

    # 앞쪽: 직전 측점이 속한 구조물의 끝
    if first > 0:
        s0, s1 = stations[first - 1], stations[first]
        ends = [end for _, start, end in structures if start <= s0 <= end]
        if ends:
            b = max(ends)
            if s0 <= b < s1 - _MIN_GAP:
                params.insert(0, (first - 1, first, (b - s0) / (s1 - s0)))

    # 뒤쪽: 다음 측점이 속한 구조물의 시작
    if last < len(stations) - 1:
        s0, s1 = stations[last], stations[last + 1]
        starts = [start for _, start, end in structures if start <= s1 <= end]
        if starts:
            b = min(starts)
            if s0 + _MIN_GAP < b <= s1:
                params.append((last, last + 1, (b - s0) / (s1 - s0)))
    return params


def interpolate_points(points, params):
    """earthwork_sample_params 결과로 점 목록을 보간"""
    out = []
    for i0, i1, t in params:
        p0 = np.asarray(points[i0], dtype=np.float64)
        if t == 0.0:
            out.append(p0)
        else:
            p1 = np.asarray(points[i1], dtype=np.float64)
            out.append(p0 + (p1 - p0) * t)
    return out


def is_bridge_tunnel(sta, structure_list):
    """sta가 교량/터널/토공 구간에 해당하는지 구분하는 함수"""
    for name, start, end in structure_list['bridge']:
        if start <= sta <= end:
            return True

    for name, start, end in structure_list['tunnel']:
        if start <= sta <= end:
            return True

    return False

def try_parse_int(value, default=0):
    try:
        return int(value)
    except (ValueError, TypeError):
        return default


def try_parse_float(value, default=0.0):
    try:
        return float(value)
    except (ValueError, TypeError):
        return default