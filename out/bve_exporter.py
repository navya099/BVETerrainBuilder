import os

import config


class BVEExporter:
    @staticmethod
    def save_index_file(segments):
        """구간별 BVE 맵 파일용 구조물 정의(index) 파일로 저장"""
        start_index = 3000
        index_path = os.path.join(config.OBJ_DIR, "indexfile.txt")
        lines = []

        for idx, seg in enumerate(segments, start=1):
            # 🌟 [버그 수정] idx를 더해 세그먼트마다 고유 번호(3001, 3002...)를 부여합니다.
            index = start_index + idx
            line = f'.freeobj({index}) objpath/segment_{idx}.obj\n'
            lines.append(line)

        with open(index_path, "w", encoding="utf-8") as f:
            # 🌟 [버그 수정] 리스트 문자열 합치기 문법 교정
            f.writelines(lines)  # f.write("".join(lines)) 와 동일하며 더 깔끔합니다.

    @staticmethod
    def save_track_file(segments, stations, track_type, track_distance):
        """구간별 freeobj 맵 스크립트 명령어 파일로 저장"""
        start_index = 3000
        freeobj_path = os.path.join(config.OBJ_DIR, "freeobjfile.txt")

        # 선로 타입별 횡방향 오프셋(X) 결정
        x_offset = 0
        y_offset = -config.RAIL_TO_FORMATION_M  # 궤도 중심점 높이 보정값

        if track_type == '단선':
            x_offset = 0
        elif track_type == '복선-하선':
            x_offset = -track_distance / 2
        elif track_type == '복선-상선':
            x_offset = track_distance / 2

        lines = []
        for idx, seg in enumerate(segments, start=1):
            # 🌟 [버그 수정] 인덱스가 순차적으로 증가하도록 수정
            index = start_index + idx

            # station 리스트 범위 초과 방지 안전장치
            if idx - 1 < len(stations):
                current_station = stations[idx - 1]
                # BVE freeobj 구문 형식: 거리, .freeobj track번호; obj번호; X; Y; ...
                line = f'{current_station}, .freeobj 0; {index}; {x_offset:.2f}; {y_offset:.2f};\n'
                lines.append(line)

        # 🌟 [버그 수정] 파일 오픈을 루프 바깥으로 빼서 한 번에 쓰기 (덮어쓰기 방지)
        with open(freeobj_path, "w", encoding="utf-8") as f:
            f.writelines(lines)