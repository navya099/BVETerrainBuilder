import os

import meshio
import shapely
from shapely.ops import unary_union
import numpy as np

import config
from corridor.track_corridor import TrackCorridor, slope_edge_and_daylight
from corridor.track_group import ungrouped_runs
from coord.coord_sampler import CoordinateProcessor
import logging

from mesh.mesh_modifier import MeshModifier
from mesh.uvmapper import MeshUVMapper
from out.bvecsvexporter import BveCsvExporter
from out.output_manger import OutputExporter
from out.winding import face_up, to_world_winding
from corridor.abutment_cone import cones_at_abutments
from terrain.terrain_modifyer import TerrainModifier, snap_to_edges
from structure.building import mesh_footprints
from structure.portal import PortalBuilder
from slope.slope_overlap import track_footprint, trim_slopes_against_slopes, trim_slopes_against_tracks
from terrain.terrain_assembler import TerrainAssembler
from terrain.terrain_builder import TerrainBuilder


class SegmentProcessor:
    def __init__(self, dem_processor, xyz_list, structure_list, tracks, read_coords, track_width, section, track_type, track_distance,
                 elevation_offset=config.DEFAULT_ELEVATION_OFFSET, bridge_builder=None, bridge_pieces=None,
                 main_structure_list=None, portal_builder=None, portal_items=None, main_track_structure_list=None,
                 track_groups=None, track_structure_lists=None, utype_builder=None, utype_pieces=None,
                 building_builder=None, buildings=None):
        self.dem_processor = dem_processor
        self.xyz_list = xyz_list
        self.structure_list = structure_list
        self.tracks = tracks
        self.read_coords = read_coords
        self.track_width = track_width
        self.section = section
        self.track_type = track_type
        self.track_distance = track_distance
        self.elevation_offset = elevation_offset
        self.bridge_builder = bridge_builder
        self.bridge_pieces = bridge_pieces or []
        # 본선(첫 트랙)용 구조물 목록: 교대 쪽 토공 끝을 원추형 사면 자리만큼 물린 것
        self.main_structure_list = main_structure_list or structure_list
        # 본선 트랙(노반 면)을 만들지 않는 구조물 구간 (교량, 터널 + 갱문)
        self.main_track_structure_list = main_track_structure_list or structure_list
        # 갱문: {"owned": [갱문·사면을 이 세그먼트에 저장], "near": [지형 클리핑만], "ground_fn": DEM 지반고}
        self.portal_builder = portal_builder
        self.portal_items = portal_items or {}
        # 복선 노반 묶음 (corridor/track_group.TrackGroups): 본선에 묶인 선로는 자체 노반을 만들지 않음
        self.track_groups = track_groups
        # 상대 선로별 (코리더 구조물, 트랙 없는 구간): 선로마다 단선 터널 갱문이 있는 선로
        self.track_structure_lists = track_structure_lists or {}
        # U형 구조물 (structure/utype.UTypeBuilder): 이 세그먼트가 만들 조각, 지형은 벽 바깥 면 안쪽을 잘라냄
        self.utype_builder = utype_builder
        self.utype_pieces = utype_pieces or []
        # OSM 건물 (structure/building.BuildingBuilder): 이 세그먼트가 만들 건물
        self.building_builder = building_builder
        self.buildings = buildings or []


    def process_segment(self, idx, seg, is_visible=False, is_new_track=True, on_visualize=None):
        """세그먼트 처리 메서드 - 1개 지형에 모든 트랙 사면 반영"""

        # ── 1. 지형 1회 생성 ──────────────────────────────────────
        terrain_builder = TerrainBuilder(self.dem_processor, seg, self.elevation_offset)
        terrain_mesh = terrain_builder.build(idx)

        # ── 2. 모든 트랙의 사면을 누적 ───────────────────────────
        all_slope_lefts = []
        all_slope_rights = []
        slope_owners = []  # 각 사면(좌/우 쌍)이 속한 트랙 번호 (track_meshes 인덱스)
        track_slopes = {}  # 선로 번호 → 사면 쌍 인덱스 (원추형 사면 대상)
        track_meshes = []  # 시각화/저장용

        #트랙별 순회
        track_names = []
        if self.tracks:
            for track_idx, alignment in enumerate(self.tracks):
                track_no = next((rail.railindex for rail in alignment.raildata if rail), None) #선로번호 가져오기
                track_name = alignment.name #선로명
                track_rails = [(rail.station, rail.coord.x,rail.coord.y, rail.coord.z) for rail in alignment.raildata] #vector3객체를 x,y,z튜플로 변환
                seg_coords = CoordinateProcessor.filter_coords_by_segment(track_rails, seg) #전체 트랙에서 구간 분리

                logging.info(f'트랙: {track_name}, 선로번호: {track_no} 번 작업 시작')

                # 측점이 크게 건너뛴 곳에서 끊어 연속 구간별로 생성
                # (기존: 범위 밖으로 나갔다 들어온 두 구간을 범위 밖을 가로지르는 면으로 이어 붙임)
                runs = [r for r in CoordinateProcessor.split_by_station_gap(
                    seg_coords, config.MAX_TRACK_STATION_GAP_M) if len(r) >= 2]
                if track_idx > 0 and self.track_groups is not None and runs:
                    total = len(runs)
                    runs = [part for r in runs for part in ungrouped_runs(
                        r, self.track_groups.grouped(track_idx, [p[0] for p in r]))]
                    if total and not runs:
                        logging.info(f'트랙: {track_name} - Segment {idx} 전 구간이 본선 노반에 묶임 → 스킵')
                        continue
                if not runs:
                    logging.info(f'트랙: {track_name} - Segment {idx} 범위 내 좌표 부족 → 스킵')
                    continue
                if len(runs) > 1:
                    logging.info(f'트랙: {track_name} - Segment {idx} 범위 안에서 {len(runs)}개 구간으로 끊어 생성')

                for run_no, run in enumerate(runs, start=1):
                    label = track_name if len(runs) == 1 else f"{track_name} #{run_no}"
                    track_coords = [(x, y, z) for (station, x, y, z) in run]
                    track_stations = [station for (station, x, y, z) in run]
                    if track_idx == 0:
                        structures, no_track = self.main_structure_list, self.main_track_structure_list
                    else:
                        structures, no_track = self.track_structure_lists.get(
                            track_idx, (self.structure_list, self.structure_list))
                    track_mesh, slope_lefts, slope_rights = self._build_slopes_for_track(
                        idx, label, track_stations, track_coords, terrain_mesh, structures, no_track,
                        groups=self.track_groups if track_idx == 0 else None)
                    track_slopes.setdefault(track_idx, []).extend(
                        range(len(all_slope_lefts), len(all_slope_lefts) + len(slope_lefts)))
                    slope_owners.extend([len(track_meshes)] * len(slope_lefts))
                    track_meshes.append(track_mesh)
                    # 메쉬가 생성된 트랙만 이름을 기록해야 zip(track_meshes, track_names) 순서가 맞음
                    track_names.append(label)
                    all_slope_lefts.extend(slope_lefts)
                    all_slope_rights.extend(slope_rights)
        # ── 2-1. 옆 트랙과 겹치는 사면 정리 (기존 TODO: 사면끼리 클리핑) ──
        if all_slope_lefts and len(track_meshes) > 1:
            footprints = [track_footprint(tm) for tm in track_meshes]
            # 좌·우 사면을 한꺼번에: 마주 보는 두 트랙 사면(한쪽은 좌, 한쪽은 우)을 같이 봐야 함
            both, _ = trim_slopes_against_tracks(all_slope_lefts + all_slope_rights, slope_owners * 2, footprints)
            # 다른 트랙 사면과 엇갈리는 곳은 두 사면이 만나는 선에서 자름
            both, _ = trim_slopes_against_slopes(both, slope_owners * 2)
            all_slope_lefts, all_slope_rights = both[:len(all_slope_lefts)], both[len(all_slope_lefts):]

        # ── 2-2. 교대 주변 원추형 사면 (선로 토공 끝이 그 선로 교대 꼭대기 선에 닿는 곳) ──
        #       본선 + 교대를 따로 만드는 상대 선로(상·하선이 벌어진 교량)
        cones = []
        ground_fn = None
        cone_tracks = [0] + (self.bridge_builder.partner_tracks if self.bridge_builder is not None else [])
        if self.bridge_builder is not None and any(track_slopes.get(t) for t in cone_tracks):
            ground_fn = _terrain_sampler(terrain_mesh)
            for t in cone_tracks:
                ids = track_slopes.get(t, [])
                if ids:
                    cones += cones_at_abutments(self.section, [all_slope_lefts[i] for i in ids],
                                                [all_slope_rights[i] for i in ids],
                                                self.bridge_builder.abutment_crests(t), ground_fn,
                                                setback=self.bridge_builder.setback)
            if cones:
                logging.info(f"Segment {idx} 교대 원추형 사면 {len(cones)}개 생성")

        if not all_slope_lefts:
            logging.warning(f"Segment {idx}: 사면 없음 → 클리핑 없이 진행")
            clipped_terrain = terrain_mesh
            fixed_slope_lefts = []
            fixed_slope_rights = []
        else:
            # ── 3. 지형 클리핑 1회 (모든 트랙 사면 반영) ─────────────
            logging.info(f"Segment {idx} 지형 클리핑 시작 (사면 총 {len(all_slope_lefts)}개)")
            terrain_assembler = TerrainAssembler()
            clipped_terrain, fixed_slope_lefts, fixed_slope_rights = terrain_assembler.build(
                idx, all_slope_lefts, all_slope_rights, terrain_mesh
            )

        # ── 2-3. 터널 갱구부 사면 (지형 메쉬 기준, 세그먼트 밖은 DEM) ──
        portal_slopes, portal_polygons, portal_parts, portal_edges = [], [], [], []
        owned, near = self.portal_items.get("owned", []), self.portal_items.get("near", [])
        if self.portal_builder is not None and (owned or near):
            if ground_fn is None:
                ground_fn = _terrain_sampler(terrain_mesh)
            portal_ground = _with_fallback(ground_fn, self.portal_items.get("ground_fn"))
            seg_box = shapely.box(*seg)
            built = [(portal, *self.portal_builder.build_slopes(portal, portal_ground)) for portal in owned + near]
            # 가까운 두 갱문(선로마다 놓은 단선 갱문 등)의 둘레 사면이 겹치면 만나는 선에서 자름
            outers = [(k, outer) for k, (_, _, outer, _) in enumerate(built) if outer is not None]
            if len(outers) > 1:
                trimmed, _ = trim_slopes_against_slopes([m for _, m in outers], [k for k, _ in outers])
                cut = {k: m for (k, _), m in zip(outers, trimmed)}
            else:
                cut = {}
            for k, (portal, face, outer, poly) in enumerate(built):
                if poly is not None and poly.intersects(seg_box):
                    portal_polygons.append(poly)
                    if outer is not None:
                        portal_edges.append(slope_edge_and_daylight(outer)[1])
                if portal in owned:
                    portal_slopes += [m for m in (face, cut.get(k, outer)) if m is not None]
                    portal_parts += self.portal_builder.build_hood(portal)
            portal_parts = self.portal_builder.merge(portal_parts) if portal_parts else []
            if owned or portal_polygons:
                logging.info(f"Segment {idx} 갱문 {len(owned)}개, 갱구부 지형 클리핑 {len(portal_polygons)}개")
        portal_parts = [("Tunnel portal", p) for p in portal_parts]
        lining = self.portal_items.get("lining", [])
        if self.portal_builder is not None and lining:
            parts = [m for piece in lining for m in self.portal_builder.build_lining(piece)]
            portal_parts += [("Tunnel lining", p) for p in self.portal_builder.merge(parts)]
            logging.info(f"Segment {idx} 터널 내부 {sum(p[2] - p[1] for p in lining):.0f} m")

        utype_polygons = []
        if self.utype_builder is not None:
            utype_polygons = self.utype_builder.footprints(shapely.box(*seg))
            if self.utype_pieces:
                parts = [m for piece in self.utype_pieces for m in self.utype_builder.build(piece)]
                # 토공과 이어지는 끝: 깎기 사면·노반 횡단과 지반 사이를 날개벽으로 막음
                cut = [(np.asarray(m.points), np.vstack([c.data for c in m.cells if c.type == "triangle"]))
                       for m in fixed_slope_lefts + fixed_slope_rights + track_meshes
                       if m is not None and any(c.type == "triangle" for c in m.cells)]
                parts += [w for piece in self.utype_pieces for w in self.utype_builder.end_walls(piece, cut)]
                portal_parts += [("U-type", p) for p in PortalBuilder.merge(parts)]
                logging.info(f"Segment {idx} U형 구조물 {sum(p[2] - p[1] for p in self.utype_pieces):.0f} m")

        # 지형 클리핑은 한 번 할 때마다 지형 전체를 다시 만들므로 원추형·갱구부 사면·U형 구조물을 합쳐서 1회
        clip_polygons = [p for _, p in cones] + portal_polygons + utype_polygons
        if clip_polygons:
            clipped_terrain = TerrainModifier(clipped_terrain).clip(unary_union(clip_polygons))
        cone_meshes = [m for m, _ in cones]
        # 잘린 지형 경계를 사면 끝 선 높이에 맞춰 사면과 지형 사이 틈을 없앰
        edges = [slope_edge_and_daylight(m)[1] for m in (fixed_slope_lefts + fixed_slope_rights + cone_meshes)]
        clipped_terrain = snap_to_edges(clipped_terrain, edges + portal_edges)

        # ── 3-1. 교량 (지형은 원추형 사면 범위만 깎음, 자체 UV/재질 유지) ───────
        bridge_meshes, bridge_parts = [], []
        if self.bridge_builder is not None and self.bridge_pieces:
            for kind, part in self.bridge_builder.build(self.bridge_pieces):
                bridge_meshes.append(meshio.Mesh(part.vertices.copy(), [("triangle", part.faces)]))
                bridge_parts.append((kind, part))
            logging.info(f"Segment {idx} 교량 부재 {len(self.bridge_pieces)}개 배치")
        portal_meshes = [meshio.Mesh(p.vertices.copy(), [("triangle", p.faces)]) for _, p in portal_parts]

        # ── 3-1-1. OSM 건물 (노반·사면·교량·갱구부·U형과 겹치면 뺌) ───────
        building_parts = []
        if self.building_builder is not None and self.buildings:
            if ground_fn is None:
                ground_fn = _terrain_sampler(terrain_mesh)
            blockers = mesh_footprints(fixed_slope_lefts + fixed_slope_rights + track_meshes) + clip_polygons
            building_parts, made, skipped = self.building_builder.build(
                self.buildings, _with_fallback(ground_fn, self.portal_items.get("ground_fn")), blockers)
            logging.info(f"Segment {idx} 건물 {made}동 생성 (노반·사면·구조물과 겹쳐 제외 {skipped}동)")
        building_meshes = [meshio.Mesh(p.vertices.copy(), [("triangle", p.faces)]) for _, p in building_parts]

        # 🌟 [루나틱 코스 해방] 평행이동/회전 "직전"에 원본 상태에서 UV 맵을 1:1로 구워버림!
        logging.info(f"Segment {idx} 위성이미지 1:1 매칭 UV 맵 전개 중...")
        # 🌟 [지형 UV 전개 및 원본 BBox 획득]
        clipped_terrain, terrain_bbox = MeshUVMapper(clipped_terrain).generate_planar_uv()

        # ── 3-2. 사면 및 트랙 UV 분기 전개 ───────────────────────
        if not is_new_track:
            # [기존 노선 케이스] 지형의 BBox를 동기화하여 위성 사진 공유
            logging.info(f"Segment {idx} 기존 노선 모드: 사면 및 트랙에 위성 텍스처 투영")
            fixed_slope_lefts = [MeshUVMapper(sl).generate_planar_uv(target_bbox=terrain_bbox)[0] for sl in
                                 fixed_slope_lefts]
            fixed_slope_rights = [MeshUVMapper(sr).generate_planar_uv(target_bbox=terrain_bbox)[0] for sr in
                                  fixed_slope_rights]
            track_meshes = [MeshUVMapper(tm).generate_planar_uv(target_bbox=terrain_bbox)[0] for tm in track_meshes]
        else:
            # [신규 노선 케이스] 사면과 트랙에는 위성 UV를 주지 않음 (None 처리되거나 전용 UV 할당 가능)
            logging.info(f"Segment {idx} 신규 노선 모드: 사면 및 트랙 위성 텍스처 제외")
            fixed_slope_lefts = [MeshUVMapper(sl).generate_tiling_uv(tile_size_meters=1) for sl in
                                 fixed_slope_lefts]
            fixed_slope_rights = [MeshUVMapper(sr).generate_tiling_uv(tile_size_meters=1) for sr in
                                  fixed_slope_rights]
            track_meshes = [MeshUVMapper(tm).generate_tiling_uv(tile_size_meters=1) for tm in track_meshes]
        cone_meshes = [MeshUVMapper(c).generate_tiling_uv(tile_size_meters=1) for c in cone_meshes]
        portal_slopes = [MeshUVMapper(c).generate_tiling_uv(tile_size_meters=1) for c in portal_slopes]

        # ── 4. 평행이동 및 선로 방향 회전변환 ───────────────────────
        current_center = np.array(self.xyz_list[idx - 1], dtype=np.float64)

        # ── [STEP 1] 평행이동 수행 (0,0,0 유도) ─────────────────────────────────
        clipped_terrain = MeshModifier(clipped_terrain).translate(current_center)
        track_meshes = [MeshModifier(tm).translate(current_center) for tm in track_meshes]
        fixed_slope_lefts = [MeshModifier(sl).translate(current_center) for sl in fixed_slope_lefts]
        fixed_slope_rights = [MeshModifier(sr).translate(current_center) for sr in fixed_slope_rights]
        bridge_meshes = [MeshModifier(bm).translate(current_center) for bm in bridge_meshes]
        cone_meshes = [MeshModifier(c).translate(current_center) for c in cone_meshes]
        portal_slopes = [MeshModifier(c).translate(current_center) for c in portal_slopes]
        portal_meshes = [MeshModifier(m).translate(current_center) for m in portal_meshes]
        building_meshes = [MeshModifier(m).translate(current_center) for m in building_meshes]

        logging.debug(f"[디버깅] 평행이동 후 clipped_terrain 첫번째 정점: {clipped_terrain.points[0]}")

        # ── [STEP 2] 회전 수행 (좌표 리스트 기반 정밀 접선 각도 추출) ─────────────
        # 현재 중심점(current_center) 바로 다음 좌표를 가져와서 국소 벡터 계산
        logging.debug(f"[디버깅] 원본 현재 선로 중심좌표: {current_center}")

        # ── [STEP 2] 회전 수행 (촘촘한 샘플링 데이터 self.read_coords 기반 정밀 접선 추출) ──
        closest_idx = None
        raw_pts_xy = []  # (x, y)만 저장
        raw_pts_xyz = []  # (x, y, z) 저장
        if hasattr(self, 'read_coords') and self.read_coords:
            # 1. 촘촘한 원본 트랙 좌표들을 numpy 배열로 변환 (X, Y만 추출)
            for pt in self.read_coords:
                if len(pt) == 4:  # sta, x, y, z
                    sta, x, y, z = pt
                    raw_pts_xy.append((x, y))
                    raw_pts_xyz.append((x, y, z))
                elif len(pt) == 3:  # x, y, z
                    x, y, z = pt
                    raw_pts_xy.append((x, y))
                    raw_pts_xyz.append((x, y, z))
                else:
                    raise ValueError(f"Unexpected length {len(pt)} in {pt}")

            raw_pts = np.array(raw_pts_xy, dtype=np.float64)
            raw_pts_xyz = np.array(raw_pts_xyz, dtype=np.float64)

            # 2. 현재 세그먼트 중심점(current_center)과 가장 가까운 원본 트랙 점의 인덱스 찾기
            distances = np.linalg.norm(raw_pts - current_center[:2], axis=1)
            closest_idx = np.argmin(distances)
            # 3. 곡선 구간의 정밀 접선을 위해 바로 다음 샘플링 점과의 벡터 계산
            if closest_idx < len(raw_pts) - 1:
                p1 = raw_pts[closest_idx]
                p2 = raw_pts[closest_idx + 1]
                rot_direction = p2 - p1
            else:
                # 마지막 점일 경우 직전 점과의 벡터 활용
                p1 = raw_pts[closest_idx - 1]
                p2 = raw_pts[closest_idx]
                rot_direction = p2 - p1

            current_angle = np.arctan2(rot_direction[1], rot_direction[0])
            logging.debug(f"[디버깅] 접선 계산 점: {p1} -> {p2}")
            logging.info(f"Segment {idx}: self.read_coords 매칭 기반 정밀 접선 각도 추출 완료")
        else:
            # 백업용 데이터 처리
            # 마지막 세그먼트는 다음 점이 없으므로 직전 점과의 벡터 사용
            i1, i2 = (idx - 1, idx) if idx < len(self.xyz_list) else (idx - 2, idx - 1)
            p1 = np.asarray(self.xyz_list[i1], dtype=np.float64)
            p2 = np.asarray(self.xyz_list[i2], dtype=np.float64)
            rot_direction = p2 - p1
            current_angle = np.arctan2(rot_direction[1], rot_direction[0])
            logging.warning(f"Segment {idx}: self.read_coords를 찾을 수 없어 거시 선형으로 대체합니다.")

        # 목표 방향인 Y축 방향 각도 (90도 = pi / 2)
        target_angle = np.pi / 2
        rotation_angle = target_angle - current_angle

        logging.info(
            f"Segment {idx} 회전 변환 (리턴 선형 각도: {np.degrees(current_angle):.2f}도 -> 실제 회전각: {np.degrees(rotation_angle):.2f}도)")

        # ── [STEP 3] 모든 메쉬에 회전 적용 ──────────────────────────────────────
        clipped_terrain = MeshModifier(clipped_terrain).rotate_z(rotation_angle)
        track_meshes = [MeshModifier(tm).rotate_z(rotation_angle) for tm in track_meshes]
        fixed_slope_lefts = [MeshModifier(sl).rotate_z(rotation_angle) for sl in fixed_slope_lefts]
        fixed_slope_rights = [MeshModifier(sr).rotate_z(rotation_angle) for sr in fixed_slope_rights]
        bridge_meshes = [MeshModifier(bm).rotate_z(rotation_angle) for bm in bridge_meshes]
        cone_meshes = [MeshModifier(c).rotate_z(rotation_angle) for c in cone_meshes]
        portal_slopes = [MeshModifier(c).rotate_z(rotation_angle) for c in portal_slopes]
        portal_meshes = [MeshModifier(m).rotate_z(rotation_angle) for m in portal_meshes]
        building_meshes = [MeshModifier(m).rotate_z(rotation_angle) for m in building_meshes]

        logging.debug(f"[디버깅] 회전 변환 후 clipped_terrain 첫번째 정점: {clipped_terrain.points[0]}")

        # ── [STEP 2-1] 베리하드: 종단 구배 회전 수행 (원본 closest_idx 주변 실측 기준) ──
        if closest_idx is not None and closest_idx < len(raw_pts_xyz) - 1:
            # ⚠️ 중요: XY 평면 회전 변환으로 인해 전체 공간이 rotation_angle만큼 돌아갔습니다.
            # 원본 좌표계의 구배 벡터를 그대로 쓰면 회전축이 꼬이므로,
            # 원점 근처의 두 원본 점(closest_idx와 그 다음 점)을 추출하여 '동일하게 회전'시킨 후 Y, Z 변화량을 잽니다.

            p1_raw = raw_pts_xyz[closest_idx] - current_center
            p2_raw = raw_pts_xyz[closest_idx + 1] - current_center

            # Z축 회전 행렬을 가볍게 정의하여 두 점을 현재 메쉬 공간(Y축 정렬 상태)으로 매칭
            c, s = np.cos(rotation_angle), np.sin(rotation_angle)
            rot_z_mat = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

            p1_rotated = rot_z_mat @ p1_raw
            p2_rotated = rot_z_mat @ p2_raw

            # 이제 Y축 정렬이 완료된 공간 내에서의 순간 국소 변화량 추출!
            delta_y = p2_rotated[1] - p1_rotated[1]
            delta_z = p2_rotated[2] - p1_rotated[2]

            # YZ 평면 상에서의 순간 종단 각도 계산
            current_slope_angle = np.arctan2(delta_z, delta_y)
            pitch_angle = 0.0 - current_slope_angle

            logging.info(
                f"Segment {idx} 정밀 종단 구배 실측 성공 (구배 각도: {np.degrees(current_slope_angle):.4f}도 -> 수평 회전각: {np.degrees(pitch_angle):.4f}도)")
        else:
            pitch_angle = 0.0

        # 모든 메쉬에 X축 회전(수평화) 일괄 적용
        clipped_terrain = MeshModifier(clipped_terrain).rotate_x(pitch_angle)
        track_meshes = [MeshModifier(tm).rotate_x(pitch_angle) for tm in track_meshes]
        fixed_slope_lefts = [MeshModifier(sl).rotate_x(pitch_angle) for sl in fixed_slope_lefts]
        fixed_slope_rights = [MeshModifier(sr).rotate_x(pitch_angle) for sr in fixed_slope_rights]
        bridge_meshes = [MeshModifier(bm).rotate_x(pitch_angle) for bm in bridge_meshes]
        cone_meshes = [MeshModifier(c).rotate_x(pitch_angle) for c in cone_meshes]
        portal_slopes = [MeshModifier(c).rotate_x(pitch_angle) for c in portal_slopes]
        portal_meshes = [MeshModifier(m).rotate_x(pitch_angle) for m in portal_meshes]
        building_meshes = [MeshModifier(m).rotate_x(pitch_angle) for m in building_meshes]

        logging.debug(f"[디버깅] 구배 회전 후 clipped_terrain 첫번째 정점: {clipped_terrain.points[0]}")

        # ── 5. 저장 ───────────────────────────────────────────────
        logging.info(f"Segment {idx} 저장중...")
        # 지형 객체에서 UV 텍스처 배열 추출 (앞서 generate_planar_uv()로 주입한 데이터)
        terrain_uvs = clipped_terrain.point_data.get("uv", None)

        # 면 감기: 겉면(지형·사면·노반)은 위가 앞면, 구조물 부재는 BVE 국소좌표 규칙 → 세계 좌표 규칙 (out/winding.py)
        save_items = [
            (clipped_terrain.points, face_up(clipped_terrain.points, clipped_terrain.cells[0].data),
             "orange", "Clipped Terrain", terrain_uvs)
        ]
        for tm, name in zip(track_meshes, track_names):
            if not len(tm.cells[0].data):
                continue  # 전 구간이 구조물(교량·터널)이라 트랙 면 없음
            save_items.append((tm.points, face_up(tm.points, tm.cells[0].data), "blue", f"Track {name}", tm.point_data.get("uv", None)))
        for i, sl in enumerate(fixed_slope_lefts, start=1):
            save_items.append((sl.points, face_up(sl.points, sl.cells[0].data), "green", f"Slope Left {i}", sl.point_data.get("uv", None)))
        for i, sr in enumerate(fixed_slope_rights, start=1):
            save_items.append((sr.points, face_up(sr.points, sr.cells[0].data), "red", f"Slope Right {i}", sr.point_data.get("uv", None)))
        for i, c in enumerate(cone_meshes, start=1):
            save_items.append((c.points, face_up(c.points, c.cells[0].data), "green", f"Slope Cone {i}", c.point_data.get("uv", None)))
        for i, (bm, (kind, part)) in enumerate(zip(bridge_meshes, bridge_parts), start=1):
            material = {"color": part.color, "texture": part.texture, "face2": part.face2}
            save_items.append((bm.points, to_world_winding(part.faces), "gray", f"Bridge {kind} {i}", part.uv, material))
        for i, c in enumerate(portal_slopes, start=1):
            save_items.append((c.points, face_up(c.points, c.cells[0].data), "green", f"Slope Portal {i}", c.point_data.get("uv", None)))
        counts = {}
        for pm, (label, part) in zip(portal_meshes, portal_parts):
            counts[label] = counts.get(label, 0) + 1
            material = {"color": part.color, "texture": part.texture, "face2": part.face2}
            save_items.append((pm.points, to_world_winding(part.faces), "gray", f"{label} {counts[label]}", part.uv, material))
        for bm, (name, part) in zip(building_meshes, building_parts):  # 세계 좌표에서 만든 면이라 그대로
            material = {"color": part.color, "texture": part.texture, "face2": part.face2}
            save_items.append((bm.points, part.faces, "gray", name, part.uv, material))

        # 위성 이미지 세그먼트 매칭 파일 경로 지정해서 익스포트 실행!
        satellite_img = os.path.join(config.OBJ_DIR, f"segment_{idx}.png")  # 실제 클립된 위성이미지 경로
        obj_file = os.path.join(config.OBJ_DIR, f"segment_{idx}.obj")
        csv_file = os.path.join(config.CSV_DIR, f"segment_{idx}.csv")
        grass_img = os.path.join(config.OBJ_DIR, "Grass2.bmp")
        track_img = os.path.join(config.OBJ_DIR, "Polished.jpg")
        # ── 🛠️ [수정 후: 모든 텍스처를 익스포터에 배달] ──────────────
        OutputExporter.save_obj_with_groups(
            obj_file,
            save_items,
            texture_img_path=satellite_img,
            grass_img_path=grass_img,
            track_img_path=track_img
        )
        BveCsvExporter.save_to_bve_csv(csv_file,
            save_items,
            texture_img_path=satellite_img,
            grass_img_path=grass_img,
            track_img_path=track_img
        )
        logging.info(f"병합된 지표면 저장 완료: segment_{idx}")

        # ── 6. 시각화 ─────────────────────────────────────────────
        if is_visible:
            if on_visualize is not None:
                # GUI: 메인 스레드에서 창을 띄우도록 메쉬만 넘김
                on_visualize(idx, save_items)
            else:
                logging.info(f"Segment {idx} 시각화 중...")
                from plot.plot import MeshPlotter  # pyvista는 시각화할 때만 import
                MeshPlotter.plot_multiple_meshes(save_items, title=f"Segment {idx}")

        logging.info(f"Segment {idx} 모든 작업 완료!")

    def _build_slopes_for_track(self, idx, label, stations, seg_coords, terrain_mesh, structure_list=None,
                                track_structure_list=None, groups=None):
        """
        단일 트랙을 코리더로 만들어 트랙 메쉬와 토공 구간별 사면을 반환.
        지형 생성/클리핑은 하지 않음 (process_segment에서 통합 처리).
        반환: (track_mesh, slope_lefts, slope_rights)
        """
        corridor = TrackCorridor(label, stations, seg_coords, structure_list or self.structure_list,
                                 self.track_width, self.section, terrain_mesh,
                                 track_structure_list=track_structure_list, groups=groups)
        kinds = ", ".join(f"{r.kind} {r.start:.0f}~{r.end:.0f}" for r in corridor.ranges)
        logging.info(f"Segment {idx} [{label}] 코리더 구간: {kinds}")
        track_mesh, slope_lefts, slope_rights = corridor.build()
        logging.info(f"Segment {idx} [{label}] 토공 사면 {len(slope_lefts)}쌍 생성")
        return track_mesh, slope_lefts, slope_rights


def _terrain_sampler(terrain_mesh):
    """지형 메쉬 (x, y) → 높이 (메쉬 삼각형 면 위 선형 보간, 밖은 nan)

    점만으로 다시 삼각분할하면 대각선 방향이 달라져(격자 DEM) 사면 끝이 실제 지형 면에서 뜨거나 묻히므로
    메쉬 삼각형을 그대로 씁니다. 삼각형 배치가 겹치는 등으로 실패하면 점 기반 보간으로 대체합니다.
    """
    pts = np.asarray(terrain_mesh.points, dtype=np.float64)
    faces = np.asarray(terrain_mesh.cells[0].data) if terrain_mesh.cells else np.empty((0, 3), dtype=np.int64)
    if len(faces):
        try:
            import matplotlib.tri as mtri
            interp = mtri.LinearTriInterpolator(mtri.Triangulation(pts[:, 0], pts[:, 1], faces), pts[:, 2])

            def ground(xy):
                xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
                return np.ma.filled(interp(xy[:, 0], xy[:, 1]).astype(np.float64), np.nan)
            ground(pts[:1, :2])  # 탐색 구조 생성 확인
            return ground
        except (RuntimeError, ValueError) as err:
            logging.debug(f"지형 메쉬 삼각형 보간 실패, 점 보간으로 대체: {err}")
    from scipy.interpolate import LinearNDInterpolator
    interp = LinearNDInterpolator(pts[:, :2], pts[:, 2])
    return lambda xy: interp(np.asarray(xy, dtype=np.float64))


def _with_fallback(primary, fallback):
    """primary 높이가 없는(nan) 점만 fallback 으로 채우는 지반고 함수"""
    if fallback is None:
        return primary

    def ground(xy):
        xy = np.asarray(xy, dtype=np.float64)
        z = np.asarray(primary(xy), dtype=np.float64).copy()
        miss = ~np.isfinite(z)
        if miss.any():
            z[miss] = np.asarray(fallback(xy[miss]), dtype=np.float64)
        return z
    return ground
