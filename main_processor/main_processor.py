import logging
import os
import shutil

import numpy as np

import config
from alignment.calculoatr import AlignmentCalculator
from coord.coord_sampler import CoordinateProcessor
from corridor.cross_section import CrossSectionSpec
from out.bve_exporter import BVEExporter
from util.coordinate_utils import convert_coordinates
from dem.dem import DEMProcessor
from out.output_manger import OutputExporter
from segment.segment_manager import SegmentProcessor
from corridor.track_group import TrackGroups
from structure.bridge import BridgeSpec, create_bridge_builder, merge_rahmen
from structure.building import BuildingSpec, create_building_builder
from structure.placement import GroundProfile, PlacementSpec, StructurePlacer
from structure.portal import PortalSpec, create_portal_builder
from structure.structure_io import StructureWriter, parse_tunnel_detail
from structure.tunnel_detail import BOX, UTYPE, apply_tunnel_detail, detailed_tunnels
from structure.utype import JOIN_TOL_M, UTypeSpec, create_utype_builder, tunnel_joins
from util.util import is_bridge_tunnel


class MainProcessor:
    def __init__(self, read_coords, structure_list, tracks, track_width, section, track_type, track_distance,
                 elevation_offset=config.DEFAULT_ELEVATION_OFFSET, bridge=None, portal=None, placement=None,
                 yard_ranges=(), utype=None, building=None):
        self.xyz_list = None  # 이후에 할당되는 속성
        self.xy_list = None  # 이후에 할당되는 속성
        self.dem_processor = None  # 이후에 할당되는 속성
        self.read_coords = read_coords
        self.structure_list = structure_list or {'bridge': [], 'tunnel': []}
        self.placement = placement or PlacementSpec(mode="xlsx")
        self.tracks = tracks
        self.coord_processor = CoordinateProcessor()
        self.track_width = track_width
        self.section = section or CrossSectionSpec()
        self.track_type = track_type
        self.track_distance = track_distance
        self.elevation_offset = elevation_offset
        self.bridge = bridge or BridgeSpec()
        self.bridge_builder = None
        self.track_groups = None
        self.yard_ranges = tuple(yard_ranges or ())  # 구내 노반 묶음 측점 범위
        self.bridge_owners = {}
        self.portal = portal or PortalSpec()
        self.portal_builder = None
        self.portal_owners = {}
        self.lining_owners = {}
        self._portal_cache = {}
        self.utype = utype or UTypeSpec()
        self.utype_builder = None
        self.utype_owners = {}
        self.tunnel_sections = []
        self.building = building or BuildingSpec()
        self.building_builder = None
        self.building_owners = {}

    def execute(self, selected_segments=None, is_visible=False, on_visualize=None, on_progress=None):
        logging.debug("MainProcessor 실행 시작")
        if not self.read_coords:
            raise ValueError("좌표 파일에서 읽은 좌표가 없습니다.")

        # 출력 폴더 준비 (없으면 생성, 기존 텍스처 등은 유지)
        config.ensure_output_dirs()

        # 좌표 샘플링
        self.xy_list, self.xyz_list = self.coord_processor.sample(read_coords=self.read_coords)
        # 구간 리스트 생성
        segments = self.coord_processor.create_segments(self.xy_list, config.SEGMENT_BUFFER_M)
        logging.info(f"전체 세그먼트 수: {len(segments)}")
        logging.info(f"토공 표준횡단: {self.section.describe()}")
        logging.info(f"교량: {self.bridge.describe()}")
        logging.info(f"갱문: {self.portal.describe()}")
        logging.info(self.utype.describe())
        logging.info(self.placement.describe())
        logging.info(self.building.describe())

        if selected_segments:
            invalid = [s for s in selected_segments if not 1 <= s <= len(segments)]
            if invalid:
                logging.warning(f"존재하지 않는 세그먼트 번호 무시: {invalid} (유효 범위 1~{len(segments)})")

        # 선형 생성
        al_cal_pm = AlignmentCalculator()
        main_al = al_cal_pm.create_mainline(self.read_coords)
        self.tracks.insert(0, main_al)
        # option=1: raildata 내부에 저장된 가장 가까운 측점들이 리스트로 반환됩니다.
        stations = [main_al.get_station_by_coord(x, y, option=1) for x, y in self.xy_list]

        # DEM 클래스 호출
        self.dem_processor = DEMProcessor(convert_coordinates(self.xy_list, config.SRC_EPSG, config.DEM_EPSG))
        try:
            self._check_elevation_offset(main_al)
            self.tunnel_sections = self._load_tunnel_detail()
            self._place_structures(main_al)
            if self.tunnel_sections:  # 터널구간 세부: 개착·U형·터널 조각·형식
                self.structure_list = apply_tunnel_detail(self.structure_list, self.tunnel_sections)
            self.structure_list = merge_rahmen(self.structure_list)  # 라멘 정거장 = 교량 구간
            self.track_groups = TrackGroups(self.tracks, self.track_width, yard_ranges=self.yard_ranges) if len(self.tracks) > 1 else None
            self._prepare_bridges(main_al, segments)
            self._prepare_portals(main_al, segments)
            self._prepare_utypes(main_al, segments)
            self._prepare_buildings(main_al, segments)
            # 메인 파이프 실행 (on_progress(끝난 수, 전체 수, 지금 세그먼트 번호 | None))
            total = sum(not selected_segments or i in selected_segments for i in range(1, len(segments) + 1))
            done = 0
            for idx, seg in enumerate(segments, start=1):
                if selected_segments and idx not in selected_segments:
                    logging.debug(f"Segment {idx} 건너뜀 (선택 구간 아님)")
                    continue
                if on_progress is not None:
                    on_progress(done, total, idx)
                self._process_segment(idx, seg, is_visible, on_visualize)
                done += 1
            if on_progress is not None:
                on_progress(done, total, None)
        except Exception as e:
            logging.error('작업 도중 실패')
            logging.critical(e)
            raise
        finally:
            # 예외가 발생해도 DEM 파일 핸들은 반드시 닫음
            self.dem_processor.close()

        # 구간별 Shapefile 저장
        logging.info('Shapefile 저장중')
        OutputExporter.save_shapefile(segments)

        logging.info('QML 저장중')
        OutputExporter.save_qml(segments)

        logging.info('BVE 저장중')
        BVEExporter.save_index_file(segments)
        BVEExporter.save_track_file(segments, stations)
        logging.info('전체 작업 완료')

    def _check_elevation_offset(self, main_al):
        """토공 구간의 (선로 표고 - DEM 지반고) 중앙값으로 표고 보정값이 맞는지 진단

        실제 차이와 설정값이 크게 다르면 지형이 선로보다 크게 높거나 낮게 생성되므로 경고합니다.
        """
        rails = main_al.raildata[::4]  # 100m 간격이면 진단에 충분
        earth = [r for r in rails if not is_bridge_tunnel(r.station, self.structure_list)]
        if len(earth) < 5:
            return None
        lonlat = convert_coordinates([(r.coord.x, r.coord.y) for r in earth], config.SRC_EPSG, config.DEM_EPSG)
        ground = self.dem_processor.sample_elevations(lonlat)
        diffs = [r.coord.z - g for r, g in zip(earth, ground) if g is not None]
        if len(diffs) < 5:
            return None
        estimated = float(np.median(diffs))
        logging.info(f"표고 보정: 설정 {self.elevation_offset:.1f}m, "
                     f"토공 구간 선로표고-지반고 중앙값 {estimated:.1f}m ({len(diffs)}점)")
        if abs(estimated - self.elevation_offset) > config.ELEVATION_OFFSET_WARN_M:
            logging.warning(f"표고 보정값({self.elevation_offset:.1f}m)이 실제 선로표고와 지반고 차이"
                            f"({estimated:.1f}m)와 크게 다릅니다. 옵션에서 표고 보정을 확인하세요.")
        return estimated

    def _load_tunnel_detail(self):
        """구조물 세부 xlsx(교량 정의 파일)의 `터널구간` 시트 (없으면 빈 목록)"""
        path = getattr(self.bridge, "detail_path", "")
        if not path or not os.path.isfile(path):
            return []
        return parse_tunnel_detail(path)

    def _place_structures(self, main_al):
        """구조물표를 종단(DEM 지반고 - 시공기면고) 기준으로 보정하거나 자동 판별"""
        if self.placement.mode == "xlsx":
            return None
        profile = GroundProfile.from_alignment(main_al, self._ground_at, self.placement.step)
        placer = StructurePlacer(self.placement, profile)
        # 터널구간의 개착·U형은 넘지 않고, 세부 행이 있는 터널은 옮기지 않음
        secs = self.tunnel_sections
        fixed = {"box": [(x.tunnel, x.start, x.end, x.rail or 0) for x in secs if x.form == BOX],
                 "utype": [(x.tunnel, x.start, x.end, x.rail or 0) for x in secs if x.form == UTYPE]}
        sl = {**self.structure_list, **{k: v for k, v in fixed.items() if v}}
        self.structure_list = placer.place(sl, keep=detailed_tunnels(self.structure_list, secs))
        placer.log(describe=False)
        path = placer.save_report(os.path.join(config.OUTPUT_ROOT, "structure_placement.csv"))
        logging.info(f"구조물 위치 판별 보고서 저장: {path}")
        # 판별 결과를 입력과 같은 구조물 xlsx 형식으로 내보냄 (다음 실행 때 'xlsx 그대로'로 재사용 가능)
        xlsx = StructureWriter().save(self.structure_list,
                                      os.path.join(config.OUTPUT_ROOT, f"structure_{self.placement.mode}.xlsx"))
        logging.info(f"구조물표 내보내기: {xlsx}")
        return placer

    def _ground_at(self, xy):
        """세계좌표 (n,2) → 지반고 (DEM + 표고 보정, 없으면 nan)"""
        lonlat = convert_coordinates([tuple(p) for p in xy], config.SRC_EPSG, config.DEM_EPSG)
        z = self.dem_processor.sample_elevations(lonlat)
        return np.array([np.nan if v is None else v + self.elevation_offset for v in z], dtype=np.float64)

    def _prepare_bridges(self, main_al, segments):
        """본선 교량 배치를 만들고 배치 단위를 세그먼트에 배분, 템플릿 텍스처 복사"""
        self.bridge_builder = create_bridge_builder(self.bridge, main_al, self.structure_list,
                                                    ground_fn=self._ground_at,
                                                    formation_half_width=self.track_width / 2,
                                                    fill_ratio=self.section.fill_ratio,
                                                    formation_slope=self.section.formation_slope,
                                                    tracks=self.tracks, groups=self.track_groups)
        if self.bridge_builder is None:
            return
        self.bridge_owners = self.bridge_builder.assign_segments(segments, self.xyz_list)
        _copy_textures(self.bridge_builder.texture_files(), "교량")

    def _prepare_portals(self, main_al, segments):
        """본선 터널 갱문 배치를 만들고 세그먼트에 배분, 템플릿 텍스처 복사"""
        self.portal_builder = create_portal_builder(self.portal, main_al, self.structure_list, self.section,
                                                    formation_half_width=self.track_width / 2,
                                                    tracks=self.tracks, groups=self.track_groups,
                                                    joined_extra=tunnel_joins(self.structure_list)
                                                    if self.utype.enabled else ())
        self._portal_cache = {}
        self.portal_owners, self.lining_owners = {}, {}
        if self.portal_builder is None:
            return
        self.portal_owners = self.portal_builder.assign_segments(segments, self.xyz_list)
        self.lining_owners = self.portal_builder.assign_lining(segments, self.xyz_list)
        _copy_textures(self.portal_builder.texture_files(), "갱문")

    def _prepare_utypes(self, main_al, segments):
        """U형 구조물(구조물표 `U형` 시트): 선로별 배치를 만들고 조각을 세그먼트에 배분"""
        rail_index = {0: 0}
        for i, al in enumerate(self.tracks[1:], start=1):
            no = next((r.railindex for r in al.raildata if r), None)
            if no is not None:
                rail_index.setdefault(int(no), i)
        self.utype_builder = create_utype_builder(self.utype, self.portal, main_al, self.structure_list,
                                                  tracks=self.tracks, groups=self.track_groups,
                                                  ground_fn=self._ground_at, rail_index=rail_index,
                                                  lining_near=self._lining_near)
        self.utype_owners = {}
        if self.utype_builder is None:
            return
        self.utype_owners = self.utype_builder.assign_segments(segments, self.xyz_list)
        _copy_textures(self.utype_builder.textures, "U형 구조물")

    def _prepare_buildings(self, main_al, segments):
        """OSM 건물: 노선 주변 건물을 읽고 세그먼트에 배분"""
        self.building_builder = create_building_builder(self.building, main_al, self.tracks, self.structure_list,
                                                        self.track_width)
        self.building_owners = {}
        if self.building_builder is not None:
            self.building_owners = self.building_builder.assign_segments(segments, self.xyz_list)

    def _lining_near(self, station, length=2.0):
        """측점에서 끝나거나 시작하는 터널 라이닝 (끝 length m 만): U형 구조물 전면 벽 단면용"""
        pb = self.portal_builder
        if pb is None:
            return []
        parts = []
        for piece in pb.lining:
            name, s, e = piece[:3]
            if abs(e - station) <= JOIN_TOL_M:
                cut = (name, max(s, e - length), e)
            elif abs(s - station) <= JOIN_TOL_M:
                cut = (name, s, min(e, s + length))
            else:
                continue
            parts += pb.build_lining(cut + tuple(piece[3:]))
        return parts

    def _with_utype(self, structure_list, track=0):
        """코리더용 구조물 목록에 그 선로의 U형·개착 박스 구간 추가 (이름, 시점, 종점, 종류)

        그 선로의 것 + 본선 것 중 그 선로가 벽 바깥 면 안에 있는 구간 (track=None: 없음)"""
        out = {k: v for k, v in structure_list.items()
               if k not in ("utype", "box", "rahmen", "tunnel_detail")}  # 구조물표 원본은 빼고
        if self.utype_builder is not None and track is not None:
            b = self.utype_builder
            out["utype"] = b.track_ranges(track, b.path_of(track) if track else None)
        return out

    def _portal_items(self, idx, seg):
        """세그먼트에 넣을 갱문: 소유(갱문·사면 저장)와 근처(지형 클리핑만) 갱문 목록, 터널 내부 조각"""
        if self.portal_builder is None:
            return {"ground_fn": self._ground_at}
        from shapely import box
        seg_box = box(*seg)
        owned = self.portal_owners.get(idx, [])
        near = []
        for portal in self.portal_builder.portals:
            x, y, _ = self.portal_builder.footprint_center(portal)
            if portal not in owned and seg_box.distance(box(x, y, x, y)) <= config.PORTAL_SLOPE_REACH_M:
                near.append(portal)
        return {"owned": owned, "near": near, "ground_fn": self._ground_at,
                "lining": self.lining_owners.get(idx, [])}

    def _main_structures(self):
        sl = self.structure_list
        if self.bridge_builder is not None:
            sl = self.bridge_builder.corridor_structures(sl)
        if self.portal_builder is not None:
            sl = self.portal_builder.corridor_structures(sl)
        return sl

    def _main_track_structures(self):
        """본선 트랙을 만들지 않는 구간: 교량, 터널 (+ 갱문 길이)"""
        if self.portal_builder is not None:
            return self.portal_builder.track_structures(self.structure_list)
        return self.structure_list

    def _track_structure_lists(self):
        """상대 선로별 (코리더 구조물, 트랙 없는 구간)

        선로마다 단선 터널 갱문이 있는 선로, 교대를 따로 만드는 선로(토공을 교대 뒤 꼭대기 선에서 끝냄)"""
        sl = self.structure_list
        base = self.bridge_builder.corridor_structures(sl) if self.bridge_builder is not None else sl
        out = {}
        fn = getattr(self.portal_builder, "track_structure_lists", None)
        if fn is not None:
            corridor, raw = fn(base), fn(sl)
            out = {t: (corridor[t][0], raw[t][1]) for t in corridor}
        if self.bridge_builder is not None:
            for t in self.bridge_builder.partner_tracks:
                out.setdefault(t, (base, sl))
        if self.utype_builder is not None:
            b = self.utype_builder
            for t in range(1, len(self.tracks)):
                if t not in out and b.track_ranges(t, b.path_of(t)):
                    out.setdefault(t, (base, sl))
        return {t: (self._with_utype(c, t), self._with_utype(r, t)) for t, (c, r) in out.items()}

    def _process_segment(self, idx, seg, is_visible=False, on_visualize=None):
        processor = SegmentProcessor(
            dem_processor=self.dem_processor,
            xyz_list=self.xyz_list,
            structure_list=self._with_utype(self.structure_list, track=None),
            tracks=self.tracks,
            read_coords=self.read_coords,
            track_width=self.track_width,
            section=self.section,
            track_type=self.track_type,
            track_distance=self.track_distance,
            elevation_offset=self.elevation_offset,
            bridge_builder=self.bridge_builder,
            bridge_pieces=self.bridge_owners.get(idx, []),
            main_structure_list=self._with_utype(self._main_structures()),
            main_track_structure_list=self._with_utype(self._main_track_structures()),
            portal_builder=self.portal_builder,
            portal_items=self._portal_items(idx, seg),
            track_groups=self.track_groups,
            track_structure_lists=self._track_structure_lists(),
            utype_builder=self.utype_builder,
            utype_pieces=self.utype_owners.get(idx, []),
            building_builder=self.building_builder,
            buildings=self.building_owners.get(idx, []),
        )
        processor.process_segment(idx, seg, is_visible=is_visible, on_visualize=on_visualize)


def _copy_textures(files, label):
    """템플릿 텍스처를 OBJ/CSV 출력 폴더로 복사"""
    for src in files:
        if not os.path.isfile(src):
            logging.warning(f"{label} 텍스처 파일이 없습니다 (출력 폴더에 직접 복사하세요): {src}")
            continue
        for dst_dir in (config.OBJ_DIR, config.CSV_DIR):
            shutil.copy2(src, os.path.join(dst_dir, os.path.basename(src)))
