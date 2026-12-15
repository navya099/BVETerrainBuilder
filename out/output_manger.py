import os

import numpy as np
from shapely import box

import config

class OutputExporter:
    @staticmethod
    def save_shapefile(segments):
        """구간별 SHP로 저장"""
        import geopandas as gpd  # 무거운 의존성이므로 실제 저장 시점에 import
        for idx, (minx, miny, maxx, maxy) in enumerate(segments, start=1):

            poly = box(minx, miny, maxx, maxy)
            gdf = gpd.GeoDataFrame([{"id": idx, "geometry": poly}], crs="EPSG:5186")
            out_shp = os.path.join(config.SHP_DIR, f"segment_{idx}.shp")
            gdf.to_file(out_shp)

    @staticmethod
    def save_qml(segments):
        #템플릿
        qml_template = """<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
            <qgis version="3.16" styleCategories="Symbology">
              <renderer-v2 type="singleSymbol">
                <symbols>
                  <symbol name="0" type="fill" alpha="1">
                    <layer pass="0" class="SimpleFill" locked="0">
                      <prop k="color" v="255,255,255,0"/> <!-- 채우기 없음 -->
                      <prop k="outline_color" v="0,0,0,255"/> <!-- 외곽선 검정 -->
                      <prop k="outline_width" v="0.1"/> <!-- 외곽선 두께 -->
                      <prop k="style" v="no"/> <!-- 내부 채움 없음 -->
                    </layer>
                  </symbol>
                </symbols>
              </renderer-v2>
            </qgis>
            """
        # 구간별 QML 생성
        for idx in range(1, len(segments) + 1):
            qml_path = os.path.join(config.SHP_DIR, f"segment_{idx}.qml")
            with open(qml_path, "w", encoding="utf-8") as f:
                f.write(qml_template)
            # print("QML 저장 완료:", qml_path)

    @staticmethod
    def _mat_name(item):
        return "Mat_" + "".join(ch if ch.isalnum() else "_" for ch in item[3])

    @staticmethod
    def save_obj_with_groups(filepath, save_items, texture_img_path=None, grass_img_path=None, track_img_path=None):
        base_dir = os.path.dirname(filepath)
        filename_no_ext = os.path.splitext(os.path.basename(filepath))[0]
        mtl_filename = f"{filename_no_ext}.mtl"
        mtl_filepath = os.path.join(base_dir, mtl_filename)

        # ── [MTL 멀티 재질 빌드] ─────────────────────────────────
        with open(mtl_filepath, 'w', encoding='utf-8') as mtl_f:
            if texture_img_path:
                mtl_f.write("newmtl SatTextureMat\nKa 1.0 1.0 1.0\nKd 1.0 1.0 1.0\n")
                mtl_f.write(f"map_Kd {os.path.basename(texture_img_path)}\n\n")
            if grass_img_path:
                mtl_f.write("newmtl GrassTextureMat\nKa 1.0 1.0 1.0\nKd 1.0 1.0 1.0\n")
                mtl_f.write(f"map_Kd {os.path.basename(grass_img_path)}\n\n")
            if track_img_path:
                mtl_f.write("newmtl TrackTextureMat\nKa 1.0 1.0 1.0\nKd 1.0 1.0 1.0\n")
                mtl_f.write(f"map_Kd {os.path.basename(track_img_path)}\n\n")

            # 구조물(교량 등) 재질: 항목별 색/텍스처
            for item in save_items:
                if len(item) >= 6 and item[5]:
                    mat = item[5]
                    r, g, b = (c / 255 for c in mat.get("color", (255, 255, 255, 255))[:3])
                    mtl_f.write(f"newmtl {OutputExporter._mat_name(item)}\nKa {r:.3f} {g:.3f} {b:.3f}\n"
                                f"Kd {r:.3f} {g:.3f} {b:.3f}\n")
                    if mat.get("texture"):
                        mtl_f.write(f"map_Kd {os.path.basename(mat['texture'])}\n")
                    mtl_f.write("\n")

        # ── [OBJ 쓰기 및 재질 맵 분기 적용] ────────────────────────
        cumulative_vertex_offset = 0
        cumulative_uv_offset = 0

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(f"mtllib {mtl_filename}\n\n")

            for item in save_items:
                vertices, faces, color, name, uv_coords = item[:5]
                f.write(f"g {name}\n")

                # 각 그룹 이름과 UV 유무에 따라 3대 재질 자동 할당
                if len(item) >= 6 and item[5]:
                    f.write(f"usemtl {OutputExporter._mat_name(item)}\n")
                    if not item[5].get("texture"):
                        uv_coords = None
                elif uv_coords is not None:
                    if "Clipped Terrain" in name:
                        f.write("usemtl SatTextureMat\n")
                    elif "Slope" in name:
                        # 신규 노선일 땐 GrassTextureMat, 기존 노선일 땐 UV 매칭 방식에 따라 분기되나
                        # uv_coords가 타일링 스케일(큰 값)인지 월드 BBox(0~1 스케일)인지에 따라 스위칭 가능
                        # 가장 안전한 방법은 메쉬 생성 시점의 분기를 존중하여, 타일링 UV면 풀밭 적용
                        if np.max(uv_coords) > 1.01:
                            f.write("usemtl GrassTextureMat\n")
                        else:
                            f.write("usemtl SatTextureMat\n")
                    elif "Track" in name:
                        if np.max(uv_coords) > 1.01:
                            f.write("usemtl TrackTextureMat\n")
                        else:
                            f.write("usemtl SatTextureMat\n")

                # ... (이하 v, vt, f 작성 루프는 기존 성공 코드와 동일) ...
                for v in vertices: f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
                if uv_coords is not None:
                    for uv in uv_coords: f.write(f"vt {uv[0]:.6f} {uv[1]:.6f}\n")
                for face in faces:
                    v_indices = [idx + 1 + cumulative_vertex_offset for idx in face]
                    if uv_coords is not None:
                        uv_indices = [idx + 1 + cumulative_uv_offset for idx in face]
                        f.write(f"f {' '.join([f'{v}/{vt}' for v, vt in zip(v_indices, uv_indices)])}\n")
                    else:
                        f.write(f"f {' '.join([str(v) for v in v_indices])}\n")

                cumulative_vertex_offset += len(vertices)
                if uv_coords is not None: cumulative_uv_offset += len(uv_coords)
                f.write("\n")