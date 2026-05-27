from out.bvecsvexporter import BveCsvExporter
from out.output_manger import OutputExporter


class SegmentExporter:
    """
    세그먼트 메쉬를 save_items 형태로 조립하고 OBJ/CSV로 익스포트.
    경로 패턴 및 텍스처 경로 관리 담당.
    """

    OBJ_DIR      = "c:/temp/obj"
    CSV_DIR      = "c:/temp/csv"
    GRASS_IMG    = "c:/temp/obj/Grass2.bmp"
    TRACK_IMG    = "c:/temp/obj/Polished.jpg"

    def export(self, idx, terrain, slope_lefts, slope_rights, track_meshes, track_names):
        save_items = self._build_save_items(terrain, slope_lefts, slope_rights, track_meshes, track_names)

        satellite_img = f"{self.OBJ_DIR}/segment_{idx}.png"
        obj_file      = f"{self.OBJ_DIR}/segment_{idx}.obj"
        csv_file      = f"{self.CSV_DIR}/segment_{idx}.csv"

        OutputExporter.save_obj_with_groups(
            obj_file, save_items,
            texture_img_path=satellite_img,
            grass_img_path=self.GRASS_IMG,
            track_img_path=self.TRACK_IMG,
        )
        BveCsvExporter.save_to_bve_csv(
            csv_file, save_items,
            texture_img_path=satellite_img,
            grass_img_path=self.GRASS_IMG,
            track_img_path=self.TRACK_IMG,
        )

    # ── 내부 헬퍼 ────────────────────────────────────────────────

    def _build_save_items(self, terrain, slope_lefts, slope_rights, track_meshes, track_names):
        terrain_uvs = terrain.point_data.get("uv", None)
        items = [(terrain.points, terrain.cells[0].data, "orange", "Clipped Terrain", terrain_uvs)]

        for tm, name in zip(track_meshes, track_names):
            items.append((tm.points, tm.cells[0].data, "blue", f"Track {name}", tm.point_data.get("uv", None)))
        for i, sl in enumerate(slope_lefts, start=1):
            items.append((sl.points, sl.cells[0].data, "green", f"Slope Left {i}", sl.point_data.get("uv", None)))
        for i, sr in enumerate(slope_rights, start=1):
            items.append((sr.points, sr.cells[0].data, "red", f"Slope Right {i}", sr.point_data.get("uv", None)))

        return items
