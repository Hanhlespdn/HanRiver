"""Fixed polygon support for geographic products on the native Han River grid."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import uuid

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.windows import Window, bounds
import shapely

import hanriver_geo as geo


def polygon_parts(geometry):
    if geometry.is_empty:
        return
    if geometry.geom_type == "Polygon":
        yield geometry
    elif geometry.geom_type in ("MultiPolygon", "GeometryCollection"):
        for part in geometry.geoms:
            yield from polygon_parts(part)


def grid_key(src):
    return src.crs, src.transform, src.shape


@dataclass(frozen=True)
class StudyArea:
    geometry: object
    grid: tuple
    mask: np.ndarray
    files: tuple[Path, ...]
    audit: dict
    fingerprint: str

    @classmethod
    def open(cls, path, template, max_pixels):
        path = Path(path)
        if path.suffix.lower() == ".shp":
            files = [path, *(path.with_suffix(ext) for ext in (".shx", ".dbf", ".prj"))]
            if path.with_suffix(".cpg").is_file():
                files.append(path.with_suffix(".cpg"))
        else:
            files = [path]
        missing = [str(f) for f in files if not f.is_file()]
        if missing:
            raise FileNotFoundError(f"Thiếu tệp ranh giới vùng nghiên cứu: {missing}")
        source = gpd.read_file(path, engine="pyogrio")
        if source.crs is None:
            raise ValueError(f"Ranh giới chưa khai báo CRS: {path}. Cần bổ sung CRS gốc.")
        geometry = source.geometry
        nonempty = geometry.loc[~geometry.isna() & ~geometry.is_empty]
        if nonempty.empty or not nonempty.geom_type.isin(["Polygon", "MultiPolygon"]).all():
            raise ValueError("STUDY_AREA_SHP phải có đa giác Polygon/MultiPolygon hợp lệ về kiểu hình học.")
        # Repair in the declared source CRS, preserving all polygon parts and holes.
        fixed = nonempty.make_valid()
        polygons = [p for g in fixed for p in polygon_parts(g)]
        if not polygons:
            raise ValueError("Không còn phần đa giác nào sau khi sửa hình học vùng nghiên cứu.")
        with rasterio.open(template) as src:
            t = src.transform
            if src.crs is None or t.b != 0 or t.d != 0 or t.a <= 0 or t.e >= 0:
                raise ValueError("Ảnh cần lưới gốc có CRS, hướng bắc lên và không xoay.")
            if src.width * src.height > max_pixels:
                raise MemoryError("Lưới gốc vượt max_raster_pixels của V14.")
            projected = gpd.GeoSeries(polygons, crs=source.crs).to_crs(src.crs)
            projected_parts = [p for g in projected.make_valid() for p in polygon_parts(g)]
            geom = shapely.union_all(projected_parts)
            if geom.is_empty or not geom.is_valid or not np.isfinite(geom.bounds).all():
                raise ValueError("Vùng nghiên cứu không còn đa giác hợp lệ sau khi chuyển CRS.")
            shapely.prepare(geom)
            x = t.c + t.a * (np.arange(src.width) + 0.5)
            y = t.f + t.e * (np.arange(src.height) + 0.5)
            inside = shapely.intersects_xy(geom, x[None, :], y[:, None])
            key = grid_key(src)
            if not inside.any():
                raise ValueError("Vùng nghiên cứu không chứa tâm pixel nào trên ảnh. Kiểm tra CRS và phạm vi.")
            audit = {
                "source_path": str(path),
                "source_crs": source.crs.to_string(),
                "raster_crs": str(src.crs),
                "source_features": len(source),
                "empty_source_features": len(source) - len(nonempty),
                "invalid_source_features_repaired": int((~nonempty.is_valid).sum()),
                "invalid_after_projection_repaired": int((~projected.is_valid).sum()),
                "geometry_type": geom.geom_type,
                "polygon_bounds_m": list(geom.bounds),
                "polygon_area_ha": geom.area / 10000,
                "transform": list(t),
                "native_height": src.height,
                "native_width": src.width,
                "pixel_area_m2": abs(t.a * t.e),
                "study_area_pixels": int(inside.sum()),
                "study_pixel_area_ha": int(inside.sum()) * abs(t.a * t.e) / 10000,
                "pixel_rule": "centre inside or on the polygon boundary; interior holes retained",
            }
        digest = hashlib.sha256(geom.wkb)
        digest.update(repr(key).encode())
        digest.update(inside.tobytes())
        inside.setflags(write=False)
        return cls(geom, key, inside, tuple(files), audit, digest.hexdigest())

    def check_grid(self, src):
        if self.grid != grid_key(src):
            raise ValueError(f"Lưới khác mặt nạ SONGHAN: {src.name}")

    def write_mask(self, template, out):
        out = Path(out)
        tmp = out.with_name(f".{out.stem}-{uuid.uuid4().hex}.tif")
        try:
            with rasterio.open(template) as src:
                self.check_grid(src)
                with rasterio.open(tmp, "w", **geo._output_profile(src, "uint8", None)) as dst:
                    dst.write(self.mask.astype("uint8"), 1)
                    dst.set_band_description(1, "0_outside_study_area_1_inside_study_area")
                    dst.update_tags(study_area_fingerprint=self.fingerprint,
                                    pixel_rule="centre inside or touches polygon")
            with rasterio.open(tmp) as check:
                self.check_grid(check)
                if check.nodata is not None or not np.array_equal(check.read(1), self.mask):
                    raise RuntimeError("Đọc lại mặt nạ SONGHAN không khớp.")
            os.replace(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)

    def display_window(self, src):
        self.check_grid(src)
        rr, cc = np.nonzero(self.mask)
        margin = 6
        window = Window.from_slices(
            (max(0, int(rr.min()) - margin), min(src.height, int(rr.max()) + 1 + margin)),
            (max(0, int(cc.min()) - margin), min(src.width, int(cc.max()) + 1 + margin)),
        )
        left, bottom, right, top = bounds(window, src.transform)
        return window, (left / 1000, right / 1000, bottom / 1000, top / 1000)

    def draw_outline(self, ax):
        for part in polygon_parts(self.geometry):
            for ring in (part.exterior, *part.interiors):
                xy = np.asarray(ring.coords) / 1000
                ax.plot(xy[:, 0], xy[:, 1], color="#455763", lw=.40, zorder=5)
