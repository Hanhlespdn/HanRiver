"""Bounded-memory data and GIS utilities for annual Han River classification.

Dependencies at runtime: numpy, pandas, rasterio, pyproj; GIS export additionally
uses scipy, shapely, geopandas and pyogrio. Importing this module does not require
the geospatial dependencies. No raster is resampled or assigned a replacement CRS.

Label convention is explicit: D = land = 0; N = water = 1. Every annual training
set contains only the requested year's points. Pixel conflicts are excluded,
never resolved by majority vote. All area calculations use the affine determinant
of the native, metre-based raster grid.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import shutil
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd


PREDICTORS = ["Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2",
              "MNDWI", "NDVI", "NDBI", "Elevation", "Slope"]
DEFAULT_MODELS = ["CatBoost", "LightGBM", "HistGB", "SpatialStack", "Uniform"]
PROB_NODATA = -9999.0
MASK_NODATA = 255
GDAL_CACHE_BYTES = 64 * 1024 ** 2
MAX_VECTOR_PIXELS = 20_000_000


class PointsValidationError(ValueError):
    """Invalid input; audit_df retains the row-specific reasons."""

    def __init__(self, message: str, audit_df: pd.DataFrame):
        super().__init__(message)
        self.audit_df = audit_df


def _geo():
    import rasterio
    from pyproj import CRS, Transformer
    return rasterio, CRS, Transformer


def _json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    try:
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                  allow_nan=False), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _find_column(frame: pd.DataFrame, names: Sequence[str], required=True):
    matches = [c for c in frame.columns if str(c).casefold() in
               {n.casefold() for n in names}]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous columns for {list(names)}: {matches}")
    if not matches and required:
        raise ValueError(f"Missing required column; expected one of {list(names)}")
    return matches[0] if matches else None


def _parse_label(value: Any):
    text = str(value).strip().upper()
    if text in ("D", "N"):
        return 0 if text == "D" else 1
    try:
        number = float(text)
    except (TypeError, ValueError):
        return None
    return int(number) if math.isfinite(number) and number in (0, 1) else None


def read_points(csv_path, point_crs="EPSG:4326", metric_crs="EPSG:32649"):
    """Return normalized points and a row audit, or raise on any invalid row.

    Raw FID/Year/PopupInfo/X/Y and prepared sample_id/year/label/lon/lat work.
    UTF-8 (including BOM) is tried before cp1258. IDs are read as strings.
    Repeated IDs in different years are allowed; repeated (year, ID) is rejected.
    When both PopupInfo and label exist they must agree. Coordinate numbers are
    interpreted in point_crs; x_m/y_m use metric_crs. No missing row is dropped.
    """
    _, CRS, Transformer = _geo()
    path = Path(csv_path)
    content = path.read_bytes()
    encoding = None
    for candidate in ("utf-8-sig", "cp1258"):
        try:
            decoded = content.decode(candidate)
            encoding = candidate
            break
        except UnicodeDecodeError:
            continue
    if encoding is None:
        raise ValueError("CSV cannot be decoded as UTF-8 or cp1258.")
    try:
        delimiter = csv.Sniffer().sniff(decoded[:8192], delimiters=",;\t").delimiter
    except csv.Error:
        delimiter = ","
    frame = pd.read_csv(path, encoding=encoding, sep=delimiter, dtype=str,
                        keep_default_na=False)
    if frame.empty:
        raise ValueError("Point CSV contains no rows.")
    if frame.columns.duplicated().any():
        raise ValueError("Point CSV has duplicate column names.")
    id_col = _find_column(frame, ["sample_id"], required=False)
    if id_col is None:
        id_col = _find_column(frame, ["FID"], required=False)
    if id_col is None:
        id_col = _find_column(frame, ["OBJECTID_1"])
    year_col = _find_column(frame, ["year"])
    label_col = _find_column(frame, ["label"], required=False)
    popup_col = _find_column(frame, ["PopupInfo"], required=False)
    if label_col is None and popup_col is None:
        raise ValueError("Point CSV needs label or PopupInfo.")
    xy_pair = None
    for x_names, y_names in [(["lon", "longitude"], ["lat", "latitude"]),
                             (["X"], ["Y"])]:
        x_col = _find_column(frame, x_names, required=False)
        y_col = _find_column(frame, y_names, required=False)
        if (x_col is None) != (y_col is None):
            raise ValueError("Coordinate columns must occur as an X/Y or lon/lat pair.")
        if x_col is not None:
            xy_pair = (x_col, y_col)
            break
    if xy_pair is None:
        raise ValueError("Point CSV needs X/Y or lon/lat columns.")
    source_crs, metric = CRS.from_user_input(point_crs), CRS.from_user_input(metric_crs)
    if not metric.is_projected or any(
        abs(a.unit_conversion_factor - 1.0) > 1e-9 for a in metric.axis_info[:2]
    ):
        raise ValueError("metric_crs must be a projected CRS with metre units.")
    source_x = pd.to_numeric(frame[xy_pair[0]], errors="coerce").to_numpy(float)
    source_y = pd.to_numeric(frame[xy_pair[1]], errors="coerce").to_numpy(float)
    years = pd.to_numeric(frame[year_col], errors="coerce").to_numpy(float)
    ids = frame[id_col].astype(str).str.strip()
    selected_label_col = label_col if label_col is not None else popup_col
    labels = [_parse_label(v) for v in frame[selected_label_col]]
    errors = [[] for _ in range(len(frame))]
    for i in range(len(frame)):
        if not ids.iloc[i]: errors[i].append("missing_sample_id")
        if not np.isfinite(years[i]) or years[i] != math.floor(years[i]) or not 1900 <= years[i] <= 2100:
            errors[i].append("year_must_be_integer_1900_2100")
        if labels[i] is None: errors[i].append("label_must_be_D_N_0_1")
        if label_col is not None and popup_col is not None:
            other = _parse_label(frame[popup_col].iloc[i])
            if other is None or other != labels[i]: errors[i].append("label_PopupInfo_disagree")
        if not np.isfinite(source_x[i]) or not np.isfinite(source_y[i]):
            errors[i].append("nonfinite_coordinate")
        elif source_crs.is_geographic and not (-180 <= source_x[i] <= 180 and -90 <= source_y[i] <= 90):
            errors[i].append("longitude_latitude_out_of_range")
    duplicated = pd.DataFrame({"year": years, "id": ids}).duplicated(["year", "id"], keep=False)
    for i in np.flatnonzero(duplicated.to_numpy()): errors[i].append("duplicate_year_sample_id")
    to_geo = Transformer.from_crs(source_crs, "EPSG:4326", always_xy=True)
    to_metric = Transformer.from_crs(source_crs, metric, always_xy=True)
    lon, lat = map(np.asarray, to_geo.transform(source_x, source_y))
    x_m, y_m = map(np.asarray, to_metric.transform(source_x, source_y))
    for i in np.flatnonzero(~(np.isfinite(lon) & np.isfinite(lat) & np.isfinite(x_m) & np.isfinite(y_m))):
        errors[i].append("coordinate_transformation_failed")
    audit = pd.DataFrame({"source_row": np.arange(len(frame)) + 2,
                          "sample_id": ids, "year_raw": frame[year_col],
                          "label_raw": frame[selected_label_col],
                          "status": ["invalid" if e else "valid" for e in errors],
                          "reason": [";".join(e) for e in errors]})
    audit.attrs.update(encoding=encoding, point_crs=source_crs.to_string(),
                       metric_crs=metric.to_string(), source_file=str(path))
    bad = audit["status"].eq("invalid")
    if bad.any():
        reasons = Counter(reason for row_errors in errors for reason in row_errors)
        raise PointsValidationError(f"Invalid point CSV: {int(bad.sum())}/{len(frame)} rows; {dict(reasons)}", audit)
    result = pd.DataFrame({"sample_id": ids, "year": years.astype(np.int32),
                           "label": np.asarray(labels, dtype=np.uint8),
                           "lon": lon, "lat": lat, "x_m": x_m, "y_m": y_m})
    result.attrs.update(audit.attrs)
    return result, audit


def _grid_metadata(src) -> dict:
    _, CRS, _ = _geo()
    if src.crs is None:
        raise ValueError(f"Raster has no CRS: {src.name}")
    crs = CRS.from_user_input(src.crs)
    if not crs.is_projected or any(abs(a.unit_conversion_factor - 1) > 1e-9 for a in crs.axis_info[:2]):
        raise ValueError("Raster CRS must be projected in metres for area and pixel operations.")
    t = src.transform
    if not all(math.isfinite(v) for v in tuple(t)[:6]):
        raise ValueError("Nonfinite raster transform.")
    if not (abs(t.a - 30) <= 1e-6 and abs(t.e + 30) <= 1e-6 and abs(t.b) <= 1e-9 and abs(t.d) <= 1e-9):
        raise ValueError(f"Expected north-up, axis-aligned 30 m grid, got {t}.")
    def phase(value, step):
        p = value % step
        return 0.0 if min(abs(p), abs(p-step)) < 1e-6 else round(p, 6)
    x0 = phase(t.c, t.a)
    y0 = 10_000_000.0 + phase(t.f - 10_000_000.0, -t.e)
    grid_key = f"{crs.to_string()}|{t.a:.6f}|{t.e:.6f}|{x0:.6f}|{y0:.6f}"
    return {"crs": crs.to_string(), "width": int(src.width), "height": int(src.height),
            "transform": list(t)[:6], "bounds": list(src.bounds),
            "pixel_area_m2": abs(t.a*t.e - t.b*t.d),
            "global_origin": [x0, y0],
            "grid_signature": hashlib.sha256(grid_key.encode()).hexdigest()[:16]}


def inspect_raster(path, expected_crs="EPSG:32649", *, features=PREDICTORS,
                   allow_blank_descriptions=True) -> dict:
    """Validate the 11-band, 30 m raster without changing its native grid.

    Empty descriptions are accepted only as a complete set, using the explicitly
    declared features order. A partially described or misordered raster fails.
    If nodata metadata is absent, dataset masks, finite-value checks and the
    pipeline's declared -9999 fill sentinel govern validity; this is reported.
    """
    rasterio, CRS, _ = _geo()
    if list(features) != PREDICTORS:
        raise ValueError(f"Expected declared predictor order {PREDICTORS}.")
    with rasterio.Env(GDAL_CACHEMAX=GDAL_CACHE_BYTES, GDAL_NUM_THREADS="1"):
        with rasterio.open(path) as src:
            meta = _grid_metadata(src)
            if expected_crs is not None and CRS.from_user_input(src.crs) != CRS.from_user_input(expected_crs):
                raise ValueError(f"Raster CRS {src.crs} differs from expected {expected_crs}.")
            if src.count != len(PREDICTORS):
                raise ValueError(f"Expected 11 bands, found {src.count}: {path}")
            descriptions = [str(x).strip() if x else "" for x in src.descriptions]
            blank = not any(descriptions)
            if blank and not allow_blank_descriptions:
                raise ValueError("Raster band descriptions are blank and declared-order use is disabled.")
            if not blank and [x.casefold() for x in descriptions] != [x.casefold() for x in PREDICTORS]:
                raise ValueError(f"Band names/order do not match PREDICTORS: {descriptions}")
            if any(np.dtype(d).kind not in "iuf" for d in src.dtypes):
                raise ValueError(f"Unsupported predictor data types: {src.dtypes}")
            nodatas = [None if v is None else ("NaN" if np.isnan(v) else float(v)) for v in src.nodatavals]
            if len(set(map(str, nodatas))) != 1:
                raise ValueError(f"Bands have inconsistent nodata declarations: {nodatas}")
            meta.update(path=str(Path(path)), count=src.count, features=list(features),
                        descriptions=descriptions, dtypes=list(src.dtypes), nodata=nodatas[0],
                        band_order_evidence="declared_order_blank_descriptions" if blank else "band_descriptions",
                        validity_rule="all_11_band_masks_and_finite_and_not_minus9999",
                        warnings=[] if src.nodata is not None else ["No nodata tag; internal masks, finite values and -9999 sentinel control validity."])
            return meta


def _valid_features(masked):
    values = np.asarray(masked.data, dtype=np.float32)
    valid = (~np.ma.getmaskarray(masked)).all(axis=0)
    valid &= np.isfinite(values).all(axis=0)
    valid &= (values != PROB_NODATA).all(axis=0)
    return values, valid


def _filename_year(path):
    found = sorted(set(re.findall(r"(?<!\d)((?:19|20)\d{2})(?!\d)", Path(path).stem)))
    return int(found[0]) if len(found) == 1 else None


def extract_year_samples(points_df, raster_path, year, features=PREDICTORS):
    """Sample only year; retain an audit for every input point of that year.

    Reads 256-pixel windows containing points. Conflicting labels within the same
    native raster pixel are all excluded. Remaining duplicates keep the smallest
    sample_id lexicographically. Pixel IDs are stable across cropped rasters on
    the same grid phase; row/col remain local raster indices.
    """
    rasterio, _, Transformer = _geo()
    from rasterio.windows import Window
    meta = inspect_raster(raster_path, features=features)
    year = int(year)
    parsed_year = _filename_year(raster_path)
    if parsed_year is not None and parsed_year != year:
        raise ValueError(f"Requested year {year}, raster filename indicates {parsed_year}.")
    required = {"sample_id", "year", "label", "lon", "lat", "x_m", "y_m"}
    if not required.issubset(points_df.columns):
        raise ValueError(f"Normalized points missing {sorted(required-set(points_df.columns))}")
    audit = points_df.loc[points_df["year"].eq(year)].copy().reset_index(drop=True)
    if audit.empty:
        raise ValueError(f"No point labels exist for year {year}; no other year will be substituted.")
    if not audit["label"].isin([0, 1]).all():
        raise ValueError("Normalized labels must be 0 or 1.")
    audit["sample_id"] = audit["sample_id"].astype(str)
    if audit.duplicated(["year", "sample_id"]).any():
        raise ValueError("Duplicate (year, sample_id) in normalized points.")
    audit["status"] = "outside"
    audit["reason"] = "outside_raster_extent"
    audit["pixel_id"] = ""
    audit["has_label_conflict"] = False
    matrix = np.full((len(audit), len(features)), np.nan, dtype=np.float32)
    with rasterio.Env(GDAL_CACHEMAX=GDAL_CACHE_BYTES, GDAL_NUM_THREADS="1"):
        with rasterio.open(raster_path) as src:
            transformer = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
            xx, yy = transformer.transform(audit["lon"].to_numpy(), audit["lat"].to_numpy())
            xx, yy = np.asarray(xx), np.asarray(yy)
            if not (np.isfinite(xx).all() and np.isfinite(yy).all()):
                raise ValueError("Nonfinite coordinates after transformation to raster CRS.")
            cols = np.floor((xx-src.transform.c)/src.transform.a).astype(np.int64)
            rows = np.floor((src.transform.f-yy)/(-src.transform.e)).astype(np.int64)
            audit["row"], audit["col"] = rows, cols
            audit["raster_x"], audit["raster_y"] = xx, yy
            center_x = src.transform.c + (cols+0.5)*src.transform.a
            center_y = src.transform.f + (rows+0.5)*src.transform.e
            global_cols = np.floor((center_x-meta["global_origin"][0])/30).astype(np.int64)
            global_rows = np.floor((meta["global_origin"][1]-center_y)/30).astype(np.int64)
            audit["global_col"], audit["global_row"] = global_cols, global_rows
            audit["pixel_center_x"], audit["pixel_center_y"] = center_x, center_y
            inside = (rows >= 0) & (rows < src.height) & (cols >= 0) & (cols < src.width)
            audit.loc[inside, "pixel_id"] = [f"{meta['grid_signature']}:{r}:{c}" for r, c in
                                                zip(global_rows[inside], global_cols[inside])]
            tile_groups = {}
            for i in np.flatnonzero(inside):
                tile_groups.setdefault((int(rows[i]//256), int(cols[i]//256)), []).append(int(i))
            for (tile_row, tile_col), indices in sorted(tile_groups.items()):
                r0, c0 = tile_row*256, tile_col*256
                window = Window(c0, r0, min(256, src.width-c0), min(256, src.height-r0))
                values, valid = _valid_features(src.read(window=window, masked=True))
                ii = np.asarray(indices, dtype=np.int64)
                rr, cc = rows[ii]-r0, cols[ii]-c0
                ok = valid[rr, cc]
                matrix[ii] = values[:, rr, cc].T
                audit.loc[ii, "status"] = "NoData"
                audit.loc[ii, "reason"] = "one_or_more_predictors_masked_nonfinite_or_fill"
                audit.loc[ii[ok], "status"] = "candidate"
                audit.loc[ii[ok], "reason"] = ""
    inside_audit = audit.loc[audit["pixel_id"].ne("")]
    conflicts = set(inside_audit.groupby("pixel_id")["label"].nunique().loc[lambda s: s > 1].index)
    audit.loc[audit["pixel_id"].isin(conflicts), "has_label_conflict"] = True
    conflict_valid = audit["status"].eq("candidate") & audit["has_label_conflict"]
    audit.loc[conflict_valid, ["status", "reason"]] = ["conflict", "both_land_and_water_labels_in_one_pixel"]
    candidates = audit.loc[audit["status"].eq("candidate")].sort_values("sample_id", kind="mergesort")
    duplicate_indices = candidates.index[candidates.duplicated("pixel_id", keep="first")]
    kept_indices = candidates.index[~candidates.duplicated("pixel_id", keep="first")]
    audit.loc[duplicate_indices, ["status", "reason"]] = ["duplicate", "same_label_pixel_kept_smallest_sample_id"]
    audit.loc[kept_indices, ["status", "reason"]] = ["kept", ""]
    for k, feature in enumerate(features): audit[feature] = matrix[:, k]
    train = audit.loc[audit["status"].eq("kept")].copy().reset_index(drop=True)
    train.attrs.update(raster_metadata=meta, metric_crs=points_df.attrs.get("metric_crs", "EPSG:32649"))
    summary = {"year": year, "raster": str(raster_path), "input_points": len(audit),
               "status_counts": {str(k): int(v) for k, v in audit["status"].value_counts().items()},
               "kept_class_counts": {str(k): int(v) for k, v in train["label"].value_counts().items()},
               "conflicting_pixels_inside_extent": len(conflicts),
               "conflicting_points_inside_extent": int(audit["has_label_conflict"].sum()),
               "can_train_binary": set(train["label"].unique()) == {0, 1},
               "raster_metadata": meta}
    return train, audit, summary


def _windows(width, height, size=256):
    from rasterio.windows import Window
    for row in range(0, height, size):
        for col in range(0, width, size):
            yield Window(col, row, min(size, width-col), min(size, height-row))


def _output_profile(src, dtype, nodata):
    return dict(driver="GTiff", height=src.height, width=src.width, count=1,
                crs=src.crs, transform=src.transform, dtype=dtype, nodata=nodata,
                tiled=True, blockxsize=256, blockysize=256, compress="DEFLATE",
                predictor=3 if dtype == "float32" else 2, BIGTIFF="IF_SAFER")


def _safe_name(name):
    result = re.sub(r"[^A-Za-z0-9_-]+", "_", str(name)).strip("_")
    if not result: raise ValueError(f"Invalid model name {name!r}")
    return result


def _water_prob(array, n):
    values = np.asarray(array)
    if values.ndim == 2 and values.shape == (n, 2): values = values[:, 1]
    if values.ndim != 1 or len(values) != n:
        raise ValueError(f"Probability output must have shape ({n},) or ({n},2); got {values.shape}")
    if not np.isfinite(values).all() or (values < -1e-7).any() or (values > 1+1e-7).any():
        raise ValueError("Probability output contains invalid values outside [0,1].")
    return np.clip(values, 0, 1).astype(np.float32)


def _verify_prediction(prob_path, mask_path, threshold, expected_count, expected_digest, window_size):
    rasterio, _, _ = _geo()
    valid_count = water_count = 0
    digest = hashlib.sha256()
    with rasterio.open(prob_path) as prob, rasterio.open(mask_path) as mask:
        if prob.crs != mask.crs or prob.transform != mask.transform or prob.shape != mask.shape:
            raise RuntimeError("Prediction outputs do not share a grid.")
        for window in _windows(prob.width, prob.height, window_size):
            p = prob.read(1, window=window, masked=True)
            m = mask.read(1, window=window, masked=True)
            pv = ~np.ma.getmaskarray(p); mv = ~np.ma.getmaskarray(m)
            if not np.array_equal(pv, mv): raise RuntimeError("Probability/mask NoData footprints differ.")
            digest.update(np.ascontiguousarray(pv).tobytes())
            pp = np.asarray(p.data)[pv]; mm = np.asarray(m.data)[pv]
            if not np.isfinite(pp).all() or (pp < 0).any() or (pp > 1).any():
                raise RuntimeError("Stored probabilities failed range validation.")
            if not np.array_equal(mm, (pp.astype(np.float64) >= threshold).astype(np.uint8)):
                raise RuntimeError("Stored class mask disagrees with stored probabilities and threshold.")
            valid_count += len(pp); water_count += int((mm == 1).sum())
    if valid_count != expected_count or digest.hexdigest() != expected_digest:
        raise RuntimeError("Stored valid-pixel footprint differs from the source predictor footprint.")
    return {"valid_pixels": valid_count, "water_pixels": water_count,
            "land_pixels": valid_count-water_count, "readback_verified": True}


def infer_raster(raster_path, bundle, predict_fn: Callable, out_dir, config) -> dict:
    """Predict every valid pixel in windows; all model outputs share one mask.

    bundle/config: features=PREDICTORS; thresholds={model: float}; model_names;
    year. config additionally accepts window_size (256/512), batch_size<=32768,
    overwrite=False and entropy_model='SpatialStack'. predict_fn(bundle, X)
    returns {model: P(water)}, including the three base models, SpatialStack and
    Uniform when those model_names are requested. Nx2 assumes classes [0,1].
    Output publication occurs only after files pass readback verification.
    """
    rasterio, _, _ = _geo()
    config = dict(config or {})
    get_bundle = lambda key, default=None: bundle.get(key, default) if isinstance(bundle, Mapping) else getattr(bundle, key, default)
    features = list(get_bundle("features", PREDICTORS))
    meta = inspect_raster(raster_path, features=features)
    thresholds = config.get("thresholds", get_bundle("thresholds"))
    if not isinstance(thresholds, Mapping) or not thresholds:
        raise ValueError("Inference requires explicit per-model thresholds in bundle/config.")
    models = list(config.get("model_names", get_bundle("model_names", list(thresholds))))
    if not models or len(set(models)) != len(models): raise ValueError("model_names must be unique and nonempty.")
    safe_names = {m: _safe_name(m) for m in models}
    if len(set(safe_names.values())) != len(models): raise ValueError("Model names collide after filename normalization.")
    thresholds = {m: float(thresholds[m]) for m in models}
    if any(not math.isfinite(t) or not 0 <= t <= 1 for t in thresholds.values()):
        raise ValueError("Every threshold must be finite and in [0,1].")
    year = config.get("year", get_bundle("year", _filename_year(raster_path)))
    if year is None: raise ValueError("Provide year explicitly when it cannot be determined from the raster name.")
    year = int(year)
    fitted_year = get_bundle("year")
    if fitted_year is not None and int(fitted_year) != year:
        raise ValueError(f"Model was fitted for {fitted_year}, but requested raster year is {year}; cross-year substitution is disabled.")
    parsed_year = _filename_year(raster_path)
    if parsed_year is not None and parsed_year != year: raise ValueError("Raster year and inference year disagree.")
    window_size, batch_size = int(config.get("window_size", 256)), int(config.get("batch_size", 32768))
    if window_size not in (256, 512) or not 1 <= batch_size <= 32768:
        raise ValueError("window_size must be 256/512 and batch_size must be 1..32768.")
    destination = Path(out_dir); destination.mkdir(parents=True, exist_ok=True)
    entropy_model = config.get("entropy_model", "SpatialStack")
    entropy_name = f"Entropy_{safe_names[entropy_model]}_{year}.tif" if entropy_model in models else None
    files = {m: {"probability": f"WaterProb_{safe_names[m]}_{year}.tif",
                 "mask": f"WaterMask_{safe_names[m]}_{year}.tif"} for m in models}
    filenames = [f for pair in files.values() for f in pair.values()] + ([entropy_name] if entropy_name else [])
    audit_name = f"Inference_Audit_{year}.json"
    if not config.get("overwrite", False):
        existing = [str(destination/f) for f in filenames+[audit_name] if (destination/f).exists()]
        if existing: raise FileExistsError(f"Inference output already exists: {existing[:3]}")
    temporary = destination/(".infer_"+uuid.uuid4().hex); temporary.mkdir()
    writers = {}; entropy_writer = None
    valid_count = 0; digest = hashlib.sha256()
    try:
        with rasterio.Env(GDAL_CACHEMAX=GDAL_CACHE_BYTES, GDAL_NUM_THREADS="1"):
            with rasterio.open(raster_path) as src:
                try:
                    for model in models:
                        p = rasterio.open(temporary/files[model]["probability"], "w", **_output_profile(src, "float32", PROB_NODATA))
                        m = rasterio.open(temporary/files[model]["mask"], "w", **_output_profile(src, "uint8", MASK_NODATA))
                        writers[model] = (p, m)
                        p.set_band_description(1, "P_water"); m.set_band_description(1, "land_0_water_1")
                        for writer in (p, m): writer.update_tags(year=year, model=model, threshold=thresholds[model], label_0="land", label_1="water")
                    if entropy_name:
                        entropy_writer = rasterio.open(temporary/entropy_name, "w", **_output_profile(src, "float32", PROB_NODATA))
                        entropy_writer.set_band_description(1, "binary_entropy_bits")
                        entropy_writer.update_tags(year=year, model=entropy_model)
                    for window in _windows(src.width, src.height, window_size):
                        values, valid = _valid_features(src.read(window=window, masked=True))
                        digest.update(np.ascontiguousarray(valid).tobytes())
                        indices = np.flatnonzero(valid.ravel()); valid_count += len(indices)
                        output = {m: np.full(valid.shape, PROB_NODATA, dtype=np.float32) for m in models}
                        flat = values.reshape(len(features), -1)
                        for offset in range(0, len(indices), batch_size):
                            selected = indices[offset:offset+batch_size]
                            X = np.ascontiguousarray(flat[:, selected].T, dtype=np.float32)
                            predictions = predict_fn(bundle, X)
                            if not isinstance(predictions, Mapping): raise TypeError("predict_fn must return a mapping of model names to probabilities.")
                            missing = set(models)-set(predictions)
                            if missing: raise ValueError(f"predict_fn omitted requested models: {sorted(missing)}")
                            for model in models: output[model].ravel()[selected] = _water_prob(predictions[model], len(selected))
                        for model in models:
                            mask = np.full(valid.shape, MASK_NODATA, dtype=np.uint8)
                            mask[valid] = (output[model][valid].astype(np.float64) >= thresholds[model]).astype(np.uint8)
                            writers[model][0].write(output[model], 1, window=window)
                            writers[model][1].write(mask, 1, window=window)
                        if entropy_writer is not None:
                            entropy = np.full(valid.shape, PROB_NODATA, dtype=np.float32)
                            p = output[entropy_model][valid].astype(np.float64)
                            inside = (p > 0) & (p < 1)
                            h = np.zeros(len(p), dtype=np.float64)
                            h[inside] = -p[inside]*np.log2(p[inside])-(1-p[inside])*np.log2(1-p[inside])
                            entropy[valid] = h.astype(np.float32)
                            entropy_writer.write(entropy, 1, window=window)
                finally:
                    for p, m in writers.values(): p.close(); m.close()
                    if entropy_writer is not None: entropy_writer.close()
            if valid_count == 0: raise ValueError("Raster contains no pixels with all 11 valid predictors.")
            model_results = {}
            for model in models:
                checked = _verify_prediction(temporary/files[model]["probability"], temporary/files[model]["mask"],
                                             thresholds[model], valid_count, digest.hexdigest(), window_size)
                model_results[model] = {**checked, **{k: str(destination/v) for k, v in files[model].items()},
                                        "threshold": thresholds[model], "water_area_m2": checked["water_pixels"]*meta["pixel_area_m2"]}
            if entropy_name:
                with rasterio.open(temporary/entropy_name) as src:
                    entropy_count = 0; entropy_digest = hashlib.sha256()
                    for window in _windows(src.width, src.height, window_size):
                        h = src.read(1, window=window, masked=True)
                        valid = ~np.ma.getmaskarray(h)
                        entropy_digest.update(np.ascontiguousarray(valid).tobytes())
                        hv = np.asarray(h.data)[valid]
                        if not np.isfinite(hv).all() or (hv < 0).any() or (hv > 1+1e-6).any():
                            raise RuntimeError("Entropy readback failed.")
                        entropy_count += len(hv)
                    if entropy_count != valid_count or entropy_digest.hexdigest() != digest.hexdigest():
                        raise RuntimeError("Entropy mask differs from the shared predictor mask.")
        result = {"year": year, "source_raster": str(raster_path), "raster_metadata": meta,
                  "valid_pixels": valid_count, "nodata_pixels": meta["width"]*meta["height"]-valid_count,
                  "valid_mask_sha256": digest.hexdigest(), "models": model_results,
                  "entropy": str(destination/entropy_name) if entropy_name else None,
                  "window_size": window_size, "batch_size": batch_size, "readback_verified": True}
        for filename in filenames: os.replace(temporary/filename, destination/filename)
        _json_atomic(destination/audit_name, result)
        return result
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


def _read_class_window(src, window=None):
    masked = src.read(1, window=window, masked=True)
    data = np.asarray(masked.data)
    visible = ~np.ma.getmaskarray(masked)
    unknown = visible & np.isfinite(data) & ~np.isin(data, [0, 1, MASK_NODATA])
    if unknown.any(): raise ValueError(f"Unexpected class codes in {src.name}: {np.unique(data[unknown])[:8]}")
    return data, visible & np.isin(data, [0, 1])


def apply_river_seed(mask_path, seed_path, out_path, *, year=None,
                     model="SpatialStack", connectivity=8, min_pixels=1,
                     all_touched=True, require_seed=True,
                     repair_seed_geometry=True, max_pixels=MAX_VECTOR_PIXELS, allow_empty_selected=False,
                     overwrite=False):
    """Select complete classified-water components touching a reference seed.

    This is a separate GIS product, never the classification map used for model
    accuracy. Class 1 is selected river water; class 0 means valid pixels not in
    selected river water, including other classified water; 255 remains NoData.
    The seed is reprojected using its declared CRS and only identifies connected
    components. It does not clip old water to a modern river outline, turn seed
    pixels into water, bridge land/NoData gaps, or interpolate missing pixels.

    Connectivity and the minimum component size are explicit. Global component
    labeling reads a single byte mask under max_pixels; feature-stack inference
    remains windowed. An invalid seed is repaired only if the explicit repair
    option is true, and source/repaired geometry counts and area are audited.
    """
    import geopandas as gpd
    from scipy import ndimage
    from rasterio.features import rasterize
    from shapely import make_valid
    rasterio, CRS, _ = _geo()
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8.")
    if int(min_pixels) != min_pixels or min_pixels < 1:
        raise ValueError("min_pixels must be an integer >= 1.")
    source, seed_path, output = Path(mask_path), Path(seed_path), Path(out_path)
    if source.resolve() == output.resolve():
        raise ValueError("Seeded output must differ from the original ML classification mask.")
    if output.exists() and not overwrite:
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    parsed_year = _filename_year(source)
    year = parsed_year if year is None else int(year)
    if year is None:
        raise ValueError("Provide year when it cannot be determined from the mask filename.")
    if parsed_year is not None and parsed_year != year:
        raise ValueError("Mask filename year disagrees with requested river-selection year.")
    seed = gpd.read_file(seed_path, engine="pyogrio")
    if seed.crs is None:
        raise ValueError("Seed has no declared CRS; assigning a guessed CRS is disabled.")
    original_crs = CRS.from_user_input(seed.crs).to_string()
    original_features = len(seed)
    null_or_empty = seed.geometry.isna() | seed.geometry.is_empty
    seed = seed.loc[~null_or_empty].copy()
    if seed.empty:
        raise ValueError("Seed contains no nonempty geometry.")
    allowed = {"Polygon", "MultiPolygon", "LineString", "MultiLineString"}
    kinds = seed.geom_type.value_counts().to_dict()
    if not set(kinds).issubset(allowed):
        raise ValueError(f"Seed requires line or polygon geometries, found {kinds}.")
    invalid_count = int((~seed.geometry.is_valid).sum())
    if invalid_count and not repair_seed_geometry:
        raise ValueError(f"Seed has {invalid_count} invalid geometries; enable explicit repair or supply a corrected seed.")
    temporary = output.with_name(output.name + ".tmp-" + uuid.uuid4().hex + ".tif")
    try:
        with rasterio.Env(GDAL_CACHEMAX=GDAL_CACHE_BYTES, GDAL_NUM_THREADS="1"):
            with rasterio.open(source) as src:
                if src.count != 1:
                    raise ValueError("Water mask must have one band.")
                meta = _grid_metadata(src)
                if src.width*src.height > int(max_pixels):
                    raise ValueError(f"Global river connectivity needs {src.width*src.height} pixels, exceeding explicit cap {max_pixels}.")
                seed = seed.to_crs(src.crs)
                area_before = float(seed.geometry.area.sum())
                fixed_geometries = []
                def compatible_parts(geometry, target_dimension):
                    if geometry is None or geometry.is_empty:
                        return
                    dimension = 2 if geometry.geom_type in ("Polygon", "MultiPolygon") else (
                        1 if geometry.geom_type in ("LineString", "MultiLineString") else None)
                    if dimension == target_dimension:
                        fixed_geometries.append(geometry)
                    elif geometry.geom_type == "GeometryCollection":
                        for part in geometry.geoms:
                            compatible_parts(part, target_dimension)
                for geometry in seed.geometry:
                    dimension = 2 if geometry.geom_type in ("Polygon", "MultiPolygon") else 1
                    corrected = make_valid(geometry) if not geometry.is_valid else geometry
                    compatible_parts(corrected, dimension)
                if not fixed_geometries or not all(g.is_valid for g in fixed_geometries):
                    raise ValueError("Seed repair left no usable, valid line/polygon geometry.")
                area_after = float(sum(g.area for g in fixed_geometries))
                geometry_digest = hashlib.sha256()
                geometry_digest.update(str(src.crs).encode())
                for geometry in fixed_geometries:
                    geometry_digest.update(geometry.wkb)
                seed_mask = rasterize([(g, 1) for g in fixed_geometries],
                                      out_shape=src.shape, transform=src.transform,
                                      fill=0, dtype="uint8", all_touched=bool(all_touched)).astype(bool)
                data, valid = _read_class_window(src)
                water = valid & (data == 1)
                seed_grid = int(seed_mask.sum())
                seed_valid = int((seed_mask & valid).sum())
                seed_water = int((seed_mask & water).sum())
                if require_seed and not seed_grid:
                    raise ValueError("Seed does not intersect the raster grid; check declared CRS and extent.")
                if require_seed and not seed_valid:
                    raise ValueError("Seed intersects no valid pixels; no river selection can be justified.")
                structure = ndimage.generate_binary_structure(2, 1 if connectivity == 4 else 2)
                components, n_components = ndimage.label(water, structure=structure)
                touching_ids = np.unique(components[seed_mask & water])
                touching_ids = touching_ids[touching_ids != 0]
                component_sizes = np.bincount(components.ravel(), minlength=n_components+1)
                kept_ids = touching_ids[component_sizes[touching_ids] >= int(min_pixels)]
                lookup = np.zeros(n_components+1, dtype=bool)
                lookup[kept_ids] = True
                kept = lookup[components]
                if require_seed and not kept.any() and not allow_empty_selected:
                    raise ValueError("No classified-water component meets the seed/minimum-size rule. No seed burning, snapping or gap filling is performed.")
                if np.any(kept & ~water):
                    raise RuntimeError("River selection introduced water absent from the original ML mask.")
                result_mask = np.full(src.shape, MASK_NODATA, dtype=np.uint8)
                result_mask[valid] = 0
                result_mask[kept] = 1
                with rasterio.open(temporary, "w", **_output_profile(src, "uint8", MASK_NODATA)) as dst:
                    dst.write(result_mask, 1)
                    dst.set_band_description(1, "0_other_valid_1_selected_river_water")
                    dst.update_tags(year=year, model=str(model),
                                    product="river_connected_water_for_GIS_only",
                                    class_0="valid_pixel_not_in_selected_river_water",
                                    class_1="classified_water_component_touching_reference_seed",
                                    connectivity=connectivity, min_component_pixels=int(min_pixels),
                                    seed_all_touched=bool(all_touched), seed=str(seed_path),
                                    forces_seed_to_water="false", fills_gaps="false")
            with rasterio.open(temporary) as check:
                checked, checked_valid = _read_class_window(check)
                if not np.array_equal(checked_valid, valid) or not np.array_equal(checked == 1, kept):
                    raise RuntimeError("River mask failed readback identity for water/validity.")
            raw_water_count, kept_count = int(water.sum()), int(kept.sum())
            excluded_by_min = int(component_sizes[touching_ids].sum()-kept_count)
            result = {
                "status": "complete" if kept_count else "no_selected_river_water",
                "year": year, "model": str(model), "source_mask": str(source),
                "mask": str(output), "seed_path": str(seed_path),
                "seed_source_crs": original_crs, "seed_raster_crs": meta["crs"],
                "seed_source_features": original_features,
                "seed_empty_features_removed": int(null_or_empty.sum()),
                "seed_geometry_types": {str(k): int(v) for k, v in kinds.items()},
                "seed_invalid_features_repaired": invalid_count,
                "seed_repaired_geometry_parts": len(fixed_geometries),
                "seed_area_before_repair_m2": area_before,
                "seed_area_after_repair_m2": area_after,
                "seed_area_change_due_to_repair_m2": area_after-area_before,
                "seed_geometry_sha256": geometry_digest.hexdigest(),
                "seed_pixels_in_grid": seed_grid, "seed_pixels_valid": seed_valid,
                "seed_valid_fraction": seed_valid/seed_grid if seed_grid else None,
                "seed_pixels_classified_water": seed_water,
                "valid_pixels": int(valid.sum()),
                "raw_water_pixels": raw_water_count, "river_water_pixels": kept_count,
                "water_removed_pixels": raw_water_count-kept_count,
                "water_removed_no_seed_pixels": raw_water_count-int(component_sizes[touching_ids].sum()),
                "water_removed_small_seeded_component_pixels": excluded_by_min,
                "raw_components": int(n_components),
                "components_touching_seed": len(touching_ids), "components_kept": len(kept_ids),
                "connectivity": connectivity, "min_component_pixels": int(min_pixels),
                "seed_all_touched": bool(all_touched),
                "water_area_m2": kept_count*meta["pixel_area_m2"],
                "water_removed_area_m2": (raw_water_count-kept_count)*meta["pixel_area_m2"],
                "readback_verified": True, "forces_seed_to_water": False,
                "fills_gaps": False, "clips_to_seed_boundary": False,
                "class_0_meaning": "valid_pixels_other_than_selected_river_water",
                "raster_metadata": meta}
            os.replace(temporary, output)
            _json_atomic(output.with_suffix(".json"), result)
            return result
    finally:
        temporary.unlink(missing_ok=True)


def _polygon_records(data, selected, transform, connectivity=4, max_features=250000):
    from rasterio.features import shapes
    from shapely.geometry import shape
    polygons = []
    for geometry, value in shapes(np.asarray(data, dtype=np.uint8), mask=selected,
                                   transform=transform, connectivity=connectivity):
        polygon = shape(geometry)
        if not polygon.is_valid:
            from shapely import make_valid
            polygon = make_valid(polygon)
        if polygon.geom_type == "GeometryCollection":
            polygons.extend(g for g in polygon.geoms if g.geom_type in ("Polygon", "MultiPolygon"))
        elif polygon.geom_type in ("Polygon", "MultiPolygon"):
            polygons.append(polygon)
        if len(polygons) > max_features:
            raise RuntimeError(f"Vector feature count exceeds safety cap {max_features}; raster remains the authoritative output.")
    return polygons


def _write_vector_pair(geometries, path_stem, crs, year, model, geometry_type, extra=None):
    import geopandas as gpd
    path_stem = Path(path_stem); path_stem.parent.mkdir(parents=True, exist_ok=True)
    n = len(geometries)
    data = {"feat_id": np.arange(n, dtype=np.int32), "year": np.full(n, int(year), dtype=np.int32),
            "model": pd.Series([str(model)]*n, dtype="str")}
    if extra:
        for key, value in extra.items(): data[key] = [value]*n
    frame = gpd.GeoDataFrame(data, geometry=gpd.GeoSeries(geometries, crs=crs), crs=crs)
    if geometry_type.endswith("Polygon"): frame["area_m2"] = frame.geometry.area
    else: frame["length_m"] = frame.geometry.length
    gpkg, shp = path_stem.with_suffix(".gpkg"), path_stem.with_suffix(".shp")
    # pyogrio supports explicit geometry_type for empty outputs, including a
    # legitimate year/pair with zero gain or loss polygons.
    frame.to_file(gpkg, layer=path_stem.name, driver="GPKG", engine="pyogrio",
                  geometry_type=geometry_type, promote_to_multi=True)
    frame.to_file(shp, driver="ESRI Shapefile", engine="pyogrio",
                  geometry_type=geometry_type, promote_to_multi=True, encoding="UTF-8")
    measure = "area" if geometry_type.endswith("Polygon") else "length"
    expected_measure = float(getattr(frame.geometry, measure).sum())
    for saved_path in (gpkg, shp):
        saved = gpd.read_file(saved_path, engine="pyogrio")
        if len(saved) != n or saved.crs != frame.crs:
            raise RuntimeError(f"Vector readback failed feature count/CRS: {saved_path}")
        if not saved.geometry.is_valid.all():
            raise RuntimeError(f"Invalid geometry after vector readback: {saved_path}")
        observed_measure = float(getattr(saved.geometry, measure).sum())
        if not math.isclose(expected_measure, observed_measure, rel_tol=1e-8, abs_tol=0.01):
            raise RuntimeError(f"Vector readback changed geometry {measure}: {saved_path}")
    return {"gpkg": str(gpkg), "shp": str(shp), "features": n,
            "readback_verified": True}


def export_vectors(maskpath, outdir, year, model="SpatialStack", *, connectivity=4,
                   max_vector_pixels=MAX_VECTOR_PIXELS, max_features=250000, clip_geometry=None):
    """Export water polygons and conservative shoreline segments.

    Shoreline = original water boundary intersected with the one-pixel-eroded
    valid-data interior. This excludes artificial NoData/study-edge segments;
    it does NOT create a new boundary around clipped/eroded water polygons.
    Four-connected water is the default; eight-connectivity must be explicit.
    """
    rasterio, _, _ = _geo()
    if connectivity not in (4, 8): raise ValueError("connectivity must be 4 or 8.")
    year = int(year); destination = Path(outdir); destination.mkdir(parents=True, exist_ok=True)
    parsed_year = _filename_year(maskpath)
    if parsed_year is not None and parsed_year != year:
        raise ValueError("Mask filename year disagrees with requested vector year.")
    with rasterio.Env(GDAL_CACHEMAX=GDAL_CACHE_BYTES, GDAL_NUM_THREADS="1"):
        with rasterio.open(maskpath) as src:
            if src.count != 1: raise ValueError("Water mask must have one band.")
            meta = _grid_metadata(src)
            water_scope = ("seed_selected_river_water" if src.tags().get("product") ==
                           "river_connected_water_for_GIS_only" else "all_classified_water")
            if src.width*src.height > int(max_vector_pixels):
                return {"status": "skipped_pixel_limit", "year": year, "model": model,
                        "pixels": src.width*src.height, "limit": int(max_vector_pixels), "source_mask": str(maskpath)}
            data, valid = _read_class_window(src)
            water = valid & (data == 1)
            pixel_area = meta["pixel_area_m2"]
            area = int(water.sum())*pixel_area
            polygons = _polygon_records(data, water, src.transform, connectivity, max_features)
            polygon_area = sum(g.area for g in polygons)
            if not math.isclose(area, polygon_area, rel_tol=1e-8, abs_tol=0.01):
                raise RuntimeError("Vector water area differs from native raster water area.")
            from scipy.ndimage import binary_erosion
            from shapely.ops import unary_union
            interior = binary_erosion(valid, structure=np.ones((3, 3), dtype=bool), border_value=0)
            interior_polygons = _polygon_records(interior.astype(np.uint8), interior, src.transform, 4, max_features)
            interior_geometry = unary_union(interior_polygons)
            shorelines = []
            def add_lines(geometry):
                if geometry.is_empty: return
                if geometry.geom_type == "LineString": shorelines.append(geometry)
                elif geometry.geom_type in ("MultiLineString", "GeometryCollection"):
                    for part in geometry.geoms: add_lines(part)
            for polygon in polygons: add_lines(polygon.boundary.intersection(interior_geometry))
            if clip_geometry is not None:
                from hanriver_study_area import polygon_parts

                # A retained raster cell covers its full square. Clip its vector footprint
                # to the exact polygon without counting the new cut edge as a shoreline.
                polygons = [part for polygon in polygons
                            for part in polygon_parts(polygon.intersection(clip_geometry))]
                uncut_shorelines, shorelines = shorelines, []
                for line in uncut_shorelines:
                    add_lines(line.intersection(clip_geometry))
            safe = _safe_name(model)
            water_files = _write_vector_pair(polygons, destination/f"Water_{safe}_{year}", src.crs, year, model, "MultiPolygon")
            shore_files = _write_vector_pair(shorelines, destination/f"Shoreline_{safe}_{year}", src.crs, year, model, "MultiLineString")
    result = {"status": "complete", "year": year, "model": model, "source_mask": str(maskpath),
              "water_scope": water_scope,
              "water_pixels": int(water.sum()), "valid_pixels": int(valid.sum()),
              "water_area_m2": area, "water_area_km2": area/1e6,
              "exported_vector_water_area_m2": float(sum(g.area for g in polygons)),
              "vector_exactly_clipped_to_study_polygon": clip_geometry is not None,
              "shoreline_length_m": float(sum(g.length for g in shorelines)),
              "connectivity": connectivity, "shoreline_boundary_exclusion_pixels": 1,
              "water": water_files, "shoreline": shore_files,
              "shoreline_definition": "original_water_boundary_intersect_one_pixel_eroded_valid_interior",
              "raster_metadata": meta}
    _json_atomic(destination/f"Vector_Audit_{_safe_name(model)}_{year}.json", result)
    return result


def compare_years(mask_a, mask_b, outdir, year_a, year_b, config=None):
    """Compare exact same-grid masks on their common valid pixels only.

    Change codes: 0 stable nonwater in the selected scope, 1 persistent water,
    2 water gain, 3 water loss, 255 NoData. For unfiltered classification masks,
    nonwater means land; for river-selection masks it means other valid pixels.
    No missing year is synthesized. GeoTIFF creation is windowed;
    three separate gain/loss/persistent-water SHP/GPKG pairs are optional when
    the raster is below the explicit vector size cap.
    """
    rasterio, _, _ = _geo()
    config = dict(config or {})
    year_a, year_b = int(year_a), int(year_b)
    if year_b <= year_a: raise ValueError("year_b must exceed year_a.")
    for filename, requested in ((mask_a, year_a), (mask_b, year_b)):
        detected = _filename_year(filename)
        if detected is not None and detected != requested: raise ValueError("Mask filename year disagrees with requested comparison year.")
    model = str(config.get("model", "SpatialStack")); safe = _safe_name(model)
    destination = Path(outdir); destination.mkdir(parents=True, exist_ok=True)
    output = destination/f"WaterChange_{safe}_{year_a}_{year_b}.tif"
    if output.exists() and not config.get("overwrite", False): raise FileExistsError(output)
    temporary = output.with_name(output.name+".tmp-"+uuid.uuid4().hex+".tif")
    counts = np.zeros(4, dtype=np.int64); valid_a_total = valid_b_total = 0
    try:
        with rasterio.Env(GDAL_CACHEMAX=GDAL_CACHE_BYTES, GDAL_NUM_THREADS="1"):
            with rasterio.open(mask_a) as a, rasterio.open(mask_b) as b:
                if a.count != 1 or b.count != 1: raise ValueError("Annual masks must have one band each.")
                meta = _grid_metadata(a); _grid_metadata(b)
                if a.crs != b.crs or a.transform != b.transform or a.shape != b.shape:
                    raise ValueError("Annual masks do not have EXACTLY the same CRS, transform and dimensions. No resampling is performed.")
                selected_a = a.tags().get("product") == "river_connected_water_for_GIS_only"
                selected_b = b.tags().get("product") == "river_connected_water_for_GIS_only"
                if selected_a != selected_b:
                    raise ValueError("Cannot compare a seed-selected river mask with an unfiltered classification mask.")
                water_scope = "seed_selected_river_water" if selected_a else "all_classified_water"
                with rasterio.open(temporary, "w", **_output_profile(a, "uint8", MASK_NODATA)) as dst:
                    dst.set_band_description(1, "0_stable_other_1_persistent_water_2_gain_3_loss")
                    dst.update_tags(year_a=year_a, year_b=year_b, delta_years=year_b-year_a,
                                    support="intersection_of_valid_pixels", model=model,
                                    water_scope=water_scope)
                    for window in _windows(a.width, a.height, 256):
                        aa, va = _read_class_window(a, window); bb, vb = _read_class_window(b, window)
                        common = va & vb
                        valid_a_total += int(va.sum()); valid_b_total += int(vb.sum())
                        change = np.full(aa.shape, MASK_NODATA, dtype=np.uint8)
                        change[common & (aa == 0) & (bb == 0)] = 0
                        change[common & (aa == 1) & (bb == 1)] = 1
                        change[common & (aa == 0) & (bb == 1)] = 2
                        change[common & (aa == 1) & (bb == 0)] = 3
                        counts += np.bincount(change[common], minlength=4)[:4]
                        dst.write(change, 1, window=window)
            verified = np.zeros(4, dtype=np.int64)
            with rasterio.open(temporary) as check:
                for window in _windows(check.width, check.height, 256):
                    arr = check.read(1, window=window)
                    valid = arr != MASK_NODATA
                    if not np.isin(arr[valid], [0, 1, 2, 3]).all(): raise RuntimeError("Invalid change raster class codes.")
                    verified += np.bincount(arr[valid], minlength=4)[:4]
            if not np.array_equal(counts, verified): raise RuntimeError("Change raster failed readback counts.")
            os.replace(temporary, output)
            pixel_area = meta["pixel_area_m2"]
            stable, persistent, gain, loss = map(int, counts)
            common_count = int(counts.sum())
            water_a, water_b = persistent+loss, persistent+gain
            if water_b-water_a != gain-loss: raise RuntimeError("Water area identity failed.")
            result = {"status": "complete" if common_count else "no_common_valid_pixels", "model": model,
                      "year_a": year_a, "year_b": year_b, "delta_years": year_b-year_a,
                      "source_a": str(mask_a), "source_b": str(mask_b), "change_raster": str(output),
                      "water_scope": water_scope,
                      "support": "intersection_valid_only", "common_valid_pixels": common_count,
                      "valid_pixels_a_total": valid_a_total, "valid_pixels_b_total": valid_b_total,
                      "common_valid_area_m2": common_count*pixel_area,
                      "stable_nonwater_pixels": stable,
                      "stable_land_pixels": stable if not selected_a else None,
                      "persistent_water_pixels": persistent,
                      "water_gain_pixels": gain, "water_loss_pixels": loss,
                      "stable_nonwater_area_m2": stable*pixel_area,
                      "stable_land_area_m2": stable*pixel_area if not selected_a else None,
                      "persistent_water_area_m2": persistent*pixel_area,
                      "water_gain_area_m2": gain*pixel_area, "water_loss_area_m2": loss*pixel_area,
                      "water_a_common_area_m2": water_a*pixel_area, "water_b_common_area_m2": water_b*pixel_area,
                      "net_water_change_m2": (gain-loss)*pixel_area,
                      "net_water_change_m2_per_year": (gain-loss)*pixel_area/(year_b-year_a),
                      "area_identity_verified": True, "readback_verified": True, "vectors": {},
                      "raster_metadata": meta}
            cap = int(config.get("max_vector_pixels", MAX_VECTOR_PIXELS))
            if config.get("export_vectors", True) and meta["width"]*meta["height"] <= cap and common_count:
                with rasterio.open(output) as src:
                    change = src.read(1)
                    for name, code in (("WaterGain", 2), ("WaterLoss", 3), ("PersistentWater", 1)):
                        selected = change == code
                        polygons = _polygon_records(change, selected, src.transform,
                                                     int(config.get("connectivity", 4)),
                                                     int(config.get("max_features", 250000)))
                        expected = int(selected.sum())*pixel_area
                        if not math.isclose(sum(p.area for p in polygons), expected, rel_tol=1e-8, abs_tol=0.01):
                            raise RuntimeError(f"{name} vector area identity failed.")
                        result["vectors"][name] = _write_vector_pair(
                            polygons, destination/f"{name}_{safe}_{year_a}_{year_b}", src.crs,
                            year_b, model, "MultiPolygon", {"year_a": year_a, "year_b": year_b})
                result["vector_status"] = "complete"
            else:
                result["vector_status"] = "disabled" if not config.get("export_vectors", True) else (
                    "skipped_no_common_valid_pixels" if not common_count else "skipped_pixel_limit")
        _json_atomic(destination/f"Change_Audit_{safe}_{year_a}_{year_b}.json", result)
        return result
    finally:
        temporary.unlink(missing_ok=True)


__all__ = ["PREDICTORS", "DEFAULT_MODELS", "PointsValidationError", "read_points",
           "inspect_raster", "extract_year_samples", "infer_raster", "apply_river_seed",
           "export_vectors", "compare_years"]
