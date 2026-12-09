"""Han River V11.3 (2016–2025): annual manual-label training, spatial evaluation and GIS.

The Colab notebook embeds this module and all companion modules. No ESA labels,
old image directory, or a different year's samples are used as fallbacks.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import importlib.metadata
import json
import os
import re
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

import hanriver_geo as geo
import hanriver_ml as ml
import hanriver_reports as reports
import hanriver_comprehensive as comprehensive

CODE_VERSION = "HanRiver_V14_SHAN_20261205"
ANALYSIS_START_YEAR = 2016
ANALYSIS_END_YEAR = 2025
PREDICTORS = list(ml.PREDICTORS)
MY_DRIVE = "/content/drive/MyDrive"
PROJECT_DIR = MY_DRIVE + "/02_NGHIEN_CUU_KHOA_HOC/01_Song_Han"
DATA_DIR = PROJECT_DIR + "/GEE_Exports_HanRiver"

DEFAULT_CONFIG = {
    "samples_dir": MY_DRIVE + "/GEE_HanRiver_Samples_ByYear_SHAN",
    "images_dir": MY_DRIVE + "/GEE_HanRiver_Images_ByYear_SHAN",
    "raw_points_csv": "/content/hanriver_assets_v14_shan/N_2016_2025_GEE_UTF8.csv",
    "river_seed": DATA_DIR + "/SONGHAN.shp",
    "study_area_path": DATA_DIR + "/SONGHAN.shp",
    "output_root": DATA_DIR + "/HanRiver_V14_SHAN_Q1_SCIE",
    "years": [],
    "start_year": ANALYSIS_START_YEAR,
    "end_year": ANALYSIS_END_YEAR,
    "execution_mode": "FULL",  # CHECK_ONLY / TRAIN_ONLY / FULL / POSTPROCESS
    "resume": True,
    "resume_run": "",          # Optional exact existing RUN directory.
    "expected_crs": "EPSG:32649",
    "minimum_observations": 2,
    "csv_raster_rtol": 5e-5,
    "csv_raster_atol": 2e-5,
    "coordinate_tolerance_m": 1.0,
    "ml": dict(ml.DEFAULTS),
    # The same two-origin spatial design is used for every year in this period.
    "year_overrides": {},
    "inference": {"window_size": 256, "batch_size": 32768},
    "gis_models": ["SpatialStack"],
    "use_river_seed": True,
    "connectivity": 8,
    "minimum_patch_pixels": 1,
    "export_vectors": True,
    "make_shap": True,
    "make_planform": True,
    "include_index_baselines": True,
    "reports": {
        "bootstrap_reps": 300,
        "min_bootstrap_groups": 6,
        "report_dpi": 300,
        "make_plots": True,
        "shap_max_samples": 500,
        "nonprobabilistic_models": ["NDWI", "MNDWI"],
        "nonprobabilistic_thresholds": {"NDWI": 0.0, "MNDWI": 0.0},
        "seed": 42,
    },
    "comprehensive": dict(comprehensive.DEFAULTS),
    "planform": {
        "pairs": [(2016, 2020), (2020, 2025), (2016, 2025)],
        "include_consecutive": True,
        "export_vectors": True,
        "max_map_pixels": 20000000,
        "dpi": 300,
    },
}


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(json_safe(data), ensure_ascii=False, indent=2,
                              allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def write_csv(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(2 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def merge_config(config=None):
    result = copy.deepcopy(DEFAULT_CONFIG)
    for key, value in (config or {}).items():
        if key in ("ml", "reports", "inference", "planform", "comprehensive"):
            result[key].update(value)
        else:
            result[key] = copy.deepcopy(value)
    if not (ANALYSIS_START_YEAR <= result["start_year"] <= result["end_year"] <= ANALYSIS_END_YEAR):
        raise ValueError(f"Giai đoạn phải nằm trong {ANALYSIS_START_YEAR}–{ANALYSIS_END_YEAR}.")
    result["execution_mode"] = str(result["execution_mode"]).upper()
    if result["execution_mode"] not in {"FULL", "CHECK_ONLY", "TRAIN_ONLY", "POSTPROCESS"}:
        raise ValueError("execution_mode must be FULL/CHECK_ONLY/TRAIN_ONLY/POSTPROCESS")
    if not result["gis_models"] or len(set(result["gis_models"])) != len(result["gis_models"]):
        raise ValueError("gis_models must be unique and nonempty.")
    return result


def year_config(config, year):
    result = copy.deepcopy(config["ml"])
    overrides = config.get("year_overrides", {})
    result.update(overrides.get(year, overrides.get(str(year), {})))
    return result


def _discover(folder, prefix, suffix, selected_years):
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu GEE mới: {folder}")
    matches = {}
    selected_years = set(selected_years)
    pattern = re.compile(r"^" + re.escape(prefix) + r"(\d{4})(?:[ ._(-].*)?\.[^\.]+$", re.I)
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in suffix:
            continue
        found = pattern.match(path.name)
        if found and int(found.group(1)) in selected_years:
            matches.setdefault(int(found.group(1)), []).append(path)
    duplicates = {y: [str(p) for p in paths] for y, paths in matches.items() if len(paths) > 1}
    if duplicates:
        raise ValueError("Có nhiều tệp cho cùng một năm; hãy chọn một bản xuất GEE nhất quán "
                         "hoặc đổi samples_dir/images_dir sang thư mục chỉ chứa một bộ. "
                         + json.dumps(duplicates, ensure_ascii=False))
    return {y: paths[0] for y, paths in matches.items()}


def _read_annual(csv_path, raster_path, year, raw_points, config):
    """Use GEE CSV features; sample the raster only to verify exact pairing."""
    import rasterio
    normalized, row_audit = geo.read_points(csv_path, metric_crs=config["expected_crs"])
    table = pd.read_csv(csv_path, dtype={"sample_id": str}, encoding="utf-8-sig")
    required = PREDICTORS + ["n_obs", "utm_x", "utm_y", "pixel_id"]
    missing = [name for name in required if name not in table]
    if missing:
        raise ValueError(f"{csv_path.name}: thiếu cột GEE {missing}")
    if len(table) != len(normalized) or set(normalized.year) != {year}:
        raise ValueError(f"Năm bên trong CSV không khớp tên tệp {csv_path.name}")
    result = normalized.copy()
    for feature in PREDICTORS:
        result[feature] = pd.to_numeric(table[feature], errors="raise").to_numpy(float)
    result["n_obs"] = pd.to_numeric(table.n_obs, errors="raise").to_numpy(float)
    result["gee_pixel_id"] = table.pixel_id.astype(str).to_numpy()
    feature_array = result[PREDICTORS].to_numpy(float)
    if not np.isfinite(feature_array).all() or np.any(feature_array == -9999):
        raise ValueError(f"{year}: CSV có giá trị thiếu/NoData trong 11 biến.")
    if not np.isfinite(result.n_obs).all() or (result.n_obs < config["minimum_observations"]).any():
        raise ValueError(f"{year}: n_obs dưới mức cấu hình; cần kiểm tra bộ xuất GEE.")
    dxy = np.hypot(result.x_m - pd.to_numeric(table.utm_x),
                   result.y_m - pd.to_numeric(table.utm_y))
    if (dxy > config["coordinate_tolerance_m"]).any():
        raise ValueError(f"{year}: X/Y và utm_x/utm_y không khớp CRS đã khai báo.")
    source = raw_points.loc[raw_points.year.eq(year)].set_index("sample_id")
    if not set(result.sample_id).issubset(source.index):
        raise ValueError(f"{year}: annual CSV có sample_id không tồn tại trong CSV điểm gốc cùng năm.")
    original = source.loc[result.sample_id].reset_index()
    if not np.array_equal(original.label.to_numpy(), result.label.to_numpy()):
        raise ValueError(f"{year}: nhãn GEE khác nhãn gốc N/D của cùng sample_id.")
    raw_delta = np.hypot(original.x_m.to_numpy() - result.x_m,
                         original.y_m.to_numpy() - result.y_m)
    if (raw_delta > config["coordinate_tolerance_m"]).any():
        raise ValueError(f"{year}: tọa độ annual CSV khác CSV mẫu gốc.")
    meta = geo.inspect_raster(raster_path, expected_crs=config["expected_crs"])
    with rasterio.Env(GDAL_CACHEMAX=64 * 1024**2, GDAL_NUM_THREADS="1"):
        with rasterio.open(raster_path) as src:
            rr, cc = rasterio.transform.rowcol(src.transform, result.x_m.to_numpy(),
                                               result.y_m.to_numpy())
            rr, cc = np.asarray(rr), np.asarray(cc)
            if ((rr < 0) | (cc < 0) | (rr >= src.height) | (cc >= src.width)).any():
                raise ValueError(f"{year}: điểm GEE nằm ngoài ảnh cùng năm.")
            values = np.ma.vstack(list(src.sample(zip(result.x_m, result.y_m), masked=True)))
            array = values.filled(np.nan)
            if np.ma.getmaskarray(values).any() or not np.isfinite(array).all() or (array == -9999).any():
                raise ValueError(f"{year}: điểm GEE rơi vào NoData của GeoTIFF.")
            delta = np.abs(array - feature_array)
            matching = np.isclose(array, feature_array, rtol=config["csv_raster_rtol"],
                                   atol=config["csv_raster_atol"])
            if not matching.all():
                bad = np.flatnonzero(~matching.all(axis=1))
                raise ValueError(f"{year}: {len(bad)} điểm có biến CSV khác GeoTIFF; "
                                 f"max_abs_difference={delta.max():.6g}. Hãy kiểm tra cặp xuất cùng phiên bản GEE.")
    result["raster_row"], result["raster_col"] = rr, cc
    if result.duplicated(["raster_row", "raster_col"]).any():
        raise ValueError(f"{year}: có nhiều điểm trong cùng pixel; cần xuất lại CSV GEE đã xử lý xung đột.")
    summary = {
        "year": year, "n_source_points": len(source), "n_training": len(result),
        "n_not_exported_by_GEE": len(source) - len(result),
        "n_land": int(result.label.eq(0).sum()), "n_water": int(result.label.eq(1).sum()),
        "minimum_n_obs": float(result.n_obs.min()),
        "max_csv_raster_difference": float(delta.max()),
        "max_coordinate_difference_m": float(dxy.max()),
        "n_invalid_feature_rows": 0, "n_duplicate_pixels": 0,
        "band_order_evidence": meta["band_order_evidence"],
        "source_counts_note": "not_exported includes ROI/masking/conflicts/duplicates; reasons require GEE QualitySummary",
    }
    return result, summary, meta


def validate_inputs(config=None):
    """Read only the two new GEE directories and validate all requested years."""
    c = merge_config(config)
    raw_path = Path(c["raw_points_csv"])
    if not raw_path.is_file():
        raise FileNotFoundError(f"Thiếu CSV điểm gốc: {raw_path}; chạy ô giải nén dữ liệu đính kèm.")
    raw, raw_audit = geo.read_points(raw_path, metric_crs=c["expected_crs"])
    expected = list(range(c["start_year"], c["end_year"] + 1))
    selected = sorted(set(map(int, c["years"]))) if c["years"] else expected
    if not selected or not set(selected).issubset(expected):
        raise ValueError(f"Chỉ chọn các năm trong phạm vi: {expected}; years={selected}")
    missing_raw = sorted(set(selected) - set(raw.year.unique()))
    if missing_raw:
        raise ValueError(f"Thiếu điểm tham chiếu gốc cho năm: {missing_raw}.")
    # Restrict audit/reference rows as well as discovery, training and mapping.
    # Duplicate or missing input files outside the requested years are ignored.
    raw = raw.loc[raw.year.isin(selected)].reset_index(drop=True)
    raw_audit = raw_audit.loc[pd.to_numeric(raw_audit.year_raw).isin(selected)].reset_index(drop=True)
    csv_files = _discover(c["samples_dir"], "HanRiver_Training_", {".csv"}, selected)
    raster_files = _discover(c["images_dir"], "HanRiver_Predictors_", {".tif", ".tiff"}, selected)
    missing_csv = sorted(set(selected) - set(csv_files))
    missing_tif = sorted(set(selected) - set(raster_files))
    if missing_csv or missing_tif:
        raise FileNotFoundError(f"Thiếu dữ liệu GEE mới: CSV={missing_csv}; GeoTIFF={missing_tif}. "
                                "Hoàn thành Tasks hoặc đặt years thành danh sách năm muốn xử lý. "
                                "Không thay bằng ảnh ESA/cũ hoặc mẫu năm khác.")
    if c["use_river_seed"] and c["execution_mode"] != "TRAIN_ONLY":
        seed = Path(c["river_seed"])
        required_seed = [seed.with_suffix(s) for s in (".shp", ".shx", ".dbf", ".prj")] if seed.suffix.lower() == ".shp" else [seed]
        if any(not p.is_file() for p in required_seed):
            raise FileNotFoundError("Thiếu bộ SONGHAN dùng chọn nước kết nối: " + str(required_seed) +
                                    ". Sửa river_seed hoặc đặt use_river_seed=False để phân tích toàn ROI.")
    frames, summaries, metadata, inventory = {}, [], {}, []
    template = None
    for year in selected:
        frame, summary, meta = _read_annual(csv_files[year], raster_files[year], year, raw, c)
        key = (meta["crs"], meta["width"], meta["height"], tuple(meta["transform"]))
        if template is not None and key != template:
            raise ValueError(f"{year}: ảnh không cùng extent/lưới với các năm khác; cần xuất lại trên lưới GEE cố định.")
        template = key
        frames[year], metadata[year] = frame, meta
        summaries.append(summary)
        inventory.append({"year": year, "csv": str(csv_files[year]), "raster": str(raster_files[year]),
                          "csv_sha256": sha256(csv_files[year]), "raster_sha256": sha256(raster_files[year]),
                          "csv_bytes": csv_files[year].stat().st_size,
                          "raster_bytes": raster_files[year].stat().st_size})
        print(f"{year}: CSV ↔ GeoTIFF khớp; {len(frame)} mẫu "
              f"({summary['n_land']} đất, {summary['n_water']} nước).", flush=True)
    return {"config": c, "frames": frames, "years": selected, "raw_points": raw,
            "raw_audit": raw_audit, "summary": pd.DataFrame(summaries),
            "metadata": metadata, "inventory": inventory, "raw_sha256": sha256(raw_path)}


def add_index_baselines(oof, frame):
    """Fixed zero-index baselines, evaluated on the same held-out observations.

    expit(score) is a schema-only bounded score; reports explicitly exclude these
    methods from probability calibration/Brier/log-loss calculations.
    """
    if oof.empty:
        return oof.copy()
    base = oof.loc[oof.model.eq("SpatialStack")].copy()
    values = frame.set_index("sample_id")
    ordered = values.loc[base.sample_id]
    green, nir = ordered.Green.to_numpy(), ordered.NIR.to_numpy()
    den = green + nir
    ndwi = np.divide(green - nir, den, out=np.full_like(den, np.nan), where=np.abs(den) > 1e-6)
    indices = {"NDWI": ndwi, "MNDWI": ordered.MNDWI.to_numpy()}
    frames = [oof]
    for name, score in indices.items():
        good = np.isfinite(score)
        out = base.loc[good].copy()
        out["model"], out["score"] = name, score[good]
        out["probability"] = expit(score[good])
        out["threshold"] = 0.5
        out["prediction"] = (score[good] >= 0).astype(int)
        out["probability_role"] = "bounded_score_only_not_a_probability"
        frames.append(out)
    return pd.concat(frames, ignore_index=True, sort=False)


def _run_signature(validated):
    c = copy.deepcopy(validated["config"])
    for key in ("execution_mode", "resume", "resume_run", "output_root"):
        c.pop(key, None)
    versions = {}
    for package in ("numpy", "pandas", "scikit-learn", "scipy", "lightgbm", "catboost", "rasterio", "shapely", "geopandas"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not_installed"
    modules = {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("hanriver_*.py"))}
    seed_files = {}
    seed = Path(validated["config"]["river_seed"])
    if validated["config"]["use_river_seed"] and seed.exists():
        paths = [seed.with_suffix(s) for s in (".shp", ".shx", ".dbf", ".prj")] if seed.suffix.lower() == ".shp" else [seed]
        seed_files = {str(p): sha256(p) for p in paths if p.exists()}
    study_files = {str(p): sha256(p) for p in validated.get("study_area_files", ())}
    description = {"code_version": CODE_VERSION, "config": c, "inputs": validated["inventory"],
                   "raw_points_sha256": validated["raw_sha256"], "river_seed_files": seed_files,
                   "study_area_files": study_files,
                   "module_sha256": modules, "package_versions": versions}
    digest = hashlib.sha256(json.dumps(json_safe(description), sort_keys=True).encode()).hexdigest()
    return digest, description


def _open_run(validated):
    c = validated["config"]
    signature, description = _run_signature(validated)
    root = Path(c["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    pointer = root / "Latest_run.json"
    explicit = c.get("resume_run", "")
    selected = Path(explicit) if explicit else None
    if selected is None and c["resume"] and pointer.exists():
        old = json.loads(pointer.read_text())
        if old.get("signature") == signature:
            selected = Path(old["run_dir"])
    if selected is not None:
        if selected.resolve().parent != root.resolve():
            raise ValueError('Resume path must be an immediate RUN directory within the configured V14 output root.')
        manifest_path = selected / "00_Audit" / "Run_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Không có manifest của lần chạy: {selected}")
        old = json.loads(manifest_path.read_text())
        if old.get("signature") != signature:
            raise ValueError("Lần chạy cũ khác dữ liệu/cấu hình/mã/phiên bản. Để resume_run rỗng để tạo lần chạy mới.")
    else:
        if c["execution_mode"] == "POSTPROCESS":
            raise FileNotFoundError("POSTPROCESS cần một lần chạy đã huấn luyện với cùng dữ liệu/cấu hình; "
                                    "đặt resume_run đến thư mục đó hoặc chạy FULL/TRAIN_ONLY trước.")
        stamp = datetime.now(timezone.utc).strftime("RUN_%Y%m%dT%H%M%S_%fZ")
        selected = root / stamp
        selected.mkdir(parents=True, exist_ok=False)
    for folder in ("00_Audit", "01_Models", "02_Accuracy", "03_Rasters", "04_River_GIS", "05_Planform", "06_SHAP"):
        (selected / folder).mkdir(exist_ok=True)
    write_json(selected / "00_Audit/Run_manifest.json", {"signature": signature, **description})
    write_json(selected / "00_Audit/Effective_config.json", c)
    write_json(pointer, {"signature": signature, "run_dir": str(selected)})
    return selected, signature


def _checked_inference_record(path, source_sha, fingerprint):
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    if value.get("source_sha256") != source_sha or value.get("model_fingerprint") != fingerprint:
        return None
    result = value["result"]
    file_hashes = value.get("output_sha256", {})
    for name, digest in file_hashes.items():
        if not Path(name).exists() or sha256(name) != digest:
            return None
    required = [p for item in result["models"].values() for p in (item["probability"], item["mask"])]
    if not file_hashes or any(p not in file_hashes for p in required):
        return None
    return result


def run(config=None):
    """Execute one complete annual pipeline; all persistent outputs live in Drive."""
    validated = validate_inputs(config)
    c = validated["config"]
    run_dir, signature = _open_run(validated)
    audit_dir = run_dir / "00_Audit"
    write_csv(audit_dir / "Input_QA_by_year.csv", validated["summary"])
    write_csv(audit_dir / "Raw_points_row_audit.csv", validated["raw_audit"])
    write_json(audit_dir / "Raster_metadata.json", validated["metadata"])
    write_json(audit_dir / "Input_inventory.json", validated["inventory"])
    spatial_audits = []
    print("\nKiểm tra khả thi thiết kế không gian trước khi huấn luyện...", flush=True)
    for year in validated["years"]:
        try:
            checked = ml.check_spatial_design(validated["frames"][year], year_config(c, year))
            checked["year"] = year
            spatial_audits.append(checked)
        except ml.SpatialCVError as exc:
            write_csv(audit_dir / f"Spatial_design_FAILED_{year}.csv", exc.audit)
            raise
    write_csv(audit_dir / "Spatial_design_preflight.csv", pd.concat(spatial_audits, ignore_index=True))
    print(f"Dữ liệu và thiết kế kiểm định đã đạt: {len(validated['years'])} năm.\nKết quả: {run_dir}", flush=True)
    if c["execution_mode"] == "CHECK_ONLY":
        return {"run_dir": str(run_dir), "input_qa": validated["summary"], "status": "checked_only", "years": validated["years"], "signature": signature}
    all_oof, all_folds, all_records, status = [], [], [], []
    inference_by_year = {}
    for year, item in zip(validated["years"], validated["inventory"]):
        print(f"\n{'=' * 16} NĂM {year} {'=' * 16}", flush=True)
        model_dir = run_dir / "01_Models" / str(year)
        model_dir.mkdir(exist_ok=True)
        frame = validated["frames"][year]
        write_csv(audit_dir / f"Validated_training_{year}.csv", frame)
        effective = year_config(c, year)
        write_json(model_dir / "Spatial_config.json", effective)
        try:
            fitted = (ml.load_year_result(frame, effective, model_dir)
                      if c["execution_mode"] == "POSTPROCESS"
                      else ml.fit_year(frame, effective, model_dir))
            bundle = fitted["bundle"]
            oof = fitted["oof"]
            if c["include_index_baselines"]:
                oof = add_index_baselines(oof, frame)
            all_oof.append(oof)
            all_folds.append(fitted["fold_metrics"])
            if c["make_shap"]:
                reports.shap_year(bundle, frame, run_dir / "06_SHAP" / str(year), c["reports"])
            if c["execution_mode"] != "TRAIN_ONLY":
                raster_dir = run_dir / "03_Rasters" / str(year)
                raster_dir.mkdir(exist_ok=True)
                stamp = raster_dir / "Inference_checkpoint.json"
                inference = _checked_inference_record(stamp, item["raster_sha256"], bundle["fingerprint"])
                if inference is None:
                    inference = geo.infer_raster(item["raster"], bundle, ml.predict_methods, raster_dir,
                                                {**c["inference"], "year": year,
                                                 "model_names": list(bundle["thresholds"]),
                                                 "entropy_model": "SpatialStack", "overwrite": True})
                    paths = [p for obj in inference["models"].values() for p in (obj["probability"], obj["mask"])]
                    if inference.get("entropy"):
                        paths.append(inference["entropy"])
                    write_json(stamp, {"source_sha256": item["raster_sha256"],
                                      "model_fingerprint": bundle["fingerprint"], "result": inference,
                                      "output_sha256": {p: sha256(p) for p in paths}})
                else:
                    print(f"{year}: tái sử dụng raster đã xác minh hash/dữ liệu/mô hình.", flush=True)
                inference_by_year[year] = inference
                for model in c["gis_models"]:
                    if model not in inference["models"]:
                        raise ValueError(f"GIS model {model} không nằm trong mô hình đã xuất.")
                    paths = inference["models"][model]
                    folder = run_dir / "04_River_GIS" / model / str(year)
                    folder.mkdir(parents=True, exist_ok=True)
                    raw_mask, analysis_mask = paths["mask"], paths["mask"]
                    if c["use_river_seed"]:
                        selected = geo.apply_river_seed(raw_mask, c["river_seed"],
                                                       folder / f"RiverMask_{model}_{year}.tif",
                                                       year=year, model=model,
                                                       connectivity=c["connectivity"],
                                                       min_pixels=c["minimum_patch_pixels"],
                                                       repair_seed_geometry=True, overwrite=True)
                        analysis_mask = selected["mask"]
                    vector = {}
                    if c["export_vectors"]:
                        vector = geo.export_vectors(analysis_mask, folder, year, model,
                                                    connectivity=4)
                    all_records.append({"year": year, "model": model, "raw_mask": raw_mask,
                                        "analysis_mask": analysis_mask, "probability": paths["probability"],
                                        "threshold": paths["threshold"],
                                        "water_gpkg": vector.get("water", {}).get("gpkg"),
                                        "shoreline_gpkg": vector.get("shoreline", {}).get("gpkg")})
            status.append({"year": year, "status": "completed", "n_samples": len(frame),
                           "origins": len(effective["origin_shifts"]), "fingerprint": bundle["fingerprint"]})
            write_csv(audit_dir / "Year_status.csv", pd.DataFrame(status))
            del fitted, bundle
            gc.collect()
        except Exception as exc:
            status.append({"year": year, "status": "failed", "error": str(exc)})
            write_csv(audit_dir / "Year_status.csv", pd.DataFrame(status))
            (audit_dir / f"Failure_{year}.txt").write_text(traceback.format_exc(), encoding="utf-8")
            raise
    oof = pd.concat(all_oof, ignore_index=True, sort=False)
    write_csv(run_dir / "02_Accuracy/Outer_OOF_repeated.csv", oof)
    write_csv(run_dir / "02_Accuracy/Outer_fold_metrics.csv", pd.concat(all_folds, ignore_index=True))
    accuracy = reports.build_accuracy(oof, run_dir / "02_Accuracy", c["reports"])
    planform = None
    if all_records:
        write_csv(audit_dir / "Analysis_raster_index.csv", pd.DataFrame(all_records))
    if c["make_planform"] and c["execution_mode"] != "TRAIN_ONLY":
        import hanriver_planform
        planform = hanriver_planform.build_planform(all_records, run_dir / "05_Planform",
                                                    {**c["planform"], "models": c["gis_models"], "overwrite": True})
    comprehensive_result = comprehensive.build(validated, accuracy, all_records, inference_by_year, run_dir, c["comprehensive"], oof_repeated=oof, fold_metrics=pd.concat(all_folds, ignore_index=True))
    notes = {
        "training": "Separate model per year using only the same-year GEE Training CSV.",
        "features": PREDICTORS,
        "validation": "Held-out buffered spatial outer folds; tuning/calibration/thresholds/weights use training folds only.",
        "analysis_period": "2016–2025 only; the supplied default uses two spatial origins for every year.",
        "independence": "N_09_25 labels are training/development labels, not a new independent reference survey.",
        "probabilities": "Calibrated to the curated labelled sample distribution; landscape prevalence is not known.",
        "index_baselines": "Fixed NDWI>=0 and MNDWI>=0; ranking scores, not calibrated probabilities; no probability metrics.",
        "gis_scope": "Raw ML masks and seed-selected river masks are separate outputs.",
        "seed": "SONGHAN is an existing spatial selection polygon, not historical truth; geometry repaired and reprojected with audit.",
        "boundaries": "Water-to-valid-land grid edges, excluding interfaces with NoData; not surveyed bank lines.",
        "changes": "Mapped water gain/loss on common observed support, not proven erosion/accretion or causal effects.",
        "season": "GEE seasonal composites March-August; labels by year do not ensure matching date/tide.",
        "dem": "Elevation and slope are static SRTM-derived predictors, not annual terrain surveys.",
        "ci": "Cluster bootstrap intervals condition on the fitted held-out predictions, not full refitting uncertainty.",
        "package_versions": _run_signature(validated)[1]["package_versions"],
    }
    write_json(audit_dir / "Interpretation_and_limits.json", notes)
    result = {"run_dir": str(run_dir), "status": "completed", "years": validated["years"],
              "signature": signature, "input_qa": validated["summary"],
              "accuracy": accuracy, "planform": planform, "comprehensive": comprehensive_result}
    write_json(audit_dir / "Completion.json", {k: v for k, v in result.items() if k not in {"input_qa", "accuracy"}})
    print(f"\nHOÀN TẤT. Kết quả đã lưu: {run_dir}", flush=True)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to a JSON configuration file")
    arguments = parser.parse_args()
    run(json.loads(Path(arguments.config).read_text(encoding="utf-8")))
