"""Portable adaptation of the archived training and mapping notebook.

Scientific settings and computational cells retained; full refitting requires the recorded environment.
"""
# ==============================================================================
# 0. ENVIRONMENT
# ==============================================================================
import os, re, sys, json, math, glob, gc, warnings, subprocess, importlib, hashlib
from datetime import datetime, timezone
from pathlib import Path

# Install dependencies explicitly before execution. No cloud mount is required.
IN_COLAB = False

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import shapes, rasterize, geometry_mask
from rasterio.transform import from_origin
from rasterio.windows import Window
from rasterio.plot import show as rio_show
from shapely.geometry import Point, LineString, GeometryCollection, mapping, box
from shapely.ops import unary_union, linemerge
from scipy.spatial import cKDTree
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import (
    theilslopes, linregress, spearmanr, t as student_t,
    gaussian_kde, wilcoxon
)
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm

from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss, log_loss,
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, confusion_matrix, roc_curve,
    precision_recall_curve, silhouette_score
)
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

import lightgbm as lgb
from catboost import CatBoostClassifier
import optuna
import shap
import skgstat as skg
import pygeoops
import pymannkendall as mk
import ruptures as rpt
import joblib
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import Patch, Rectangle
import seaborn as sns
from IPython.display import display

warnings.filterwarnings('default')
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Journal-oriented plotting defaults. Figures are also exported as PDF.
sns.set_theme(style='ticks', context='paper')
mpl.rcParams.update({
    'font.family':'serif',
    'font.serif':['Times New Roman','DejaVu Serif'],
    'axes.titlesize':10,
    'axes.labelsize':10,
    'xtick.labelsize':8.5,
    'ytick.labelsize':8.5,
    'legend.fontsize':8,
    'figure.dpi':150,
    'savefig.dpi':600,
    'savefig.bbox':'tight',
    'pdf.fonttype':42,
    'ps.fonttype':42,
    'axes.spines.top':False,
    'axes.spines.right':False,
})
print('Environment ready.')

# ==============================================================================
# 1. CONFIGURATION — EDIT THIS CELL FIRST
# ==============================================================================
DATA_DIR = str(Path(os.environ['HANRIVER_INPUT_DIR']).resolve())
IMAGES_DIR = str(Path(DATA_DIR) / 'predictors')
CSV_PATH = os.path.join(DATA_DIR, 'HanRiver_TrainingData_ESA_Reference_Balanced.csv')
BOUNDARY_SHP = os.path.join(DATA_DIR, 'Tp_Da_Nang_chung.shp')

RUN_ID = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
REUSE_RUN_ROOT = None  # only set to a real completed V10 run when deliberately resuming.
PROJECT_ROOT = str(Path(os.environ['HANRIVER_OUTPUT_DIR']).resolve())
if Path(PROJECT_ROOT).exists() and any(Path(PROJECT_ROOT).iterdir()):
    raise FileExistsError('Use a new, empty output directory.')
if Path(PROJECT_ROOT).is_relative_to(Path(DATA_DIR)) or Path(DATA_DIR).is_relative_to(Path(PROJECT_ROOT)):
    raise ValueError('Inputs and outputs must use separate directories.')
ML_DIR = os.path.join(PROJECT_ROOT, '01_ML')
RASTER_DIR = os.path.join(PROJECT_ROOT, '02_Annual_Rasters')
VECTOR_DIR = os.path.join(PROJECT_ROOT, '03_Annual_Water_Polygons')
PLANFORM_DIR = os.path.join(PROJECT_ROOT, '04_Planform_Dynamics')
FIG_DIR = os.path.join(PROJECT_ROOT, '05_Figures_Main')
SUPP_DIR = os.path.join(PROJECT_ROOT, '06_Supplementary')
TABLE_DIR = os.path.join(PROJECT_ROOT, '07_Tables')
for d in [PROJECT_ROOT, ML_DIR, RASTER_DIR, VECTOR_DIR, PLANFORM_DIR, FIG_DIR, SUPP_DIR, TABLE_DIR]:
    os.makedirs(d, exist_ok=True)

WORK_CRS = 'EPSG:32648'
YEAR_MIN, YEAR_MAX = 1995, 2025

# Fixed temporal scales for manuscript analysis.
FIVE_YEAR_INTERVALS = [(1995,2000),(2000,2005),(2005,2010),(2010,2015),(2015,2020),(2020,2025)]
LONG_TERM_INTERVAL = (1995,2025)
MIN_YEARS_LOCAL_TREND = 4  # 5-year windows normally contain 6 annual observations.

RASTER_TEMPLATE = 'HanRiver_Predictors_{year}.tif'

# This order must match the raster stack when band descriptions are absent.
RASTER_BAND_ORDER = [
    'Blue','Green','Red','NIR','SWIR1','SWIR2',
    'MNDWI','NDVI','NDBI','Elevation','Slope'
]
RAW_SPECTRAL = ['Blue','Green','Red','NIR','SWIR1','SWIR2']
TERRAIN = ['Elevation','Slope']
DERIVED_INDICES = ['MNDWI','NDVI','NDBI']
PRIMARY_FEATURES = RAW_SPECTRAL + TERRAIN
INDEX_AUGMENTED_FEATURES = RAW_SPECTRAL + DERIVED_INDICES + TERRAIN
TARGET = 'label'

# Runtime switches
QUICK_MODE = False
RUN_NESTED_SPATIAL_VALIDATION = True
RUN_FINAL_TRAINING = True
RUN_ABLATION = True
RUN_SHAP = True
RUN_ANNUAL_INFERENCE = True
RUN_PLANFORM_ANALYSIS = True
RUN_GLOBAL_PELT = False
RUN_THRESHOLD_SENSITIVITY = True
RUN_BLOCK_SENSITIVITY = True
RUN_MMU_SENSITIVITY = True
RUN_ANNUAL_REGIME_CLUSTERING = False

# Primary algorithms. XGBoost is deliberately excluded because outer-spatial
# validation remained unstable after monotonic calibration protection.
MODEL_NAMES = ['LightGBM','CatBoost','HistGB']
AUTO_EXCLUDE_UNSTABLE_MODELS = False  # QC is diagnostic; never select candidates on outer outcomes.
MIN_ENSEMBLE_MODELS = 2
MODEL_QC_MIN_MEDIAN_RAW_AUC = 0.70
MODEL_QC_MIN_MEDIAN_RAW_AP = 0.65
MODEL_QC_CATASTROPHIC_AUC = 0.40
MODEL_QC_MAX_CATASTROPHIC_FRACTION = 0.20
MODEL_QC_MAX_SHIFT_MEDIAN_AUC_GAP = 0.25
FORCE_EXCLUDE_MODELS = []
FORCE_INCLUDE_MODELS = []
OUTER_ORIGIN_SHIFTS = [(0.0,0.0),(0.5,0.5)] if not QUICK_MODE else [(0.0,0.0)]
N_OUTER_SPLITS = 5
N_INNER_SPLITS = 4
NESTED_OPTUNA_TRIALS = 12 if not QUICK_MODE else 3
FINAL_OPTUNA_TRIALS = 20 if not QUICK_MODE else 5
TUNING_METRIC = 'roc_auc'  # 'roc_auc' or 'average_precision'
BUFFER_MULTIPLIER = 1.0
MIN_TRAIN_AFTER_BUFFER = 150
MIN_TEST_SIZE = 30
BLOCK_MULTIPLIERS = [0.75,1.0,1.5,2.0]

# Adaptive inner CV. Outer CV remains strict at the selected full buffer.
INNER_BUFFER_FRACTIONS = [1.0, 0.75, 0.50, 0.25, 0.0]
INNER_BLOCK_FRACTIONS = [1.0, 0.75, 0.50]
INNER_SPLIT_CANDIDATES = [4, 3, 2]
INNER_SHIFT_CANDIDATES = [
    (0.25,0.25), (0.00,0.00), (0.50,0.50),
    (0.25,0.75), (0.75,0.25)
]
MIN_INNER_TRAIN = 50
MIN_INNER_TEST = 15
MIN_INNER_OOF_COVERAGE = 0.50
ALLOW_UNBUFFERED_INNER_FALLBACK = False

CALIBRATION_METHOD = 'platt'
THRESHOLD_CRITERION = 'mcc'  # 'mcc', 'f1', or 'youden'
ECE_BINS = 10
DEPLOYMENT_PREVALENCE = None
AOA_QUANTILE = 0.95
INFERENCE_WINDOW_ROWS = 512
REBUILD_ANNUAL_OUTPUTS = True  # V9 always regenerates outputs for current seed/domain/model
MIN_VECTOR_POLYGON_M2 = 4 * (30**2)

# Planform / polygon analysis (NO transects)
OCCUPANCY_STABLE_THRESHOLD = 0.50
PERSISTENCE_RES_M = 30
CENTERLINE_DENSIFY_M = 30
CENTERLINE_MIN_BRANCH_M = 500
CENTERLINE_SIMPLIFY_M = 20
# This tolerance only matches annual centerlines to the SONGHAN reference.
# It does not select/filter water or change patches.
CENTERLINE_MATCH_DISTANCE_M = 90.0
MIN_OCCUPANCY_VALID_YEARS = 8
MIN_VALID_YEARS_TREND = 8
FDR_ALPHA = 0.05
MMU_PIXELS = [0,1,4,9]
PIXEL_SIZE_M = 30
MIN_CHANGE_PATCH_M2 = 4 * (PIXEL_SIZE_M**2)
PELT_PENALTY_FACTOR = 3.0
REGIME_K_MIN, REGIME_K_MAX = 2, 5


# River-connected change filtering (TOPOLOGY ONLY — no buffer around the river).
CONNECTED_CHANGE_ONLY = True
CHANGE_CONNECTIVITY_MODE = 'annual_SONGHAN_seeded_components_before_overlay'
# Minimum mapped change patch remains controlled by MIN_CHANGE_PATCH_M2 above.
# Detached gain/loss is retained only in audit columns, not in manuscript totals/maps.

# Figure settings
EXPORT_PDF = True
EXPORT_SVG = False
FIGURE_PALETTE = {
    'LightGBM':'#E69F00', 'CatBoost':'#009E73',
    'HistGB':'#CC79A7', 'Ensemble':'#000000',
    'Water_Gain':'#0072B2', 'Water_Loss':'#D55E00', 'Persistent_Water':'#56B4E9'
}

# Optional independent hydrology CSV with a Year column.
HYDROLOGY_CSV = None

print('Training CSV:', CSV_PATH)
print('Annual rasters:', IMAGES_DIR)
print('Output root:', PROJECT_ROOT)
try:
    freeze = subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)
    Path(os.path.join(PROJECT_ROOT,'Q1_V10_Environment_Freeze.txt')).write_text(freeze,encoding='utf-8')
except Exception as e:
    print('Environment manifest warning:',repr(e))


# ==============================================================================
# V6 OPTIONAL EVIDENCE INPUTS — drop files into DATA_DIR using these names
# ==============================================================================
# Independent validation points: columns Year, lon, lat, label (0/1).
INDEPENDENT_VALIDATION_CSV = os.path.join(DATA_DIR, 'HanRiver_Independent_Validation_Points.csv')

# Independent reference-water polygons for map validation.
# Accepted names inside the directory: Reference_Water_YYYY.shp/.gpkg/.geojson
REFERENCE_WATER_DIR = os.path.join(DATA_DIR, 'Reference_Water_Validation')

# Acquisition/sensor support metadata: at minimum Year; recommended columns:
# Sensor, N_Scenes, Median_DOY, DOY_Min, DOY_Max, Cloud_Free_Obs,
# Tide_m, Discharge_m3s, Rainfall_mm.
ACQUISITION_METADATA_CSV = os.path.join(DATA_DIR, 'HanRiver_Acquisition_Metadata.csv')

# Annual environmental/human drivers: Year + numeric driver columns.
DRIVER_CSV = os.path.join(DATA_DIR, 'HanRiver_Annual_Drivers.csv')

# Optional event/intervention timeline: Year, Event, Category, Notes.
INTERVENTION_CSV = os.path.join(DATA_DIR, 'HanRiver_Interventions.csv')

# Optional fixed reach polygons. Required geometry; optional Reach_ID / Reach_Name.
REACHES_SHP = os.path.join(DATA_DIR, 'HanRiver_Reaches.shp')

# Reliability / uncertainty settings.
RESIDUAL_K_NEIGHBORS = 8
RESIDUAL_MORAN_PERMUTATIONS = 999 if not QUICK_MODE else 199
UNCERTAINTY_SD_MULTIPLIER = 1.96
UNCERTAINTY_WITHIN_AOA_ONLY = False  # keep the same support as primary annual areas
UNCERTAINTY_ENDPOINT_YEARS = sorted(set([y for ab in FIVE_YEAR_INTERVALS for y in ab] + list(LONG_TERM_INTERVAL)))
SAVE_UNCERTAINTY_ENVELOPE_RASTERS = True

# Driver analysis. A positive lag means the driver precedes the planform response.
DRIVER_LAGS_YEARS = [0, 1, 2]
DRIVER_MIN_N = 8
# Specify <=4 driver columns for confirmatory multivariable HAC regression.
# Leave empty to run only exploratory lagged Spearman + FDR.
DRIVER_MODEL_COLUMNS = []
DRIVER_HAC_MAXLAGS = 1

# Map-validation boundary sampling step (m).
BOUNDARY_VALIDATION_STEP_M = 30

# Acquisition QC thresholds (diagnostic only).
MIN_VALID_PIXEL_FRACTION = 0.50
MIN_AOA_COVERAGE_FLAG = 0.80

# Mandatory SONGHAN input: keep .shp, .shx, .dbf, .prj in the same directory.
SONGHAN_SHP = os.path.join(DATA_DIR, 'SONGHAN.shp')
# Preferred: an independently delineated polygon for the study reach.
RIVER_STUDY_AOI_SHP = None
# Used only if no study polygon is supplied; includes river plus land training examples.
RIVER_DOMAIN_MARGIN_M = 2500.0
RIVER_CONNECTIVITY = 4  # primary edge-sharing; 8-neighbour alternative is audited separately
SEED_ALL_TOUCHED = True
RIVER_MMU_PIXELS = 4
# Global common support is diagnostic only; do not censor all years by it.
MIN_COMMON_VALID_FRACTION = 0.80
COMMON_SUPPORT_POLICY = 'diagnostic_only'
# Annual low coverage warns by default; no seed/no valid predictors is a real error.
ANNUAL_SUPPORT_POLICY = 'with_qc'  # or 'error' to enforce MIN_VALID_PIXEL_FRACTION

EXPORT_ANNUAL_VALID_SUPPORT = True
# Change totals use all changes of already-mapped annual river water.
# Patch-level descriptive plots may omit small slivers; omitted area is audited separately.
# V9.1: find rasters and allow transparent analysis of available observed years.
MISSING_YEAR_POLICY = 'available'  # missing years are skipped in analysis, joined across in plots
RASTER_SEARCH_RECURSIVE = True
# Set a real existing path if a year has a different product name or ambiguous copies.
RASTER_PATH_OVERRIDES = {}
# Example: set an explicitly verified alternate predictor path for a year.


# V10 prespecified methodological settings. Declare BEFORE viewing outer results.
V10_VERSION = 'V10_METHOD_PRACTICE'
CV_BLOCK_M = 2000.0
CV_BUFFER_M = 2000.0  # fixed design; full-data variogram is a descriptive diagnostic.
V10_STACK_RIDGE = 0.02
V10_META_BLOCK_BALANCE = True  # each training spatial block has equal total meta-risk weight.
V10_MIN_META_N = 60
V10_DI_QUANTILE = 0.95
RUN_V10_EXTENSIONS = True
V10_SCENARIO_OFFSETS = [-0.10, -0.05, 0.0, 0.05, 0.10]
V10_SCENARIO_MMUS = [1, 4, 9]
V10_SCENARIO_CONNECTIVITY = [4, 8]
V10_SCENARIO_ENSEMBLES = ['SpatialStack', 'UniformEnsemble']
V10_CONSISTENCY_FRACTION = 0.90
V10_GRID_TARGET_M = 500.0  # rounded to whole pixels and actual cell size exported.
V10_BOOTSTRAP_REPS = 999 if not QUICK_MODE else 99
V10_VALIDATION_PAIRS = [LONG_TERM_INTERVAL, FIVE_YEAR_INTERVALS[-1]]
V10_VALIDATION_ALLOCATIONS = {0:80, 1:120, 2:120, 3:80}
V10_REFERENCE_LABELS_CSV = os.path.join(DATA_DIR, 'HanRiver_V10_Independent_Change_Labels.csv')
V10_METHOD_DIR = os.path.join(PROJECT_ROOT, '09_V10_Method_and_Practice')
V10_MAP_DIR = os.path.join(V10_METHOD_DIR, 'Maps')
V10_SAMPLE_DIR = os.path.join(V10_METHOD_DIR, 'Independent_Validation')
for d in [V10_METHOD_DIR, V10_MAP_DIR, V10_SAMPLE_DIR]: os.makedirs(d, exist_ok=True)
METHOD_SIGNATURE = hashlib.sha256(json.dumps({
    'version': V10_VERSION, 'models': MODEL_NAMES, 'features': PRIMARY_FEATURES,
    'block': CV_BLOCK_M, 'buffer': CV_BUFFER_M, 'ridge': V10_STACK_RIDGE,
    'meta_min_n': V10_MIN_META_N, 'meta_block_balance': V10_META_BLOCK_BALANCE, 'calibration': CALIBRATION_METHOD,
    'threshold': THRESHOLD_CRITERION, 'seed': RANDOM_SEED, 'quick': QUICK_MODE,
    'trials': [NESTED_OPTUNA_TRIALS, FINAL_OPTUNA_TRIALS],
    'di_quantile': V10_DI_QUANTILE, 'deployment_prevalence': DEPLOYMENT_PREVALENCE,
    'inner': [INNER_BUFFER_FRACTIONS, INNER_BLOCK_FRACTIONS, INNER_SPLIT_CANDIDATES,
              MIN_INNER_OOF_COVERAGE, ALLOW_UNBUFFERED_INNER_FALLBACK]
}, sort_keys=True).encode()).hexdigest()
print('V10 run root:', PROJECT_ROOT)

# Independent reference assessment extension. Keep training/model signatures unchanged.
REF_MAP_MANIFEST_CSV = os.path.join(DATA_DIR, 'HanRiver_V10_Reference_Maps.csv')
REF_MAX_YEAR_OFFSET = 0  # actual reference dates must match endpoints unless a scientific tolerance is declared.
REF_MIN_EXTERNAL_POINTS_PER_CLASS = 20
REF_ENABLE_LEGACY_VALIDATORS = False  # replaced by V10-E1/E2 with explicit label targets and independent coverage.


# ==============================================================================
# 2. GENERAL UTILITIES + FIGURE HELPERS
# ==============================================================================
def save_csv(df, path):
    df.to_csv(path, index=False, encoding='utf-8-sig')
    return path

def save_figure(fig, stem, folder=FIG_DIR, dpi=600):
    os.makedirs(folder, exist_ok=True)
    png=os.path.join(folder, stem+'.png')
    fig.savefig(png, dpi=dpi, bbox_inches='tight')
    if EXPORT_PDF:
        fig.savefig(os.path.join(folder, stem+'.pdf'), bbox_inches='tight')
    if EXPORT_SVG:
        fig.savefig(os.path.join(folder, stem+'.svg'), bbox_inches='tight')
    return png

def panel_label(ax, label, x=-0.10, y=1.04):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=11, fontweight='bold', va='bottom')

def safe_quantile(x, q):
    a = np.asarray(x, float)
    a = a[np.isfinite(a)]
    return np.nan if len(a) == 0 else float(np.quantile(a, q))

def extract_polygons(geom):
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == 'Polygon':
        return [geom]
    if geom.geom_type in ('MultiPolygon','GeometryCollection'):
        out=[]
        for g in geom.geoms:
            out.extend(extract_polygons(g))
        return out
    return []

def extract_lines(geom):
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == 'LineString':
        return [geom]
    if geom.geom_type in ('MultiLineString','GeometryCollection'):
        out=[]
        for g in geom.geoms:
            out.extend(extract_lines(g))
        return out
    return []

def safe_union(gdf_or_geoms):
    if isinstance(gdf_or_geoms, gpd.GeoDataFrame):
        geoms=list(gdf_or_geoms.geometry)
    else:
        geoms=list(gdf_or_geoms)
    geoms=[g for g in geoms if g is not None and not g.is_empty]
    return unary_union(geoms).buffer(0) if geoms else GeometryCollection()

def keep_large_polygons(geom, min_area_m2):
    if min_area_m2 <= 0:
        return geom
    polys=[p for p in extract_polygons(geom) if p.area >= min_area_m2]
    return unary_union(polys).buffer(0) if polys else GeometryCollection()

def annual_raster_path(year):
    return os.path.join(IMAGES_DIR, RASTER_TEMPLATE.format(year=int(year)))

def acquisition_era(year):
    # Sensor-era grouping used only as a diagnostic grouping variable.
    if year <= 1998: return '1995–1998'
    if year <= 2012: return '1999–2012'
    if year <= 2021: return '2013–2021'
    return '2022–2025'

def period_bin(year):
    if year <= 2004: return '1995–2004'
    if year <= 2014: return '2005–2014'
    return '2015–2025'

def compactness(area, perimeter):
    if area <= 0 or perimeter <= 0:
        return np.nan
    return float(4*np.pi*area/(perimeter**2))

def ridge_density(ax, data, group_col, value_col, group_order=None, xlim=None,
                  xlabel=None, title=None, fill_alpha=0.40, line_width=1.1):
    """Compact ridgeline density without an extra plotting dependency."""
    d=data[[group_col,value_col]].dropna().copy()
    if group_order is None:
        group_order=list(pd.unique(d[group_col]))
    if xlim is None:
        vals=d[value_col].to_numpy(float)
        lo,hi=np.nanquantile(vals,[0.01,0.99]) if len(vals) else (0,1)
        if not np.isfinite(lo) or not np.isfinite(hi) or lo==hi: lo,hi=0,1
    else:
        lo,hi=xlim
    xs=np.linspace(lo,hi,350)
    offset=1.0
    cmap=mpl.colormaps['viridis']
    for j,g in enumerate(group_order):
        vals=d.loc[d[group_col]==g,value_col].to_numpy(float)
        vals=vals[np.isfinite(vals)]
        base=j*offset
        if len(vals) >= 3 and np.nanstd(vals)>0:
            try:
                den=gaussian_kde(vals)(xs)
                den=den/(den.max()+1e-12)*0.85
                col=cmap(j/max(len(group_order)-1,1))
                ax.fill_between(xs,base,base+den,alpha=fill_alpha,color=col,lw=0)
                ax.plot(xs,base+den,color=col,lw=line_width)
            except Exception:
                pass
        med=np.nanmedian(vals) if len(vals) else np.nan
        if np.isfinite(med): ax.plot([med,med],[base,base+0.15],color='black',lw=0.8)
    ax.set_yticks(np.arange(len(group_order))*offset)
    ax.set_yticklabels(group_order)
    ax.set_xlim(lo,hi)
    ax.set_xlabel(xlabel or value_col)
    if title: ax.set_title(title,loc='left')
    sns.despine(ax=ax)
    return ax

def violin_box_jitter(ax, data, x, y, order=None, palette=None, ylabel=None):
    d=data[[x,y]].dropna().copy()
    sns.violinplot(data=d,x=x,y=y,order=order,palette=palette,inner=None,cut=0,
                   linewidth=0.8,alpha=0.55,ax=ax)
    sns.boxplot(data=d,x=x,y=y,order=order,width=0.20,showfliers=False,
                boxprops={'facecolor':'white','alpha':0.92},
                medianprops={'color':'black','linewidth':1.2},
                whiskerprops={'linewidth':0.9},capprops={'linewidth':0.9},ax=ax)
    sns.stripplot(data=d,x=x,y=y,order=order,color='black',size=2.2,jitter=0.12,
                  alpha=0.55,ax=ax)
    ax.set_xlabel('')
    if ylabel: ax.set_ylabel(ylabel)
    return ax

def observed_series(years, values):
    """Finite observed pairs only, sorted by actual calendar year; never impute."""
    years=np.asarray(years,float); values=np.asarray(values,float)
    if years.ndim!=1 or values.ndim!=1 or len(years)!=len(values):
        raise ValueError('Years and values must be equal-length 1D arrays.')
    if np.any(~np.isfinite(years)) or np.any(years!=np.floor(years)):
        raise ValueError('Time-series years must be finite calendar integers.')
    years=years.astype(int)
    if len(np.unique(years))!=len(years):
        raise ValueError('Duplicate years in a time series plot.')
    keep=np.isfinite(values); order=np.argsort(years[keep])
    return years[keep][order],values[keep][order]

def plot_observed_years(ax,years,values,*args,**kwargs):
    """Join successive available observations, with no synthetic missing-year points."""
    yy,vv=observed_series(years,values)
    return ax.plot(yy,vv,*args,**kwargs) if len(yy) else []


# ==============================================================================
# 2B. SONGHAN: INDEPENDENT STUDY DOMAIN, COMMON GRID, ANNUAL SUPPORT, STRICT CONNECTIVITY
# ==============================================================================
from contextlib import contextmanager
from scipy import ndimage as ndi
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform
from shapely.geometry import shape as shapely_shape, box
from shapely import make_valid
import hashlib

def read_required_vector(path, polygon_only=False):
    if not os.path.isfile(path):
        raise FileNotFoundError(f'Missing required vector: {path}')
    if Path(path).suffix.lower() == '.shp':
        for suffix in ['.shp', '.shx', '.dbf', '.prj']:
            if not Path(path).with_suffix(suffix).is_file():
                raise FileNotFoundError(f'Shapefile companion missing: {Path(path).with_suffix(suffix)}')
    g = gpd.read_file(path)
    if g.crs is None:
        raise ValueError(f'{path}: CRS is missing; assign its TRUE source CRS before running.')
    g = g.to_crs(WORK_CRS)
    good = [make_valid(z) for z in g.geometry if z is not None and not z.is_empty]
    geom = unary_union(good) if good else GeometryCollection()
    if geom.is_empty:
        raise ValueError(f'Empty vector: {path}')
    if polygon_only:
        geom = unary_union(extract_polygons(geom))
        if geom.is_empty:
            raise ValueError(f'{path} must contain polygon study boundaries.')
    return geom

RIVER_SEED_GEOM = read_required_vector(SONGHAN_SHP)
if not set(gpd.read_file(SONGHAN_SHP).geom_type).issubset(
        {'LineString', 'MultiLineString', 'Polygon', 'MultiPolygon'}):
    raise ValueError('SONGHAN.shp must represent the river as lines or polygons.')
ADMIN_GEOM = read_required_vector(BOUNDARY_SHP, polygon_only=True)
if RIVER_STUDY_AOI_SHP:
    RIVER_DOMAIN_GEOM = read_required_vector(RIVER_STUDY_AOI_SHP, polygon_only=True).intersection(ADMIN_GEOM)
    DOMAIN_SOURCE = 'independent_user_polygon'
else:
    RIVER_DOMAIN_GEOM = RIVER_SEED_GEOM.buffer(RIVER_DOMAIN_MARGIN_M).intersection(ADMIN_GEOM)
    DOMAIN_SOURCE = 'fixed_seed_margin_for_water_and_land_classification'
RIVER_DOMAIN_GEOM = make_valid(RIVER_DOMAIN_GEOM)
if RIVER_DOMAIN_GEOM.is_empty or not RIVER_DOMAIN_GEOM.intersects(RIVER_SEED_GEOM):
    raise ValueError('Study domain does not overlap SONGHAN. Check CRS and boundaries.')
gpd.GeoDataFrame({'Domain_Source': [DOMAIN_SOURCE]}, geometry=[RIVER_DOMAIN_GEOM], crs=WORK_CRS).to_file(
    os.path.join(PROJECT_ROOT, 'River_Study_Domain.gpkg'), layer='study_domain', driver='GPKG')
gpd.GeoDataFrame({'Source': ['SONGHAN.shp']}, geometry=[RIVER_SEED_GEOM], crs=WORK_CRS).to_file(
    os.path.join(PROJECT_ROOT, 'River_Seed.gpkg'), layer='river_seed', driver='GPKG')

# Resolve annual rasters ONCE, before common-grid support and before model training.
# Only matching HanRiver_Predictors products are accepted. Other water masks,
# probabilities, or individual GEE raster tiles are not substituted as predictors.
REQUESTED_YEARS = list(range(YEAR_MIN,YEAR_MAX+1))
if MISSING_YEAR_POLICY not in ('available','error'):
    raise ValueError("MISSING_YEAR_POLICY must be 'available' or 'error'.")
if not Path(IMAGES_DIR).is_dir():
    raise FileNotFoundError(f'Predictor directory not found: {IMAGES_DIR}')
file_iter=Path(IMAGES_DIR).rglob('*') if RASTER_SEARCH_RECURSIVE else Path(IMAGES_DIR).glob('*')
candidate_paths=[p for p in file_iter if p.is_file() and p.suffix.lower() in ('.tif','.tiff')]
pattern=re.compile(r'^HanRiver[_ -]Predictors[_ -]((?:19|20)\d{2})(?P<suffix>[^/]*)\.(?:tif|tiff)$',re.I)
tile_pattern=re.compile(r'(?:\d{10}-\d{10}|(?:^|[_ -])(?:tile|part)[_ -]?\d+)',re.I)
matches={yy:[] for yy in REQUESTED_YEARS}
tiles={yy:[] for yy in REQUESTED_YEARS}
for path in candidate_paths:
    match=pattern.fullmatch(path.name)
    if not match: continue
    yy=int(match.group(1))
    if yy not in matches: continue
    suffix=match.group('suffix')
    # A year must be a separate token; do not mistake 20020 for 2002.
    if suffix and suffix[0].isalnum(): continue
    (tiles if tile_pattern.search(suffix) else matches)[yy].append(str(path))

RASTER_BY_YEAR={}; raster_inventory_rows=[]; unresolved=[]
for yy in REQUESTED_YEARS:
    expected=os.path.join(IMAGES_DIR,RASTER_TEMPLATE.format(year=yy))
    choices=sorted(set(matches[yy]))
    override=RASTER_PATH_OVERRIDES.get(yy,RASTER_PATH_OVERRIDES.get(str(yy)))
    if override:
        path=str(Path(override).expanduser())
        if not Path(path).is_file():
            raise FileNotFoundError(f'Explicit RASTER_PATH_OVERRIDES[{yy}] not found: {path}')
        status='explicit_override'
    elif os.path.isfile(expected):
        path=expected; status='exact_name'
    elif len(choices)==1:
        path=choices[0]; status='resolved_alternate_name_or_subfolder'
    else:
        path=None; status='ambiguous' if len(choices)>1 else 'missing'
        if len(choices)>1:
            unresolved.append(f'{yy}: multiple candidates; select the correct predictor in RASTER_PATH_OVERRIDES: {choices}')
    if path is not None:
        RASTER_BY_YEAR[yy]=path
    raster_inventory_rows.append({'Year':yy,'Status':status,'Expected_Path':expected,
        'Resolved_Path':path,'Alternative_Candidates':' | '.join(choices),
        'Unmerged_GEE_Tiles':' | '.join(sorted(tiles[yy]))})
raster_input_inventory=pd.DataFrame(raster_inventory_rows)
save_csv(raster_input_inventory,os.path.join(TABLE_DIR,'Q1_V10_Raster_Input_Inventory.csv'))
if unresolved:
    raise ValueError('\n'.join(unresolved))
ANALYSIS_YEARS=sorted(RASTER_BY_YEAR)
MISSING_RASTER_YEARS=[yy for yy in REQUESTED_YEARS if yy not in RASTER_BY_YEAR]
# Compatibility alias: every downstream loop must use ACTUALLY available rasters.
EXPECTED_YEARS=ANALYSIS_YEARS
def annual_raster_path(year):
    return RASTER_BY_YEAR.get(int(year),os.path.join(IMAGES_DIR,RASTER_TEMPLATE.format(year=int(year))))
missing_rasters=[annual_raster_path(yy) for yy in MISSING_RASTER_YEARS]
if MISSING_RASTER_YEARS and MISSING_YEAR_POLICY=='error':
    raise FileNotFoundError('Strict mode requires all requested annual predictors. Missing:\n'+'\n'.join(missing_rasters))
if len(ANALYSIS_YEARS)<MIN_VALID_YEARS_TREND:
    raise RuntimeError(f'Only {len(ANALYSIS_YEARS)} predictor years found; need at least {MIN_VALID_YEARS_TREND}.')
if MISSING_RASTER_YEARS:
    print('MISSING YEARS:',MISSING_RASTER_YEARS)
    print(f'Analysis will use {len(ANALYSIS_YEARS)}/{len(REQUESTED_YEARS)} observed years; no interpolation or zero-area substitution.')
else:
    print('All requested predictor years found.')
print('Analysed years:',ANALYSIS_YEARS)
display(raster_input_inventory)


# A single, north-up, metric grid is used by every year and every scenario.
with rasterio.open(annual_raster_path(ANALYSIS_YEARS[0])) as template:
    if template.crs is None:
        raise ValueError('Reference predictor raster has no CRS.')
    use_original = (template.crs == rasterio.crs.CRS.from_string(WORK_CRS)
                    and template.transform.b == 0 and template.transform.d == 0
                    and template.transform.a > 0 and template.transform.e < 0
                    and np.isclose(template.transform.a, PIXEL_SIZE_M)
                    and np.isclose(-template.transform.e, PIXEL_SIZE_M))
    if use_original:
        anchor = template.transform
    else:
        anchor, _, _ = calculate_default_transform(template.crs, WORK_CRS, template.width,
                template.height, *template.bounds, resolution=PIXEL_SIZE_M)
    minx, miny, maxx, maxy = RIVER_DOMAIN_GEOM.bounds
    c0 = math.floor((minx - anchor.c) / PIXEL_SIZE_M)
    c1 = math.ceil((maxx - anchor.c) / PIXEL_SIZE_M)
    r0 = math.floor((anchor.f - maxy) / PIXEL_SIZE_M)
    r1 = math.ceil((anchor.f - miny) / PIXEL_SIZE_M)
    GRID_TRANSFORM = from_origin(anchor.c + c0*PIXEL_SIZE_M,
                                  anchor.f - r0*PIXEL_SIZE_M, PIXEL_SIZE_M, PIXEL_SIZE_M)
    GRID_WIDTH, GRID_HEIGHT = int(c1-c0), int(r1-r0)
GRID_SHAPE = (GRID_HEIGHT, GRID_WIDTH)
PIXEL_AREA_M2 = abs(GRID_TRANSFORM.a*GRID_TRANSFORM.e - GRID_TRANSFORM.b*GRID_TRANSFORM.d)
GRID_PROFILE = dict(driver='GTiff', height=GRID_HEIGHT, width=GRID_WIDTH, count=1,
                    crs=WORK_CRS, transform=GRID_TRANSFORM, compress='lzw')
DOMAIN_MASK = rasterize([(RIVER_DOMAIN_GEOM, 1)], out_shape=GRID_SHAPE,
                        transform=GRID_TRANSFORM, all_touched=False, dtype='uint8').astype(bool)
SEED_MASK = rasterize([(RIVER_SEED_GEOM.intersection(RIVER_DOMAIN_GEOM), 1)],
                      out_shape=GRID_SHAPE, transform=GRID_TRANSFORM,
                      all_touched=SEED_ALL_TOUCHED, dtype='uint8').astype(bool) & DOMAIN_MASK
if not SEED_MASK.any():
    raise ValueError('SONGHAN does not intersect a study-domain grid cell.')

@contextmanager
def open_river_predictors(path):
    with rasterio.open(path) as src:
        if src.crs is None:
            raise ValueError(f'Predictor raster has no CRS: {path}')
        # VRT introduces no interpolated connectivity; it only aligns continuous predictors.
        with WarpedVRT(src, crs=WORK_CRS, transform=GRID_TRANSFORM,
                       width=GRID_WIDTH, height=GRID_HEIGHT, nodata=np.nan,
                       dtype='float32', resampling=Resampling.bilinear) as vrt:
            yield vrt

def band_indices_v9(src, names):
    desc = [(d.strip() if isinstance(d, str) else None) for d in src.descriptions]
    if all(n in desc for n in names):
        return [desc.index(n)+1 for n in names]
    if src.count != len(RASTER_BAND_ORDER):
        raise ValueError(f'Band descriptions unavailable and band count {src.count} != configured {len(RASTER_BAND_ORDER)}.')
    return [RASTER_BAND_ORDER.index(n)+1 for n in names]

# Export diagnostics BEFORE enforcing QC, so failed runs are inspectable.
def write_grid(path, arr, nodata, dtype):
    prof = GRID_PROFILE.copy(); prof.update(nodata=nodata, dtype=dtype)
    with rasterio.open(path, 'w', **prof) as dst:
        dst.write(np.asarray(arr, dtype=dtype), 1)
    return path

def read_primary_block(src, window):
    # Respect each requested band's GDAL mask and nonfinite values.
    # Do not treat zero/negative reflectance as nodata without source metadata.
    # Do not use dataset_mask() (which can OR band validity) for an all-features test.
    idx = band_indices_v9(src, PRIMARY_FEATURES)
    a = src.read(idx, window=window, masked=True).astype('float32')
    return np.asarray(np.ma.filled(a, np.nan), dtype='float32')

def enforce_annual_support_qc(rows):
    """Export diagnostics first. Global intersection is never an annual mask."""
    fatal=[r['Year'] for r in rows if r['Valid_Domain_Pixels']==0 or r['Valid_Seed_Pixels']==0]
    if fatal:
        raise ValueError(f'No valid predictors/SONGHAN seed in years {fatal}; inspect Annual_Valid_Support. '
                         'No source-year copying, seed burning or gap filling is applied.')
    low=[r['Year'] for r in rows if r['Valid_Domain_Fraction']<MIN_VALID_PIXEL_FRACTION]
    if low:
        msg=f'Annual predictor coverage below {MIN_VALID_PIXEL_FRACTION:.1%} in {low}; inspect annual support maps.'
        if ANNUAL_SUPPORT_POLICY=='error': raise ValueError(msg)
        warnings.warn(msg+' Continuing with annual coverage QC flags.',RuntimeWarning)

if COMMON_SUPPORT_POLICY!='diagnostic_only':
    raise ValueError("V9.4 requires COMMON_SUPPORT_POLICY='diagnostic_only'; pair comparisons use endpoint support.")
if ANNUAL_SUPPORT_POLICY not in ('with_qc','error'):
    raise ValueError("ANNUAL_SUPPORT_POLICY must be 'with_qc' or 'error'.")
for value in [MIN_COMMON_VALID_FRACTION,MIN_VALID_PIXEL_FRACTION]:
    if not np.isfinite(value) or not 0<=value<=1:
        raise ValueError('Coverage thresholds must be finite numbers in [0,1].')

INPUT_SUPPORT_DIR = os.path.join(PROJECT_ROOT, '00_Input_Support_QC')
os.makedirs(INPUT_SUPPORT_DIR, exist_ok=True)
domain_pixels = int(DOMAIN_MASK.sum())
seed_pixels = int(SEED_MASK.sum())
COMMON_VALID_MASK = DOMAIN_MASK.copy()
VALID_OBSERVATION_COUNT = np.zeros(GRID_SHAPE, dtype='uint16')
YEAR_VALID_MASKS = {}
support_rows, support_band_rows, support_metadata_rows = [], [], []
for yy in EXPECTED_YEARS:
    year_valid = np.zeros(GRID_SHAPE, bool)
    band_valid_counts = np.zeros(len(PRIMARY_FEATURES), dtype='int64')
    with rasterio.open(annual_raster_path(yy)) as native:
        support_metadata_rows.append({
            'Year': yy, 'Path': annual_raster_path(yy), 'Source_CRS': str(native.crs),
            'Source_Width': native.width, 'Source_Height': native.height,
            'Source_Transform': str(native.transform),
            'Source_Band_Descriptions': json.dumps(native.descriptions),
            'Source_Nodata_Values': json.dumps([str(z) for z in native.nodatavals]),
            'Source_Mask_Flags': json.dumps([[f.name for f in flags] for flags in native.mask_flag_enums]),
            'Source_Has_External_Mask': Path(str(annual_raster_path(yy)) + '.msk').is_file()})
    with open_river_predictors(annual_raster_path(yy)) as src:
        for row in range(0, GRID_HEIGHT, INFERENCE_WINDOW_ROWS):
            h = min(INFERENCE_WINDOW_ROWS, GRID_HEIGHT-row)
            a = read_primary_block(src, Window(0,row,GRID_WIDTH,h))
            finite = np.isfinite(a) & DOMAIN_MASK[None,row:row+h]
            band_valid_counts += finite.sum(axis=(1,2))
            year_valid[row:row+h] = finite.all(axis=0)
    previous_pixels = int(COMMON_VALID_MASK.sum())
    COMMON_VALID_MASK &= year_valid
    VALID_OBSERVATION_COUNT += year_valid.astype('uint16')
    YEAR_VALID_MASKS[int(yy)] = year_valid.copy()
    support_rows.append({
        'Year': yy, 'Valid_Domain_Pixels': int(year_valid.sum()), 'Domain_Pixels': domain_pixels,
        'Valid_Domain_Fraction': float(year_valid.sum()/domain_pixels),
        'Valid_Seed_Pixels': int((year_valid & SEED_MASK).sum()), 'Seed_Pixels': seed_pixels,
        'Valid_Seed_Fraction': float((year_valid & SEED_MASK).sum()/seed_pixels),
        'Cumulative_Common_Pixels': int(COMMON_VALID_MASK.sum()),
        'Cumulative_Common_Fraction': float(COMMON_VALID_MASK.sum()/domain_pixels),
        'Removed_From_Previous_Common_Pixels': previous_pixels-int(COMMON_VALID_MASK.sum())})
    for name, count in zip(PRIMARY_FEATURES, band_valid_counts):
        support_band_rows.append({'Year': yy, 'Feature': name, 'Valid_Domain_Pixels': int(count),
                                  'Domain_Pixels': domain_pixels, 'Valid_Domain_Fraction': float(count/domain_pixels)})
    if EXPORT_ANNUAL_VALID_SUPPORT:
        write_grid(os.path.join(INPUT_SUPPORT_DIR, f'Annual_Valid_Support_{yy}.tif'),
                   np.where(DOMAIN_MASK, year_valid.astype('uint8'), 255), 255, 'uint8')

# Leave-one-year-out diagnostics: exact marginal recovery without changing the analysis years.
for row in support_rows:
    yy = row['Year']
    yvalid = YEAR_VALID_MASKS[int(yy)]
    exclusive_invalid = DOMAIN_MASK & ~yvalid & (VALID_OBSERVATION_COUNT == len(EXPECTED_YEARS)-1)
    recovered = int(exclusive_invalid.sum())
    row['Recovered_Pixels_If_Only_This_Year_Excluded'] = recovered
    row['Common_Fraction_If_Only_This_Year_Excluded'] = float((COMMON_VALID_MASK.sum()+recovered)/domain_pixels)
    row['Recovered_Seed_Pixels_If_Only_This_Year_Excluded'] = int((exclusive_invalid & SEED_MASK).sum())
if not np.array_equal(COMMON_VALID_MASK, DOMAIN_MASK & (VALID_OBSERVATION_COUNT == len(EXPECTED_YEARS))):
    raise AssertionError('Common support and valid-observation counts disagree.')
common_fraction = float(COMMON_VALID_MASK.sum()/domain_pixels)
COMMON_SEED_VALID_FRACTION = float((COMMON_VALID_MASK & SEED_MASK).sum()/seed_pixels)
COMMON_COVERAGE_OK = bool(common_fraction >= MIN_COMMON_VALID_FRACTION)
for r in support_rows:
    r['Annual_Input_QC_Status']=('FAIL_NO_VALID_SONGHAN_SEED' if r['Valid_Seed_Pixels']==0 else
        'PASS_CONFIGURED_ANNUAL_COVERAGE' if r['Valid_Domain_Fraction']>=MIN_VALID_PIXEL_FRACTION else 'REVIEW_REQUIRED')
    r['Seed_Observation_Incomplete']=bool(r['Valid_Seed_Fraction']<1.0)
SUPPORT_COVERAGE_OK = all(r['Annual_Input_QC_Status']=='PASS_CONFIGURED_ANNUAL_COVERAGE' for r in support_rows)
SUPPORT_QC_STATUS = 'PASS_CONFIGURED_ANNUAL_COVERAGE' if SUPPORT_COVERAGE_OK else 'REVIEW_REQUIRED'
ANNUAL_SUPPORT_ROW = {int(r['Year']):r for r in support_rows}

support_qc_row = {
    'Status': SUPPORT_QC_STATUS, 'Policy': COMMON_SUPPORT_POLICY,
    'Configured_Coverage_Threshold': float(MIN_COMMON_VALID_FRACTION),
    'Coverage_Threshold_Met': COMMON_COVERAGE_OK, 'Global_Common_Support_Role': 'diagnostic_only', 'Domain_Source': DOMAIN_SOURCE,
    'Analysed_Year_Count': len(EXPECTED_YEARS), 'Domain_Pixels': domain_pixels,
    'Common_Valid_Pixels': int(COMMON_VALID_MASK.sum()), 'Common_Valid_Fraction': common_fraction,
    'Excluded_Domain_Fraction': 1.0-common_fraction, 'Seed_Pixels': seed_pixels,
    'Common_Valid_Seed_Pixels': int((COMMON_VALID_MASK & SEED_MASK).sum()),
    'Common_Valid_Seed_Fraction': COMMON_SEED_VALID_FRACTION,
    'Domain_Area_ha': domain_pixels*PIXEL_AREA_M2/10000,
    'Common_Support_Area_ha': COMMON_VALID_MASK.sum()*PIXEL_AREA_M2/10000,
    'Uses_Annual_Variable_Support': True, 'Change_Support': 'intersection_of_two_endpoint_valid_masks', 'Automatically_Excludes_Years': False,
    'Fills_Nodata': False,
    'Interpretation': 'Annual maps use annual observed support; changes use pairwise observed support. '
                      'Global common intersection is diagnostic only. Coverage PASS is not independent validation.'}
support_qc_df = pd.DataFrame([support_qc_row])
annual_input_support_df = pd.DataFrame(support_rows)
save_csv(annual_input_support_df, os.path.join(TABLE_DIR, 'Q1_V10_Annual_Input_Support.csv'))
save_csv(pd.DataFrame(support_band_rows), os.path.join(TABLE_DIR, 'Q1_V10_Annual_Band_Input_Support.csv'))
save_csv(pd.DataFrame(support_metadata_rows), os.path.join(TABLE_DIR, 'Q1_V10_Raster_Mask_Metadata.csv'))
save_csv(support_qc_df, os.path.join(TABLE_DIR, 'Q1_V10_Common_Support_QC.csv'))
write_grid(os.path.join(PROJECT_ROOT, 'Common_Valid_Support.tif'),
           np.where(DOMAIN_MASK, COMMON_VALID_MASK.astype('uint8'), 255), 255, 'uint8')
write_grid(os.path.join(PROJECT_ROOT, 'Valid_Observation_Count.tif'),
           np.where(DOMAIN_MASK, VALID_OBSERVATION_COUNT, 65535), 65535, 'uint16')
write_grid(os.path.join(PROJECT_ROOT, 'SONGHAN_Seed_Mask.tif'),
           np.where(DOMAIN_MASK, SEED_MASK.astype('uint8'), 255), 255, 'uint8')
print('Input support QC:', SUPPORT_QC_STATUS, '| common domain:', f'{common_fraction:.1%}',
      '| valid SONGHAN seed:', f'{COMMON_SEED_VALID_FRACTION:.1%}')
print('Lowest annual valid fractions (screening only; years are not automatically excluded):')
display(annual_input_support_df.sort_values('Valid_Domain_Fraction').head(10))
display(support_qc_df)

# The QC plot is diagnostic, not independent validation or a model accuracy figure.
fig, axes = plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
q = annual_input_support_df.sort_values('Year')
axes[0].plot(q.Year, q.Valid_Domain_Fraction, 'o-', ms=3, label='Annual valid fraction')
axes[0].plot(q.Year, q.Cumulative_Common_Fraction, '.-', ms=3, label='Cumulative intersection')
axes[0].axhline(MIN_COMMON_VALID_FRACTION, color='gray', ls='--', label='Configured screening threshold')
axes[0].set(xlabel='Year', ylabel='Fraction of fixed study domain', ylim=(0,1.05))
axes[0].legend(frameon=False,fontsize=8); axes[0].grid(ls=':',alpha=.3)
im = axes[1].imshow(np.ma.masked_where(~DOMAIN_MASK, VALID_OBSERVATION_COUNT),
                     vmin=0, vmax=len(EXPECTED_YEARS), cmap='viridis')
axes[1].contour(SEED_MASK.astype(float), levels=[.5], colors=['#D55E00'], linewidths=.7)
axes[1].set(xlabel='Grid column', ylabel='Grid row', title='Valid observation count; orange = SONGHAN seed')
fig.colorbar(im, ax=axes[1], label='Years with all primary predictors valid')
save_figure(fig, 'Q1_V10_Fig00_Input_Support_QC', folder=SUPP_DIR)
plt.show()
enforce_annual_support_qc(support_rows)

def connected_water(candidate, valid=None, connectivity=None, min_pixels=None, require_seed=False):
    """Keep entire WATER components intersecting SONGHAN; never traverse seed, land, or nodata."""
    valid = DOMAIN_MASK if valid is None else np.asarray(valid, bool)
    connectivity = RIVER_CONNECTIVITY if connectivity is None else int(connectivity)
    min_pixels = RIVER_MMU_PIXELS if min_pixels is None else int(min_pixels)
    if connectivity not in (4, 8):
        raise ValueError('Connectivity must be 4 or 8.')
    candidate=np.asarray(candidate,bool)
    if candidate.shape!=GRID_SHAPE or valid.shape!=GRID_SHAPE:
        raise ValueError('Connectivity and validity must cover the full canonical grid, never inference windows.')
    water=candidate & valid & DOMAIN_MASK
    structure = ndi.generate_binary_structure(2, 1 if connectivity == 4 else 2)
    labels, n = ndi.label(water, structure=structure)
    ids = np.unique(labels[water & SEED_MASK]); ids = ids[ids != 0]
    sizes = np.bincount(labels.ravel(), minlength=n+1)
    ids = ids[sizes[ids] >= max(min_pixels,1)]
    lookup = np.zeros(n+1, bool); lookup[ids] = True
    kept = lookup[labels]
    if require_seed and not kept.any():
        raise ValueError('No classified water component touches SONGHAN: inspect seed alignment, '
                         'nodata and threshold. No snapping, seed burning or gap filling is applied.')
    assert not np.any(kept & ~water)
    info = {'Raw_Water_Pixels': int(water.sum()), 'Connected_Water_Pixels': int(kept.sum()),
            'Excluded_Water_Pixels': int(water.sum()-kept.sum()),
            'Raw_Components': int(n), 'Seeded_Components': int(len(ids)),
            'Seed_Water_Pixels': int((water & SEED_MASK).sum()),
            'Connectivity': connectivity, 'MMU_pixels': min_pixels}
    return kept, info

def mask_geometry(mask):
    # 4-neighbour vectorization preserves valid polygon boundaries even in the 8-neighbour scenario.
    geoms = [shapely_shape(g) for g,v in shapes(np.asarray(mask,'uint8'),
             mask=np.asarray(mask,bool), transform=GRID_TRANSFORM, connectivity=4) if int(v)==1]
    return unary_union(geoms) if geoms else GeometryCollection()

def geometry_to_mask(geom):
    if geom is None or geom.is_empty:
        return np.zeros(GRID_SHAPE, bool)
    return rasterize([(geom,1)],out_shape=GRID_SHAPE,transform=GRID_TRANSFORM,
                     all_touched=False,dtype='uint8').astype(bool) & DOMAIN_MASK

def connected_geometry(geom, valid=None, require_seed=False):
    a, info = connected_water(geometry_to_mask(geom),valid=valid,require_seed=require_seed)
    return mask_geometry(a), info

def point_domain_flags(points):
    points = points.to_crs(WORK_CRS)
    rr, cc = rasterio.transform.rowcol(GRID_TRANSFORM,points.geometry.x,points.geometry.y)
    rr, cc = np.asarray(rr), np.asarray(cc)
    in_grid = (rr>=0)&(rr<GRID_HEIGHT)&(cc>=0)&(cc<GRID_WIDTH)
    keep = np.zeros(len(points),bool)
    keep[in_grid] = DOMAIN_MASK[rr[in_grid],cc[in_grid]]
    return keep

seed_bytes = b''.join(Path(SONGHAN_SHP).with_suffix(s).read_bytes() for s in ['.shp','.shx','.dbf','.prj'])
if not Path(CSV_PATH).is_file():
    raise FileNotFoundError(CSV_PATH)
training_sha256=hashlib.sha256(Path(CSV_PATH).read_bytes()).hexdigest()
raster_inventory=[{'Year':yy,'Path':annual_raster_path(yy),
    'Size_bytes':Path(annual_raster_path(yy)).stat().st_size,
    'Mtime_ns':Path(annual_raster_path(yy)).stat().st_mtime_ns} for yy in EXPECTED_YEARS]
INPUT_SIGNATURE = hashlib.sha256(seed_bytes + RIVER_DOMAIN_GEOM.wkb +
            b''.join(YEAR_VALID_MASKS[yy].tobytes() for yy in EXPECTED_YEARS) + training_sha256.encode() + json.dumps(raster_inventory,sort_keys=True).encode() +
            str((GRID_TRANSFORM,RIVER_CONNECTIVITY,RIVER_MMU_PIXELS,PRIMARY_FEATURES,RASTER_BAND_ORDER)).encode()).hexdigest()
PROVENANCE = {'Version':V10_VERSION, 'Method_signature':METHOD_SIGNATURE,'SONGHAN_SHP':SONGHAN_SHP,
    'SONGHAN_sha256':hashlib.sha256(seed_bytes).hexdigest(), 'Training_CSV_sha256':training_sha256,
    'Raster_inventory_metadata_not_content_hashes':raster_inventory,'Input_signature':INPUT_SIGNATURE,
    'Domain_source':DOMAIN_SOURCE,'River_domain_margin_m':RIVER_DOMAIN_MARGIN_M,
    'River_study_AOI':RIVER_STUDY_AOI_SHP,'Connectivity':RIVER_CONNECTIVITY,
    'MMU_pixels':RIVER_MMU_PIXELS,'Seed_all_touched':SEED_ALL_TOUCHED,
    'Uses_gap_filling':False,'Forces_seed_to_water':False,
    'CRS':WORK_CRS,'Grid_transform':list(GRID_TRANSFORM),'Grid_shape':list(GRID_SHAPE),
    'Pixel_area_m2':PIXEL_AREA_M2,'Common_valid_fraction':float(common_fraction),
    'Common_seed_valid_fraction':COMMON_SEED_VALID_FRACTION,
    'Input_support_QC_status':SUPPORT_QC_STATUS,'Common_support_policy':COMMON_SUPPORT_POLICY,
    'Configured_common_coverage_threshold':MIN_COMMON_VALID_FRACTION,
    'Annual_coverage_threshold_met':SUPPORT_COVERAGE_OK, 'Global_common_threshold_met':COMMON_COVERAGE_OK,
    'Support_interpretation':'Annual observed support; pairwise observed support for gain/loss. '
                             'Global common support is diagnostic only. Review coverage before comparing annual totals.',
    'Reference_centerline_source':'SONGHAN.shp only',
    'Persistent_water_definition':'intersection of two annual SONGHAN-connected endpoint water masks',
    'Missing_year_plot_mode':'join successive observed years; no interpolation or imputed table values',
    'Years':ANALYSIS_YEARS,'Requested_years':REQUESTED_YEARS,
    'Missing_raster_years':MISSING_RASTER_YEARS,'Missing_year_policy':MISSING_YEAR_POLICY,
    'Occupancy_denominator':'per-pixel valid observation count',
    'Occupancy_minimum_valid_years':MIN_OCCUPANCY_VALID_YEARS,'Raw_rasters':'private computational cache; not publication results',
    'Probability_interpretation':'sample-prevalence calibration unless an independent deployment prevalence is supplied'}
Path(os.path.join(PROJECT_ROOT,'Q1_V10_Method_Provenance.json')).write_text(json.dumps(PROVENANCE,indent=2),encoding='utf-8')
print('SONGHAN topology ready:',GRID_SHAPE,'common support:',f'{common_fraction:.1%}')
print('Classifier domain contains river and land examples; reported water must independently pass annual topology.')

# ==============================================================================
# 3. LOAD TRAINING DATA + FEATURE SETS
# ==============================================================================
if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(CSV_PATH)

df = pd.read_csv(CSV_PATH)
if '.geo' not in df.columns:
    raise ValueError("Training CSV must contain '.geo' with point coordinates.")

def extract_coords(geo_str):
    try:
        g = json.loads(geo_str)
        return float(g['coordinates'][0]), float(g['coordinates'][1])
    except Exception:
        return np.nan, np.nan

df['lon'], df['lat'] = zip(*df['.geo'].apply(extract_coords))
required = sorted(set(PRIMARY_FEATURES + [TARGET,'lon','lat']))
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f'Missing required columns: {missing}')

df = df.dropna(subset=required).reset_index(drop=True)
if not df[TARGET].isin([0,1]).all():
    raise ValueError('Target labels must be exactly 0 or 1 before casting.')
df[TARGET] = df[TARGET].astype(int)
if set(df[TARGET].unique()) - {0,1}:
    raise ValueError('Target must be binary 0/1.')

gdf_pts = gpd.GeoDataFrame(
    df.copy(), geometry=gpd.points_from_xy(df.lon, df.lat), crs='EPSG:4326'
).to_crs(WORK_CRS)
# Filter the classifier samples before ANY variogram, spatial folds, tuning, or validation.
flags=point_domain_flags(gdf_pts)
save_csv(pd.DataFrame([{'Input_Samples':len(df),'Retained_Samples':int(flags.sum()),
                       'Excluded_Outside_SONGHAN_Study_Domain':int((~flags).sum()),
                       'Domain_Source':DOMAIN_SOURCE}]),os.path.join(TABLE_DIR,'Q1_V10_Training_Domain_Audit.csv'))
df=df.loc[flags].copy().reset_index(drop=True)
gdf_pts=gdf_pts.loc[flags].copy().reset_index(drop=True)
if df[TARGET].nunique()!=2 or df[TARGET].value_counts().min()<20:
    raise ValueError('The fixed river study domain needs at least 20 labelled samples in EACH class; spatial CV may need more.')
df['x_utm'] = gdf_pts.geometry.x.to_numpy(float)
df['y_utm'] = gdf_pts.geometry.y.to_numpy(float)

X = df[PRIMARY_FEATURES].copy()
y = df[TARGET].to_numpy(int)
SAMPLE_PREVALENCE = float(np.mean(y))
if DEPLOYMENT_PREVALENCE is None:
    print('NOTE: the reference sample prevalence is', SAMPLE_PREVALENCE,
          '; probability rasters are calibrated to this sampled prevalence and should not be interpreted as natural water prevalence probabilities.')
else:
    if not (0 < float(DEPLOYMENT_PREVALENCE) < 1):
        raise ValueError('DEPLOYMENT_PREVALENCE must be between 0 and 1.')
XY_M = df[['x_utm','y_utm']].to_numpy(float)
BASE_ORIGIN = (float(df.x_utm.min()), float(df.y_utm.min()))

available_index_features = [c for c in INDEX_AUGMENTED_FEATURES if c in df.columns]
print(f'Samples: {len(df):,}')
print('Class counts:', pd.Series(y).value_counts().to_dict())
print('Primary features:', PRIMARY_FEATURES)
print('Index-augmented features available:', available_index_features)

# ==============================================================================
# 4. SPATIAL DEPENDENCE: RESPONSE VARIOGRAM + DETRENDED BLUE VARIOGRAM
#    V7: fitted statistics are printed directly on the publication figure.
# ==============================================================================
def fitted_variogram_range(coords_m, values, model='spherical', n_lags=20):
    vv = skg.Variogram(
        coords_m, np.asarray(values, float), model=model,
        normalize=False, n_lags=n_lags
    )
    rr = float(vv.parameters[0])
    return vv, rr


def variogram_fit_diagnostics(vv):
    """Return robust diagnostics for a scikit-gstat fitted variogram."""
    pars = np.asarray(vv.parameters, dtype=float).ravel()
    effective_range = float(pars[0]) if len(pars) >= 1 else np.nan
    sill = float(pars[1]) if len(pars) >= 2 else np.nan
    nugget = float(pars[2]) if len(pars) >= 3 else 0.0

    bins = np.asarray(vv.bins, dtype=float)
    empirical = np.asarray(vv.experimental, dtype=float)
    fitted = np.asarray(vv.fitted_model(bins), dtype=float)
    ok = np.isfinite(empirical) & np.isfinite(fitted)
    if ok.any():
        rmse = float(np.sqrt(np.mean((empirical[ok] - fitted[ok])**2)))
        ss_res = float(np.sum((empirical[ok] - fitted[ok])**2))
        ss_tot = float(np.sum((empirical[ok] - np.mean(empirical[ok]))**2))
        r2 = 1.0 - ss_res/ss_tot if ss_tot > 0 else np.nan
    else:
        rmse, r2 = np.nan, np.nan

    try:
        pair_count = int(np.nansum(np.asarray(vv.bin_count, dtype=float)))
    except Exception:
        pair_count = np.nan

    return {
        'Effective_Range_m': effective_range,
        'Sill': sill,
        'Nugget': nugget,
        'RMSE': rmse,
        'Empirical_Fit_R2': r2,
        'N_Lag_Bins': int(np.isfinite(empirical).sum()),
        'N_Pairs': pair_count
    }


# Indicator/response spatial structure.
vario_y, range_y = fitted_variogram_range(XY_M, y)

# Predictor-side diagnostic after quadratic spatial detrending.
XY_KM = XY_M / 1000.0
poly = PolynomialFeatures(degree=2, include_bias=False)
XYp = poly.fit_transform(XY_KM)
trend_model = LinearRegression().fit(XYp, df['Blue'].to_numpy(float))
blue_resid = df['Blue'].to_numpy(float) - trend_model.predict(XYp)
vario_blue, range_blue = fitted_variogram_range(XY_M, blue_resid)

candidate_ranges = [r for r in [range_y, range_blue] if np.isfinite(r) and r > 0]
if not candidate_ranges:
    raise RuntimeError('No valid variogram range could be estimated.')

# Conservative spatial design: use the larger fitted dependence range.
SPATIAL_RANGE_M = float(max(candidate_ranges))
BLOCK_SIZE_M = float(CV_BLOCK_M)
BUFFER_M = float(CV_BUFFER_M)
print('V10 fixed spatial design; fitted range is diagnostic only.')

diag_y = variogram_fit_diagnostics(vario_y)
diag_blue = variogram_fit_diagnostics(vario_blue)
spatial_diag = pd.DataFrame([
    {'Diagnostic':'Binary_response_indicator', **diag_y},
    {'Diagnostic':'Detrended_Blue', **diag_blue},
    {'Diagnostic':'Conservative_selected_range', 'Effective_Range_m':SPATIAL_RANGE_M},
    {'Diagnostic':'Outer_buffer', 'Effective_Range_m':BUFFER_M},
])
save_csv(spatial_diag, os.path.join(ML_DIR,'Q1_V10_Spatial_Range_Diagnostics.csv'))
display(spatial_diag)

fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), constrained_layout=True)
for ax, vv, title, rr, dg in [
    (axes[0], vario_y, 'Binary response', range_y, diag_y),
    (axes[1], vario_blue, 'Detrended Blue', range_blue, diag_blue)
]:
    bins = np.asarray(vv.bins, dtype=float)
    exp = np.asarray(vv.experimental, dtype=float)
    ax.plot(bins, exp, 'o', ms=4.4)
    xx = np.linspace(0, np.nanmax(bins), 300)
    ax.plot(xx, vv.fitted_model(xx), lw=1.7)
    ax.axvline(rr, ls='--', lw=1.25, color='0.35')
    ax.set_xlabel('Lag distance (m)')
    ax.set_ylabel('Semivariance')
    ax.set_title(title)
    ax.grid(True, ls=':', alpha=.35)

    info = (
        f"Range = {dg['Effective_Range_m']/1000:.3f} km\n"
        f"Sill = {dg['Sill']:.6g}\n"
        f"Nugget = {dg['Nugget']:.6g}\n"
        f"RMSE = {dg['RMSE']:.3g}\n"
        f"Empirical-fit R² = {dg['Empirical_Fit_R2']:.3f}\n"
        f"Lag bins = {dg['N_Lag_Bins']}"
    )
    ax.text(
        0.985, 0.035, info, transform=ax.transAxes,
        ha='right', va='bottom', fontsize=8.2,
        bbox=dict(boxstyle='round,pad=0.35', facecolor='white', alpha=.90, edgecolor='0.65')
    )


# No legend and no overall figure title: keep the plotting area clean.
save_figure(fig, 'Q1_V10_1_Spatial_Variograms')
plt.show()

print(f'Selected block size = {BLOCK_SIZE_M/1000:.3f} km; buffer = {BUFFER_M/1000:.3f} km')

# ==============================================================================
# 5. SHIFTED BLOCKS + BUFFERED SPATIAL SPLITS — FIXED + QC
# ==============================================================================
# cKDTree is imported in Cell 0. The local import below is retained deliberately
# so this cell is also safe if it is executed independently after a partial run.
from scipy.spatial import cKDTree


def make_block_groups_xy(
    xy_m,
    block_size_m,
    shift=(0.0, 0.0),
    base_origin=BASE_ORIGIN
):
    """Create spatial block IDs from projected X/Y coordinates (metres)."""
    xy_m = np.asarray(xy_m, dtype=float)

    if xy_m.ndim != 2 or xy_m.shape[1] != 2:
        raise ValueError(
            f"xy_m must have shape (n_samples, 2); got {xy_m.shape}"
        )
    if not np.isfinite(block_size_m) or float(block_size_m) <= 0:
        raise ValueError("block_size_m must be a finite value > 0.")

    x0 = float(base_origin[0]) - float(shift[0]) * float(block_size_m)
    y0 = float(base_origin[1]) - float(shift[1]) * float(block_size_m)

    xb = np.floor((xy_m[:, 0] - x0) / float(block_size_m)).astype(np.int64)
    yb = np.floor((xy_m[:, 1] - y0) / float(block_size_m)).astype(np.int64)

    return np.array([f"{a}_{b}" for a, b in zip(xb, yb)], dtype=object)


def buffered_spatial_splits(
    indices,
    y_all,
    xy_all,
    block_size_m,
    buffer_m,
    n_splits,
    shift=(0.0, 0.0),
    random_state=42,
    min_train=MIN_TRAIN_AFTER_BUFFER,
    min_test=MIN_TEST_SIZE
):
    """
    Stratified grouped spatial CV with an explicit geographic exclusion buffer.

    Workflow
    --------
    1. Divide samples into shifted spatial blocks.
    2. Assign spatial groups to train/test using StratifiedGroupKFold.
    3. Remove every candidate training sample closer than ``buffer_m`` to any
       outer-test sample using scipy.spatial.cKDTree.
    4. Keep only folds with adequate sample size and both target classes.

    Returns
    -------
    list[dict]
        Valid folds. Each dictionary contains train/test indices and fold-level
        QC statistics that can be reported in the manuscript/supplement.
    """
    indices = np.asarray(indices, dtype=int)
    y_all = np.asarray(y_all)
    xy_all = np.asarray(xy_all, dtype=float)

    if indices.size == 0:
        return []
    if xy_all.ndim != 2 or xy_all.shape[1] != 2:
        raise ValueError(
            f"xy_all must have shape (n_samples, 2); got {xy_all.shape}"
        )
    if len(y_all) != len(xy_all):
        raise ValueError(
            f"y_all and xy_all have different lengths: {len(y_all)} vs {len(xy_all)}"
        )
    if np.any(indices < 0) or np.any(indices >= len(y_all)):
        raise IndexError("indices contain values outside the dataset range.")
    if not np.isfinite(buffer_m) or float(buffer_m) < 0:
        raise ValueError("buffer_m must be finite and >= 0.")

    yy = y_all[indices]
    xy = xy_all[indices]

    finite_xy = np.isfinite(xy).all(axis=1)
    if not finite_xy.all():
        raise ValueError(
            f"Found {(~finite_xy).sum()} samples with non-finite projected coordinates."
        )
    if len(np.unique(yy)) < 2:
        return []

    groups = make_block_groups_xy(
        xy,
        block_size_m,
        shift=shift,
        base_origin=BASE_ORIGIN
    )

    n_groups = int(len(np.unique(groups)))
    ns = min(int(n_splits), n_groups)
    if ns < 2:
        return []

    cv = StratifiedGroupKFold(
        n_splits=ns,
        shuffle=True,
        random_state=int(random_state)
    )

    out = []

    try:
        split_iterator = cv.split(
            np.zeros(len(indices), dtype=np.int8),
            yy,
            groups
        )

        for fold, (tr_local, te_local) in enumerate(split_iterator, start=1):
            tr0 = indices[np.asarray(tr_local, dtype=int)]
            te = indices[np.asarray(te_local, dtype=int)]

            # Test-set QC before buffering.
            if len(te) < int(min_test):
                continue
            if len(np.unique(y_all[te])) < 2:
                continue

            # Geographic exclusion buffer around every test sample.
            if float(buffer_m) > 0:
                test_xy = xy_all[te]
                train_xy = xy_all[tr0]
                if len(test_xy) == 0 or len(train_xy) == 0:
                    continue

                tree = cKDTree(test_xy)
                dist, _ = tree.query(train_xy, k=1, workers=-1)
                dist = np.asarray(dist, dtype=float)
                keep = np.isfinite(dist) & (dist >= float(buffer_m))
                tr = tr0[keep]
            else:
                tr = tr0.copy()

            # Training-set QC after spatial exclusion.
            if len(tr) < int(min_train):
                continue
            if len(np.unique(y_all[tr])) < 2:
                continue

            # Directly verify train-test separation after buffering.
            if len(tr) and len(te):
                test_tree = cKDTree(xy_all[te])
                min_dist, _ = test_tree.query(xy_all[tr], k=1, workers=-1)
                observed_min_distance = float(np.nanmin(min_dist))
            else:
                observed_min_distance = np.nan

            # Class fractions are useful for checking fold stability.
            train_pos = float(np.mean(y_all[tr]))
            test_pos = float(np.mean(y_all[te]))

            n_removed = int(len(tr0) - len(tr))
            removed_fraction = float(n_removed / max(len(tr0), 1))

            out.append({
                'fold': int(fold),
                'train_idx': tr,
                'test_idx': te,
                'n_train_prebuffer': int(len(tr0)),
                'n_train': int(len(tr)),
                'n_test': int(len(te)),
                'n_removed_by_buffer': n_removed,
                'removed_fraction': removed_fraction,
                'n_groups': n_groups,
                'block_size_m': float(block_size_m),
                'buffer_m': float(buffer_m),
                'shift_x': float(shift[0]),
                'shift_y': float(shift[1]),
                'observed_min_train_test_distance_m': observed_min_distance,
                'train_positive_fraction': train_pos,
                'test_positive_fraction': test_pos,
            })

    except ValueError as exc:
        # Some rare spatial layouts cannot support the requested stratified
        # group split. Returning [] lets the adaptive inner-CV code try its next
        # candidate design, while outer-CV will fail loudly below if necessary.
        print(f"[WARN] Spatial split failed for shift={shift}: {exc}")
        return []

    return out


# ------------------------------------------------------------------------------
# BUILD STRICT OUTER SPATIAL FOLDS
# ------------------------------------------------------------------------------
ALL_IDX = np.arange(len(df), dtype=int)
outer_splits = []

for sidx, shift in enumerate(OUTER_ORIGIN_SHIFTS):
    print(
        f"\nCreating outer buffered folds | "
        f"shift_id={sidx} | shift={shift}"
    )

    ss = buffered_spatial_splits(
        indices=ALL_IDX,
        y_all=y,
        xy_all=XY_M,
        block_size_m=BLOCK_SIZE_M,
        buffer_m=BUFFER_M,
        n_splits=N_OUTER_SPLITS,
        shift=shift,
        random_state=RANDOM_SEED + 100 * sidx,
        min_train=MIN_TRAIN_AFTER_BUFFER,
        min_test=MIN_TEST_SIZE,
    )

    print(f"  valid folds = {len(ss)}")

    for z in ss:
        z['shift_id'] = int(sidx)
        outer_splits.append(z)


# ------------------------------------------------------------------------------
# OUTER-CV VALIDATION
# ------------------------------------------------------------------------------
if len(outer_splits) < 3:
    raise RuntimeError(
        f"Only {len(outer_splits)} valid buffered outer folds were generated.\n"
        f"BLOCK_SIZE_M = {BLOCK_SIZE_M:.1f} m\n"
        f"BUFFER_M = {BUFFER_M:.1f} m\n\n"
        "This is now a spatial-design issue, not a cKDTree/import issue.\n"
        "Check spatial sampling, class distribution by block, BUFFER_MULTIPLIER, "
        "and N_OUTER_SPLITS before changing the model."
    )


# ------------------------------------------------------------------------------
# SAVE FOLD-LEVEL QC
# ------------------------------------------------------------------------------
outer_qc = pd.DataFrame([
    {k: v for k, v in s.items() if k not in ('train_idx', 'test_idx')}
    for s in outer_splits
]).sort_values(['shift_id', 'fold']).reset_index(drop=True)

save_csv(
    outer_qc,
    os.path.join(ML_DIR, 'Q1_V10_Outer_Buffered_Fold_QC.csv')
)

print("\n" + "=" * 82)
print("OUTER BUFFERED SPATIAL CV — QC SUMMARY")
print("=" * 82)
print(f"Valid outer evaluations     : {len(outer_splits)}")
print(f"Spatial block size          : {BLOCK_SIZE_M / 1000:.3f} km")
print(f"Requested exclusion buffer  : {BUFFER_M / 1000:.3f} km")
print(f"Median test size            : {outer_qc['n_test'].median():.0f}")
print(f"Median train size           : {outer_qc['n_train'].median():.0f}")
print(
    f"Median removed by buffer    : "
    f"{100 * outer_qc['removed_fraction'].median():.1f}%"
)
print(
    f"Minimum observed separation : "
    f"{outer_qc['observed_min_train_test_distance_m'].min() / 1000:.3f} km"
)

# This should be >= BUFFER_M up to floating-point precision.
min_sep = float(outer_qc['observed_min_train_test_distance_m'].min())
if float(BUFFER_M) > 0 and min_sep + 1e-6 < float(BUFFER_M):
    raise RuntimeError(
        "Spatial-buffer QC failed: observed train-test separation is smaller "
        "than BUFFER_M. Inspect coordinates/CRS before continuing."
    )

display(outer_qc)

# ==============================================================================
# 6. MODELS, METRICS, CALIBRATION, THRESHOLD
# ==============================================================================
def make_model(name, params=None):
    p = dict(params or {})
    if name == 'LightGBM':
        defaults = dict(objective='binary', random_state=RANDOM_SEED, verbose=-1, n_jobs=-1, subsample_freq=1)
        defaults.update(p)
        return lgb.LGBMClassifier(**defaults)
    if name == 'CatBoost':
        defaults = dict(loss_function='Logloss', random_seed=RANDOM_SEED, verbose=0, thread_count=-1)
        defaults.update(p)
        return CatBoostClassifier(**defaults)
    if name == 'HistGB':
        defaults = dict(random_state=RANDOM_SEED)
        defaults.update(p)
        return HistGradientBoostingClassifier(**defaults)
    raise ValueError(name)

def suggest_params(name, trial):
    if name == 'LightGBM':
        return {
            'n_estimators':trial.suggest_int('n_estimators',100,450),
            'learning_rate':trial.suggest_float('learning_rate',0.01,0.18,log=True),
            'max_depth':trial.suggest_int('max_depth',3,9),
            'num_leaves':trial.suggest_int('num_leaves',15,80),
            'min_child_samples':trial.suggest_int('min_child_samples',10,60),
            'subsample':trial.suggest_float('subsample',0.70,1.0),
            'colsample_bytree':trial.suggest_float('colsample_bytree',0.70,1.0),
            'reg_lambda':trial.suggest_float('reg_lambda',0.1,20,log=True)
        }
    if name == 'CatBoost':
        return {
            'iterations':trial.suggest_int('iterations',100,450),
            'learning_rate':trial.suggest_float('learning_rate',0.01,0.18,log=True),
            'depth':trial.suggest_int('depth',3,9),
            'l2_leaf_reg':trial.suggest_float('l2_leaf_reg',1,20,log=True),
            'random_strength':trial.suggest_float('random_strength',0.0,2.0)
        }
    return {
        'max_iter':trial.suggest_int('max_iter',100,450),
        'learning_rate':trial.suggest_float('learning_rate',0.01,0.18,log=True),
        'max_depth':trial.suggest_int('max_depth',3,9),
        'min_samples_leaf':trial.suggest_int('min_samples_leaf',10,50),
        'l2_regularization':trial.suggest_float('l2_regularization',1e-3,20,log=True)
    }

def predict_probability(model, Xv):
    if hasattr(model, 'predict_proba'):
        return np.asarray(model.predict_proba(Xv)[:,1], float)
    if hasattr(model, 'decision_function'):
        z = np.asarray(model.decision_function(Xv), float)
        return 1/(1+np.exp(-z))
    return np.asarray(model.predict(Xv), float)

def clip_prob(p):
    return np.clip(np.asarray(p,float), 1e-6, 1-1e-6)

def prior_adjust_probability(prob, sample_prevalence, target_prevalence):
    if target_prevalence is None:
        return np.asarray(prob,float)
    p=clip_prob(prob)
    ps=float(sample_prevalence); pt=float(target_prevalence)
    sample_odds=ps/(1-ps); target_odds=pt/(1-pt)
    odds=(p/(1-p))*(target_odds/sample_odds)
    return odds/(1+odds)

def logit_prob(p):
    pp = clip_prob(p)
    return np.log(pp/(1-pp)).reshape(-1,1)

def fit_platt(y_true, raw_prob):
    """
    Monotonic sigmoid/Platt calibration.

    The slope is parameterized as exp(theta), so it is strictly positive.
    Consequently calibration can improve probability reliability but CANNOT
    reverse the ranking of predictions or turn a good AUC into an AUC near zero.
    """
    yy = np.asarray(y_true, int)
    zz = logit_prob(raw_prob).ravel()
    prev = float(np.clip(yy.mean(), 1e-4, 1-1e-4))
    init = np.array([0.0, np.log(prev/(1-prev))], dtype=float)  # slope=1

    def objective(v):
        log_slope, intercept = float(v[0]), float(v[1])
        slope = np.exp(np.clip(log_slope, -6, 6))
        pp = expit(slope*zz + intercept)
        pp = np.clip(pp, 1e-9, 1-1e-9)
        return -float(np.sum(yy*np.log(pp) + (1-yy)*np.log(1-pp)))

    res = minimize(
        objective, init, method='L-BFGS-B',
        bounds=[(-6,6), (-20,20)]
    )
    slope = float(np.exp(np.clip(res.x[0], -6, 6))) if res.success else 1.0
    intercept = float(res.x[1]) if res.success else float(init[1])
    return {
        'kind':'monotonic_platt',
        'slope':slope,
        'intercept':intercept,
        'success':bool(res.success),
        'objective':float(res.fun) if np.isfinite(res.fun) else np.nan
    }


def apply_platt(calibrator, raw_prob):
    # V8 native calibrator.
    if isinstance(calibrator, dict) and calibrator.get('kind') == 'monotonic_platt':
        z = logit_prob(raw_prob).ravel()
        return expit(float(calibrator['slope'])*z + float(calibrator['intercept']))
    # Backward compatibility with older sklearn LogisticRegression bundles.
    return calibrator.predict_proba(logit_prob(raw_prob))[:,1]


def calibrator_parameters(calibrator):
    if isinstance(calibrator, dict):
        return float(calibrator.get('slope', np.nan)), float(calibrator.get('intercept', np.nan))
    try:
        return float(calibrator.coef_[0,0]), float(calibrator.intercept_[0])
    except Exception:
        return np.nan, np.nan


def expected_calibration_error(y_true, prob, n_bins=10):
    y_true = np.asarray(y_true,int)
    prob = np.asarray(prob,float)
    edges = np.linspace(0,1,n_bins+1)
    ece = 0.0
    for lo,hi in zip(edges[:-1], edges[1:]):
        m = (prob >= lo) & ((prob < hi) if hi < 1 else (prob <= hi))
        if not m.any():
            continue
        ece += m.mean() * abs(y_true[m].mean() - prob[m].mean())
    return float(ece)

def calibration_intercept_slope(y_true, prob):
    try:
        lp = logit_prob(prob).ravel()
        Xc = sm.add_constant(lp)
        fit = sm.GLM(np.asarray(y_true,int), Xc, family=sm.families.Binomial()).fit()
        return float(fit.params[0]), float(fit.params[1])
    except Exception:
        return np.nan, np.nan

def choose_threshold(y_true, prob, criterion='mcc'):
    grid = np.linspace(0.05,0.95,181)
    vals = []
    for t in grid:
        yp = (np.asarray(prob) >= t).astype(int)
        if criterion == 'f1':
            score = f1_score(y_true, yp, zero_division=0)
        elif criterion == 'youden':
            tn,fp,fn,tp = confusion_matrix(y_true,yp,labels=[0,1]).ravel()
            sens = tp/(tp+fn) if (tp+fn) else 0
            spec = tn/(tn+fp) if (tn+fp) else 0
            score = sens + spec - 1
        else:
            score = matthews_corrcoef(y_true,yp) if len(np.unique(yp)) > 1 else -1
        vals.append(score)
    return float(grid[int(np.nanargmax(vals))])

def binary_metrics(y_true, prob, threshold=0.5):
    y_true = np.asarray(y_true,int)
    prob = clip_prob(prob)
    yp = (prob >= threshold).astype(int)
    tn,fp,fn,tp = confusion_matrix(y_true,yp,labels=[0,1]).ravel()
    prevalence = y_true.mean()
    brier = brier_score_loss(y_true,prob)
    ref_brier = np.mean((y_true-prevalence)**2)
    ci,cs = calibration_intercept_slope(y_true,prob)
    return {
        'ROC_AUC':roc_auc_score(y_true,prob),
        'Average_Precision':average_precision_score(y_true,prob),
        'Brier':brier,
        'Brier_Skill':1 - brier/ref_brier if ref_brier > 0 else np.nan,
        'LogLoss':log_loss(y_true,prob,labels=[0,1]),
        'ECE':expected_calibration_error(y_true,prob,ECE_BINS),
        'Calibration_Intercept':ci,
        'Calibration_Slope':cs,
        'Accuracy':accuracy_score(y_true,yp),
        'Balanced_Accuracy':balanced_accuracy_score(y_true,yp),
        'Precision':precision_score(y_true,yp,zero_division=0),
        'Sensitivity':recall_score(y_true,yp,zero_division=0),
        'Specificity':tn/(tn+fp) if (tn+fp) else np.nan,
        'F1':f1_score(y_true,yp,zero_division=0),
        'MCC':matthews_corrcoef(y_true,yp),
        'Threshold':float(threshold),
        'N':len(y_true),
        'Prevalence':float(prevalence)
    }

"""Numerical kernels embedded in the V10 notebook; no external module required."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.stats import theilslopes
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors


def convex_weights(y_true, probabilities, ridge=0.02, min_n=60, group_ids=None):
    """Learn on TRAINING OOF only. Ridge is declared before outer evaluation."""
    yy = np.asarray(y_true, float)
    pp = np.asarray(probabilities, float)
    if pp.ndim != 2 or len(yy) != len(pp) or pp.shape[1] < 2:
        raise ValueError('Expected an aligned n x m matrix, with m >= 2.')
    keep = np.isfinite(yy) & np.isfinite(pp).all(axis=1)
    groups = None if group_ids is None else np.asarray(group_ids)
    if groups is not None and len(groups) != len(yy):
        raise ValueError('Meta-training block IDs must align with OOF rows.')
    yy, pp = yy[keep], pp[keep]
    if groups is not None:groups = groups[keep]
    uniform = np.full(pp.shape[1], 1 / pp.shape[1])
    if len(yy) < min_n or len(np.unique(yy)) < 2:
        return uniform, {'Status': 'UNIFORM_FALLBACK_INSUFFICIENT_TRAINING_OOF', 'N': len(yy)}
    if np.any((pp < 0) | (pp > 1)) or not set(np.unique(yy)).issubset({0, 1}):
        raise ValueError('Binary labels and probabilities in [0,1] are required.')
    sample_weight = np.full(len(yy), 1/len(yy))
    if groups is not None:
        _, inverse, block_n = np.unique(groups, return_inverse=True, return_counts=True)
        if len(block_n) < 3:
            return uniform, {'Status':'UNIFORM_FALLBACK_FEWER_THAN_THREE_META_BLOCKS', 'N':len(yy)}
        sample_weight = 1 / (len(block_n)*block_n[inverse])
    def objective(w):
        return np.sum(sample_weight*(yy - pp @ w)**2) + ridge * np.sum((w - uniform)**2)
    def gradient(w):
        return 2 * pp.T @ (sample_weight*(pp @ w - yy)) + 2 * ridge * (w - uniform)
    result = minimize(objective, uniform, jac=gradient, method='SLSQP',
                      bounds=[(0., 1.)] * len(uniform),
                      constraints={'type': 'eq', 'fun': lambda w: w.sum() - 1,
                                   'jac': lambda w: np.ones_like(w)},
                      options={'ftol': 1e-10, 'maxiter': 500})
    w = np.maximum(result.x, 0) if result.success else uniform
    w /= w.sum()
    return w, {'Status': 'FITTED' if result.success else 'UNIFORM_FALLBACK_OPTIMIZER',
               'N': len(yy), 'Ridge': float(ridge), 'Objective': float(objective(w)),
               'Meta_Risk_Weighting':'equal spatial blocks' if groups is not None else 'equal samples',
               'Meta_Spatial_Blocks':len(np.unique(groups)) if groups is not None else np.nan,
               'Training_OOF_Brier_Descriptive': float(np.mean((yy - pp @ w)**2))}


def combine_probabilities(probabilities, weights):
    pp, ww = np.asarray(probabilities, float), np.asarray(weights, float)
    if pp.ndim != 2 or pp.shape[1] != len(ww):
        raise ValueError('Probability/weight dimensions differ.')
    if np.any(ww < -1e-10) or not np.isclose(ww.sum(), 1):
        raise ValueError('Weights must be nonnegative and sum to one.')
    return pp @ ww


def normalized_difference(first, second, eps=1e-8):
    a, b = np.asarray(first, float), np.asarray(second, float)
    den = a + b
    valid = np.isfinite(a) & np.isfinite(b) & (np.abs(den) > eps)
    out = np.zeros(np.broadcast(a, b).shape, float)
    np.divide(a-b, den, out=out, where=valid)
    return np.clip(out, -1, 1), valid


def fit_crossblock_support(features, groups, quantile=0.95, min_reference=20):
    """Equal-feature standardized DI; NOT a claim of canonical weighted AOA."""
    xx = np.asarray(features, float)
    groups = np.asarray(groups)
    if len(xx) != len(groups) or not np.isfinite(xx).all():
        raise ValueError('Invalid support-diagnostic inputs.')
    scaler = StandardScaler().fit(xx)
    zz = scaler.transform(xx)
    distances = np.full(len(xx), np.nan)
    for group in np.unique(groups):
        test = groups == group
        train = ~test
        if train.sum() >= min_reference:
            distances[test] = cKDTree(zz[train]).query(zz[test], k=1)[0]
    ok = np.isfinite(distances)
    if ok.sum() < max(20, int(0.5 * len(xx))):
        raise RuntimeError('Insufficient cross-block distances; inspect block geometry.')
    threshold = max(float(np.quantile(distances[ok], quantile)), 1e-9)
    nn = NearestNeighbors(n_neighbors=1, n_jobs=-1).fit(zz)
    return scaler, nn, threshold, distances


def change_classes(water0, water1, support):
    """0 stable dry; 1 gain; 2 loss; 3 persistent water; 255 unobserved."""
    a, b, valid = map(lambda z: np.asarray(z, bool), (water0, water1, support))
    if a.shape != b.shape or a.shape != valid.shape:
        raise ValueError('Change grids must match.')
    return np.where(valid, 2*a.astype('uint8') + b.astype('uint8'), 255).astype('uint8')


def pair_area_metrics(water0, water1, support, pixel_ha):
    classes = change_classes(water0, water1, support)
    counts = np.bincount(classes[classes != 255], minlength=4)
    dry, gain, loss, persistent = counts * pixel_ha
    a0, a1 = loss+persistent, gain+persistent
    net, turnover = gain-loss, gain+loss
    return {'Support_Area_ha': float(counts.sum()*pixel_ha), 'A0_ha': float(a0),
            'A1_ha': float(a1), 'Persistent_ha': float(persistent), 'Gain_ha': float(gain),
            'Loss_ha': float(loss), 'Net_ha': float(net), 'Turnover_ha': float(turnover),
            'Net_pct': float(100*net/a0) if a0 else np.nan,
            'Turnover_to_abs_Net': float(turnover/abs(net)) if abs(net) > 1e-12 else np.nan,
            'Offset_Fraction': float(1-abs(net)/turnover) if turnover > 0 else np.nan,
            'Balance_Residual_ha': float((a1-a0)-net)}


def summarize_scenario_votes(counts, support, central_classes, consistency=0.9):
    """Scenario fractions are sensitivity frequencies, never event probabilities."""
    counts = np.asarray(counts, float)
    support = np.asarray(support, bool)
    central = np.asarray(central_classes, int)
    if counts.shape != (4,) + support.shape:
        raise ValueError('Four class-count grids required.')
    total = counts.sum(axis=0)
    eligible = support & (total > 0)
    frac = np.full(counts.shape, np.nan)
    np.divide(counts, total, out=frac, where=np.broadcast_to(eligible, counts.shape))
    safe = np.clip(frac, 1e-12, 1)
    entropy = -np.sum(np.where(frac > 0, frac*np.log(safe), 0), axis=0)/np.log(4)
    entropy[~eligible] = np.nan
    agreement = np.full(support.shape, np.nan)
    for j in range(4):
        sel = eligible & (central == j)
        agreement[sel] = frac[j][sel]
    return {'Fractions': frac, 'Entropy': entropy, 'Central_Agreement': agreement,
            'Consistent_Gain': eligible & (central == 1) & (frac[1] >= consistency),
            'Consistent_Loss': eligible & (central == 2) & (frac[2] >= consistency)}


def fixed_support_history(water_masks, support_masks, years):
    yy = np.asarray(years, int)
    water = np.stack([np.asarray(z, bool) for z in water_masks])
    valid = np.stack([np.asarray(z, bool) for z in support_masks])
    if water.shape != valid.shape or len(yy) != len(water) or np.any(np.diff(yy) <= 0):
        raise ValueError('History years/masks are not aligned and increasing.')
    common = valid.all(axis=0)
    ever = (water & valid).any(axis=0)
    always = water.all(axis=0) & common
    observed_count = valid.sum(axis=0)
    wet_count = (water & valid).sum(axis=0)
    adjacent_transitions = np.zeros(common.shape, 'uint16')
    for i in range(1, len(yy)):
        if yy[i] - yy[i-1] == 1:
            adjacent_transitions += (valid[i] & valid[i-1] & (water[i] != water[i-1])).astype('uint16')
    first = np.full(common.shape, -9999, 'int16')
    last = np.full(common.shape, -9999, 'int16')
    for year, w, v in zip(yy, water, valid):
        hit = w & v
        first[(first == -9999) & hit] = year
        last[hit] = year
    # Three final consecutive calendar observations: no assertion of permanent land.
    final_three = len(yy) >= 3 and np.array_equal(yy[-3:], np.arange(yy[-1]-2, yy[-1]+1))
    recent_dry = valid[-3:].all(axis=0) & ~water[-3:].any(axis=0) if final_three else np.zeros(common.shape, bool)
    recent_wet = valid[-3:].all(axis=0) & water[-3:].all(axis=0) if final_three else np.zeros(common.shape, bool)
    return {'Common': common, 'Ever': ever, 'Always': always, 'Observations': observed_count,
            'Water_Observations': wet_count, 'Adjacent_Transitions': adjacent_transitions,
            'First_Water_Year': first, 'Last_Water_Year': last,
            'Terminal_Loss_Candidate': common & water[0] & ~water[-1] & recent_dry,
            'Terminal_Gain_Candidate': common & ~water[0] & water[-1] & recent_wet,
            'Recurrent_Candidate': common & ever & (adjacent_transitions >= 2),
            'Three_Final_Calendar_Years_Available': bool(final_three)}


def grid_zone_ids(domain_mask, cell_pixels):
    domain = np.asarray(domain_mask, bool)
    if cell_pixels < 1 or domain.ndim != 2:
        raise ValueError('Invalid grid partition.')
    rr, cc = np.indices(domain.shape)
    ncols = int(np.ceil(domain.shape[1]/cell_pixels))
    ids = (rr//cell_pixels)*ncols + cc//cell_pixels + 1
    return np.where(domain, ids, 0).astype('int32')


def zone_pair_statistics(zone_ids, classes, pixel_ha, gain_consistent=None,
                         loss_consistent=None, unstable=None):
    zone, cls = np.asarray(zone_ids, int), np.asarray(classes, int)
    if zone.shape != cls.shape:
        raise ValueError('Zone and class rasters differ.')
    zmax = int(zone.max())
    good = (zone > 0) & (cls >= 0) & (cls < 4)
    result = np.zeros((zmax+1, 4), float)
    for j in range(4):
        select = good & (cls == j)
        result[:, j] = np.bincount(zone[select], minlength=zmax+1)*pixel_ha
    frame = pd.DataFrame(result[1:], columns=['Stable_Dry_ha', 'Gain_ha', 'Loss_ha', 'Persistent_ha'])
    frame.insert(0, 'Zone_ID', np.arange(1, zmax+1))
    frame['Support_Area_ha'] = result[1:].sum(axis=1)
    frame['A0_ha'] = frame.Loss_ha + frame.Persistent_ha
    frame['A1_ha'] = frame.Gain_ha + frame.Persistent_ha
    frame['Net_ha'] = frame.Gain_ha - frame.Loss_ha
    frame['Turnover_ha'] = frame.Gain_ha + frame.Loss_ha
    for name, mask in [('Consistent_Gain_ha', gain_consistent), ('Consistent_Loss_ha', loss_consistent),
                       ('Unstable_Central_Change_ha', unstable)]:
        if mask is not None:
            pick = good & np.asarray(mask, bool)
            frame[name] = np.bincount(zone[pick], minlength=zmax+1)[1:]*pixel_ha
    return frame[frame.Support_Area_ha > 0].reset_index(drop=True)


def stratified_pixel_sample(classes, target_per_class, seed=42):
    """Stratified simple random sampling without replacement on a fixed frame."""
    cls = np.asarray(classes, int)
    rng = np.random.default_rng(seed)
    rows, frame = [], []
    for h in range(4):
        population = np.flatnonzero(cls.ravel() == h)
        nh = min(len(population), int(target_per_class.get(h, 60)))
        if len(population) and nh < 1:
            raise ValueError('Every nonempty stratum needs a positive allocation.')
        selected = rng.choice(population, size=nh, replace=False)
        frame.append({'Stratum': h, 'Population_N': len(population), 'Planned_n': nh,
                      'Inclusion_Probability': nh/len(population) if len(population) else np.nan})
        for flat in selected:
            row, col = np.unravel_index(int(flat), cls.shape)
            rows.append({'Row': int(row), 'Col': int(col), 'Stratum': h,
                         'Population_N': len(population), 'Planned_n': nh,
                         'Inclusion_Probability': nh/len(population)})
    return pd.DataFrame(rows), pd.DataFrame(frame)


def stratified_reference_estimates(design, labels, frame, pixel_ha):
    """Design-based areas/SE under complete-response stratified pixel SRSWOR.

    Net variance is computed on gain-minus-loss reference indicators directly,
    retaining their covariance. Scenario envelopes never enter these SEs.
    """
    req = {'Sample_ID', 'Reference_Class'}
    if not req.issubset(labels.columns) or labels.Sample_ID.duplicated().any():
        raise ValueError('Unique Sample_ID and Reference_Class are required.')
    if design.Sample_ID.duplicated().any() or set(design.Sample_ID) != set(labels.Sample_ID):
        raise ValueError('All planned sampled units must be labelled; no extras or silent nonresponse deletion.')
    merged = design.merge(labels[['Sample_ID', 'Reference_Class']], on='Sample_ID', validate='one_to_one')
    if merged.Reference_Class.isna().any() or not merged.Reference_Class.isin(range(4)).all():
        raise ValueError('Reference_Class must be independently assigned 0,1,2,3.')
    total_n = int(frame.Population_N.sum())
    if total_n == 0:
        raise ValueError('Empty sampling frame.')
    total_area = total_n*pixel_ha
    matrix = np.zeros((4, 4), float)
    estimates, variances = {}, {}
    targets = {f'Class_{j}': (lambda values, j=j: (values == j).astype(float)) for j in range(4)}
    targets['Net'] = lambda values: (values == 1).astype(float)-(values == 2).astype(float)
    targets['Turnover'] = lambda values: np.isin(values, [1, 2]).astype(float)
    for name, transform in targets.items():
        mean, var = 0., 0.
        for row in frame.itertuples():
            h, population = int(row.Stratum), int(row.Population_N)
            if not population:
                continue
            sub = merged[merged.Stratum == h]
            nh = len(sub)
            if nh != int(row.Planned_n) or (nh < 2 and nh < population):
                raise ValueError('Incomplete stratum or insufficient noncensus sample for variance.')
            values = transform(sub.Reference_Class.to_numpy(int))
            wh = population/total_n
            mean += wh*values.mean()
            if nh < population:
                var += wh**2*(1-nh/population)*values.var(ddof=1)/nh
        estimates[name], variances[name] = total_area*mean, total_area**2*var
    for row in frame.itertuples():
        if row.Population_N:
            ref = merged.loc[merged.Stratum == row.Stratum, 'Reference_Class'].to_numpy(int)
            matrix[int(row.Stratum)] = row.Population_N/total_n * np.bincount(ref, minlength=4)/len(ref)
    rows = []
    for name, area in estimates.items():
        se = float(np.sqrt(variances[name]))
        rows.append({'Quantity': name, 'Estimate_ha': float(area), 'SE_ha': se,
                     'CI95_Low_ha': float(area-1.96*se), 'CI95_High_ha': float(area+1.96*se),
                     'CI_Method': 'normal approximation; design-based stratified SRSWOR',
                     'Sampling_Frame_Area_ha': total_area,
                     'Caution': 'Rare-class normal intervals may be unreliable; zero SE is not proof of no error.'})
    users = np.divide(np.diag(matrix), matrix.sum(axis=1), out=np.full(4, np.nan), where=matrix.sum(axis=1)>0)
    producers = np.divide(np.diag(matrix), matrix.sum(axis=0), out=np.full(4, np.nan), where=matrix.sum(axis=0)>0)
    accuracy = pd.DataFrame({'Class': range(4), 'Users_Accuracy': users, 'Producers_Accuracy': producers})
    accuracy['Overall_Accuracy'] = float(np.trace(matrix))
    return pd.DataFrame(rows), matrix, accuracy


# ==============================================================================
# 7. ADAPTIVE INNER SPATIAL CV TUNING + OOF CALIBRATION
# ==============================================================================
def _inner_oof_coverage(splits, train_idx):
    """Fraction of outer-training samples that receive a spatial inner-test prediction."""
    if not splits:
        return 0.0
    tested = np.unique(np.concatenate([np.asarray(sp['test_idx'], int) for sp in splits]))
    train_idx = np.asarray(train_idx, int)
    return float(np.intersect1d(tested, train_idx).size / max(len(train_idx), 1))


def _summarize_inner_candidate(splits, train_idx, block_m, buffer_m,
                               block_fraction, buffer_fraction,
                               n_requested, shift):
    coverage = _inner_oof_coverage(splits, train_idx)
    nvalid = len(splits)
    if nvalid:
        min_train = int(min(sp['n_train'] for sp in splits))
        min_test = int(min(sp['n_test'] for sp in splits))
        n_groups = int(min(sp['n_groups'] for sp in splits))
    else:
        min_train = min_test = n_groups = 0
    return {
        'splits': splits,
        'coverage': coverage,
        'n_valid_folds': nvalid,
        'n_requested_folds': int(n_requested),
        'block_m': float(block_m),
        'buffer_m': float(buffer_m),
        'block_fraction': float(block_fraction),
        'buffer_fraction': float(buffer_fraction),
        'shift_x': float(shift[0]),
        'shift_y': float(shift[1]),
        'min_train': min_train,
        'min_test': min_test,
        'n_groups': n_groups,
        'mode': 'buffered' if buffer_m > 0 else 'grouped_unbuffered'
    }


def inner_splits_for_outer(train_idx, seed):
    """
    Build an INNER spatial CV design without touching the outer test set.

    Selection logic:
      1) keep the largest possible spatial buffer;
      2) within that buffer, prefer higher OOF coverage, more valid folds,
         larger block size, and larger minimum training support;
      3) if the full buffer is geometrically impossible, relax only the INNER
         buffer/block design. The OUTER CV remains unchanged and strict.

    A grouped-but-unbuffered inner fallback is allowed only as the last resort
    (if ALLOW_UNBUFFERED_INNER_FALLBACK=True). This does not alter the primary
    outer performance estimate; its use is recorded in the output tables.
    """
    train_idx = np.asarray(train_idx, int)
    if len(train_idx) < 2 * MIN_INNER_TEST:
        raise RuntimeError(
            f'Outer-training subset too small for inner spatial CV: n={len(train_idx)}.'
        )

    buffer_fracs = list(INNER_BUFFER_FRACTIONS)
    if not ALLOW_UNBUFFERED_INNER_FALLBACK:
        buffer_fracs = [z for z in buffer_fracs if z > 0]

    all_candidates = []

    # Search from strictest to progressively less restrictive INNER designs.
    for bf in buffer_fracs:
        same_buffer_candidates = []
        for block_frac in INNER_BLOCK_FRACTIONS:
            block_m = float(BLOCK_SIZE_M) * float(block_frac)
            buffer_m = float(BUFFER_M) * float(bf)

            for ns in INNER_SPLIT_CANDIDATES:
                for sj, shift in enumerate(INNER_SHIFT_CANDIDATES):
                    splits = buffered_spatial_splits(
                        train_idx, y, XY_M,
                        block_m, buffer_m, ns,
                        shift=shift,
                        random_state=int(seed + 101*sj + 17*ns + round(1000*bf) + round(100*block_frac)),
                        min_train=MIN_INNER_TRAIN,
                        min_test=MIN_INNER_TEST
                    )
                    meta = _summarize_inner_candidate(
                        splits, train_idx, block_m, buffer_m,
                        block_frac, bf, ns, shift
                    )
                    all_candidates.append(meta)
                    if (
                        meta['n_valid_folds'] >= 2 and
                        meta['coverage'] >= MIN_INNER_OOF_COVERAGE and
                        meta['min_train'] >= MIN_INNER_TRAIN and
                        meta['min_test'] >= MIN_INNER_TEST
                    ):
                        same_buffer_candidates.append(meta)

        # Important: stop at the first buffer fraction that can support a valid design.
        # This preserves the maximum feasible INNER separation distance.
        if same_buffer_candidates:
            chosen = max(
                same_buffer_candidates,
                key=lambda m: (
                    m['coverage'],
                    m['n_valid_folds'],
                    m['block_m'],
                    m['min_train'],
                    m['min_test']
                )
            )
            if chosen['buffer_m'] <= 0:
                warnings.warn(
                    'INNER CV required grouped-but-unbuffered fallback. '
                    'OUTER buffered evaluation remains unchanged; report this inner fallback in Methods/Supplement.'
                )
            return chosen['splits'], {k:v for k,v in chosen.items() if k != 'splits'}

    # Nothing feasible: return an informative diagnostic rather than a generic XGBoost error.
    if all_candidates:
        ranked = sorted(
            all_candidates,
            key=lambda m: (m['buffer_m'], m['coverage'], m['n_valid_folds'], m['min_train']),
            reverse=True
        )[:8]
        diag = pd.DataFrame([{k:v for k,v in m.items() if k != 'splits'} for m in ranked])
        print('\nTop attempted INNER spatial-CV configurations:')
        display(diag)
    raise RuntimeError(
        'No feasible INNER grouped spatial CV design was found. '
        'The OUTER design is valid, but the outer-training subset is too spatially sparse '
        'for nested tuning under the current sample geometry. Consider more training samples '
        'or, as a documented sensitivity analysis, lower MIN_INNER_OOF_COVERAGE.'
    )


def score_params_buffered(model_name, params, splits, Xdf):
    scores = []
    for sp in splits:
        tr,te = sp['train_idx'], sp['test_idx']
        m = make_model(model_name,params)
        m.fit(Xdf.iloc[tr], y[tr])
        p = predict_probability(m, Xdf.iloc[te])
        # Guard against degenerate test folds even if an upstream dataset changes.
        if len(np.unique(y[te])) < 2:
            continue
        if TUNING_METRIC == 'average_precision':
            scores.append(average_precision_score(y[te],p))
        else:
            scores.append(roc_auc_score(y[te],p))
    return float(np.mean(scores)) if scores else -np.inf


def tune_model_buffered(model_name, train_idx, n_trials, seed, Xdf=X):
    inner, inner_meta = inner_splits_for_outer(train_idx, seed)
    if len(inner) < 2:
        raise RuntimeError(
            f'Insufficient valid inner spatial folds for {model_name}; '
            f"selected design={inner_meta}."
        )

    def objective(trial):
        return score_params_buffered(
            model_name, suggest_params(model_name,trial), inner, Xdf
        )

    study = optuna.create_study(
        direction='maximize', sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params, inner, float(study.best_value), inner_meta


def spatial_oof_raw(model_name, params, splits, Xdf=X):
    p = np.full(len(df), np.nan, dtype=float)
    fold_rows = []
    for sp in splits:
        tr,te = sp['train_idx'],sp['test_idx']
        m = make_model(model_name,params)
        m.fit(Xdf.iloc[tr],y[tr])
        pp = predict_probability(m,Xdf.iloc[te])
        p[te] = pp
        fold_rows.append({
            'fold':sp['fold'],'n_train':len(tr),'n_test':len(te),
            'roc_auc':roc_auc_score(y[te],pp) if len(np.unique(y[te])) > 1 else np.nan,
            'average_precision':average_precision_score(y[te],pp) if len(np.unique(y[te])) > 1 else np.nan
        })
    return p, pd.DataFrame(fold_rows)

# ==============================================================================
# 8. NESTED BUFFERED + SHIFTED-ORIGIN SPATIAL VALIDATION
#    V7: raw and calibrated discrimination are audited separately.
# ==============================================================================
v10_inner_probs = {}
v10_inner_designs = {}
nested_fold_rows = []
nested_pred_rows = []
nested_params_rows = []
inner_design_rows = []

if RUN_NESTED_SPATIAL_VALIDATION:
    for model_i, model_name in enumerate(MODEL_NAMES):
        print('\n###', model_name)
        for oi, sp in enumerate(outer_splits):
            tr, te = sp['train_idx'], sp['test_idx']
            seed = RANDOM_SEED + 17*oi  # identical inner design across candidate models

            best_params, inner, inner_best, inner_meta = tune_model_buffered(
                model_name, tr, NESTED_OPTUNA_TRIALS, seed
            )

            # Inner OOF predictions. The untouched outer test is never used here.
            inner_prob = np.full(len(df), np.nan, dtype=float)
            for isp in inner:
                itr, ite = isp['train_idx'], isp['test_idx']
                im = make_model(model_name, best_params)
                im.fit(X.iloc[itr], y[itr])
                inner_prob[ite] = predict_probability(im, X.iloc[ite])

            valid_inner = np.isfinite(inner_prob) & np.isin(np.arange(len(df)), tr)
            inner_n = int(valid_inner.sum())
            inner_cov = float(inner_n / max(len(tr),1))
            min_required = max(50, int(math.ceil(MIN_INNER_OOF_COVERAGE * len(tr))))
            if inner_n < min_required:
                raise RuntimeError(
                    f'Too few inner OOF predictions for calibration: '
                    f'{inner_n}/{len(tr)} ({inner_cov:.1%}), required >= {min_required}. '
                    f'Chosen inner design: {inner_meta}'
                )

            inner_y = y[valid_inner]
            inner_raw = inner_prob[valid_inner]
            inner_raw_auc = roc_auc_score(inner_y, inner_raw)
            inner_raw_ap = average_precision_score(inner_y, inner_raw)

            # Monotonic calibration: ranking is mathematically preserved.
            cal = fit_platt(inner_y, inner_raw)
            inner_cal = apply_platt(cal, inner_raw)
            key = (int(sp['shift_id']), int(sp['fold']))
            full_cal = np.full(len(df), np.nan)
            full_cal[valid_inner] = inner_cal
            v10_inner_probs.setdefault(key, {})[model_name] = full_cal
            v10_inner_designs[key] = inner_meta
            for isp in inner:
                if not set(isp['train_idx']).issubset(set(tr)) or not set(isp['test_idx']).issubset(set(tr)):
                    raise AssertionError('Inner folds must be subsets of outer training.')
            inner_cal_auc = roc_auc_score(inner_y, inner_cal)
            cal_slope, cal_intercept = calibrator_parameters(cal)
            fold_threshold = choose_threshold(inner_y, inner_cal, THRESHOLD_CRITERION)

            # One fit on the complete outer-training set; one evaluation on untouched outer test.
            om = make_model(model_name, best_params)
            om.fit(X.iloc[tr], y[tr])
            raw = predict_probability(om, X.iloc[te])
            prob = apply_platt(cal, raw)

            raw_met = binary_metrics(y[te], raw, 0.5)
            met = binary_metrics(y[te], prob, fold_threshold)

            # Positive-slope calibration should preserve AUC (within numerical tolerance).
            rank_delta = float(met['ROC_AUC'] - raw_met['ROC_AUC'])
            if abs(rank_delta) > 0.01:
                print(
                    f'[WARN] Unexpected AUC change after monotonic calibration for {model_name}: '
                    f'raw={raw_met["ROC_AUC"]:.3f}, calibrated={met["ROC_AUC"]:.3f}'
                )

            met.update({
                'Model':model_name,
                'Shift_ID':sp['shift_id'], 'Fold':sp['fold'],
                'Shift_X':sp['shift_x'], 'Shift_Y':sp['shift_y'],
                'N_Train':len(tr), 'N_Test':len(te),
                'Outer_Block_m':float(BLOCK_SIZE_M),
                'Outer_Buffer_m':float(BUFFER_M),
                'Inner_Best_Score':inner_best,
                'Inner_Mode':inner_meta['mode'],
                'Inner_Block_m':inner_meta['block_m'],
                'Inner_Buffer_m':inner_meta['buffer_m'],
                'Inner_Block_Fraction':inner_meta['block_fraction'],
                'Inner_Buffer_Fraction':inner_meta['buffer_fraction'],
                'Inner_Requested_Folds':inner_meta['n_requested_folds'],
                'Inner_Valid_Folds':inner_meta['n_valid_folds'],
                'Inner_OOF_Coverage':inner_cov,
                'Inner_Shift_X':inner_meta['shift_x'],
                'Inner_Shift_Y':inner_meta['shift_y'],
                'Inner_Raw_ROC_AUC':float(inner_raw_auc),
                'Inner_Raw_AP':float(inner_raw_ap),
                'Inner_Calibrated_ROC_AUC':float(inner_cal_auc),
                'Calibrator_Slope':float(cal_slope),
                'Calibrator_Intercept':float(cal_intercept),
                'Raw_ROC_AUC':float(raw_met['ROC_AUC']),
                'Raw_Average_Precision':float(raw_met['Average_Precision']),
                'Raw_Brier':float(raw_met['Brier']),
                'Raw_ECE':float(raw_met['ECE']),
                'Calibration_AUC_Delta':rank_delta
            })
            nested_fold_rows.append(met)

            nested_params_rows.append({
                'Model':model_name, 'Shift_ID':sp['shift_id'], 'Fold':sp['fold'],
                'Inner_Mode':inner_meta['mode'],
                'Inner_Block_m':inner_meta['block_m'],
                'Inner_Buffer_m':inner_meta['buffer_m'],
                'Inner_OOF_Coverage':inner_cov,
                'Calibrator_Slope':float(cal_slope),
                'Calibrator_Intercept':float(cal_intercept),
                'Best_Params_JSON':json.dumps(best_params, sort_keys=True)
            })

            inner_design_rows.append({
                'Model':model_name, 'Shift_ID':sp['shift_id'], 'Outer_Fold':sp['fold'],
                **inner_meta, 'Actual_OOF_N':inner_n, 'Actual_OOF_Coverage':inner_cov,
                'Inner_Raw_ROC_AUC':float(inner_raw_auc),
                'Inner_Calibrated_ROC_AUC':float(inner_cal_auc),
                'Calibrator_Slope':float(cal_slope)
            })

            for idx, yy, pr, rawp in zip(te, y[te], prob, raw):
                nested_pred_rows.append({
                    'Sample_Index':int(idx), 'Model':model_name,
                    'Shift_ID':sp['shift_id'], 'Fold':sp['fold'],
                    'y_true':int(yy),
                    'prob_calibrated':float(pr), 'prob_raw':float(rawp),
                    'threshold_inner':float(fold_threshold),
                    'inner_buffer_m':float(inner_meta['buffer_m']),
                    'inner_mode':inner_meta['mode'],
                    'calibrator_slope':float(cal_slope)
                })

            print(
                model_name,
                'shift', sp['shift_id'], 'fold', sp['fold'],
                'inner', inner_meta['mode'],
                f"buffer={inner_meta['buffer_m']/1000:.3f} km",
                f"coverage={inner_cov:.1%}",
                f"rawAUC={raw_met['ROC_AUC']:.3f}",
                f"calAUC={met['ROC_AUC']:.3f}",
                f"AP={met['Average_Precision']:.3f}",
                f"Brier={met['Brier']:.3f}",
                f"calSlope={cal_slope:.3f}"
            )

    nested_folds_df = pd.DataFrame(nested_fold_rows)
    nested_preds_df = pd.DataFrame(nested_pred_rows)
    nested_params_df = pd.DataFrame(nested_params_rows)
    inner_design_df = pd.DataFrame(inner_design_rows)

    save_csv(nested_folds_df, os.path.join(ML_DIR,'Q1_V10_Nested_Buffered_Fold_Metrics.csv'))
    save_csv(nested_preds_df, os.path.join(ML_DIR,'Q1_V10_Nested_Buffered_Predictions.csv'))
    save_csv(nested_params_df, os.path.join(ML_DIR,'Q1_V10_Nested_Best_Params.csv'))
    save_csv(inner_design_df, os.path.join(ML_DIR,'Q1_V10_Inner_Spatial_Design_QC.csv'))

    joblib.dump({'input_signature': INPUT_SIGNATURE, 'method_signature': METHOD_SIGNATURE,
                 'inner_probs': v10_inner_probs, 'inner_designs': v10_inner_designs},
                os.path.join(ML_DIR, 'Q1_V10_Nested_TrainingOnly_Cache.joblib'))
    print('\nINNER spatial-CV design summary:')
    display(inner_design_df[[
        'Model','Shift_ID','Outer_Fold','mode','block_m','buffer_m',
        'n_valid_folds','Actual_OOF_Coverage','Inner_Raw_ROC_AUC',
        'Calibrator_Slope','min_train','min_test'
    ]])
else:
    nested_folds_path = os.path.join(ML_DIR,'Q1_V10_Nested_Buffered_Fold_Metrics.csv')
    nested_preds_path = os.path.join(ML_DIR,'Q1_V10_Nested_Buffered_Predictions.csv')
    if not os.path.exists(nested_folds_path) or not os.path.exists(nested_preds_path):
        raise FileNotFoundError('Nested validation outputs not found; enable RUN_NESTED_SPATIAL_VALIDATION.')
    nested_folds_df = pd.read_csv(nested_folds_path)
    nested_preds_df = pd.read_csv(nested_preds_path)
if not RUN_NESTED_SPATIAL_VALIDATION:
    cache = joblib.load(os.path.join(ML_DIR, 'Q1_V10_Nested_TrainingOnly_Cache.joblib'))
    if cache['input_signature'] != INPUT_SIGNATURE or cache['method_signature'] != METHOD_SIGNATURE:
        raise ValueError('Nested cache differs from current input/method configuration; retrain.')
    v10_inner_probs, v10_inner_designs = cache['inner_probs'], cache['inner_designs']


# ==============================================================================
# 9. MODEL STABILITY QC + ELIGIBLE ENSEMBLE PERFORMANCE SUMMARY
# ==============================================================================
def summarize_outer_metrics(dfm, group_col='Model'):
    metric_cols = [
        'ROC_AUC','Average_Precision','Brier','Brier_Skill','ECE',
        'Balanced_Accuracy','Precision','Sensitivity','Specificity','F1','MCC'
    ]
    out=[]
    for key,g in dfm.groupby(group_col):
        r={group_col:key,'N_Outer_Evaluations':len(g)}
        for c in metric_cols:
            vals=g[c].to_numpy(float)
            n=np.isfinite(vals).sum()
            mean=np.nanmean(vals); sd=np.nanstd(vals,ddof=1) if n>1 else np.nan
            r[f'{c}_Mean']=mean; r[f'{c}_SD']=sd
            r[f'{c}_FoldMin']=float(np.nanmin(vals)) if n else np.nan
            r[f'{c}_FoldMax']=float(np.nanmax(vals)) if n else np.nan
        out.append(r)
    return pd.DataFrame(out)


def build_model_stability_qc(nested_df):
    rows=[]
    for name,g in nested_df.groupby('Model'):
        auc = g['Raw_ROC_AUC'].to_numpy(float)
        ap = g['Raw_Average_Precision'].to_numpy(float)
        catastrophic = np.isfinite(auc) & (auc < MODEL_QC_CATASTROPHIC_AUC)
        shift_medians = g.groupby('Shift_ID')['Raw_ROC_AUC'].median().dropna()
        shift_gap = float(shift_medians.max()-shift_medians.min()) if len(shift_medians)>=2 else 0.0
        med_auc = float(np.nanmedian(auc))
        med_ap = float(np.nanmedian(ap))
        cat_frac = float(np.mean(catastrophic)) if len(auc) else np.nan
        min_auc = float(np.nanmin(auc)) if np.isfinite(auc).any() else np.nan
        cal_delta_max = float(np.nanmax(np.abs(g['Calibration_AUC_Delta']))) if 'Calibration_AUC_Delta' in g else np.nan
        min_inner_cov = float(np.nanmin(g['Inner_OOF_Coverage'])) if 'Inner_OOF_Coverage' in g else np.nan

        checks = {
            'median_auc': med_auc >= MODEL_QC_MIN_MEDIAN_RAW_AUC,
            'median_ap': med_ap >= MODEL_QC_MIN_MEDIAN_RAW_AP,
            'catastrophic_fraction': cat_frac <= MODEL_QC_MAX_CATASTROPHIC_FRACTION,
            'shift_gap': shift_gap <= MODEL_QC_MAX_SHIFT_MEDIAN_AUC_GAP,
        }
        passed = all(checks.values())
        reason = '; '.join([k for k,v in checks.items() if not v]) or 'PASS'
        if name in FORCE_EXCLUDE_MODELS:
            passed=False; reason='FORCE_EXCLUDE'
        if name in FORCE_INCLUDE_MODELS:
            passed=True; reason='FORCE_INCLUDE'

        rows.append({
            'Model':name,
            'N_Outer_Evaluations':len(g),
            'Median_Raw_ROC_AUC':med_auc,
            'Median_Raw_AP':med_ap,
            'Minimum_Raw_ROC_AUC':min_auc,
            'Catastrophic_AUC_Threshold':MODEL_QC_CATASTROPHIC_AUC,
            'Catastrophic_Fold_Fraction':cat_frac,
            'Shift_Median_AUC_Gap':shift_gap,
            'Max_Abs_Calibration_AUC_Delta':cal_delta_max,
            'Minimum_Inner_OOF_Coverage':min_inner_cov,
            'Eligible':bool(passed),
            'QC_Reason':reason
        })
    return pd.DataFrame(rows)


model_summary_df = summarize_outer_metrics(nested_folds_df)
model_stability_qc_df = build_model_stability_qc(nested_folds_df)
model_summary_df = model_summary_df.merge(
    model_stability_qc_df[['Model','Eligible','QC_Reason']], on='Model', how='left'
)
save_csv(model_summary_df, os.path.join(ML_DIR,'Q1_V10_Model_Performance_Summary.csv'))
save_csv(model_stability_qc_df, os.path.join(ML_DIR,'Q1_V10_Model_Stability_QC.csv'))
display(model_stability_qc_df)

# All members were fixed in CONFIGURATION; stability outcomes are diagnostic.
ELIGIBLE_MODELS = list(MODEL_NAMES)
DEPLOYMENT_MODEL_NAMES = list(MODEL_NAMES)
print('Prespecified deployment candidates:', DEPLOYMENT_MODEL_NAMES)


# V10: all candidate models are declared in advance; outer scores do not select members.
def _build_outer_ensemble_outputs():
    global ensemble_eval_preds_df, ensemble_folds_df, plot_oof, pivot, y_plot, p_plot
    global nested_plot_preds_df, v10_method_fold_metrics, v10_method_unique_predictions
    global v10_weight_audit, BASELINE_MODELS
    names = list(DEPLOYMENT_MODEL_NAMES)
    src = nested_preds_df[nested_preds_df.Model.isin(names)].copy()
    keys = ['Shift_ID', 'Fold', 'Sample_Index', 'y_true']
    if src.duplicated(keys + ['Model']).any():
        raise ValueError('Duplicate outer predictions; no silent averaging inside a fold.')
    wide = src.pivot(index=keys, columns='Model', values='prob_calibrated').reset_index()
    wide.columns.name = None
    if wide[names].isna().any().any():
        raise ValueError('Every prespecified candidate must predict every aligned outer-test sample.')
    wide['Ensemble_Prob'] = np.nan
    all_preds, all_metrics, weight_rows = [], [], []
    split_lookup = {(int(z['shift_id']), int(z['fold'])): z for z in outer_splits}
    for (shift, fold), group in wide.groupby(['Shift_ID', 'Fold'], sort=True):
        key = (int(shift), int(fold))
        split = split_lookup[key]
        tr, te = np.asarray(split['train_idx']), group.Sample_Index.to_numpy(int)
        stack_inner = np.column_stack([v10_inner_probs[key][m] for m in names])
        common = np.isfinite(stack_inner).all(axis=1) & np.isin(np.arange(len(y)), tr)
        if np.any(common[split['test_idx']]):
            raise AssertionError('Outer-test observations reached ensemble-weight fitting.')
        meta_groups=make_block_groups_xy(XY_M[common],BLOCK_SIZE_M) if V10_META_BLOCK_BALANCE else None
        weights, audit = convex_weights(y[common], stack_inner[common], V10_STACK_RIDGE, V10_MIN_META_N, meta_groups)
        inner_ensemble = combine_probabilities(stack_inner[common], weights)
        if DEPLOYMENT_PREVALENCE is not None:
            inner_ensemble = prior_adjust_probability(inner_ensemble, SAMPLE_PREVALENCE, DEPLOYMENT_PREVALENCE)
        threshold = choose_threshold(y[common], inner_ensemble, THRESHOLD_CRITERION) if common.sum() >= V10_MIN_META_N else 0.5
        probabilities = group[names].to_numpy(float)
        adaptive = combine_probabilities(probabilities, weights)
        uniform = probabilities.mean(axis=1)
        if DEPLOYMENT_PREVALENCE is not None:
            adaptive = prior_adjust_probability(adaptive, SAMPLE_PREVALENCE, DEPLOYMENT_PREVALENCE)
            uniform = prior_adjust_probability(uniform, SAMPLE_PREVALENCE, DEPLOYMENT_PREVALENCE)
        wide.loc[group.index, 'Ensemble_Prob'] = adaptive
        uniform_threshold = choose_threshold(y[common], prior_adjust_probability(stack_inner[common].mean(axis=1), SAMPLE_PREVALENCE, DEPLOYMENT_PREVALENCE), THRESHOLD_CRITERION) if common.sum() >= V10_MIN_META_N else 0.5
        ordinary_weights,ordinary_audit=convex_weights(y[common],stack_inner[common],V10_STACK_RIDGE,V10_MIN_META_N)
        ordinary_train=prior_adjust_probability(combine_probabilities(stack_inner[common],ordinary_weights),SAMPLE_PREVALENCE,DEPLOYMENT_PREVALENCE)
        ordinary_test=prior_adjust_probability(combine_probabilities(probabilities,ordinary_weights),SAMPLE_PREVALENCE,DEPLOYMENT_PREVALENCE)
        ordinary_threshold=choose_threshold(y[common],ordinary_train,THRESHOLD_CRITERION) if common.sum()>=V10_MIN_META_N else 0.5
        methods = {'SpatialStack': (adaptive, threshold), 'OrdinaryStack':(ordinary_test,ordinary_threshold),
                   'UniformEnsemble': (uniform, uniform_threshold)}
        for name, w in zip(names, weights):
            weight_rows.append({'Shift_ID': key[0], 'Fold': key[1], 'Model': name, 'Weight': float(w),
                                'Threshold_TrainingOnly': threshold, 'Outer_Never_Used': True, 'Method':'SpatialStack', **audit})
        for name,w in zip(names,ordinary_weights):
            weight_rows.append({'Shift_ID':key[0],'Fold':key[1],'Model':name,'Weight':float(w),
                                'Threshold_TrainingOnly':ordinary_threshold,'Outer_Never_Used':True,
                                'Method':'OrdinaryStack',**ordinary_audit})
        # Baseline scores depend on spectra only; calibrator and threshold use OUTER TRAINING.
        for baseline, second in [('NDWI', 'NIR'), ('MNDWI', 'SWIR1')]:
            train_score, train_valid = normalized_difference(X.iloc[tr].Green, X.iloc[tr][second])
            test_score, test_valid = normalized_difference(X.iloc[te].Green, X.iloc[te][second])
            calibration = fit_platt(y[tr], expit(4*train_score))
            train_p = apply_platt(calibration, expit(4*train_score))
            test_p = apply_platt(calibration, expit(4*test_score))
            bt = choose_threshold(y[tr], train_p, THRESHOLD_CRITERION)
            methods[baseline] = (test_p, bt)
            weight_rows.append({'Shift_ID': key[0], 'Fold': key[1], 'Model': baseline,
                                'Threshold_TrainingOnly': bt, 'Outer_Never_Used': True,
                                'Near_Zero_Denominator_Train': int((~train_valid).sum()),
                                'Near_Zero_Denominator_Test': int((~test_valid).sum()),
                                'Status': 'BASELINE_TRAINING_ONLY_CALIBRATION'})
        for method, (prob, threshold_method) in methods.items():
            met = binary_metrics(y[te], prob, threshold_method)
            all_metrics.append({'Model': method, 'Shift_ID': key[0], 'Fold': key[1], **met,
                                'Threshold_Source': 'outer training only', 'Evaluation': 'untouched outer test'})
            for idx, pp in zip(te, prob):
                all_preds.append({'Model': method, 'Shift_ID': key[0], 'Fold': key[1],
                                  'Sample_Index': int(idx), 'y_true': int(y[idx]), 'Probability': float(pp)})
    v10_method_fold_metrics = pd.DataFrame(all_metrics)
    ensemble_folds_df = v10_method_fold_metrics[v10_method_fold_metrics.Model == 'SpatialStack'].copy()
    ensemble_folds_df['Model'] = 'Ensemble'  # compatibility label; provenance says SpatialStack.
    ensemble_eval_preds_df = wide.copy()
    plot_oof = wide.groupby('Sample_Index', as_index=False).agg(
        y_true=('y_true', 'first'), Ensemble_Prob=('Ensemble_Prob', 'mean'),
        N_Outer_Evaluations=('Ensemble_Prob', 'size')).sort_values('Sample_Index').reset_index(drop=True)
    pivot = plot_oof[['Sample_Index', 'y_true', 'Ensemble_Prob']].copy()
    y_plot, p_plot = plot_oof.y_true.to_numpy(int), plot_oof.Ensemble_Prob.to_numpy(float)
    nested_plot_preds_df = src.groupby(['Model', 'Sample_Index', 'y_true'], as_index=False).agg(prob_calibrated=('prob_calibrated', 'mean'))
    individual = src.rename(columns={'prob_calibrated': 'Probability'})[['Model', 'Shift_ID', 'Fold', 'Sample_Index', 'y_true', 'Probability']]
    v10_method_unique_predictions = pd.concat([pd.DataFrame(all_preds), individual], ignore_index=True).groupby(
        ['Model', 'Sample_Index', 'y_true'], as_index=False).agg(Probability=('Probability', 'mean'), N_Evaluations=('Probability', 'size'))
    v10_weight_audit = pd.DataFrame(weight_rows)
    for frame, name in [(ensemble_eval_preds_df, 'Outer_Ensemble_Evaluation_Predictions'),
                        (ensemble_folds_df, 'Outer_Ensemble_Fold_Metrics'), (plot_oof, 'Outer_Ensemble_UniqueSample_OOF'),
                        (v10_method_fold_metrics, 'Method_Comparison_Outer_Folds'),
                        (v10_method_unique_predictions, 'Method_Comparison_Unique_OOF'),
                        (v10_weight_audit, 'TrainingOnly_Weight_and_Baseline_Audit')]:
        save_csv(frame, os.path.join(ML_DIR, f'Q1_V10_{name}.csv'))
    # Final baseline deployment fits. Their TRAINING metrics are not validation evidence.
    BASELINE_MODELS = {}
    for baseline, second in [('NDWI', 'NIR'), ('MNDWI', 'SWIR1')]:
        score, valid = normalized_difference(X.Green, X[second])
        calibrator = fit_platt(y, expit(4*score))
        pp = apply_platt(calibrator, expit(4*score))
        BASELINE_MODELS[baseline] = {'second': second, 'calibrator': calibrator,
                                    'threshold': choose_threshold(y, pp, THRESHOLD_CRITERION),
                                    'Near_Zero_Denominator_Training_N': int((~valid).sum())}
    display(v10_method_fold_metrics.groupby('Model')[['ROC_AUC', 'Average_Precision', 'Brier', 'MCC']].mean())


_build_outer_ensemble_outputs()


# ==============================================================================
# 10. FINAL FULL-DATA TUNING, SPATIAL OOF CALIBRATION, ENSEMBLE THRESHOLD, AOA
# ==============================================================================
final_models={}
final_calibrators={}
final_params={}
final_oof_probs={}
final_tuning_rows=[]

base_final_splits = buffered_spatial_splits(
    ALL_IDX,y,XY_M,BLOCK_SIZE_M,BUFFER_M,N_OUTER_SPLITS,
    shift=(0.0,0.0),random_state=RANDOM_SEED+777
)
if len(base_final_splits)<3:
    raise RuntimeError('Insufficient final spatial folds.')

if RUN_FINAL_TRAINING:
    for mi,name in enumerate(MODEL_NAMES):
        print('Final tuning:',name)
        def obj(trial):
            return score_params_buffered(name,suggest_params(name,trial),base_final_splits,X)
        st=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED+mi))
        st.optimize(obj,n_trials=FINAL_OPTUNA_TRIALS,show_progress_bar=False)
        params=st.best_params
        final_params[name]=params
        raw_oof,_=spatial_oof_raw(name,params,base_final_splits,X)
        valid=np.isfinite(raw_oof)
        cal=fit_platt(y[valid],raw_oof[valid])
        cal_oof=np.full(len(df),np.nan)
        cal_oof[valid]=apply_platt(cal,raw_oof[valid])
        final_oof_probs[name]=cal_oof
        model=make_model(name,params); model.fit(X,y)
        final_models[name]=model; final_calibrators[name]=cal
        raw_mm=binary_metrics(y[valid],raw_oof[valid],0.5)
        mm=binary_metrics(y[valid],cal_oof[valid],0.5)
        csl,cint=calibrator_parameters(cal)
        final_tuning_rows.append({'Model':name,'Tuning_Score':st.best_value,**mm,
                                  'Raw_ROC_AUC':raw_mm['ROC_AUC'],'Raw_AP':raw_mm['Average_Precision'],
                                  'Raw_Brier':raw_mm['Brier'],'Calibrator_Slope':csl,
                                  'Calibrator_Intercept':cint,
                                  'Eligible_for_Deployment':name in DEPLOYMENT_MODEL_NAMES,
                                  'Best_Params_JSON':json.dumps(params,sort_keys=True)})

    final_tuning_df=pd.DataFrame(final_tuning_rows)
    save_csv(final_tuning_df,os.path.join(ML_DIR,'Q1_V10_Final_Tuning_and_OOF_Calibration.csv'))

    final_stack=np.column_stack([final_oof_probs[m] for m in DEPLOYMENT_MODEL_NAMES])
    valid_ens=np.isfinite(final_stack).all(axis=1)
    final_ens_oof=np.full(len(df),np.nan)
    meta_groups=make_block_groups_xy(XY_M[valid_ens],BLOCK_SIZE_M) if V10_META_BLOCK_BALANCE else None
    FINAL_WEIGHTS, final_weight_meta = convex_weights(y[valid_ens], final_stack[valid_ens], V10_STACK_RIDGE, V10_MIN_META_N, meta_groups)
    final_ens_oof[valid_ens] = combine_probabilities(final_stack[valid_ens], FINAL_WEIGHTS)
    save_csv(pd.DataFrame({'Model': DEPLOYMENT_MODEL_NAMES, 'Weight': FINAL_WEIGHTS}),
             os.path.join(ML_DIR, 'Q1_V10_Final_Ensemble_Weights.csv'))
    if DEPLOYMENT_PREVALENCE is not None:
        final_ens_oof[valid_ens]=prior_adjust_probability(final_ens_oof[valid_ens],SAMPLE_PREVALENCE,DEPLOYMENT_PREVALENCE)
    FINAL_THRESHOLD=choose_threshold(y[valid_ens],final_ens_oof[valid_ens],THRESHOLD_CRITERION)
    uniform_final_oof=prior_adjust_probability(final_stack[valid_ens].mean(axis=1), SAMPLE_PREVALENCE, DEPLOYMENT_PREVALENCE)
    UNIFORM_FINAL_THRESHOLD=choose_threshold(y[valid_ens],uniform_final_oof,THRESHOLD_CRITERION)
    final_ens_metrics=binary_metrics(y[valid_ens],final_ens_oof[valid_ens],FINAL_THRESHOLD)
    save_csv(pd.DataFrame([final_ens_metrics]),os.path.join(ML_DIR,'Q1_V10_Final_Ensemble_Spatial_OOF.csv'))
    print('Final deployment threshold:',FINAL_THRESHOLD)

    # Cross-block feature support: training neighbours from a different spatial block.
    support_groups = make_block_groups_xy(XY_M, BLOCK_SIZE_M)
    aoa_scaler, aoa_nn, AOA_DISTANCE_THRESHOLD, crossblock_dist = fit_crossblock_support(
        X, support_groups, V10_DI_QUANTILE)
    loo_dist = NearestNeighbors(n_neighbors=2).fit(aoa_scaler.transform(X.to_numpy(float))).kneighbors(
        aoa_scaler.transform(X.to_numpy(float)), n_neighbors=2)[0][:,1]
    save_csv(pd.DataFrame([{'Definition': 'equal-feature cross-block nearest-distance diagnostic',
        'Crossblock_Quantile': V10_DI_QUANTILE, 'Crossblock_Threshold': AOA_DISTANCE_THRESHOLD,
        'Ordinary_LOO_Threshold_Diagnostic': float(np.quantile(loo_dist, V10_DI_QUANTILE)),
        'Feature_Count': X.shape[1], 'Threshold_Valid_N': int(np.isfinite(crossblock_dist).sum()),
        'Canonical_Weighted_AOA': False, 'Error_Guarantee': False}]),
        os.path.join(ML_DIR, 'Q1_V10_AOA_Training_Threshold.csv'))
    save_csv(pd.DataFrame({'Sample_Index': np.arange(len(df)), 'Block': support_groups,
                          'Crossblock_Distance': crossblock_dist, 'Ordinary_LOO_Distance': loo_dist}),
        os.path.join(ML_DIR, 'Q1_V10_Crossblock_Support_Training_Distances.csv'))

    model_bundle={
        'version':'HanRiver_Q1_V10_SONGHAN_CONNECTED',
        'input_signature':INPUT_SIGNATURE, 'method_signature':METHOD_SIGNATURE,
        'ensemble_weights':FINAL_WEIGHTS, 'meta_weight_diagnostics':final_weight_meta, 'baseline_models':BASELINE_MODELS,
        'features':PRIMARY_FEATURES,
        'raster_band_order':RASTER_BAND_ORDER,
        'models':final_models,
        'calibrators':final_calibrators,
        'params':final_params,
        'ensemble_threshold':FINAL_THRESHOLD, 'uniform_threshold':UNIFORM_FINAL_THRESHOLD,
        'spatial_range_m':SPATIAL_RANGE_M,
        'block_size_m':BLOCK_SIZE_M,
        'buffer_m':BUFFER_M,
        'aoa_scaler':aoa_scaler,
        'aoa_nn':aoa_nn,
        'aoa_distance_threshold':AOA_DISTANCE_THRESHOLD,
        'sample_prevalence':SAMPLE_PREVALENCE,
        'deployment_prevalence':DEPLOYMENT_PREVALENCE,
        'eligible_models':DEPLOYMENT_MODEL_NAMES,
        'model_stability_qc':model_stability_qc_df.to_dict(orient='records')
    }
    joblib.dump(model_bundle,os.path.join(ML_DIR,'HanRiver_Q1_V10_Final_Ensemble.joblib'))
else:
    model_bundle=joblib.load(os.path.join(ML_DIR,'HanRiver_Q1_V10_Final_Ensemble.joblib'))
    if model_bundle.get('input_signature') != INPUT_SIGNATURE or model_bundle.get('method_signature') != METHOD_SIGNATURE:
        raise ValueError('Stored model input signature differs from current seed/domain/data. Set RUN_FINAL_TRAINING=True.')
    final_models=model_bundle['models']; final_calibrators=model_bundle['calibrators']
    final_params=model_bundle['params']; FINAL_THRESHOLD=model_bundle['ensemble_threshold']
    aoa_scaler=model_bundle['aoa_scaler']; aoa_nn=model_bundle['aoa_nn']
    AOA_DISTANCE_THRESHOLD=model_bundle['aoa_distance_threshold']
    DEPLOYMENT_MODEL_NAMES=model_bundle.get('eligible_models',list(final_models))
FINAL_WEIGHTS=np.asarray(model_bundle['ensemble_weights'], float)
BASELINE_MODELS=model_bundle['baseline_models']
UNIFORM_FINAL_THRESHOLD=float(model_bundle['uniform_threshold'])


# ==============================================================================
# 11. DIAGNOSTICS: RANDOM-vs-SPATIAL, BLOCK SENSITIVITY, FEATURE ABLATION
# ==============================================================================
def evaluate_fixed_models_on_splits(Xdf, splits, feature_label):
    rows=[]
    for name in MODEL_NAMES:
        params=final_params[name]
        for si,sp in enumerate(splits):
            tr,te=sp['train_idx'],sp['test_idx']
            m=make_model(name,params); m.fit(Xdf.iloc[tr],y[tr])
            p=predict_probability(m,Xdf.iloc[te])
            met=binary_metrics(y[te],p,0.5)
            rows.append({'Feature_Set':feature_label,'Model':name,'Split':si+1,**met})
    return pd.DataFrame(rows)

if RUN_BLOCK_SENSITIVITY:
    br=[]
    for mult in BLOCK_MULTIPLIERS:
        bs=SPATIAL_RANGE_M*mult; bf=bs*BUFFER_MULTIPLIER
        ss=buffered_spatial_splits(ALL_IDX,y,XY_M,bs,bf,5,shift=(0,0),random_state=RANDOM_SEED+9)
        if len(ss)<2: continue
        # Evaluate the retained primary algorithms with fixed final parameters.
        for name in MODEL_NAMES:
            vals=[]
            for sp in ss:
                m=make_model(name,final_params[name]); m.fit(X.iloc[sp['train_idx']],y[sp['train_idx']])
                p=predict_probability(m,X.iloc[sp['test_idx']])
                vals.append(binary_metrics(y[sp['test_idx']],p,0.5))
            for metric in ['ROC_AUC','Average_Precision','Brier','MCC']:
                br.append({'Block_Multiplier':mult,'Block_Size_m':bs,'Buffer_m':bf,'Model':name,'Metric':metric,'Mean':np.mean([v[metric] for v in vals]),'SD':np.std([v[metric] for v in vals],ddof=1) if len(vals)>1 else np.nan})
    block_sensitivity_df=pd.DataFrame(br)
    save_csv(block_sensitivity_df,os.path.join(SUPP_DIR,'Q1_V10_Block_Buffer_Sensitivity.csv'))

if RUN_ABLATION:
    ablation_sets={
        'Spectral_only':RAW_SPECTRAL,
        'Spectral_plus_terrain':PRIMARY_FEATURES
    }
    if all(c in df.columns for c in INDEX_AUGMENTED_FEATURES):
        ablation_sets['Spectral_terrain_indices']=INDEX_AUGMENTED_FEATURES
    ar=[]
    # HistGB is used as a fixed benchmark for controlled feature-set sensitivity.
    benchmark='HistGB'
    for label,cols in ablation_sets.items():
        Xa=df[cols].copy()
        # Retune benchmark within the same spatial splits because dimensionality changes.
        def obj_a(trial):
            pars=suggest_params(benchmark,trial)
            scores=[]
            for sp in base_final_splits:
                m=make_model(benchmark,pars); m.fit(Xa.iloc[sp['train_idx']],y[sp['train_idx']])
                pp=predict_probability(m,Xa.iloc[sp['test_idx']])
                scores.append(roc_auc_score(y[sp['test_idx']],pp))
            return float(np.mean(scores))
        st=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
        st.optimize(obj_a,n_trials=max(3,FINAL_OPTUNA_TRIALS//2),show_progress_bar=False)
        for si,sp in enumerate(base_final_splits,1):
            m=make_model(benchmark,st.best_params); m.fit(Xa.iloc[sp['train_idx']],y[sp['train_idx']])
            pp=predict_probability(m,Xa.iloc[sp['test_idx']])
            met=binary_metrics(y[sp['test_idx']],pp,0.5)
            ar.append({'Feature_Set':label,'N_Features':len(cols),'Fold':si,**met})
    ablation_df=pd.DataFrame(ar)
    save_csv(ablation_df,os.path.join(SUPP_DIR,'Q1_V10_Feature_Ablation.csv'))
    display(ablation_df.groupby('Feature_Set')[['ROC_AUC','Average_Precision','Brier','MCC']].agg(['mean','std']))

# Random CV diagnostic with final fixed parameters; not used as the primary performance estimate.
random_cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=RANDOM_SEED)
rand_rows=[]
for name in MODEL_NAMES:
    for fold,(tr,te) in enumerate(random_cv.split(X,y),1):
        m=make_model(name,final_params[name]); m.fit(X.iloc[tr],y[tr])
        pp=predict_probability(m,X.iloc[te])
        met=binary_metrics(y[te],pp,0.5)
        rand_rows.append({'Model':name,'Fold':fold,**met})
random_diag_df=pd.DataFrame(rand_rows)
save_csv(random_diag_df,os.path.join(SUPP_DIR,'Q1_V10_RandomCV_Diagnostic.csv'))

# ==============================================================================
# 12. EXPLAINABILITY — MODEL-SPECIFIC SHAP + ENSEMBLE NORMALIZED IMPORTANCE
# ==============================================================================
if RUN_SHAP:
    shap_rows=[]
    X_shap=X.sample(min(800,len(X)),random_state=RANDOM_SEED)
    for name in DEPLOYMENT_MODEL_NAMES:
        try:
            model=final_models[name]
            raw=shap.TreeExplainer(model).shap_values(X_shap)
            if isinstance(raw,list):
                sv=np.asarray(raw[-1])
            elif np.ndim(raw)==3:
                sv=np.asarray(raw[:,:,1])
            else:
                sv=np.asarray(raw)
            imp=np.abs(sv).mean(axis=0)
            imp=imp/(imp.sum()+1e-12)
            for f,v in zip(PRIMARY_FEATURES,imp):
                shap_rows.append({'Model':name,'Feature':f,'Normalized_MeanAbsSHAP':float(v)})
            plt.figure(figsize=(8,5.5))
            shap.summary_plot(sv,X_shap,show=False,max_display=len(PRIMARY_FEATURES))
            plt.tight_layout()
            plt.savefig(os.path.join(SUPP_DIR,f'Q1_V10_SHAP_{name}.png'))
            plt.show()
        except Exception as e:
            print('SHAP skipped for',name,repr(e))
    if shap_rows:
        shap_df=pd.DataFrame(shap_rows)
        weight_map=dict(zip(DEPLOYMENT_MODEL_NAMES,FINAL_WEIGHTS))
        represented=sum(weight_map[m] for m in shap_df.Model.unique())
        shap_df['Deployment_Weight']=shap_df.Model.map(weight_map)
        shap_df['Weighted_Proxy']=shap_df.Normalized_MeanAbsSHAP*shap_df.Deployment_Weight/max(represented,1e-12)
        ens_imp=shap_df.groupby('Feature',as_index=False).Weighted_Proxy.sum().rename(columns={'Weighted_Proxy':'Normalized_MeanAbsSHAP'}).sort_values('Normalized_MeanAbsSHAP',ascending=False)
        ens_imp['Represented_Deployment_Weight']=represented
        ens_imp['Interpretation']='weighted normalized importance proxy; not exact SHAP of calibrated ensemble or a causal effect'
        save_csv(shap_df,os.path.join(ML_DIR,'Q1_V10_SHAP_By_Model.csv'))
        save_csv(ens_imp,os.path.join(ML_DIR,'Q1_V10_SHAP_Ensemble_Importance.csv'))
        display(ens_imp)

# ==============================================================================
# 13. ANNUAL INFERENCE + SONGHAN FILTER BEFORE ALL DOWNSTREAM ANALYSES
# ==============================================================================
RAW_CACHE_DIR = os.path.join(PROJECT_ROOT,'_computational_cache')
os.makedirs(RAW_CACHE_DIR,exist_ok=True)

def feature_band_indices(src, names):
    return band_indices_v9(src,names)

def entropy_binary(p):
    q=clip_prob(p)
    return -(q*np.log(q)+(1-q)*np.log(1-q))/np.log(2)

def raw_prediction_path(kind,year):
    return os.path.join(RAW_CACHE_DIR,f'{kind}_{int(year)}.tif')

def read_raw_predictions(year):
    out=[]
    for kind in ['Probability','ModelSD','Entropy','DI','AOA']:
        with rasterio.open(raw_prediction_path(kind,year)) as src:
            if src.shape != GRID_SHAPE or src.transform != GRID_TRANSFORM or src.crs != rasterio.crs.CRS.from_string(WORK_CRS):
                raise ValueError('Cached prediction grid differs from current study grid.')
            out.append(src.read(1))
    return out

def export_connected_vector(mask,year):
    feats=[{'geometry':g,'properties':{'Year':int(year),'Connected':1}}
           for g,v in shapes(mask.astype('uint8'),mask=mask,transform=GRID_TRANSFORM,connectivity=4) if int(v)==1]
    if not feats:
        raise ValueError(f'{year}: no connected river water to export.')
    g=gpd.GeoDataFrame.from_features(feats,crs=WORK_CRS)
    path=os.path.join(VECTOR_DIR,f'Water_Ensemble_{year}.shp')
    # MMU already applied to complete connected raster components. No second polygon filter/clipping.
    g.to_file(path,encoding='utf-8')
    g.to_file(os.path.join(VECTOR_DIR,f'Water_Ensemble_{year}.gpkg'),layer='river_water',driver='GPKG')
    check=geometry_to_mask(safe_union(g))
    if not np.array_equal(check,mask):
        raise AssertionError(f'{year}: raster/vector water mismatch.')
    return path

def infer_year(year,raster_path):
    yearly_support=YEAR_VALID_MASKS[int(year)]
    kinds=['Probability','ModelSD','Entropy','DI','AOA', 'Probability_Uniform'] + [f'Probability_{m}' for m in DEPLOYMENT_MODEL_NAMES] + ['Probability_NDWI','Probability_MNDWI']
    arrays={k:np.full(GRID_SHAPE,255 if k=='AOA' else np.nan,
                     dtype='uint8' if k=='AOA' else 'float32') for k in kinds}
    with open_river_predictors(raster_path) as src:
        idx=feature_band_indices(src,PRIMARY_FEATURES)
        for row in range(0,GRID_HEIGHT,INFERENCE_WINDOW_ROWS):
            h=min(INFERENCE_WINDOW_ROWS,GRID_HEIGHT-row)
            a=read_primary_block(src,Window(0,row,GRID_WIDTH,h))
            flat=np.asarray(a,float).reshape(len(idx),-1).T
            valid=yearly_support[row:row+h].ravel() & np.isfinite(flat).all(axis=1)
            if not valid.any(): continue
            xv=pd.DataFrame(flat[valid],columns=PRIMARY_FEATURES)
            P=np.column_stack([apply_platt(final_calibrators[name],predict_probability(final_models[name],xv))
                               for name in DEPLOYMENT_MODEL_NAMES])
            pe=combine_probabilities(P, FINAL_WEIGHTS)
            uniform_pe=P.mean(axis=1)
            # Same order of operations as training threshold selection and point validation.
            if DEPLOYMENT_PREVALENCE is not None:
                pe=prior_adjust_probability(pe,SAMPLE_PREVALENCE,DEPLOYMENT_PREVALENCE)
                sd=np.std(np.column_stack([prior_adjust_probability(P[:,j],SAMPLE_PREVALENCE,
                                 DEPLOYMENT_PREVALENCE) for j in range(P.shape[1])]),axis=1)
            else:
                sd=P.std(axis=1,ddof=0)
            dist,_=aoa_nn.kneighbors(aoa_scaler.transform(xv.to_numpy(float)),n_neighbors=1)
            di=dist[:,0]/max(AOA_DISTANCE_THRESHOLD,1e-12)
            values={'Probability':pe,'ModelSD':sd,'Entropy':entropy_binary(pe),'DI':di,'AOA':di<=1}
            values['Probability_Uniform'] = prior_adjust_probability(uniform_pe, SAMPLE_PREVALENCE, DEPLOYMENT_PREVALENCE)
            for j, name in enumerate(DEPLOYMENT_MODEL_NAMES):
                values[f'Probability_{name}'] = prior_adjust_probability(P[:,j], SAMPLE_PREVALENCE, DEPLOYMENT_PREVALENCE)
            for baseline, bundle in BASELINE_MODELS.items():
                score, score_valid = normalized_difference(xv.Green, xv[bundle['second']])
                values[f'Probability_{baseline}'] = apply_platt(bundle['calibrator'], expit(4*score))
            for k in kinds:
                block=arrays[k][row:row+h].reshape(-1)
                block[valid]=values[k]
    p,sd,entropy,di,aoa=[arrays[k] for k in ['Probability','ModelSD','Entropy','DI','AOA']]
    valid=yearly_support & np.isfinite(p)
    if not np.array_equal(valid,yearly_support):
        raise ValueError(f'{year}: missing predictions on the actual annual valid support.')
    connected,info=connected_water(p>=FINAL_THRESHOLD,valid=valid,require_seed=True)
    # Raw probabilities exist only to recompute topology under alternative thresholds/envelopes.
    for kind in kinds:
        write_grid(raw_prediction_path(kind,year),arrays[kind],255 if kind=='AOA' else np.nan,
                   'uint8' if kind=='AOA' else 'float32')
    encoded=np.where(valid,connected.astype('uint8'),255)
    write_grid(os.path.join(RASTER_DIR,f'WaterMask_Ensemble_{year}.tif'),encoded,255,'uint8')
    public={'Probability_Ensemble':p,'Uncertainty_ModelSD':sd,'Uncertainty_Entropy':entropy,'AOA_DI':di}
    for kind,a in public.items():
        write_grid(os.path.join(RASTER_DIR,f'{kind}_{year}.tif'),np.where(connected,a,np.nan),np.nan,'float32')
    write_grid(os.path.join(RASTER_DIR,f'AOA_Within_{year}.tif'),np.where(connected,aoa,255),255,'uint8')
    shp=export_connected_vector(connected,year)
    return {'Year':int(year),'Status':'generated','Probability':os.path.join(RASTER_DIR,f'Probability_Ensemble_{year}.tif'),
            'Water_SHP':shp,'Valid_Pixels':int(valid.sum()),'Connected_Pixels':int(connected.sum()),
            'Common_Support_Pixels':int(COMMON_VALID_MASK.sum()),
            'Common_Valid_Fraction':common_fraction,'Common_Seed_Valid_Fraction':COMMON_SEED_VALID_FRACTION,
            'Input_Support_QC_Status':ANNUAL_SUPPORT_ROW[int(year)]['Annual_Input_QC_Status'],
            'Annual_Valid_Fraction':ANNUAL_SUPPORT_ROW[int(year)]['Valid_Domain_Fraction'],
            'Annual_Seed_Valid_Fraction':ANNUAL_SUPPORT_ROW[int(year)]['Valid_Seed_Fraction'],
            'Annual_Support_Pixels':int(valid.sum()), 'River_Seed_Source':'SONGHAN.shp',
            'AOA_Coverage':float((aoa[connected]==1).mean()),
            'DI_Support_Coverage_All_Valid':float((aoa[valid]==1).mean()),
            'DI_Definition':'standardized cross-block feature-distance diagnostic',
            'Mean_Model_SD':float(sd[connected].mean()),'Mean_Entropy':float(entropy[connected].mean()),
            'Threshold':float(FINAL_THRESHOLD),'Raw_Area_ha':info['Raw_Water_Pixels']*PIXEL_AREA_M2/10000,
            'Connected_Area_ha':info['Connected_Water_Pixels']*PIXEL_AREA_M2/10000,
            'Excluded_Detached_Area_ha':info['Excluded_Water_Pixels']*PIXEL_AREA_M2/10000,**info}

annual_inference_rows=[]
if not RUN_ANNUAL_INFERENCE:
    raise ValueError('V10 requires annual inference to regenerate topology from the current SONGHAN and models.')
for yy in EXPECTED_YEARS:
    try:
        row=infer_year(yy,annual_raster_path(yy))
        annual_inference_rows.append(row)
        print(yy,'connected:',f'{row["Connected_Area_ha"]:.2f} ha','excluded:',f'{row["Excluded_Detached_Area_ha"]:.2f} ha')
    except Exception as exc:
        annual_inference_rows.append({'Year':yy,'Status':'ERROR','Error':repr(exc)})
        save_csv(pd.DataFrame(annual_inference_rows),os.path.join(RASTER_DIR,'Q1_V10_Annual_Inference_QC.csv'))
        raise RuntimeError(f'{yy}: stopped; missing/failed years cannot be treated as zero water.') from exc
annual_inference_qc=pd.DataFrame(annual_inference_rows)
save_csv(annual_inference_qc,os.path.join(RASTER_DIR,'Q1_V10_Annual_Inference_QC.csv'))
save_csv(annual_inference_qc[['Year','Raw_Area_ha','Connected_Area_ha','Excluded_Detached_Area_ha',
                            'Raw_Components','Seeded_Components','Seed_Water_Pixels','Connectivity','MMU_pixels']],
         os.path.join(TABLE_DIR,'Q1_V10_SONGHAN_Connectivity_Audit.csv'))
display(annual_inference_qc)

# ==============================================================================
# 14. OPTIONAL YEAR HOLDOUT: RETUNE AND CALIBRATE INSIDE TRAINING YEARS ONLY
# ==============================================================================
year_col=next((c for c in ['Year','year','YEAR'] if c in df.columns),None)
temporal_rows=[]
if year_col is not None:
    tv=pd.to_numeric(df[year_col],errors='coerce').to_numpy(float)
    for yy in sorted(np.unique(tv[np.isfinite(tv)]).astype(int)):
        te=np.flatnonzero(tv==yy); tr=np.flatnonzero(np.isfinite(tv)&(tv!=yy))
        if len(te)<20 or len(np.unique(y[te]))<2 or len(np.unique(y[tr]))<2: continue
        try:
            preds=[]; training_oof=[]
            # Fixed candidate set: deployment gating used held-out outer folds and must not select here.
            for mi,name in enumerate(MODEL_NAMES):
                params,splits,score,meta=tune_model_buffered(name,tr,NESTED_OPTUNA_TRIALS,RANDOM_SEED+yy)
                raw_oof,_=spatial_oof_raw(name,params,splits,X)
                ok=np.zeros(len(df),bool); ok[tr]=True; ok &= np.isfinite(raw_oof)
                if ok.sum()<20 or len(np.unique(y[ok]))<2: raise ValueError('Insufficient training-only OOF calibration.')
                cal=fit_platt(y[ok],raw_oof[ok])
                calibrated=np.full(len(df),np.nan); calibrated[ok]=apply_platt(cal,raw_oof[ok])
                training_oof.append(calibrated)
                model=make_model(name,params); model.fit(X.iloc[tr],y[tr])
                preds.append(apply_platt(cal,predict_probability(model,X.iloc[te])))
            stack=np.column_stack(training_oof); ok=np.isfinite(stack).all(axis=1)
            meta_groups=make_block_groups_xy(XY_M[ok],BLOCK_SIZE_M) if V10_META_BLOCK_BALANCE else None; tw,_=convex_weights(y[ok], stack[ok], V10_STACK_RIDGE, V10_MIN_META_N,meta_groups); pt=combine_probabilities(stack[ok],tw); pe=combine_probabilities(np.column_stack(preds),tw)
            if DEPLOYMENT_PREVALENCE is not None:
                prev=float(y[tr].mean())
                pt=prior_adjust_probability(pt,prev,DEPLOYMENT_PREVALENCE)
                pe=prior_adjust_probability(pe,prev,DEPLOYMENT_PREVALENCE)
            threshold=choose_threshold(y[ok],pt,THRESHOLD_CRITERION)
            temporal_rows.append({'Holdout_Year':int(yy),'N_Test':len(te),'N_Train':len(tr),
                'Status':'ok','Validation_Target':'classifier in fixed independent river study domain',
                'Models':'|'.join(MODEL_NAMES),'Training_Only_Threshold':float(threshold),
                'Design':'Leave-one-year-out; not forecasting future years',**binary_metrics(y[te],pe,threshold)})
        except Exception as exc:
            temporal_rows.append({'Holdout_Year':int(yy),'Status':'ERROR','Reason':repr(exc)})
temporal_validation_df=pd.DataFrame(temporal_rows) if temporal_rows else pd.DataFrame([{
    'Status':'NOT_RUN','Reason':'Need training samples labelled by year, both classes and enough training-only spatial folds.'}])
save_csv(temporal_validation_df,os.path.join(SUPP_DIR,'Q1_V10_Temporal_Holdout_Validation.csv'))
display(temporal_validation_df)

# ==============================================================================
# 15. READ ANNUAL WATER POLYGONS + MULTI-YEAR OCCUPANCY (NO TRANSECTS)
# ==============================================================================
def parse_year_from_filename(path):
    m=re.search(r'_(19|20)\d{2}\.shp$',os.path.basename(path),flags=re.I)
    return int(m.group(0)[1:-4]) if m else None

def list_water_files():
    unique={}
    for p in sorted(glob.glob(os.path.join(VECTOR_DIR,'Water_Ensemble_*.shp'))):
        yy=parse_year_from_filename(p)
        if yy is not None:
            unique[yy]=p
    return sorted(unique.items())

def make_centerline(corridor_geom):
    lines=[]
    for poly in sorted(extract_polygons(corridor_geom.buffer(0)),key=lambda g:g.area,reverse=True):
        try:
            try:
                c=pygeoops.centerline(
                    poly,densify_distance=CENTERLINE_DENSIFY_M,
                    min_branch_length=CENTERLINE_MIN_BRANCH_M,
                    simplifytolerance=CENTERLINE_SIMPLIFY_M,extend=False
                )
            except TypeError:
                c=pygeoops.centerline(
                    poly,densify_distance=CENTERLINE_DENSIFY_M,
                    min_branch_length=CENTERLINE_MIN_BRANCH_M
                )
            lines.extend([l for l in extract_lines(c) if l.length>0])
        except Exception as e:
            print('Centerline warning:',repr(e))
    if not lines:
        return None
    return max(lines,key=lambda g:g.length)

def occupancy_arrays(annual_water):
    freq=np.zeros(GRID_SHAPE,'uint16')
    obs=np.zeros(GRID_SHAPE,'uint16')
    for yy,geom in annual_water.items():
        a=geometry_to_mask(geom); valid=YEAR_VALID_MASKS[int(yy)]
        if np.any(a & ~valid): raise AssertionError(f'{yy}: annual water outside observed support.')
        with rasterio.open(os.path.join(RASTER_DIR,f'WaterMask_Ensemble_{int(yy)}.tif')) as src:
            if not np.array_equal(src.read(1)==1,a): raise AssertionError('Annual polygon differs from connected raster.')
        freq+=a.astype('uint16'); obs+=valid.astype('uint16')
    if not np.array_equal(obs,VALID_OBSERVATION_COUNT):
        raise AssertionError('Occupancy requires every analysed year, including valid dry cells.')
    frac=np.full(GRID_SHAPE,np.nan,'float32')
    np.divide(freq,obs,out=frac,where=obs>0)
    return freq,obs,frac

def occupancy_geometry(annual_water,threshold_fraction,res_m):
    if not np.isclose(res_m,PIXEL_SIZE_M):
        raise ValueError('Persistence resolution must equal the canonical pixel size.')
    freq,obs,frac=occupancy_arrays(annual_water)
    eligible=DOMAIN_MASK & (obs>=MIN_OCCUPANCY_VALID_YEARS)
    stable,_=connected_water(frac>=threshold_fraction,valid=eligible,min_pixels=0)
    return mask_geometry(stable),freq,GRID_TRANSFORM

def songhan_reference_centerline(seed_geom):
    """Reference geometry can only come from SONGHAN; never from annual water."""
    lines=extract_lines(seed_geom)
    if lines:
        merged=unary_union(lines)
        if merged.geom_type=='MultiLineString': merged=linemerge(merged)
        candidates=extract_lines(merged)
        ref=max(candidates,key=lambda z:z.length) if candidates else None
        mode='longest_merged_line_from_SONGHAN'
    else:
        ref=make_centerline(seed_geom)
        mode='centerline_from_SONGHAN_polygon'
    if ref is None or ref.is_empty:
        raise ValueError('Cannot derive a reference centerline from SONGHAN.shp. Supply a valid river line/polygon.')
    return ref,mode

if RUN_PLANFORM_ANALYSIS:
    file_years=list_water_files()
    if len(file_years)<MIN_VALID_YEARS_TREND:
        raise RuntimeError(f'Only {len(file_years)} annual water shapefiles found in {VECTOR_DIR}.')

    file_years=[(yy,path) for yy,path in file_years if yy in ANALYSIS_YEARS]
    if [int(yy) for yy,_ in file_years] != ANALYSIS_YEARS:
        raise RuntimeError('Annual polygons must cover every year in the resolved raster inventory.')

    annual_water={}
    annual_rows=[]
    for year,path in file_years:
        g=gpd.read_file(path)
        if g.empty or g.crs is None:
            continue
        g=g.to_crs(WORK_CRS)
        g=g[g.geometry.notna() & ~g.geometry.is_empty].copy()
        geom=safe_union(g)
        a=geometry_to_mask(geom)
        check,info=connected_water(a,valid=YEAR_VALID_MASKS[int(year)],require_seed=True)
        if not np.array_equal(a,check): raise AssertionError(f'{year}: invalid/detached water in annual vector.')
        if geom.is_empty:
            continue
        annual_water[int(year)]=geom
        ps=extract_polygons(geom)
        total_area=geom.area
        largest=max([p.area for p in ps],default=0.0)
        annual_rows.append({
            'Year':int(year),
            'Water_Area_ha':total_area/10000,
            'Water_Perimeter_km':geom.length/1000,
            'N_Polygon_Components':len(ps),
            'Largest_Component_ha':largest/10000,
            'Largest_Component_Fraction':largest/total_area if total_area>0 else np.nan,
            'Fragmentation_Index':1-(largest/total_area) if total_area>0 else np.nan,
            'Planform_Compactness':compactness(total_area,geom.length),
            'Acquisition_Era':acquisition_era(int(year)),
            'Period':period_bin(int(year)),
            'Source_SHP':path, 'River_Seed_Source':'SONGHAN.shp',
            'Annual_Valid_Fraction':ANNUAL_SUPPORT_ROW[int(year)]['Valid_Domain_Fraction'],
            'Annual_Seed_Valid_Fraction':ANNUAL_SUPPORT_ROW[int(year)]['Valid_Seed_Fraction']
        })

    annual_geometry_df=pd.DataFrame(annual_rows).sort_values('Year').reset_index(drop=True)
    save_csv(annual_geometry_df,os.path.join(PLANFORM_DIR,'Q1_V10_Annual_Water_Geometry.csv'))
    YEARS=np.array(sorted(annual_water),dtype=int)
    EARLIEST_YEAR,LATEST_YEAR=int(YEARS.min()),int(YEARS.max())

    stable_corridor,freq_arr,freq_transform=occupancy_geometry(
        annual_water,OCCUPANCY_STABLE_THRESHOLD,PERSISTENCE_RES_M
    )
    reference_centerline,reference_centerline_mode=songhan_reference_centerline(RIVER_SEED_GEOM)
    gpd.GeoDataFrame({
        'Feature':['SONGHAN_reference_centerline'],
        'Source':['SONGHAN.shp'], 'Derivation':[reference_centerline_mode],
        'Length_km':[reference_centerline.length/1000]
    },geometry=[reference_centerline],crs=WORK_CRS).to_file(
        os.path.join(PLANFORM_DIR,'Q1_V10_Reference_Centerline.gpkg'),
        layer='centerline',driver='GPKG')
    PROVENANCE['Reference_centerline_derivation']=reference_centerline_mode
    PROVENANCE['Reference_centerline_length_m']=float(reference_centerline.length)
    Path(os.path.join(PROJECT_ROOT,'Q1_V10_Method_Provenance.json')).write_text(
        json.dumps(PROVENANCE,indent=2),encoding='utf-8')

    # Occupancy count and fraction rasters.
    occ_profile={
        'driver':'GTiff','height':freq_arr.shape[0],'width':freq_arr.shape[1],
        'count':1,'dtype':'uint16','crs':WORK_CRS,'transform':freq_transform,
        'nodata':65535,'compress':'lzw'
    }
    with rasterio.open(os.path.join(PLANFORM_DIR,'Q1_V10_Water_Occupancy_Count.tif'),'w',**occ_profile) as dst:
        dst.write(np.where(VALID_OBSERVATION_COUNT>0,freq_arr,65535).astype('uint16'),1)

    frac=np.full(GRID_SHAPE,np.nan,'float32')
    np.divide(freq_arr,VALID_OBSERVATION_COUNT,out=frac,where=VALID_OBSERVATION_COUNT>0)
    frac_profile=occ_profile.copy(); frac_profile.update(dtype='float32',nodata=np.nan)
    with rasterio.open(os.path.join(PLANFORM_DIR,'Q1_V10_Water_Occupancy_Fraction.tif'),'w',**frac_profile) as dst:
        dst.write(frac,1)

    print('Planform years:',YEARS.tolist())
    print('Annual geometries:',len(annual_geometry_df))

# ==============================================================================
# 16. ANNUAL CENTERLINE LENGTH + SINUOSITY (NO CROSS-SECTIONS)
# ==============================================================================
def longest_centerline_of_geom(geom):
    # Match candidates to the actual SONGHAN reference; a longer remote branch cannot win.
    corridor=reference_centerline.buffer(CENTERLINE_MATCH_DISTANCE_M)
    candidates=[]
    for poly in extract_polygons(geom.buffer(0)):
        try:
            try:
                c=pygeoops.centerline(poly,densify_distance=CENTERLINE_DENSIFY_M,
                    min_branch_length=CENTERLINE_MIN_BRANCH_M,extend=False)
            except TypeError:
                c=pygeoops.centerline(poly,densify_distance=CENTERLINE_DENSIFY_M,
                    min_branch_length=CENTERLINE_MIN_BRANCH_M)
            for line in extract_lines(c):
                candidates.extend(z for z in extract_lines(line.intersection(corridor)) if z.length>500)
        except Exception as exc:
            warnings.warn(f'Annual centerline extraction: {exc}',RuntimeWarning)
    if not candidates: return None
    merged=unary_union(candidates)
    if merged.geom_type=='MultiLineString': merged=linemerge(merged)
    def score(line):
        stations=[reference_centerline.project(Point(xy)) for xy in line.coords]
        return (max(stations)-min(stations),line.length)
    return max(extract_lines(merged),key=score)

annual_centerline_rows=[]
annual_centerlines={}
for yy in YEARS:
    geom=annual_water[int(yy)]
    # Annual water area is unchanged; only the centerline is matched to SONGHAN.
    cc=longest_centerline_of_geom(geom)
    if cc is None:
        annual_centerline_rows.append({
            'Year':int(yy),'Reference_Source':'SONGHAN.shp','Centerline_Status':'NOT_EXTRACTED',
            'Annual_Centerline_km':np.nan,
            'Endpoint_Distance_km':np.nan,'Sinuosity':np.nan
        })
    else:
        annual_centerlines[int(yy)]=cc
        straight=Point(cc.coords[0]).distance(Point(cc.coords[-1]))
        annual_centerline_rows.append({
            'Year':int(yy),'Reference_Source':'SONGHAN.shp','Centerline_Status':'OBSERVED_MATCHED_SEGMENT',
            'Reference_Span_Fraction':abs(reference_centerline.project(Point(cc.coords[-1]))-
                reference_centerline.project(Point(cc.coords[0])))/reference_centerline.length,
            'Annual_Centerline_km':cc.length/1000,
            'Endpoint_Distance_km':straight/1000,
            'Sinuosity':cc.length/straight if straight>0 else np.nan
        })

if annual_centerlines:
    gpd.GeoDataFrame([{'Year':yy,'Source':'annual water matched to SONGHAN','geometry':geom}
                     for yy,geom in annual_centerlines.items()],geometry='geometry',crs=WORK_CRS).to_file(
        os.path.join(PLANFORM_DIR,'Q1_V10_Annual_Centerlines.gpkg'),layer='centerlines',driver='GPKG')
annual_centerline_df=pd.DataFrame(annual_centerline_rows)
save_csv(annual_centerline_df,os.path.join(PLANFORM_DIR,'Q1_V10_Annual_Centerline_Sinuosity.csv'))
annual_state_df=annual_geometry_df.merge(annual_centerline_df,on='Year',how='left')
if 'annual_inference_qc' in globals() and not annual_inference_qc.empty:
    keep=[c for c in ['Year','AOA_Coverage','Mean_Model_SD','Mean_Entropy','Valid_Pixels','Status'] if c in annual_inference_qc.columns]
    annual_state_df=annual_state_df.merge(annual_inference_qc[keep],on='Year',how='left')
save_csv(annual_state_df,os.path.join(PLANFORM_DIR,'Q1_V10_Annual_Planform_State.csv'))
display(annual_state_df.head())

# ==============================================================================
# 17. RIVER-CONNECTED WATER GAIN / LOSS / TURNOVER + CHANGE-PATCH GEOMETRY
#    V7: detached water-change patches are excluded by topology, NOT by buffer.
# ==============================================================================
def _legacy_change_filter_unused(*args):
    raise RuntimeError("Use annual SONGHAN topology before overlay; persistent-touch filtering was removed.")


def pair_valid_mask(from_year,to_year):
    return YEAR_VALID_MASKS[int(from_year)] & YEAR_VALID_MASKS[int(to_year)] & DOMAIN_MASK

def pair_water_masks(prev,curr,from_year,to_year):
    valid=pair_valid_mask(from_year,to_year)
    if not valid.any():
        raise ValueError(f'{from_year}-{to_year}: no comparable observed pixels; cannot report zero change.')
    # Topology was enforced separately in each original year. Do not re-seed after clipping.
    return geometry_to_mask(prev)&valid,geometry_to_mask(curr)&valid,valid

def geom_pair_metrics(prev,curr,from_year,to_year):
    a,b,valid=pair_water_masks(prev,curr,from_year,to_year)
    stable=mask_geometry(a&b); loss=mask_geometry(a&~b); gain=mask_geometry(b&~a)
    ph,ch=a.sum()*PIXEL_AREA_M2/10000,b.sum()*PIXEL_AREA_M2/10000
    sh,lh,gh=stable.area/10000,loss.area/10000,gain.area/10000
    tol=max(1e-7,(ph+ch)*1e-9); residual=(ch-ph)-(gh-lh)
    if abs(ph-sh-lh)>tol or abs(ch-sh-gh)>tol or abs(residual)>tol:
        raise AssertionError('Pairwise observed water gain/loss mass balance failed.')
    return {'Persistent_ha':sh,'Loss_ha':lh,'Gain_ha':gh,'Turnover_ha':lh+gh,
        'Stable_geom':stable,'Loss_geom':loss,'Gain_geom':gain,
        'Raw_Loss_ha':lh,'Raw_Gain_ha':gh,'Raw_Turnover_ha':lh+gh,
        'Excluded_Detached_Loss_ha':0.,'Excluded_Detached_Gain_ha':0.,
        'Start_Comparable_Water_ha':float(ph),'End_Comparable_Water_ha':float(ch),
        'Start_Full_Observed_Water_ha':prev.area/10000,'End_Full_Observed_Water_ha':curr.area/10000,
        'Start_Uncompared_Water_ha':max(0.,prev.area/10000-ph),
        'End_Uncompared_Water_ha':max(0.,curr.area/10000-ch),
        'Pair_Valid_Pixels':int(valid.sum()),'Pair_Valid_Fraction':float(valid.sum()/domain_pixels),
        'Comparison_Support':'pairwise_observed_endpoint_support',
        'Connectivity_Filter':'annual_SONGHAN_seeded_components_before_overlay',
        'Mass_Balance_Residual_ha':float(residual)}

def pair_support_fields(rr):
    return {k:rr[k] for k in ['Start_Comparable_Water_ha','End_Comparable_Water_ha',
        'Start_Full_Observed_Water_ha','End_Full_Observed_Water_ha','Start_Uncompared_Water_ha',
        'End_Uncompared_Water_ha','Pair_Valid_Pixels','Pair_Valid_Fraction','Comparison_Support']}

def patch_records(geom, change_type, from_year, to_year, min_area_m2=MIN_CHANGE_PATCH_M2):
    rows=[]
    for i,p in enumerate(extract_polygons(geom)):
        if p.area < min_area_m2:
            continue
        rows.append({
            'Patch_ID':f'{from_year}_{to_year}_{change_type}_{i+1:04d}',
            'From_Year':int(from_year),'To_Year':int(to_year),
            'Interval_Years':int(to_year)-int(from_year),
            'Mid_Year':(int(from_year)+int(to_year))/2,
            'Period':period_bin(int(to_year)),
            'Acquisition_Era':acquisition_era(int(to_year)),
            'Change_Type':change_type,
            'Area_ha':p.area/10000,
            'Perimeter_m':p.length,
            'Compactness':compactness(p.area,p.length),
            'Equivalent_Radius_m':math.sqrt(p.area/np.pi),
            'geometry':p
        })
    return rows

change_rows=[]
patch_rows=[]
for yp,yc in zip(YEARS[:-1],YEARS[1:]):
    rr=geom_pair_metrics(annual_water[int(yp)],annual_water[int(yc)],yp,yc)
    change_rows.append({
        'From_Year':int(yp),'To_Year':int(yc),
        'Interval_Years':int(yc)-int(yp),
        'Comparison_Type':'annual_1_year' if int(yc)-int(yp)==1 else 'multi_year_gap',
        'Endpoint_Gain_Rate_ha_per_year':rr['Gain_ha']/(int(yc)-int(yp)),
        'Endpoint_Loss_Rate_ha_per_year':rr['Loss_ha']/(int(yc)-int(yp)),
        'Persistent_ha':rr['Persistent_ha'],'Loss_ha':rr['Loss_ha'],
        'Gain_ha':rr['Gain_ha'],'Turnover_ha':rr['Turnover_ha'],
        'Net_Area_Change_ha':rr['Gain_ha']-rr['Loss_ha'],
        'Turnover_to_Net_Ratio':rr['Turnover_ha']/(abs(rr['Gain_ha']-rr['Loss_ha'])+1e-9),
        'Raw_Gain_ha':rr['Raw_Gain_ha'],'Raw_Loss_ha':rr['Raw_Loss_ha'],
        'Excluded_Detached_Gain_ha':rr['Excluded_Detached_Gain_ha'],
        'Excluded_Detached_Loss_ha':rr['Excluded_Detached_Loss_ha'],
        'Connectivity_Filter':rr['Connectivity_Filter'],
        'Mass_Balance_Residual_ha':rr['Mass_Balance_Residual_ha'], **pair_support_fields(rr),
        'Period':period_bin(int(yc)), 'Acquisition_Era':acquisition_era(int(yc))
    })
    patch_rows.extend(patch_records(rr['Gain_geom'],'Water_Gain',yp,yc))
    patch_rows.extend(patch_records(rr['Loss_geom'],'Water_Loss',yp,yc))

turnover_df=pd.DataFrame(change_rows)
save_csv(turnover_df,os.path.join(PLANFORM_DIR,'Q1_V10_Observed_Interval_Gross_Gain_Loss_Turnover.csv'))

if patch_rows:
    change_patches_gdf=gpd.GeoDataFrame(patch_rows,geometry='geometry',crs=WORK_CRS)
    change_patches_df=pd.DataFrame(change_patches_gdf.drop(columns='geometry'))
    save_csv(change_patches_df,os.path.join(PLANFORM_DIR,'Q1_V10_Change_Patches.csv'))
    change_patches_gdf.to_file(
        os.path.join(PLANFORM_DIR,'Q1_V10_Change_Patches.gpkg'),
        layer='change_patches',driver='GPKG'
    )
else:
    change_patches_gdf=gpd.GeoDataFrame(columns=['geometry'],geometry='geometry',crs=WORK_CRS)
    change_patches_df=pd.DataFrame()

first_geom=annual_water[int(YEARS[0])]
last_geom=annual_water[int(YEARS[-1])]
endm=geom_pair_metrics(first_geom,last_geom,YEARS[0],YEARS[-1])
end_change_gdf=gpd.GeoDataFrame([
    {'Class':'Persistent_Water','Area_ha':endm['Persistent_ha'],'geometry':endm['Stable_geom']},
    {'Class':'Water_Loss','Area_ha':endm['Loss_ha'],'geometry':endm['Loss_geom']},
    {'Class':'Water_Gain','Area_ha':endm['Gain_ha'],'geometry':endm['Gain_geom']}
],crs=WORK_CRS)
end_change_gdf=end_change_gdf[~end_change_gdf.geometry.is_empty].copy()
end_change_gdf.to_file(
    os.path.join(PLANFORM_DIR,'Q1_V10_EndPeriod_Gain_Loss_RiverConnected.gpkg'),
    layer='gain_loss',driver='GPKG'
)

# Compatibility overlay audit: Raw_* columns here are AFTER annual connectivity.
# Actual excluded raw water is reported in Q1_V10_SONGHAN_Connectivity_Audit.csv.
connected_change_audit=pd.DataFrame([{
    'From_Year':int(YEARS[0]),'To_Year':int(YEARS[-1]),
    'Raw_Gain_ha':endm['Raw_Gain_ha'],'Connected_Gain_ha':endm['Gain_ha'],
    'Excluded_Detached_Gain_ha':endm['Excluded_Detached_Gain_ha'],
    'Raw_Loss_ha':endm['Raw_Loss_ha'],'Connected_Loss_ha':endm['Loss_ha'],
    'Excluded_Detached_Loss_ha':endm['Excluded_Detached_Loss_ha'],
    'Connectivity_Filter':endm['Connectivity_Filter'],
    'Uses_Spatial_Buffer':False, **pair_support_fields(endm)
}])
save_csv(connected_change_audit,os.path.join(PLANFORM_DIR,'Q1_V10_RiverConnected_Change_Filter_Audit.csv'))
display(connected_change_audit)

persistent_all=first_geom
for yy in YEARS[1:]:
    persistent_all=persistent_all.intersection(annual_water[int(yy)]).buffer(0)
ever_water=unary_union(list(annual_water.values())).buffer(0)
persistence_summary=pd.DataFrame([
    {'Metric':'Earliest_water_area_ha','Value':first_geom.area/10000},
    {'Metric':'Latest_water_area_ha','Value':last_geom.area/10000},
    {'Metric':'Full_observed_area_difference_ha','Value':(last_geom.area-first_geom.area)/10000},
    {'Metric':'Pairwise_observed_net_change_ha','Value':endm['Gain_ha']-endm['Loss_ha']},
    {'Metric':'Endpoint_Persistent_Water_ha','Value':endm['Persistent_ha']},
    {'Metric':'Endpoint_Pair_Valid_Fraction','Value':endm['Pair_Valid_Fraction']},
    {'Metric':'EndPeriod_Connected_Gain_ha','Value':endm['Gain_ha']},
    {'Metric':'EndPeriod_Connected_Loss_ha','Value':endm['Loss_ha']},
    {'Metric':'EndPeriod_Connected_Turnover_ha','Value':endm['Turnover_ha']},
    {'Metric':'EndPeriod_Raw_Gain_ha','Value':endm['Raw_Gain_ha']},
    {'Metric':'EndPeriod_Raw_Loss_ha','Value':endm['Raw_Loss_ha']},
    {'Metric':'Persistent_AllYears_ha','Value':persistent_all.area/10000},
    {'Metric':'EverWater_ha','Value':ever_water.area/10000}
])
save_csv(persistence_summary,os.path.join(PLANFORM_DIR,'Q1_V10_Persistence_Summary.csv'))

# MMU for patch morphology is a reporting subset, never a second filter of total gain/loss.
patch_audit=[]
for _,r in turnover_df.iterrows():
    sub=change_patches_df
    if not sub.empty:
        sub=sub[(sub.From_Year==r.From_Year)&(sub.To_Year==r.To_Year)]
    for typ,total in [('Water_Gain',r.Gain_ha),('Water_Loss',r.Loss_ha)]:
        mapped=float(sub.loc[sub.Change_Type==typ,'Area_ha'].sum()) if not sub.empty else 0.
        patch_audit.append({'From_Year':r.From_Year,'To_Year':r.To_Year,'Change_Type':typ,
                            'Total_Change_ha':total,'Morphology_Patch_Subset_ha':mapped,
                            'Below_Patch_MMU_ha':max(0.,total-mapped)})
save_csv(pd.DataFrame(patch_audit),os.path.join(TABLE_DIR,'Q1_V10_Patch_Morphology_MMU_Audit.csv'))
# A three-year endpoint comparison cannot stand in for a missing one-year change.
observed_interval_turnover_df=turnover_df.copy()
annual_only_turnover_df=turnover_df[turnover_df.Interval_Years==1].copy()
gap_interval_turnover_df=turnover_df[turnover_df.Interval_Years>1].copy()
save_csv(observed_interval_turnover_df,os.path.join(TABLE_DIR,'Q1_V10_Observed_Interval_GainLossTurnover.csv'))
save_csv(annual_only_turnover_df,os.path.join(TABLE_DIR,'Q1_V10_Annual_Only_GainLossTurnover.csv'))
save_csv(gap_interval_turnover_df,os.path.join(TABLE_DIR,'Q1_V10_MultiYear_Gap_GainLossTurnover.csv'))
save_csv(turnover_df[['From_Year','To_Year','Interval_Years','Comparison_Type']],
         os.path.join(TABLE_DIR,'Q1_V10_Observed_Interval_Audit.csv'))
annual_change_patches_df=change_patches_df[change_patches_df.Interval_Years==1].copy() if not change_patches_df.empty else pd.DataFrame()
save_csv(annual_change_patches_df,os.path.join(TABLE_DIR,'Q1_V10_Annual_Only_Change_Patches.csv'))


# ==============================================================================
# 18. GLOBAL TREND TESTS + CHANGE POINTS FOR ANNUAL PLANFORM VARIABLES
# ==============================================================================
def mk_sen_series(years,values):
    years=np.asarray(years,float); values=np.asarray(values,float)
    ok=np.isfinite(years)&np.isfinite(values); years,values=years[ok],values[ok]
    order=np.argsort(years); years,values=years[order],values[order]
    complete=bool(len(years)>1 and np.all(np.diff(years)==1))
    out={'n':len(values),'trend':None,'p_value':np.nan,'tau':np.nan,'z':np.nan,
         'sen_slope':np.nan,'sen_low':np.nan,'sen_high':np.nan,'mk_method':None,
         'Complete_Annual_Series':complete,'Missing_Within_Series':int(years[-1]-years[0]+1-len(years)) if len(years) else 0}
    if len(values)<MIN_VALID_YEARS_TREND: return out
    if complete:
        try:
            res=mk.hamed_rao_modification_test(values)
            out['mk_method']='Hamed-Rao modified MK'
            out.update(trend=getattr(res,'trend',None),p_value=float(res.p),tau=float(res.Tau),z=float(res.z))
        except Exception:
            out['mk_method']='Hamed-Rao failed; no uncorrected fallback'
    else:
        out['mk_method']='NOT_TESTED: calendar gaps; Sen slope descriptive on observed years'
    try:
        sl=theilslopes(values,years,alpha=.95)
        out.update(sen_slope=float(sl.slope),sen_low=float(sl.low_slope),sen_high=float(sl.high_slope))
    except Exception: pass
    return out

def pettitt_test(values, years):
    x=np.asarray(values,float); yr=np.asarray(years,int)
    m=np.isfinite(x); x,yr=x[m],yr[m]
    n=len(x)
    if n<6:
        return {'n':n,'K':np.nan,'p_value':np.nan,'cp_year':np.nan,'cp_between':None}
    ranks=pd.Series(x).rank(method='average').to_numpy()
    U=np.array([2*ranks[:k].sum()-k*(n+1) for k in range(1,n)])
    idx=int(np.argmax(np.abs(U))); K=float(abs(U[idx])); k=idx+1
    p=float(min(1.0,2*np.exp((-6*K**2)/(n**3+n**2))))
    return {
        'n':n,'K':K,'p_value':p,'cp_year':int(yr[k]),
        'cp_between':f'{int(yr[k-1])}-{int(yr[k])}'
    }

def fdr_column(pvals, alpha=FDR_ALPHA):
    p=np.asarray(pvals,float); q=np.full(len(p),np.nan)
    m=np.isfinite(p)
    if m.any(): q[m]=multipletests(p[m],alpha=alpha,method='fdr_bh')[1]
    return q

TREND_VARIABLES={
    'Water_Area_ha':'Water area (ha)',
    'Water_Perimeter_km':'Water perimeter (km)',
    'N_Polygon_Components':'Polygon components',
    'Largest_Component_Fraction':'Largest-component fraction',
    'Fragmentation_Index':'Fragmentation index',
    'Annual_Centerline_km':'Centerline length (km)',
    'Sinuosity':'Sinuosity'
}
for c in ['AOA_Coverage','Mean_Model_SD','Mean_Entropy']:
    if c in annual_state_df.columns:
        TREND_VARIABLES[c]=c.replace('_',' ')

trend_rows=[]; cp_rows=[]; pelt_rows=[]
for col,label in TREND_VARIABLES.items():
    if col not in annual_state_df.columns:
        continue
    sub=annual_state_df[['Year',col]].dropna()
    tr=mk_sen_series(sub.Year,sub[col])
    trend_rows.append({'Variable':col,'Label':label,**tr})
    cp=pettitt_test(sub[col],sub.Year)
    cp['Complete_Annual_Series']=bool(len(sub)>1 and np.all(np.diff(sub.Year.to_numpy(int))==1))
    if not cp['Complete_Annual_Series']:
        cp['p_value']=np.nan
        cp['Inference_Status']='NOT_TESTED: calendar gaps; candidate split descriptive only'
    cp_rows.append({'Variable':col,'Label':label,**cp})

    if RUN_GLOBAL_PELT and len(sub)>=8 and np.all(np.diff(sub.Year.to_numpy(int))==1):
        x=sub[col].to_numpy(float)
        variance=max(float(np.nanvar(x)),1e-9)
        pen=PELT_PENALTY_FACTOR*np.log(len(x))*variance
        bkps=rpt.Pelt(model='l2').fit(x.reshape(-1,1)).predict(pen=pen)
        years_break=[int(sub.Year.iloc[b]) for b in bkps[:-1] if 1<=b<len(sub)]
        pelt_rows.append({'Variable':col,'PELT_break_years':';'.join(map(str,years_break)) if years_break else None})

trend_df=pd.DataFrame(trend_rows)
trend_df['q_value']=fdr_column(trend_df.p_value)
trend_df['significant_FDR']=trend_df.q_value<=FDR_ALPHA
change_point_df=pd.DataFrame(cp_rows)
change_point_df['q_value']=fdr_column(change_point_df.p_value)
change_point_df['significant_FDR']=change_point_df.q_value<=FDR_ALPHA
pelt_df=pd.DataFrame(pelt_rows)

save_csv(trend_df,os.path.join(PLANFORM_DIR,'Q1_V10_Global_MK_Sen_Trends.csv'))
save_csv(change_point_df,os.path.join(PLANFORM_DIR,'Q1_V10_Global_Pettitt_ChangePoints.csv'))
if not pelt_df.empty:
    save_csv(pelt_df,os.path.join(SUPP_DIR,'Q1_V10_Global_PELT_Sensitivity.csv'))

display(trend_df)
display(change_point_df)

# ==============================================================================
# 18B. FIXED 5-YEAR INTERVALS + FULL 1995–2025 MULTI-SCALE TREND ANALYSIS
# ==============================================================================
# Scientific distinction:
#   * Endpoint planform change = exact overlay of start/end water geometries.
#   * Within-window trend = annual observations inside the interval.
# Five-year MK tests have low statistical power (typically n=6) and are therefore
# reported as exploratory; the complete annual series can use Hamed–Rao MK; when years are missing,
# only descriptive Sen slopes using actual years are reported here.

FIVE_YEAR_INTERVALS = globals().get(
    'FIVE_YEAR_INTERVALS',
    [(1995,2000),(2000,2005),(2005,2010),(2010,2015),(2015,2020),(2020,2025)]
)
LONG_TERM_INTERVAL = globals().get('LONG_TERM_INTERVAL', (1995,2025))
MIN_YEARS_LOCAL_TREND = globals().get('MIN_YEARS_LOCAL_TREND', 4)


def local_mk_sen(years, values, min_n=MIN_YEARS_LOCAL_TREND):
    """Exploratory short-window original MK + Theil-Sen slope."""
    yy=np.asarray(years,dtype=float)
    vv=np.asarray(values,dtype=float)
    m=np.isfinite(yy)&np.isfinite(vv)
    yy,vv=yy[m],vv[m]
    out={
        'n':int(len(vv)), 'trend':None, 'p_value':np.nan, 'tau':np.nan,
        'z':np.nan, 'sen_slope':np.nan, 'sen_low':np.nan, 'sen_high':np.nan,
        'mean_value':float(np.nanmean(vv)) if len(vv) else np.nan,
        'relative_sen_pct_per_year':np.nan,
        'mk_method':'Original MK (exploratory 5-year window)'
    }
    complete=bool(len(yy)>1 and np.all(np.diff(yy)==1))
    out['Complete_Annual_Series']=complete
    if len(vv) < int(min_n):
        return out
    try:
        if not complete: raise ValueError('Incomplete calendar series')
        res=mk.original_test(vv)
        out['trend']=getattr(res,'trend',None)
        out['p_value']=float(getattr(res,'p',np.nan))
        out['tau']=float(getattr(res,'Tau',np.nan))
        out['z']=float(getattr(res,'z',np.nan))
    except Exception:
        out['mk_method']='NOT_TESTED: calendar gaps' if not complete else 'Original MK failed'
    try:
        sl=theilslopes(vv,yy,alpha=0.95)
        out['sen_slope']=float(sl.slope)
        out['sen_low']=float(sl.low_slope)
        out['sen_high']=float(sl.high_slope)
        denom=float(np.nanmean(vv))
        if np.isfinite(denom) and abs(denom)>1e-12:
            out['relative_sen_pct_per_year']=100.0*out['sen_slope']/abs(denom)
    except Exception:
        pass
    return out


def _exact_interval_available(y0,y1):
    return int(y0) in annual_water and int(y1) in annual_water


def _state_value(year, col):
    q=annual_state_df.loc[annual_state_df.Year==int(year), col]
    return float(q.iloc[0]) if len(q) and np.isfinite(q.iloc[0]) else np.nan


# ------------------------------------------------------------------------------
# A. Exact 5-year endpoint overlays and rates
# ------------------------------------------------------------------------------
five_year_rows=[]
five_year_geom_rows=[]
missing_intervals=[]

for y0,y1 in FIVE_YEAR_INTERVALS:
    if not _exact_interval_available(y0,y1):
        missing_intervals.append(f'{y0}-{y1}')
        continue

    rr=geom_pair_metrics(annual_water[int(y0)],annual_water[int(y1)],y0,y1)
    years_elapsed=float(y1-y0)
    a0=rr['Start_Comparable_Water_ha']
    a1=rr['End_Comparable_Water_ha']
    net=float(rr['Gain_ha']-rr['Loss_ha'])

    five_year_rows.append({
        'Interval':f'{y0}–{y1}',
        'From_Year':int(y0),'To_Year':int(y1),'Years':years_elapsed,
        'N_Observed_Years':sum(y0<=yy<=y1 for yy in ANALYSIS_YEARS),
        'Missing_Years':';'.join(str(yy) for yy in range(y0,y1+1) if yy not in ANALYSIS_YEARS),
        'Start_Water_Area_ha':a0,'End_Water_Area_ha':a1, **pair_support_fields(rr),
        'Persistent_ha':float(rr['Persistent_ha']),
        'Gain_ha':float(rr['Gain_ha']),'Loss_ha':float(rr['Loss_ha']),
        'Turnover_ha':float(rr['Turnover_ha']),'Net_Area_Change_ha':net,
        'Raw_Gain_ha':float(rr.get('Raw_Gain_ha',rr['Gain_ha'])),
        'Raw_Loss_ha':float(rr.get('Raw_Loss_ha',rr['Loss_ha'])),
        'Excluded_Detached_Gain_ha':float(rr.get('Excluded_Detached_Gain_ha',0.0)),
        'Excluded_Detached_Loss_ha':float(rr.get('Excluded_Detached_Loss_ha',0.0)),
        'Connectivity_Filter':rr.get('Connectivity_Filter','none'),
        'Net_Area_Change_pct_start':100*net/a0 if np.isfinite(a0) and a0!=0 else np.nan,
        'Gain_pct_start':100*rr['Gain_ha']/a0 if np.isfinite(a0) and a0!=0 else np.nan,
        'Loss_pct_start':100*rr['Loss_ha']/a0 if np.isfinite(a0) and a0!=0 else np.nan,
        'Turnover_pct_start':100*rr['Turnover_ha']/a0 if np.isfinite(a0) and a0!=0 else np.nan,
        'Annualized_Gain_ha_yr':rr['Gain_ha']/years_elapsed,
        'Annualized_Loss_ha_yr':rr['Loss_ha']/years_elapsed,
        'Annualized_Turnover_ha_yr':rr['Turnover_ha']/years_elapsed,
        'Annualized_Net_ha_yr':net/years_elapsed,
        'Turnover_to_Net_Ratio':rr['Turnover_ha']/(abs(net)+1e-9)
    })

    for cls,area_key,geom_key in [
        ('Persistent_Water','Persistent_ha','Stable_geom'),
        ('Water_Loss','Loss_ha','Loss_geom'),
        ('Water_Gain','Gain_ha','Gain_geom')
    ]:
        geom=rr[geom_key]
        if geom is None or geom.is_empty:
            continue
        five_year_geom_rows.append({
            'Scale':'5-year','Interval':f'{y0}–{y1}',
            'From_Year':int(y0),'To_Year':int(y1),
            'Class':cls,'Area_ha':float(rr[area_key]),'geometry':geom
        })

five_year_change_df=pd.DataFrame(five_year_rows)
save_csv(five_year_change_df,os.path.join(PLANFORM_DIR,'Q1_V10_FiveYear_Endpoint_Change.csv'))

if five_year_geom_rows:
    five_year_change_gdf=gpd.GeoDataFrame(five_year_geom_rows,geometry='geometry',crs=WORK_CRS)
    five_year_change_gdf.to_file(
        os.path.join(PLANFORM_DIR,'Q1_V10_FiveYear_Planform_Change.gpkg'),
        layer='five_year_change',driver='GPKG'
    )
else:
    five_year_change_gdf=gpd.GeoDataFrame(columns=['geometry'],geometry='geometry',crs=WORK_CRS)

# ------------------------------------------------------------------------------
# B. Within-window annual trend for each 5-year interval
# ------------------------------------------------------------------------------
five_year_trend_rows=[]
for y0,y1 in FIVE_YEAR_INTERVALS:
    sub0=annual_state_df[(annual_state_df.Year>=y0)&(annual_state_df.Year<=y1)].copy()
    for var,label in TREND_VARIABLES.items():
        if var not in sub0.columns:
            continue
        sub=sub0[['Year',var]].dropna().sort_values('Year')
        tr=local_mk_sen(sub.Year,sub[var])
        start_val=_state_value(y0,var) if y0 in set(annual_state_df.Year.astype(int)) else np.nan
        end_val=_state_value(y1,var) if y1 in set(annual_state_df.Year.astype(int)) else np.nan
        endpoint_pct=(100*(end_val-start_val)/abs(start_val)
                      if np.isfinite(start_val) and np.isfinite(end_val) and abs(start_val)>1e-12
                      else np.nan)
        five_year_trend_rows.append({
            'Interval':f'{y0}–{y1}','From_Year':int(y0),'To_Year':int(y1),
            'Variable':var,'Label':label,
            'Expected_N':int(y1-y0+1),'Observed_N':len(sub),
            'Missing_Years':';'.join(str(yy) for yy in range(y0,y1+1) if yy not in set(sub.Year.astype(int))),
            'Start_Value':start_val,'End_Value':end_val,'Endpoint_Change_pct':endpoint_pct,
            **tr
        })

five_year_trend_df=pd.DataFrame(five_year_trend_rows)
five_year_trend_df['q_value']=np.nan
if not five_year_trend_df.empty:
    # FDR is applied across the six 5-year windows separately for each variable.
    for var,idx in five_year_trend_df.groupby('Variable').groups.items():
        idx=list(idx)
        p=five_year_trend_df.loc[idx,'p_value'].to_numpy(float)
        m=np.isfinite(p)
        q=np.full(len(p),np.nan)
        if m.any():
            q[m]=multipletests(p[m],alpha=FDR_ALPHA,method='fdr_bh')[1]
        five_year_trend_df.loc[idx,'q_value']=q
five_year_trend_df['significant_FDR']=five_year_trend_df['q_value']<=FDR_ALPHA
save_csv(five_year_trend_df,os.path.join(PLANFORM_DIR,'Q1_V10_FiveYear_WithinWindow_MK_Sen.csv'))

# ------------------------------------------------------------------------------
# C. Full 1995–2025 endpoint + primary long-term trend summary
# ------------------------------------------------------------------------------
y0,y1=LONG_TERM_INTERVAL
if _exact_interval_available(y0,y1):
    rr=geom_pair_metrics(annual_water[int(y0)],annual_water[int(y1)],y0,y1)
    a0=rr['Start_Comparable_Water_ha']; a1=rr['End_Comparable_Water_ha']
    net=rr['Gain_ha']-rr['Loss_ha']
    overall_rows=[{
        'Scale':'Full period','Interval':f'{y0}–{y1}',
        'From_Year':int(y0),'To_Year':int(y1),'Years':float(y1-y0),
        'N_Observed_Years':sum(y0<=yy<=y1 for yy in ANALYSIS_YEARS),
        'Missing_Years':';'.join(str(yy) for yy in range(y0,y1+1) if yy not in ANALYSIS_YEARS),
        'Start_Water_Area_ha':a0,'End_Water_Area_ha':a1, **pair_support_fields(rr),
        'Persistent_ha':rr['Persistent_ha'],'Gain_ha':rr['Gain_ha'],
        'Loss_ha':rr['Loss_ha'],'Turnover_ha':rr['Turnover_ha'],
        'Raw_Gain_ha':rr.get('Raw_Gain_ha',rr['Gain_ha']),
        'Raw_Loss_ha':rr.get('Raw_Loss_ha',rr['Loss_ha']),
        'Excluded_Detached_Gain_ha':rr.get('Excluded_Detached_Gain_ha',0.0),
        'Excluded_Detached_Loss_ha':rr.get('Excluded_Detached_Loss_ha',0.0),
        'Connectivity_Filter':rr.get('Connectivity_Filter','none'),
        'Net_Area_Change_ha':net,
        'Net_Area_Change_pct_start':100*net/a0 if np.isfinite(a0) and a0!=0 else np.nan,
        'Annualized_Gain_ha_yr':rr['Gain_ha']/(y1-y0),
        'Annualized_Loss_ha_yr':rr['Loss_ha']/(y1-y0),
        'Annualized_Turnover_ha_yr':rr['Turnover_ha']/(y1-y0),
        'Annualized_Net_ha_yr':net/(y1-y0)
    }]
    overall_change_df=pd.DataFrame(overall_rows)
else:
    overall_change_df=pd.DataFrame()

# Add the already-computed primary global trend results for manuscript linkage.
if not overall_change_df.empty:
    area_global=trend_df[trend_df.Variable=='Water_Area_ha']
    if not area_global.empty:
        r=area_global.iloc[0]
        overall_change_df['Global_WaterArea_Sen_ha_yr']=r.sen_slope
        overall_change_df['Global_WaterArea_Sen_low']=r.sen_low
        overall_change_df['Global_WaterArea_Sen_high']=r.sen_high
        overall_change_df['Global_WaterArea_MK_p']=r.p_value
        overall_change_df['Global_WaterArea_MK_q']=r.q_value
        overall_change_df['Global_WaterArea_MK_method']=r.mk_method
    area_cp=change_point_df[change_point_df.Variable=='Water_Area_ha']
    if not area_cp.empty:
        r=area_cp.iloc[0]
        overall_change_df['WaterArea_Pettitt_cp_year']=r.cp_year
        overall_change_df['WaterArea_Pettitt_q']=r.q_value

save_csv(overall_change_df,os.path.join(PLANFORM_DIR,'Q1_V10_Overall_1995_2025_Summary.csv'))

# ------------------------------------------------------------------------------
# D. Q1 figures: 5-year endpoint changes and trends
# ------------------------------------------------------------------------------
if not five_year_change_df.empty:
    # Figure 18: gross gain/loss, net change, and turnover at fixed 5-year scale.
    fig,axes=plt.subplots(2,1,figsize=(10.4,7.0),sharex=True,constrained_layout=True)
    x=np.arange(len(five_year_change_df))
    axes[0].bar(x,five_year_change_df.Gain_ha,label='Water gain',alpha=.82)
    axes[0].bar(x,-five_year_change_df.Loss_ha,label='Water loss',alpha=.82)
    axes[0].plot(x,five_year_change_df.Net_Area_Change_ha,'ko-',ms=4,lw=1.15,label='Net area change')
    axes[0].axhline(0,color='0.25',lw=.8)
    axes[0].set_ylabel('Area change over 5 years (ha)')
    axes[0].legend(frameon=False,ncol=3)
    axes[0].grid(axis='y',ls=':',alpha=.3); panel_label(axes[0],'A')

    axes[1].bar(x,five_year_change_df.Annualized_Turnover_ha_yr,alpha=.72,label='Gross turnover rate')
    axes[1].plot(x,five_year_change_df.Annualized_Net_ha_yr,'s--',color='0.15',ms=4,lw=1.2,label='Net rate')
    axes[1].axhline(0,color='0.25',lw=.8)
    axes[1].set_ylabel('Annualized rate (ha yr$^{-1}$)')
    axes[1].set_xlabel('Fixed 5-year interval')
    axes[1].set_xticks(x); axes[1].set_xticklabels(five_year_change_df.Interval,rotation=20,ha='right')
    axes[1].legend(frameon=False,ncol=2); axes[1].grid(axis='y',ls=':',alpha=.3); panel_label(axes[1],'B')
    save_figure(fig,'Q1_V10_Fig18_FiveYear_GainLossTurnover')
    plt.show()

# Figure 19: annual water area with 5-year divisions and long-term Sen trend.
fig,ax=plt.subplots(figsize=(10.2,4.8))
d=annual_state_df[['Year','Water_Area_ha']].dropna().sort_values('Year')
plot_observed_years(ax,d.Year,d.Water_Area_ha,'o-',color='0.20',lw=1.25,ms=3,label='Observed water area (joined across missing years)')
for j,(a,b) in enumerate(FIVE_YEAR_INTERVALS):
    if j%2==0:
        ax.axvspan(a,b,color='0.85',alpha=.25,zorder=0)
    ax.axvline(a,color='0.65',lw=.55,ls=':')
ax.axvline(FIVE_YEAR_INTERVALS[-1][1],color='0.65',lw=.55,ls=':')
tr=trend_df[trend_df.Variable=='Water_Area_ha']
if not tr.empty and np.isfinite(tr.iloc[0].sen_slope):
    r=tr.iloc[0]; slope=float(r.sen_slope)
    intercept=float(np.nanmedian(d.Water_Area_ha-slope*d.Year))
    xx=np.array([d.Year.min(),d.Year.max()],float)
    ax.plot(xx,intercept+slope*xx,'--',lw=1.7,label=f'1995–2025 Sen slope = {slope:.3g} ha yr$^{{-1}}$')
cp=change_point_df[change_point_df.Variable=='Water_Area_ha']
if not cp.empty and bool(cp.iloc[0].significant_FDR) and np.isfinite(cp.iloc[0].cp_year):
    ax.axvline(float(cp.iloc[0].cp_year),color='#D55E00',ls='-.',lw=1.4,label=f"Pettitt change point: {int(cp.iloc[0].cp_year)}")
ax.set_xlabel('Year'); ax.set_ylabel('Water area (ha)')
ax.grid(ls=':',alpha=.25); ax.legend(frameon=False,ncol=1)
save_figure(fig,'Q1_V10_Fig19_AnnualArea_5YearDivisions_LongTermTrend')
plt.show()

# Figure 20: endpoint % change vs within-window relative Sen slope for key variables.
key_vars=[v for v in ['Water_Area_ha','Water_Perimeter_km','Fragmentation_Index','Annual_Centerline_km','Sinuosity'] if v in five_year_trend_df.Variable.unique()]
if key_vars and not five_year_trend_df.empty:
    label_map={k:TREND_VARIABLES.get(k,k) for k in key_vars}
    ep=five_year_trend_df[five_year_trend_df.Variable.isin(key_vars)].pivot(index='Variable',columns='Interval',values='Endpoint_Change_pct').reindex(key_vars)
    rs=five_year_trend_df[five_year_trend_df.Variable.isin(key_vars)].pivot(index='Variable',columns='Interval',values='relative_sen_pct_per_year').reindex(key_vars)
    ep.index=[label_map[x] for x in ep.index]; rs.index=[label_map[x] for x in rs.index]
    ordered=[f'{a}–{b}' for a,b in FIVE_YEAR_INTERVALS]
    ep=ep.reindex(columns=[x for x in ordered if x in ep.columns])
    rs=rs.reindex(columns=[x for x in ordered if x in rs.columns])
    vmax_ep=float(np.nanquantile(np.abs(ep.to_numpy(float)),.95)) if np.isfinite(ep.to_numpy(float)).any() else 1
    vmax_rs=float(np.nanquantile(np.abs(rs.to_numpy(float)),.95)) if np.isfinite(rs.to_numpy(float)).any() else 1
    vmax_ep=max(vmax_ep,1e-6); vmax_rs=max(vmax_rs,1e-6)
    fig,axes=plt.subplots(2,1,figsize=(10.8,7.0),constrained_layout=True)
    sns.heatmap(ep,cmap='vlag',center=0,vmin=-vmax_ep,vmax=vmax_ep,annot=True,fmt='.1f',ax=axes[0],cbar_kws={'label':'Endpoint change (%)'})
    axes[0].set_xlabel(''); axes[0].set_ylabel(''); axes[0].set_title('Endpoint change within each fixed 5-year interval',loc='left'); panel_label(axes[0],'A')
    sns.heatmap(rs,cmap='vlag',center=0,vmin=-vmax_rs,vmax=vmax_rs,annot=True,fmt='.2f',ax=axes[1],cbar_kws={'label':'Relative Sen slope (% yr⁻¹)'})
    axes[1].set_xlabel('Fixed 5-year interval'); axes[1].set_ylabel(''); axes[1].set_title('Within-window annual trend (exploratory short-window Sen slope)',loc='left'); panel_label(axes[1],'B')
    save_figure(fig,'Q1_V10_Fig20_FiveYear_TrendHeatmaps',folder=SUPP_DIR)
    plt.show()

print('\nFixed 5-year intervals analyzed:', len(five_year_change_df))
if missing_intervals:
    print('WARNING — exact endpoint years missing for:', ', '.join(missing_intervals))
display(five_year_change_df)
display(five_year_trend_df[five_year_trend_df.Variable=='Water_Area_ha'])
display(overall_change_df)

# ==============================================================================
# 19. SENSOR-ERA / INFERENCE-SUPPORT DIAGNOSTICS + OPTIONAL HYDROLOGY
# ==============================================================================
acq_df=annual_state_df.copy()
if 'Acquisition_Era' not in acq_df.columns:
    acq_df['Acquisition_Era']=acq_df.Year.apply(acquisition_era)

agg_spec={
    'N_Years':('Year','count'),
    'Mean_Area_ha':('Water_Area_ha','mean'),
    'SD_Area_ha':('Water_Area_ha','std'),
    'Mean_Perimeter_km':('Water_Perimeter_km','mean'),
    'Mean_Components':('N_Polygon_Components','mean')
}
if 'AOA_Coverage' in acq_df.columns: agg_spec['Mean_AOA_Coverage']=('AOA_Coverage','mean')
if 'Mean_Model_SD' in acq_df.columns: agg_spec['Mean_Model_SD']=('Mean_Model_SD','mean')
if 'Mean_Entropy' in acq_df.columns: agg_spec['Mean_Entropy']=('Mean_Entropy','mean')
era_df=acq_df.groupby('Acquisition_Era',as_index=False).agg(**agg_spec)
save_csv(acq_df,os.path.join(PLANFORM_DIR,'Q1_V10_Annual_Acquisition_Support_QC.csv'))
save_csv(era_df,os.path.join(PLANFORM_DIR,'Q1_V10_Acquisition_Era_Summary.csv'))
display(era_df)

if HYDROLOGY_CSV is not None and os.path.exists(HYDROLOGY_CSV):
    hyd=pd.read_csv(HYDROLOGY_CSV)
    if 'Year' not in hyd.columns:
        raise ValueError('HYDROLOGY_CSV must contain Year.')
    hm=annual_state_df.merge(hyd,on='Year',how='inner')
    hydro_rows=[]
    for response in ['Water_Area_ha','Water_Perimeter_km','Sinuosity']:
        if response not in hm.columns: continue
        for c in [c for c in hyd.columns if c!='Year']:
            if pd.api.types.is_numeric_dtype(hm[c]):
                ss=hm[[response,c]].dropna()
                if len(ss)>=6:
                    rho,p=spearmanr(ss[response],ss[c])
                    hydro_rows.append({'Response':response,'Driver':c,'Spearman_rho':rho,'p_value':p,'N':len(ss)})
    hydro_df=pd.DataFrame(hydro_rows)
    if not hydro_df.empty:
        hydro_df['q_value']=fdr_column(hydro_df.p_value)
        save_csv(hydro_df,os.path.join(PLANFORM_DIR,'Q1_V10_Hydrology_Associations.csv'))
else:
    print('No independent hydrology CSV supplied; no causal-driver analysis is inferred from water masks.')

# ==============================================================================
# 19B. V6 INPUT TEMPLATES + EVIDENCE PATH AUDIT
# ==============================================================================
INPUT_TEMPLATE_DIR = os.path.join(PROJECT_ROOT, '00_Input_Templates')
os.makedirs(INPUT_TEMPLATE_DIR, exist_ok=True)

# Independent point validation template.
ind_tpl = pd.DataFrame(columns=['Year','lon','lat','label'])
save_csv(ind_tpl, os.path.join(INPUT_TEMPLATE_DIR,'Template_Independent_Validation_Points.csv'))

# Acquisition metadata template.
acq_tpl = pd.DataFrame(columns=[
    'Year','Sensor','N_Scenes','Median_DOY','DOY_Min','DOY_Max','Cloud_Free_Obs',
    'Tide_m','Discharge_m3s','Rainfall_mm'
])
save_csv(acq_tpl, os.path.join(INPUT_TEMPLATE_DIR,'Template_Acquisition_Metadata.csv'))

# Driver template. Users may append additional numeric drivers.
drv_tpl = pd.DataFrame(columns=[
    'Year','Discharge_mean_m3s','Discharge_max_m3s','Rainfall_annual_mm',
    'Rainfall_extreme_mm','Tide_mean_m','UrbanArea_ha','Dredging_Index'
])
save_csv(drv_tpl, os.path.join(INPUT_TEMPLATE_DIR,'Template_Annual_Drivers.csv'))

# Intervention template.
int_tpl = pd.DataFrame(columns=['Year','Event','Category','Notes'])
save_csv(int_tpl, os.path.join(INPUT_TEMPLATE_DIR,'Template_Interventions.csv'))

Path(os.path.join(INPUT_TEMPLATE_DIR,'README_Reference_Water_and_Reaches.txt')).write_text(
    'REFERENCE WATER MAPS:\n'
    'Create DATA_DIR/Reference_Water_Validation and place independent reference polygons named '\
    'Reference_Water_YYYY.shp, .gpkg, or .geojson. They should represent water extent independently '\
    'interpreted from the model outputs.\n\n'
    'REACHES:\n'
    'Optional fixed reach polygons may be supplied as DATA_DIR/HanRiver_Reaches.shp. '\
    'Use Reach_ID and Reach_Name attributes when available. No transects are generated.\n',
    encoding='utf-8'
)

evidence_paths = pd.DataFrame([
    {'Evidence':'Independent point validation','Path':INDEPENDENT_VALIDATION_CSV,'Available':os.path.exists(INDEPENDENT_VALIDATION_CSV)},
    {'Evidence':'Independent reference-water polygons','Path':REFERENCE_WATER_DIR,'Available':os.path.isdir(REFERENCE_WATER_DIR)},
    {'Evidence':'Acquisition metadata','Path':ACQUISITION_METADATA_CSV,'Available':os.path.exists(ACQUISITION_METADATA_CSV)},
    {'Evidence':'Annual drivers','Path':DRIVER_CSV,'Available':os.path.exists(DRIVER_CSV)},
    {'Evidence':'Intervention timeline','Path':INTERVENTION_CSV,'Available':os.path.exists(INTERVENTION_CSV)},
    {'Evidence':'Fixed reach polygons','Path':REACHES_SHP,'Available':os.path.exists(REACHES_SHP)},
])
save_csv(evidence_paths, os.path.join(TABLE_DIR,'Q1_V10_External_Evidence_Path_Audit.csv'))
display(evidence_paths)
print('Input templates:', INPUT_TEMPLATE_DIR)

# ==============================================================================
# 19C. INDEPENDENT POINT + INDEPENDENT MAP VALIDATION
# ==============================================================================
def _predict_independent_points(points_df):
    req={'Year','lon','lat','label'}
    missing=req-set(points_df.columns)
    if missing:
        raise ValueError(f'Independent validation CSV missing columns: {sorted(missing)}')
    d=points_df.copy()
    d['Year']=pd.to_numeric(d['Year'],errors='coerce')
    d['lon']=pd.to_numeric(d['lon'],errors='coerce')
    d['lat']=pd.to_numeric(d['lat'],errors='coerce')
    d['label']=pd.to_numeric(d['label'],errors='coerce')
    d=d.dropna(subset=['Year','lon','lat','label']).copy()
    if not d['label'].isin([0,1]).all(): raise ValueError('Independent labels must be exactly 0/1.')
    d['Year']=d['Year'].astype(int); d['label']=d['label'].astype(int)
    d=d[d.label.isin([0,1])].copy()
    if d.empty:
        return pd.DataFrame()
    gp=gpd.GeoDataFrame(d.copy(),geometry=gpd.points_from_xy(d.lon,d.lat),crs='EPSG:4326')
    keep=point_domain_flags(gp)
    save_csv(pd.DataFrame([{'Input':len(d),'Retained':int(keep.sum()),'Excluded':int((~keep).sum())}]),
             os.path.join(TABLE_DIR,'Q1_V10_Independent_Point_Domain_Audit.csv'))
    d=d.loc[keep].copy()
    if d.empty: return pd.DataFrame()

    rows=[]
    train_tree=cKDTree(XY_M)
    for year,gy in d.groupby('Year'):
        rp=annual_raster_path(int(year))
        if not os.path.exists(rp):
            for idx,r in gy.iterrows():
                rows.append({**r.to_dict(),'Status':'missing_raster','Probability':np.nan,
                             'Prediction':np.nan,'Connected_Map_Prediction':np.nan})
            continue
        with open_river_predictors(rp) as src:
            band_idx=feature_band_indices(src,PRIMARY_FEATURES)
            pg=gpd.GeoDataFrame(
                gy[['Year','lon','lat','label']].copy(),
                geometry=gpd.points_from_xy(gy.lon,gy.lat),crs='EPSG:4326'
            ).to_crs(src.crs)
            coords=[(p.x,p.y) for p in pg.geometry]
            vals=[]
            for s in src.sample(coords,indexes=band_idx,masked=True):
                a=np.asarray(s.filled(np.nan) if hasattr(s,'filled') else s,dtype=float)
                vals.append(a)
            vals=np.asarray(vals,float)
            valid=np.isfinite(vals).all(axis=1)

            # Distance from training samples in WORK_CRS.
            pg_work=pg.to_crs(WORK_CRS)
            pxy=np.c_[pg_work.geometry.x.to_numpy(),pg_work.geometry.y.to_numpy()]
            dist_train,_=train_tree.query(pxy,k=1,workers=-1)

            # Initialize outputs.
            ens=np.full(len(pg),np.nan,float)
            di=np.full(len(pg),np.nan,float)
            within=np.zeros(len(pg),dtype=bool)
            if valid.any():
                xv=pd.DataFrame(vals[valid],columns=PRIMARY_FEATURES)
                pp=[]
                for name in DEPLOYMENT_MODEL_NAMES:
                    raw=predict_probability(final_models[name],xv)
                    pp.append(apply_platt(final_calibrators[name],raw))
                pe=combine_probabilities(np.column_stack(pp), FINAL_WEIGHTS)
                if DEPLOYMENT_PREVALENCE is not None:
                    pe=prior_adjust_probability(pe,SAMPLE_PREVALENCE,DEPLOYMENT_PREVALENCE)
                ens[valid]=pe
                xz=aoa_scaler.transform(xv.to_numpy(float))
                dd,_=aoa_nn.kneighbors(xz,n_neighbors=1)
                di[valid]=dd[:,0]
                within[valid]=dd[:,0] <= AOA_DISTANCE_THRESHOLD

            with rasterio.open(os.path.join(RASTER_DIR,f'WaterMask_Ensemble_{int(year)}.tif')) as smask:
                mapped=np.asarray([float(z[0]) for z in smask.sample(coords,indexes=1)]);
            for j,(idx,r) in enumerate(gy.iterrows()):
                rows.append({
                    **r.to_dict(),
                    'Status':'ok' if valid[j] else 'invalid_predictors',
                    'Probability':float(ens[j]) if np.isfinite(ens[j]) else np.nan,
                    'Prediction':int(ens[j]>=FINAL_THRESHOLD) if np.isfinite(ens[j]) else np.nan,
                    'Connected_Map_Prediction':int(mapped[j]) if mapped[j] in (0,1) and valid[j] else np.nan,
                    'AOA_DI':float(di[j]) if np.isfinite(di[j]) else np.nan,
                    'Within_AOA':bool(within[j]) if valid[j] else False,
                    'Nearest_Training_Distance_m':float(dist_train[j]),
                    'Spatially_Independent_at_Buffer':bool(dist_train[j] >= BUFFER_M)
                })
    return pd.DataFrame(rows)

independent_point_predictions=pd.DataFrame()
independent_point_metrics=pd.DataFrame([{'Status':'NOT_RUN','Reason':'Independent validation CSV not supplied.'}])
if REF_ENABLE_LEGACY_VALIDATORS and os.path.exists(INDEPENDENT_VALIDATION_CSV):
    raw_ind=pd.read_csv(INDEPENDENT_VALIDATION_CSV)
    independent_point_predictions=_predict_independent_points(raw_ind)
    save_csv(independent_point_predictions,os.path.join(SUPP_DIR,'Q1_V10_Independent_Point_Predictions.csv'))
    metric_rows=[]
    for scope,sub in [
        ('All_valid',independent_point_predictions),
        ('Within_AOA', independent_point_predictions[independent_point_predictions['Within_AOA']==True] if 'Within_AOA' in independent_point_predictions.columns else pd.DataFrame()),
        ('Beyond_training_buffer', independent_point_predictions[independent_point_predictions['Spatially_Independent_at_Buffer']==True] if 'Spatially_Independent_at_Buffer' in independent_point_predictions.columns else pd.DataFrame())
    ]:
        ss=sub.dropna(subset=['label','Probability']) if not sub.empty else pd.DataFrame()
        if len(ss)>=20 and ss.label.nunique()==2:
            met=binary_metrics(ss.label.astype(int).to_numpy(),ss.Probability.to_numpy(),FINAL_THRESHOLD)
            metric_rows.append({'Scope':scope,'N':len(ss),**met})
    # Year-specific validation if sample size allows.
    for yy,sub in independent_point_predictions.groupby('Year') if not independent_point_predictions.empty else []:
        ss=sub.dropna(subset=['label','Probability'])
        if len(ss)>=20 and ss.label.nunique()==2:
            met=binary_metrics(ss.label.astype(int).to_numpy(),ss.Probability.to_numpy(),FINAL_THRESHOLD)
            metric_rows.append({'Scope':f'Year_{int(yy)}','N':len(ss),**met})
    independent_point_metrics=pd.DataFrame(metric_rows) if metric_rows else pd.DataFrame([{'Status':'INSUFFICIENT','Reason':'Need >=20 valid points and both classes per evaluated scope.'}])
    save_csv(independent_point_metrics,os.path.join(TABLE_DIR,'Q1_V10_Table_Independent_Point_Validation.csv'))
    display(independent_point_metrics)
else:
    save_csv(independent_point_metrics,os.path.join(TABLE_DIR,'Q1_V10_Table_Independent_Point_Validation.csv'))
    print(independent_point_metrics.iloc[0].Reason)


def _sample_boundary_xy(geom,step_m=30):
    if geom is None or geom.is_empty:
        return np.empty((0,2),float)
    lines=extract_lines(geom.boundary)
    pts=[]
    for ln in lines:
        if ln.length<=0: continue
        ds=np.arange(0,ln.length+step_m,step_m)
        for dd in ds:
            p=ln.interpolate(min(dd,ln.length))
            pts.append((p.x,p.y))
    return np.asarray(pts,float) if pts else np.empty((0,2),float)


def _map_validation_metrics(pred_geom,ref_geom,year):
    pred=pred_geom.buffer(0); ref=ref_geom.buffer(0)
    inter=pred.intersection(ref).area
    union=pred.union(ref).area
    ap,ar=pred.area,ref.area
    p_area=inter/ap if ap>0 else np.nan
    r_area=inter/ar if ar>0 else np.nan
    iou=inter/union if union>0 else np.nan
    dice=2*inter/(ap+ar) if ap+ar>0 else np.nan
    commission=(ap-inter)/ap if ap>0 else np.nan
    omission=(ar-inter)/ar if ar>0 else np.nan
    bias=100*(ap-ar)/ar if ar>0 else np.nan
    bp=_sample_boundary_xy(pred,BOUNDARY_VALIDATION_STEP_M)
    br=_sample_boundary_xy(ref,BOUNDARY_VALIDATION_STEP_M)
    mean_sym=np.nan; hd95=np.nan
    if len(bp) and len(br):
        tp=cKDTree(bp); tr=cKDTree(br)
        dpr,_=tr.query(bp,k=1,workers=-1)
        drp,_=tp.query(br,k=1,workers=-1)
        mean_sym=float(0.5*(np.mean(dpr)+np.mean(drp)))
        hd95=float(max(np.quantile(dpr,0.95),np.quantile(drp,0.95)))
    return {
        'Year':int(year),'Reference_Area_ha':ar/10000,'Predicted_Area_ha':ap/10000,
        'Intersection_ha':inter/10000,'IoU':iou,'Dice':dice,'Area_Precision':p_area,
        'Area_Recall':r_area,'Commission_Error':commission,'Omission_Error':omission,
        'Area_Bias_pct':bias,'Mean_Symmetric_Boundary_Distance_m':mean_sym,
        'Boundary_HD95_m':hd95
    }

reference_map_validation=pd.DataFrame([{'Status':'NOT_RUN','Reason':'Independent reference-water directory not supplied.'}])
if REF_ENABLE_LEGACY_VALIDATORS and os.path.isdir(REFERENCE_WATER_DIR):
    rows=[]
    for p in sorted(glob.glob(os.path.join(REFERENCE_WATER_DIR,'Reference_Water_*.*'))):
        if Path(p).suffix.lower() not in ('.shp','.gpkg','.geojson'): continue
        m=re.search(r'Reference_Water_(19|20)\d{2}',os.path.basename(p))
        if not m: continue
        yy=int(re.search(r'(19|20)\d{2}',m.group(0)).group(0))
        if yy not in annual_water: continue
        try:
            rg=gpd.read_file(p)
            if rg.empty: continue
            rg=rg.to_crs(WORK_CRS)
            ref_raw=safe_union(rg).intersection(RIVER_DOMAIN_GEOM)
            ref,ref_info=connected_geometry(ref_raw,valid=YEAR_VALID_MASKS[yy])
            if ref.is_empty: raise ValueError('Reference map has no SONGHAN-connected water on the annual observed support.')
            rows.append({**_map_validation_metrics(annual_water[yy],ref,yy),
                'Status':'ok','Reference_Excluded_Pixels':ref_info['Excluded_Water_Pixels'],
                'Validation_Domain':'canonical grid, annual observed support and SONGHAN rule'})
        except Exception as e:
            rows.append({'Year':yy,'Status':'ERROR','Reason':repr(e)})
    reference_map_validation=pd.DataFrame(rows) if rows else pd.DataFrame([{'Status':'NOT_RUN','Reason':'No files named Reference_Water_YYYY found.'}])
    save_csv(reference_map_validation,os.path.join(TABLE_DIR,'Q1_V10_Table_Independent_Map_Validation.csv'))
    display(reference_map_validation)
else:
    save_csv(reference_map_validation,os.path.join(TABLE_DIR,'Q1_V10_Table_Independent_Map_Validation.csv'))
    print(reference_map_validation.iloc[0].Reason)

# Evaluate the delivered connected map separately from classifier probabilities.
# Labels must mean connected river water (1) vs non-river-water/land (0), independently assigned.
connected_point_metrics=[]
if not independent_point_predictions.empty and 'Connected_Map_Prediction' in independent_point_predictions and 'connected_label' in independent_point_predictions:
    for scope,sub in [('All_valid',independent_point_predictions)]+[(f'Year_{yy}',z) for yy,z in independent_point_predictions.groupby('Year')]:
        z=sub.dropna(subset=['connected_label','Connected_Map_Prediction'])
        if z.connected_label.value_counts().reindex([0,1],fill_value=0).min()>=REF_MIN_EXTERNAL_POINTS_PER_CLASS:
            truth=z.connected_label.to_numpy(int); pred=z.Connected_Map_Prediction.to_numpy(int)
            tn,fp,fn,tp=confusion_matrix(truth,pred,labels=[0,1]).ravel()
            connected_point_metrics.append({'Scope':scope,'N':len(z),'TN':tn,'FP':fp,'FN':fn,'TP':tp,
                'Accuracy':accuracy_score(truth,pred),'Balanced_Accuracy':balanced_accuracy_score(truth,pred),
                'Precision':precision_score(truth,pred,zero_division=0),'Recall':recall_score(truth,pred,zero_division=0),
                'F1':f1_score(truth,pred,zero_division=0),'MCC':matthews_corrcoef(truth,pred)})
connected_point_metrics_df=pd.DataFrame(connected_point_metrics) if connected_point_metrics else pd.DataFrame([
    {'Status':'NOT_RUN','Reason':'Need independent connected-water labels and >=20 points in both classes.'}])
save_csv(connected_point_metrics_df,os.path.join(TABLE_DIR,'Q1_V10_Table_Connected_Map_Point_Validation.csv'))
# V10-E2 later supplies the final reference tables. Legacy functions remain available for compatibility.


# ==============================================================================
# 19D. OOF RESIDUAL SPATIAL AUTOCORRELATION — MORAN'S I + RESIDUAL VARIOGRAM
# ==============================================================================
def moran_knn_permutation(values,xy,k=8,n_perm=999,seed=42):
    z=np.asarray(values,float)
    xy=np.asarray(xy,float)
    valid=np.isfinite(z)&np.isfinite(xy).all(axis=1)
    z=z[valid]; xy=xy[valid]
    z=z-np.mean(z)
    if len(z)<max(20,k+2):
        return {'N':len(z),'K':k,'Moran_I':np.nan,'Expected_I':np.nan,'p_perm':np.nan}, np.empty(0), valid
    nn=NearestNeighbors(n_neighbors=min(k,len(z)-1),n_jobs=-1).fit(xy)
    ind=nn.kneighbors(X=None,return_distance=False)  # self already excluded; do not slice again.
    # Row-standardized KNN: W=n, therefore n/W=1.
    den=np.sum(z*z)
    obs=float(np.sum(z*np.mean(z[ind],axis=1))/den) if den>0 else np.nan
    if den <= 0:
        return {'N':len(z),'K':ind.shape[1],'Moran_I':np.nan,'Expected_I':-1/(len(z)-1),'p_perm':np.nan}, np.empty(0), valid
    rng=np.random.default_rng(seed)
    perm=np.empty(int(n_perm),float)
    for b in range(int(n_perm)):
        zp=rng.permutation(z)
        perm[b]=np.sum(zp*np.mean(zp[ind],axis=1))/np.sum(zp*zp)
    # Two-sided randomization p-value around the null expectation.
    exp=-1/(len(z)-1)
    p=(1+np.sum(np.abs(perm-exp)>=abs(obs-exp)))/(len(perm)+1)
    return {
        'N':len(z),'K':ind.shape[1],'Moran_I':obs,'Expected_I':exp,
        'Permutation_Mean':float(np.mean(perm)),'Permutation_SD':float(np.std(perm,ddof=1)),
        'p_perm':float(p),'N_Permutations':int(n_perm)
    },perm,valid

# plot_oof is created from the independent outer-fold ensemble predictions.
residual_moran_df=pd.DataFrame([{'Status':'NOT_RUN','Reason':'Outer OOF ensemble predictions unavailable.'}])
residual_variogram_df=pd.DataFrame()
if 'plot_oof' in globals() and not plot_oof.empty:
    po=plot_oof.copy().sort_values('Sample_Index')
    po['Residual']=po['y_true'].astype(float)-po['Ensemble_Prob'].astype(float)
    xy_oof=XY_M[po.Sample_Index.astype(int).to_numpy()]
    moran_out, residual_perm, _ = moran_knn_permutation(
        po.Residual.to_numpy(),xy_oof,RESIDUAL_K_NEIGHBORS,RESIDUAL_MORAN_PERMUTATIONS,RANDOM_SEED
    )
    residual_moran_df=pd.DataFrame([moran_out])
    save_csv(residual_moran_df,os.path.join(TABLE_DIR,'Q1_V10_Table_OOF_Residual_MoransI.csv'))

    try:
        rv=skg.Variogram(xy_oof,po.Residual.to_numpy(float),model='spherical',normalize=False,n_lags=20)
        residual_range=float(rv.parameters[0])
        residual_variogram_df=pd.DataFrame([{
            'Residual_Variogram_Range_m':residual_range,
            'Selected_CV_Buffer_m':BUFFER_M,
            'Range_to_Buffer_Ratio':residual_range/BUFFER_M if BUFFER_M>0 else np.nan
        }])
        save_csv(residual_variogram_df,os.path.join(TABLE_DIR,'Q1_V10_Table_OOF_Residual_Variogram.csv'))
    except Exception as e:
        rv=None
        residual_variogram_df=pd.DataFrame([{'Status':'ERROR','Reason':repr(e)}])
        save_csv(residual_variogram_df,os.path.join(TABLE_DIR,'Q1_V10_Table_OOF_Residual_Variogram.csv'))

    fig,axes=plt.subplots(1,2,figsize=(10.5,4.0),constrained_layout=True)
    axes[0].hist(residual_perm,bins=30,alpha=.75)
    axes[0].axvline(float(moran_out['Moran_I']),ls='--',lw=1.5,label=f"Observed I={moran_out['Moran_I']:.3f}")
    axes[0].axvline(float(moran_out['Expected_I']),ls=':',lw=1,label='Null expectation')
    axes[0].set(xlabel="Moran's I under permutation",ylabel='Frequency',title='OOF residual spatial autocorrelation')
    axes[0].legend(frameon=False); panel_label(axes[0],'A')
    if rv is not None:
        axes[1].plot(rv.bins,rv.experimental,'o',ms=4,label='Empirical')
        xx=np.linspace(0,np.nanmax(rv.bins),200)
        try: axes[1].plot(xx,rv.fitted_model(xx),lw=1.4,label='Spherical fit')
        except Exception: pass
        axes[1].axvline(BUFFER_M,ls='--',lw=1,label='Outer buffer')
        axes[1].set(xlabel='Lag distance (m)',ylabel='Residual semivariance',title='OOF residual variogram')
        axes[1].legend(frameon=False)
    panel_label(axes[1],'B')
    save_figure(fig,'Q1_V10_Fig21_OOF_Residual_Spatial_Diagnostics',folder=SUPP_DIR)
    plt.show()
    display(residual_moran_df); display(residual_variogram_df)
else:
    save_csv(residual_moran_df,os.path.join(TABLE_DIR,'Q1_V10_Table_OOF_Residual_MoransI.csv'))
    print(residual_moran_df.iloc[0].Reason)

# ==============================================================================
# 19E. CONNECTED UNCERTAINTY ENVELOPES ON EACH YEAR'S OBSERVED SUPPORT
# ==============================================================================
# Sensitivity envelope, not a statistical confidence interval.
thr_vals=np.array([],float)
if 'nested_preds_df' in globals() and 'threshold_inner' in nested_preds_df.columns:
    thr_vals=pd.to_numeric(nested_preds_df.threshold_inner,errors='coerce').dropna().unique().astype(float)
THRESHOLD_ENV_LOW=min(float(FINAL_THRESHOLD),float(np.quantile(thr_vals,.025))) if len(thr_vals)>=3 else float(FINAL_THRESHOLD)
THRESHOLD_ENV_HIGH=max(float(FINAL_THRESHOLD),float(np.quantile(thr_vals,.975))) if len(thr_vals)>=3 else float(FINAL_THRESHOLD)
UNC_ENV_DIR=os.path.join(SUPP_DIR,'Uncertainty_Envelope_Masks'); os.makedirs(UNC_ENV_DIR,exist_ok=True)

def _uncertainty_masks_for_year(year,save_masks=False):
    p,sd,_,_,aoa=read_raw_predictions(year)
    valid=YEAR_VALID_MASKS[int(year)] & np.isfinite(p)&np.isfinite(sd)
    if UNCERTAINTY_WITHIN_AOA_ONLY:
        raise ValueError('Primary V9 envelopes use the full annual observed support to match the central annual area. '
                         'Report AOA coverage separately; do not censor the primary envelope by AOA.')
    lower,_=connected_water(np.clip(p-UNCERTAINTY_SD_MULTIPLIER*sd,0,1)>=THRESHOLD_ENV_HIGH,valid=valid)
    central,_=connected_water(p>=FINAL_THRESHOLD,valid=valid,require_seed=True)
    upper,_=connected_water(np.clip(p+UNCERTAINTY_SD_MULTIPLIER*sd,0,1)>=THRESHOLD_ENV_LOW,valid=valid)
    if np.any(lower & ~central) or np.any(central & ~upper):
        raise AssertionError('Connected lower/central/upper masks are not nested.')
    with rasterio.open(os.path.join(RASTER_DIR,f'WaterMask_Ensemble_{int(year)}.tif')) as src:
        if not np.array_equal(src.read(1)==1,central):
            raise AssertionError('Uncertainty central mask differs from primary annual water.')
    px=PIXEL_AREA_M2/10000
    out={'Year':int(year),'Pixel_ha':px,'Area_Lower_ha':float(lower.sum()*px),
        'Area_Central_ha':float(central.sum()*px),'Area_Upper_ha':float(upper.sum()*px),
        'Envelope_Width_ha':float((upper.sum()-lower.sum())*px),
        'Threshold_Low':THRESHOLD_ENV_LOW,'Threshold_Central':FINAL_THRESHOLD,
        'Threshold_High':THRESHOLD_ENV_HIGH,'SD_Multiplier':UNCERTAINTY_SD_MULTIPLIER,
        'Within_AOA_Only':False,'Connectivity':RIVER_CONNECTIVITY,'Annual_Support_Pixels':int(valid.sum())}
    if save_masks:
        for kind,arr in [('Lower',lower),('Central',central),('Upper',upper)]:
            write_grid(os.path.join(UNC_ENV_DIR,f'WaterEnvelope_{kind}_{int(year)}.tif'),
                       np.where(valid,arr.astype('uint8'),255),255,'uint8')
    return out

uncertainty_area_df=pd.DataFrame([_uncertainty_masks_for_year(int(yy),
    save_masks=(SAVE_UNCERTAINTY_ENVELOPE_RASTERS and int(yy) in UNCERTAINTY_ENDPOINT_YEARS)) for yy in YEARS])
save_csv(uncertainty_area_df,os.path.join(TABLE_DIR,'Q1_V10_Table_Annual_Area_Uncertainty_Envelope.csv'))

def _read_env_mask(year,kind):
    p=os.path.join(UNC_ENV_DIR,f'WaterEnvelope_{kind}_{int(year)}.tif')
    if not os.path.exists(p): return None,None
    with rasterio.open(p) as src:
        if src.shape != GRID_SHAPE or src.transform != GRID_TRANSFORM:
            raise ValueError('Envelope grid mismatch.')
        a=src.read(1)
    return a==1,PIXEL_AREA_M2/10000

unc_change=[]
for y0,y1 in list(FIVE_YEAR_INTERVALS)+[LONG_TERM_INTERVAL]:
    L0,px=_read_env_mask(y0,'Lower'); C0,_=_read_env_mask(y0,'Central'); U0,_=_read_env_mask(y0,'Upper')
    L1,_=_read_env_mask(y1,'Lower'); C1,_=_read_env_mask(y1,'Central'); U1,_=_read_env_mask(y1,'Upper')
    if any(x is None for x in [L0,C0,U0,L1,C1,U1]): continue
    valid=pair_valid_mask(y0,y1)
    L0,C0,U0,L1,C1,U1=[a&valid for a in [L0,C0,U0,L1,C1,U1]]
    gain_lo=L1&~U0; gain_c=C1&~C0; gain_hi=U1&~L0
    loss_lo=L0&~U1; loss_c=C0&~C1; loss_hi=U0&~L1
    persist_lo=L0&L1; persist_c=C0&C1; persist_hi=U0&U1
    unc_change.append({'Interval':f'{y0}-{y1}','From_Year':y0,'To_Year':y1,
        'Pair_Valid_Pixels':int(valid.sum()),'Pair_Valid_Fraction':float(valid.sum()/domain_pixels),
        'Gain_Lower_ha':gain_lo.sum()*px,'Gain_Central_ha':gain_c.sum()*px,'Gain_Upper_ha':gain_hi.sum()*px,
        'Loss_Lower_ha':loss_lo.sum()*px,'Loss_Central_ha':loss_c.sum()*px,'Loss_Upper_ha':loss_hi.sum()*px,
        'Persistent_Lower_ha':persist_lo.sum()*px,'Persistent_Central_ha':persist_c.sum()*px,'Persistent_Upper_ha':persist_hi.sum()*px,
        'Net_Lower_ha':(L1.sum()-U0.sum())*px,'Net_Central_ha':(C1.sum()-C0.sum())*px,
        'Net_Upper_ha':(U1.sum()-L0.sum())*px,'Turnover_Central_ha':(gain_c.sum()+loss_c.sum())*px,
        'Envelope_Type':'SONGHAN-connected masks; inter-model SD and threshold sensitivity; not confidence interval'})
uncertainty_change_df=pd.DataFrame(unc_change)
save_csv(uncertainty_change_df,os.path.join(TABLE_DIR,'Q1_V10_Table_FiveYear_LongTerm_Uncertainty_Envelope.csv'))
uncertainty_trend_df=pd.DataFrame()
if len(uncertainty_area_df)>=MIN_VALID_YEARS_TREND:
    q=uncertainty_area_df.sort_values('Year'); rows=[]
    for col in ['Area_Lower_ha','Area_Central_ha','Area_Upper_ha']:
        sl=theilslopes(q[col].to_numpy(float),q.Year.to_numpy(float),alpha=.95)
        rows.append({'Series':col,'Sen_Slope_ha_per_year':float(sl.slope),'Sen_Low':float(sl.low_slope),'Sen_High':float(sl.high_slope)})
    uncertainty_trend_df=pd.DataFrame(rows)
save_csv(uncertainty_trend_df,os.path.join(TABLE_DIR,'Q1_V10_Table_Trend_Uncertainty_Envelope.csv'))
fig,ax=plt.subplots(figsize=(7.2,3.8))
q=uncertainty_area_df.sort_values('Year')
qe=q.set_index('Year')  # observed-year bounds joined; no new calendar rows
ax.fill_between(qe.index,qe.Area_Lower_ha,qe.Area_Upper_ha,color='#56B4E9',alpha=.3,label='Sensitivity envelope (joined observed years)')
plot_observed_years(ax,q.Year,q.Area_Central_ha,'o-',color='black',ms=3,lw=1.1,label='Connected annual water')
ax.set(xlabel='Year',ylabel='River-connected water area (ha)'); ax.legend(frameon=False); ax.grid(ls=':',alpha=.3)
save_figure(fig,'Q1_V10_Fig22_Connected_Area_Uncertainty_Envelope',folder=SUPP_DIR); plt.show()
if not uncertainty_change_df.empty:
    q=uncertainty_change_df[uncertainty_change_df.Interval.isin([f'{a}-{b}' for a,b in FIVE_YEAR_INTERVALS])].copy()
    if not q.empty:
        x=np.arange(len(q)); fig,ax=plt.subplots(figsize=(8.2,4.0))
        ax.errorbar(x-.08,q.Gain_Central_ha,yerr=np.vstack([q.Gain_Central_ha-q.Gain_Lower_ha,
                    q.Gain_Upper_ha-q.Gain_Central_ha]),fmt='o',color='#0072B2',capsize=3,label='Connected gain')
        ax.errorbar(x+.08,-q.Loss_Central_ha,yerr=np.vstack([q.Loss_Upper_ha-q.Loss_Central_ha,
                    q.Loss_Central_ha-q.Loss_Lower_ha]),fmt='o',color='#D55E00',capsize=3,label='Connected loss')
        ax.axhline(0,color='black',lw=.7); ax.set_xticks(x); ax.set_xticklabels(q.Interval)
        ax.set(xlabel='Fixed 5-year interval',ylabel='Area (ha; loss negative)')
        ax.legend(frameon=False); ax.grid(ls=':',alpha=.3)
        save_figure(fig,'Q1_V10_Fig23_FiveYear_Change_Uncertainty_Envelope',folder=FIG_DIR); plt.show()
display(uncertainty_area_df.head()); display(uncertainty_change_df)

# ==============================================================================
# 19F. ACQUISITION CONSISTENCY + LAGGED DRIVERS + INTERVENTIONS + OPTIONAL REACHES
# ==============================================================================
# A. Raster/acquisition QC -------------------------------------------------------
def raster_support_row(year):
    with rasterio.open(annual_raster_path(int(year))) as src:
        tags=src.tags()
        row=next(r for r in support_rows if r['Year']==int(year))
        return {'Year':int(year),'Raster_Status':'ok','Raster_CRS':str(src.crs),
            'Raster_Width':src.width,'Raster_Height':src.height,
            'Valid_Pixel_Fraction':row['Valid_Domain_Fraction'],
            'Support_Domain':'annual observed support within the fixed SONGHAN study domain',
            'Study_Domain_Source':DOMAIN_SOURCE,
            'Input_Support_QC_Status':row['Annual_Input_QC_Status'],
            'Annual_Seed_Valid_Fraction':row['Valid_Seed_Fraction'],
            'Common_Seed_Valid_Fraction':COMMON_SEED_VALID_FRACTION,
            'Common_Valid_Fraction':float(common_fraction),
            'Tag_Sensor':tags.get('Sensor',tags.get('sensor',tags.get('SPACECRAFT_ID',np.nan))),
            'Tag_Date':tags.get('Date',tags.get('date',tags.get('DATE_ACQUIRED',np.nan)))}

raster_support_df=pd.DataFrame([raster_support_row(y) for y in ANALYSIS_YEARS])
acquisition_qc_df=raster_support_df.copy()
if os.path.exists(ACQUISITION_METADATA_CSV):
    ext=pd.read_csv(ACQUISITION_METADATA_CSV)
    if 'Year' not in ext.columns: raise ValueError('ACQUISITION_METADATA_CSV must contain Year.')
    ext['Year']=pd.to_numeric(ext.Year,errors='coerce').astype('Int64')
    acquisition_qc_df=acquisition_qc_df.merge(ext.dropna(subset=['Year']).assign(Year=lambda z:z.Year.astype(int)),on='Year',how='left')

# Merge inference reliability.
if 'annual_inference_qc' in globals() and not annual_inference_qc.empty:
    cols=[c for c in ['Year','AOA_Coverage','Mean_Model_SD','Mean_Entropy','Valid_Pixels'] if c in annual_inference_qc.columns]
    acquisition_qc_df=acquisition_qc_df.merge(annual_inference_qc[cols],on='Year',how='left',suffixes=('','_Inference'))
acquisition_qc_df['Flag_Low_Common_Support'] = not COMMON_COVERAGE_OK  # diagnostic only
acquisition_qc_df['Flag_Common_Seed_Support_Incomplete'] = COMMON_SEED_VALID_FRACTION < 1.0
acquisition_qc_df['Flag_Low_Valid_Fraction']=pd.to_numeric(acquisition_qc_df.get('Valid_Pixel_Fraction'),errors='coerce') < MIN_VALID_PIXEL_FRACTION
if 'AOA_Coverage' in acquisition_qc_df.columns:
    acquisition_qc_df['Flag_Low_AOA']=pd.to_numeric(acquisition_qc_df.AOA_Coverage,errors='coerce') < MIN_AOA_COVERAGE_FLAG
else:
    acquisition_qc_df['Flag_Low_AOA']=np.nan
acquisition_qc_df['Metadata_Has_DOY']=('Median_DOY' in acquisition_qc_df.columns) & acquisition_qc_df.get('Median_DOY',pd.Series(np.nan,index=acquisition_qc_df.index)).notna()
acquisition_qc_df['Metadata_Has_Sensor']=(
    acquisition_qc_df.get('Sensor',pd.Series(np.nan,index=acquisition_qc_df.index)).notna() |
    acquisition_qc_df.get('Tag_Sensor',pd.Series(np.nan,index=acquisition_qc_df.index)).notna()
)
save_csv(acquisition_qc_df,os.path.join(TABLE_DIR,'Q1_V10_Table_Acquisition_and_Support_QC.csv'))

# B. Lagged driver analysis ------------------------------------------------------
response_state=annual_state_df[['Year']+[c for c in ['Water_Area_ha','Water_Perimeter_km','Sinuosity','Fragmentation_Index'] if c in annual_state_df.columns]].copy()
if 'turnover_df' in globals() and not turnover_df.empty:
    trn=annual_only_turnover_df.rename(columns={'To_Year':'Year'})
    add=[c for c in ['Year','Gain_ha','Loss_ha','Turnover_ha','Net_Area_Change_ha'] if c in trn.columns]
    response_state=response_state.merge(trn[add],on='Year',how='left')

driver_lag_df=pd.DataFrame([{'Status':'NOT_RUN','Reason':'Annual driver CSV not supplied.'}])
driver_hac_df=pd.DataFrame([{'Status':'NOT_RUN','Reason':'DRIVER_MODEL_COLUMNS is empty or driver CSV not supplied.'}])
if os.path.exists(DRIVER_CSV):
    drv=pd.read_csv(DRIVER_CSV)
    if 'Year' not in drv.columns: raise ValueError('DRIVER_CSV must contain Year.')
    drv['Year']=pd.to_numeric(drv.Year,errors='coerce')
    drv=drv.dropna(subset=['Year']).copy(); drv['Year']=drv.Year.astype(int)
    driver_cols=[c for c in drv.columns if c!='Year' and pd.api.types.is_numeric_dtype(drv[c])]
    response_cols=[c for c in response_state.columns if c!='Year' and pd.api.types.is_numeric_dtype(response_state[c])]
    rows=[]
    for resp in response_cols:
        for dc in driver_cols:
            for lag in DRIVER_LAGS_YEARS:
                dlag=drv[['Year',dc]].copy(); dlag['Year']=dlag['Year']+int(lag)
                q=response_state[['Year',resp]].merge(dlag,on='Year',how='inner').dropna()
                if len(q)>=DRIVER_MIN_N and q[resp].nunique()>2 and q[dc].nunique()>2:
                    rho,p=spearmanr(q[resp],q[dc])
                    rows.append({'Response':resp,'Driver':dc,'Driver_Lead_Years':int(lag),'N':len(q),'Spearman_rho':float(rho),'p_value':float(p)})
    driver_lag_df=pd.DataFrame(rows)
    if not driver_lag_df.empty:
        driver_lag_df['q_value']=fdr_column(driver_lag_df.p_value)
        save_csv(driver_lag_df,os.path.join(TABLE_DIR,'Q1_V10_Table_Lagged_Driver_Associations.csv'))

    # Confirmatory multivariable standardized regression only when explicitly specified.
    model_cols=[c for c in DRIVER_MODEL_COLUMNS if c in driver_cols]
    if model_cols and len(model_cols)<=4:
        hrows=[]
        merged=response_state.merge(drv[['Year']+model_cols],on='Year',how='inner')
        for resp in response_cols:
            q=merged[['Year',resp]+model_cols].dropna().copy()
            if len(q) < max(12, 3*len(model_cols)+3): continue
            Yv=(q[resp]-q[resp].mean())/(q[resp].std(ddof=1)+1e-12)
            Xv=q[model_cols].copy()
            Xv=(Xv-Xv.mean())/(Xv.std(ddof=1)+1e-12)
            Xv=sm.add_constant(Xv)
            fit=sm.OLS(Yv,Xv).fit(cov_type='HAC',cov_kwds={'maxlags':DRIVER_HAC_MAXLAGS})
            for dc in model_cols:
                hrows.append({'Response':resp,'Driver':dc,'N':len(q),'Std_Beta':fit.params.get(dc,np.nan),'SE_HAC':fit.bse.get(dc,np.nan),'p_value':fit.pvalues.get(dc,np.nan),'R2':fit.rsquared})
        driver_hac_df=pd.DataFrame(hrows) if hrows else pd.DataFrame([{'Status':'INSUFFICIENT','Reason':'Insufficient complete cases for specified multivariable driver model.'}])
        if 'p_value' in driver_hac_df.columns:
            driver_hac_df['q_value']=fdr_column(driver_hac_df.p_value)
        save_csv(driver_hac_df,os.path.join(TABLE_DIR,'Q1_V10_Table_Driver_HAC_Regression.csv'))
else:
    save_csv(driver_lag_df,os.path.join(TABLE_DIR,'Q1_V10_Table_Lagged_Driver_Associations.csv'))

# C. Intervention timeline -------------------------------------------------------
intervention_df=pd.DataFrame([{'Status':'NOT_RUN','Reason':'Intervention timeline not supplied.'}])
if os.path.exists(INTERVENTION_CSV):
    intervention_df=pd.read_csv(INTERVENTION_CSV)
    if 'Year' not in intervention_df.columns: raise ValueError('INTERVENTION_CSV must contain Year.')
    intervention_df['Year']=pd.to_numeric(intervention_df.Year,errors='coerce')
    intervention_df=intervention_df.dropna(subset=['Year']).copy(); intervention_df['Year']=intervention_df.Year.astype(int)
    save_csv(intervention_df,os.path.join(TABLE_DIR,'Q1_V10_Table_Intervention_Timeline.csv'))

# D. Optional fixed-reach summaries ---------------------------------------------
reach_annual_df=pd.DataFrame([{'Status':'NOT_RUN','Reason':'Fixed reach polygons not supplied.'}])
reach_fiveyear_df=pd.DataFrame()
if os.path.exists(REACHES_SHP):
    reaches=gpd.read_file(REACHES_SHP).to_crs(WORK_CRS)
    reaches=reaches[reaches.geometry.notna() & ~reaches.geometry.is_empty].copy().reset_index(drop=True)
    if 'Reach_ID' not in reaches.columns: reaches['Reach_ID']=np.arange(1,len(reaches)+1)
    if 'Reach_Name' not in reaches.columns: reaches['Reach_Name']=reaches.Reach_ID.astype(str)
    ar=[]
    for yy,gwater in annual_water.items():
        for _,r in reaches.iterrows():
            inter=gwater.intersection(r.geometry)
            ar.append({'Year':int(yy),'Reach_ID':r.Reach_ID,'Reach_Name':r.Reach_Name,'Water_Area_ha':inter.area/10000})
    reach_annual_df=pd.DataFrame(ar)
    save_csv(reach_annual_df,os.path.join(TABLE_DIR,'Q1_V10_Table_Reach_Annual_WaterArea.csv'))
    fr=[]
    for y0,y1 in FIVE_YEAR_INTERVALS:
        if y0 not in annual_water or y1 not in annual_water: continue
        rr=geom_pair_metrics(annual_water[y0],annual_water[y1],y0,y1)
        for _,r in reaches.iterrows():
            fr.append({
                'Interval':f'{y0}-{y1}','Reach_ID':r.Reach_ID,'Reach_Name':r.Reach_Name,
                'Gain_ha':rr['Gain_geom'].intersection(r.geometry).area/10000,
                'Loss_ha':rr['Loss_geom'].intersection(r.geometry).area/10000,
                'Persistent_ha':rr['Stable_geom'].intersection(r.geometry).area/10000
            })
    reach_fiveyear_df=pd.DataFrame(fr)
    if not reach_fiveyear_df.empty:
        reach_fiveyear_df['Net_Change_ha']=reach_fiveyear_df.Gain_ha-reach_fiveyear_df.Loss_ha
        reach_fiveyear_df['Turnover_ha']=reach_fiveyear_df.Gain_ha+reach_fiveyear_df.Loss_ha
        save_csv(reach_fiveyear_df,os.path.join(TABLE_DIR,'Q1_V10_Table_Reach_FiveYear_Change.csv'))

# E. Context figures -------------------------------------------------------------
if not acquisition_qc_df.empty:
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.0),constrained_layout=True)
    plot_observed_years(axes[0],acquisition_qc_df.Year,acquisition_qc_df.Valid_Pixel_Fraction,'o-',ms=3,lw=1.2)
    axes[0].axhline(MIN_VALID_PIXEL_FRACTION,ls='--',lw=1)
    axes[0].set(xlabel='Year',ylabel='Valid raster fraction',title='Annual raster support'); axes[0].grid(ls=':',alpha=.3); panel_label(axes[0],'A')
    if 'AOA_Coverage' in acquisition_qc_df.columns:
        plot_observed_years(axes[1],acquisition_qc_df.Year,acquisition_qc_df.AOA_Coverage,'o-',ms=3,lw=1.2)
        axes[1].axhline(MIN_AOA_COVERAGE_FLAG,ls='--',lw=1)
        axes[1].set(xlabel='Year',ylabel='AOA coverage',title='Applicability support'); axes[1].grid(ls=':',alpha=.3)
    panel_label(axes[1],'B')
    save_figure(fig,'Q1_V10_Fig24_Acquisition_and_Inference_Support',folder=SUPP_DIR); plt.show()

if 'q_value' in driver_lag_df.columns and not driver_lag_df.empty:
    sig=driver_lag_df[driver_lag_df.q_value<=FDR_ALPHA].copy()
    if not sig.empty:
        top=sig.sort_values('q_value').head(30)
        top['DriverLag']=top.Driver.astype(str)+' (lead '+top.Driver_Lead_Years.astype(str)+'y)'
        piv=top.pivot_table(index='Response',columns='DriverLag',values='Spearman_rho',aggfunc='first')
        fig,ax=plt.subplots(figsize=(max(8,.45*piv.shape[1]+4),max(4,.45*piv.shape[0]+2)),constrained_layout=True)
        sns.heatmap(piv,cmap='vlag',center=0,vmin=-1,vmax=1,annot=True,fmt='.2f',ax=ax,cbar_kws={'label':'Spearman ρ'})
        ax.set_title('FDR-significant lagged driver associations',loc='left'); ax.set_xlabel('Driver and lead'); ax.set_ylabel('Planform response')
        save_figure(fig,'Q1_V10_Fig25_Lagged_Driver_Associations',folder=SUPP_DIR); plt.show()

if not intervention_df.empty and 'Year' in intervention_df.columns and 'Water_Area_ha' in annual_state_df.columns:
    fig,ax=plt.subplots(figsize=(11,4.5),constrained_layout=True)
    plot_observed_years(ax,annual_state_df.Year,annual_state_df.Water_Area_ha,'o-',ms=3,lw=1.2,label='Water area')
    for _,r in intervention_df.iterrows():
        ax.axvline(int(r.Year),ls='--',lw=.8,alpha=.7)
        lab=str(r.get('Event','event'))
        ax.text(int(r.Year),ax.get_ylim()[1],lab,rotation=90,va='top',ha='right',fontsize=7)
    ax.set(xlabel='Year',ylabel='Water area (ha)',title='Planform time series with documented interventions')
    ax.grid(ls=':',alpha=.3)
    save_figure(fig,'Q1_V10_Fig26_Intervention_Timeline',folder=SUPP_DIR); plt.show()

display(acquisition_qc_df.head())
if 'q_value' in driver_lag_df.columns: display(driver_lag_df.sort_values('q_value').head(20))
if not reach_fiveyear_df.empty: display(reach_fiveyear_df.head())

# ==============================================================================
# 20. RECOMPUTE SONGHAN TOPOLOGY FOR EVERY THRESHOLD, MMU, AND CONNECTIVITY
# ==============================================================================
threshold_sens_df=pd.DataFrame(); mmu_df=pd.DataFrame(); topology_sens_df=pd.DataFrame()
if RUN_THRESHOLD_SENSITIVITY:
    # Include the deployment threshold exactly, even near 0 or 1.
    offsets=np.round(np.arange(-.20,.201,.05),8)
    threshold_grid=np.unique(np.clip(FINAL_THRESHOLD+offsets,.01,.99))
    threshold_grid=np.unique(np.r_[threshold_grid,float(FINAL_THRESHOLD)])
    rows=[]
    for yy in YEARS:
        p,_,_,_,_=read_raw_predictions(yy)
        for tt in threshold_grid:
            kept,info=connected_water(p>=tt,valid=YEAR_VALID_MASKS[int(yy)] & np.isfinite(p))
            rows.append({'Year':int(yy),'Threshold':float(tt),'Water_Area_ha':kept.sum()*PIXEL_AREA_M2/10000,
                         'Connected_Components':info['Seeded_Components'],'Connectivity':RIVER_CONNECTIVITY})
    threshold_sens_df=pd.DataFrame(rows)
    save_csv(threshold_sens_df,os.path.join(SUPP_DIR,'Q1_V10_Threshold_Sensitivity_Annual_Area.csv'))
if RUN_MMU_SENSITIVITY:
    rows=[]
    for yy in YEARS:
        p,_,_,_,_=read_raw_predictions(yy)
        for px in MMU_PIXELS:
            kept,info=connected_water(p>=FINAL_THRESHOLD,valid=YEAR_VALID_MASKS[int(yy)] & np.isfinite(p),min_pixels=px)
            rows.append({'Year':int(yy),'MMU_pixels':px,'MMU_m2':px*PIXEL_AREA_M2,
                         'Water_Area_ha':kept.sum()*PIXEL_AREA_M2/10000,'Connected_Components':info['Seeded_Components']})
    mmu_df=pd.DataFrame(rows)
    save_csv(mmu_df,os.path.join(SUPP_DIR,'Q1_V10_MMU_Sensitivity_Annual_Area.csv'))
rows=[]
for yy in YEARS:
    p,_,_,_,_=read_raw_predictions(yy)
    for rule in (4,8):
        kept,info=connected_water(p>=FINAL_THRESHOLD,valid=YEAR_VALID_MASKS[int(yy)] & np.isfinite(p),connectivity=rule)
        rows.append({'Year':int(yy),'Connectivity':rule,'Water_Area_ha':kept.sum()*PIXEL_AREA_M2/10000,
                     'Connected_Components':info['Seeded_Components'],
                     'Excluded_Area_ha':info['Excluded_Water_Pixels']*PIXEL_AREA_M2/10000})
topology_sens_df=pd.DataFrame(rows)
save_csv(topology_sens_df,os.path.join(SUPP_DIR,'Q1_V10_Connectivity_4_vs_8_Sensitivity.csv'))
fig,axes=plt.subplots(1,2,figsize=(10,3.8))
q=annual_inference_qc
plot_observed_years(axes[0],q.Year,q.Connected_Area_ha,'o-',ms=3,label='Retained river water')
plot_observed_years(axes[0],q.Year,q.Excluded_Detached_Area_ha,'o-',ms=3,label='Excluded water (audit only)')
axes[0].set(xlabel='Year',ylabel='Area (ha)'); axes[0].legend(frameon=False)
for rule,sub in topology_sens_df.groupby('Connectivity'):
    plot_observed_years(axes[1],sub.Year,sub.Water_Area_ha,'o-',ms=3,label=f'{rule}-neighbour topology')
axes[1].set(xlabel='Year',ylabel='Connected water area (ha)'); axes[1].legend(frameon=False)
for ax in axes: ax.grid(ls=':',alpha=.3)
save_figure(fig,'Q1_V10_Fig28_SONGHAN_Connectivity_Audit',folder=SUPP_DIR); plt.show()

# ==============================================================================
# 21. OPTIONAL ANNUAL PLANFORM REGIMES (NO TRANSECTS)
# ==============================================================================
if RUN_ANNUAL_REGIME_CLUSTERING:
    regime_cols=[c for c in [
        'Water_Area_ha','Water_Perimeter_km','N_Polygon_Components',
        'Largest_Component_Fraction','Fragmentation_Index',
        'Annual_Centerline_km','Sinuosity'
    ] if c in annual_state_df.columns]
    rg=annual_state_df[['Year']+regime_cols].dropna().copy()
    if len(rg)>=10 and len(regime_cols)>=3:
        Z=StandardScaler().fit_transform(rg[regime_cols])
        candidates=[]
        for k in range(REGIME_K_MIN,min(REGIME_K_MAX,len(rg)-1)+1):
            km=KMeans(n_clusters=k,random_state=RANDOM_SEED,n_init=50).fit(Z)
            sil=silhouette_score(Z,km.labels_)
            candidates.append((sil,k,km))
        _,best_k,best_km=max(candidates,key=lambda z:z[0])
        rg['Regime']=best_km.labels_.astype(int)+1
        save_csv(rg,os.path.join(SUPP_DIR,'Q1_V10_Annual_Planform_Regimes.csv'))
        print('Selected annual regime K:',best_k)
    else:
        print('Annual regime clustering skipped: insufficient complete annual data.')

# ==============================================================================
# 22. Q1 FIGURE SET A — STABLE DEPLOYMENT MODEL PERFORMANCE
# ==============================================================================
# Main manuscript figures intentionally show only candidate models that were prespecified before
# outer evaluation, plus the eligible-model ensemble.
if 'ensemble_folds_df' not in globals() or 'plot_oof' not in globals():
    if '_build_outer_ensemble_outputs' not in globals():
        raise RuntimeError('Outer ensemble objects are missing. Run Cell 9B after Model Stability QC.')
    _build_outer_ensemble_outputs()
main_individual = nested_folds_df[nested_folds_df.Model.isin(DEPLOYMENT_MODEL_NAMES)].copy()
perf_all = pd.concat([main_individual, ensemble_folds_df], ignore_index=True, sort=False)
model_order = [m for m in DEPLOYMENT_MODEL_NAMES if m in perf_all.Model.unique()]
if 'Ensemble' in perf_all.Model.unique():
    model_order += ['Ensemble']

metric_specs=[
    ('ROC_AUC','ROC–AUC'),('Average_Precision','Average precision'),
    ('Brier','Brier score'),('ECE','ECE'),('F1','F1 score'),('MCC','MCC')
]

fig,axes=plt.subplots(2,3,figsize=(12.0,7.0),constrained_layout=True)
for k,((metric,label),ax) in enumerate(zip(metric_specs,axes.ravel())):
    pal={m:FIGURE_PALETTE.get(m,'0.5') for m in model_order}
    violin_box_jitter(ax,perf_all,'Model',metric,order=model_order,palette=pal,ylabel=label)
    ax.tick_params(axis='x',rotation=25)
    ax.grid(axis='y',ls=':',alpha=.30)
    panel_label(ax,chr(65+k))
fig.suptitle('Outer-spatial performance of retained models (XGBoost excluded)',fontsize=11.5,fontweight='bold')
save_figure(fig,'Q1_V10_Fig01_ModelPerformance_ViolinBox')
plt.show()

# Forest-style mean and observed fold range for primary discrimination metrics.
summary_all=summarize_outer_metrics(perf_all)
fig,axes=plt.subplots(1,2,figsize=(9.2,3.8),constrained_layout=True)
for j,(metric,label) in enumerate([('ROC_AUC','ROC–AUC'),('Average_Precision','Average precision')]):
    ax=axes[j]
    sub=summary_all.set_index('Model').reindex(model_order).reset_index()
    yloc=np.arange(len(sub))
    mean=sub[f'{metric}_Mean'].to_numpy(float)
    lo=sub[f'{metric}_FoldMin'].to_numpy(float); hi=sub[f'{metric}_FoldMax'].to_numpy(float)
    # CI limits for bounded discrimination metrics are clipped to [0, 1].
    lo_plot=np.clip(lo,0,1); hi_plot=np.clip(hi,0,1)
    xerr=np.vstack([np.maximum(mean-lo_plot,0),np.maximum(hi_plot-mean,0)])
    for ii,row in sub.iterrows():
        col=FIGURE_PALETTE.get(row.Model,'0.35')
        ax.errorbar(mean[ii],yloc[ii],xerr=xerr[:,ii:ii+1],fmt='o',ms=5,capsize=3,color=col,lw=1.2)
    ax.set_yticks(yloc); ax.set_yticklabels(sub.Model)
    ax.invert_yaxis(); ax.set_xlabel(label)

    # Publication-focused x-axis: show the interval actually occupied by the
    # model means/observed fold ranges instead of forcing a 0–1 axis.
    finite_bounds=np.concatenate([lo_plot[np.isfinite(lo_plot)],hi_plot[np.isfinite(hi_plot)]])
    if finite_bounds.size:
        data_min=float(np.nanmin(finite_bounds)); data_max=float(np.nanmax(finite_bounds))
        span=max(data_max-data_min,0.02)
        pad=max(0.012,0.18*span)
        xmin=max(0.0,data_min-pad); xmax=min(1.0,data_max+pad)
        min_width=0.08
        if xmax-xmin < min_width:
            mid=0.5*(xmin+xmax)
            xmin=max(0.0,mid-min_width/2); xmax=min(1.0,mid+min_width/2)
            if xmax-xmin < min_width:
                if xmin <= 0: xmax=min(1.0,min_width)
                elif xmax >= 1: xmin=max(0.0,1-min_width)
        step=0.02
        xmin=max(0.0,np.floor(xmin/step)*step)
        xmax=min(1.0,np.ceil(xmax/step)*step)
        ax.set_xlim(xmin,xmax)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=5))
    else:
        ax.set_xlim(0.5,1.0)
    ax.grid(axis='x',ls=':',alpha=.3)
    panel_label(ax,chr(65+j))
fig.suptitle('Mean outer-spatial discrimination with observed fold range (retained models)',fontsize=11.2,fontweight='bold')
save_figure(fig,'Q1_V10_Fig02_ModelPerformance_ForestCI')
plt.show()

# ==============================================================================
# 23. Q1 FIGURE SET B — ROC/PR/CALIBRATION + RIDGELINE PROBABILITIES
# ==============================================================================
fig,axes=plt.subplots(2,2,figsize=(9.5,8.0),constrained_layout=True)

fpr,tpr,_=roc_curve(y_plot,p_plot)
axes[0,0].plot(fpr,tpr,lw=1.8,color=FIGURE_PALETTE['Ensemble'])
axes[0,0].plot([0,1],[0,1],'--',lw=1,color='0.55')
axes[0,0].text(.97,.05,f'AUC = {roc_auc_score(y_plot,p_plot):.3f}',ha='right',va='bottom',transform=axes[0,0].transAxes)
axes[0,0].set(xlabel='False positive rate',ylabel='True positive rate')
panel_label(axes[0,0],'A')

prec,rec,_=precision_recall_curve(y_plot,p_plot)
axes[0,1].plot(rec,prec,lw=1.8,color=FIGURE_PALETTE['Ensemble'])
axes[0,1].axhline(y_plot.mean(),ls='--',lw=1,color='0.55')
axes[0,1].text(.03,.05,f'AP = {average_precision_score(y_plot,p_plot):.3f}',ha='left',va='bottom',transform=axes[0,1].transAxes)
axes[0,1].set(xlabel='Recall',ylabel='Precision')
panel_label(axes[0,1],'B')

bins=np.linspace(0,1,ECE_BINS+1); xs=[]; ys=[]; ns=[]
for lo,hi in zip(bins[:-1],bins[1:]):
    m=(p_plot>=lo)&((p_plot<hi) if hi<1 else (p_plot<=hi))
    if m.any():
        xs.append(p_plot[m].mean()); ys.append(y_plot[m].mean()); ns.append(m.sum())
axes[1,0].plot(xs,ys,'o-',lw=1.5,color=FIGURE_PALETTE['Ensemble'])
axes[1,0].plot([0,1],[0,1],'--',lw=1,color='0.55')
axes[1,0].set(xlabel='Mean predicted probability',ylabel='Observed frequency',xlim=(0,1),ylim=(0,1))
panel_label(axes[1,0],'C')

prob_df=plot_oof.copy()
prob_df['Class']=prob_df.y_true.map({0:'Land / non-water',1:'Water'})
sns.kdeplot(data=prob_df,x='Ensemble_Prob',hue='Class',fill=True,common_norm=False,alpha=.35,ax=axes[1,1])
axes[1,1].axvline(0.5,ls='--',lw=1,color='0.45')
axes[1,1].set(xlabel='Calibrated ensemble probability',ylabel='Density',xlim=(0,1))
panel_label(axes[1,1],'D')
save_figure(fig,'Q1_V10_Fig03_ROC_PR_Calibration_Probability')
plt.show()

# Ridgeline distributions by model, separately for true non-water and true water.
ridge_rows=[]
for _,r in nested_plot_preds_df.iterrows():
    ridge_rows.append({'Model':r.Model,'y_true':int(r.y_true),'Probability':float(r.prob_calibrated)})
for _,r in pivot.iterrows():
    ridge_rows.append({'Model':'Ensemble','y_true':int(r.y_true),'Probability':float(r.Ensemble_Prob)})
ridge_df=pd.DataFrame(ridge_rows)

fig,axes=plt.subplots(1,2,figsize=(10.2,4.8),constrained_layout=True)
ridge_density(axes[0],ridge_df[ridge_df.y_true==0],'Model','Probability',model_order,xlim=(0,1),xlabel='Calibrated probability',title='True class: non-water')
ridge_density(axes[1],ridge_df[ridge_df.y_true==1],'Model','Probability',model_order,xlim=(0,1),xlabel='Calibrated probability',title='True class: water')
panel_label(axes[0],'A'); panel_label(axes[1],'B')
save_figure(fig,'Q1_V10_Fig04_Probability_Ridgelines')
plt.show()

# ==============================================================================
# 24. Q1 FIGURE SET C — VALIDATION DESIGN, ABLATION, SHAP
# ==============================================================================
# Random CV is diagnostic only; buffered spatial CV remains the primary estimate.
spatial_for_compare=nested_folds_df.copy(); spatial_for_compare['CV_Design']='Buffered spatial CV'
random_for_compare=random_diag_df.copy(); random_for_compare['CV_Design']='Random CV'
cv_comp=pd.concat([random_for_compare,spatial_for_compare],ignore_index=True,sort=False)

fig,axes=plt.subplots(1,2,figsize=(9.8,4.0),constrained_layout=True)
for j,(metric,label) in enumerate([('ROC_AUC','ROC–AUC'),('Average_Precision','Average precision')]):
    ax=axes[j]
    sns.violinplot(data=cv_comp,x='Model',y=metric,hue='CV_Design',cut=0,inner=None,linewidth=.8,alpha=.50,ax=ax)
    sns.boxplot(data=cv_comp,x='Model',y=metric,hue='CV_Design',width=.28,showfliers=False,
                boxprops={'facecolor':'white','alpha':.85},ax=ax)
    # Remove duplicate legends created by overlays.
    handles,labels=ax.get_legend_handles_labels(); n=len(pd.unique(cv_comp.CV_Design))
    ax.legend(handles[:n],labels[:n],frameon=False,loc='best')
    ax.set_xlabel(''); ax.set_ylabel(label); ax.tick_params(axis='x',rotation=20); ax.grid(axis='y',ls=':',alpha=.3)
    panel_label(ax,chr(65+j))
save_figure(fig,'Q1_V10_Fig05_RandomVsBufferedSpatialCV',folder=SUPP_DIR)
plt.show()

if 'ablation_df' in globals() and not ablation_df.empty:
    fig,axes=plt.subplots(1,2,figsize=(9.8,4.0),constrained_layout=True)
    for j,(metric,label) in enumerate([('ROC_AUC','ROC–AUC'),('Brier','Brier score')]):
        violin_box_jitter(axes[j],ablation_df,'Feature_Set',metric,order=list(pd.unique(ablation_df.Feature_Set)),ylabel=label)
        axes[j].tick_params(axis='x',rotation=20); axes[j].grid(axis='y',ls=':',alpha=.3)
        panel_label(axes[j],chr(65+j))
    save_figure(fig,'Q1_V10_Fig06_FeatureAblation',folder=SUPP_DIR)
    plt.show()

if 'shap_df' in globals() and not shap_df.empty:
    heat=shap_df.pivot_table(index='Model',columns='Feature',values='Normalized_MeanAbsSHAP').reindex(DEPLOYMENT_MODEL_NAMES)
    ens_imp_plot=heat.mean(axis=0).sort_values(ascending=True)
    fig,axes=plt.subplots(1,2,figsize=(10.4,4.2),gridspec_kw={'width_ratios':[1.25,1]},constrained_layout=True)
    sns.heatmap(heat,cmap='viridis',ax=axes[0],cbar_kws={'label':'Normalized mean |SHAP|'})
    axes[0].set_xlabel(''); axes[0].set_ylabel('')
    axes[1].barh(ens_imp_plot.index,ens_imp_plot.values,color='0.35')
    axes[1].set_xlabel('Ensemble mean normalized |SHAP|')
    panel_label(axes[0],'A'); panel_label(axes[1],'B')
    save_figure(fig,'Q1_V10_Fig07_SHAP_Consensus',folder=SUPP_DIR)
    plt.show()

# ==============================================================================
# 25. Q1 FIGURE SET D — ANNUAL PLANFORM DYNAMICS + CHANGE POINTS
# ==============================================================================
def trend_row(var):
    sub=trend_df[trend_df.Variable==var]
    return None if sub.empty else sub.iloc[0]

def cp_row(var):
    sub=change_point_df[change_point_df.Variable==var]
    return None if sub.empty else sub.iloc[0]

def plot_series_with_sen(ax, df, var, ylabel, label_letter):
    d=df[['Year',var]].dropna().sort_values('Year')
    plot_observed_years(ax,d.Year,d[var],'-o',lw=1.25,ms=3.2,color='0.20')
    tr=trend_row(var)
    if tr is not None and np.isfinite(tr.sen_slope):
        x0=float(d.Year.min()); y0=float(np.nanmedian(d[var] - tr.sen_slope*d.Year))
        xx=np.array([d.Year.min(),d.Year.max()],float)
        ax.plot(xx,y0+tr.sen_slope*xx,'--',lw=1.5,color='#0072B2',
                label=f"Sen slope = {tr.sen_slope:.3g}; q = {tr.q_value:.3g}" if np.isfinite(tr.q_value) else f"Sen slope = {tr.sen_slope:.3g}")
    cp=cp_row(var)
    if cp is not None and bool(cp.significant_FDR) and np.isfinite(cp.cp_year):
        ax.axvline(cp.cp_year,ls=':',lw=1.4,color='#D55E00',label=f'Pettitt: {int(cp.cp_year)}')
    ax.set_xlabel('Year'); ax.set_ylabel(ylabel); ax.grid(ls=':',alpha=.28)
    if len(ax.get_legend_handles_labels()[0]): ax.legend(frameon=False,fontsize=7)
    panel_label(ax,label_letter)

fig,axes=plt.subplots(2,2,figsize=(11.0,7.2),constrained_layout=True)
plot_series_with_sen(axes[0,0],annual_state_df,'Water_Area_ha','Water area (ha)','A')
plot_series_with_sen(axes[0,1],annual_state_df,'Water_Perimeter_km','Water perimeter (km)','B')
plot_series_with_sen(axes[1,0],annual_state_df,'N_Polygon_Components','Polygon components','C')
plot_series_with_sen(axes[1,1],annual_state_df,'Sinuosity','Sinuosity','D')
save_figure(fig,'Q1_V10_Fig08_AnnualPlanform_Trends')
plt.show()

# Every adjacent observed interval is shown. Rate = endpoint total / elapsed calendar years.
# Tables still distinguish annual observed changes from multi-year endpoint changes.
if not observed_interval_turnover_df.empty:
    q=observed_interval_turnover_df.sort_values('To_Year').copy()
    dt=q.Interval_Years.to_numpy(float)
    fig,axes=plt.subplots(2,1,figsize=(10.2,6.4),sharex=True,constrained_layout=True)
    axes[0].bar(q.To_Year,q.Gain_ha/dt,label='Endpoint gain / interval years',alpha=.8)
    axes[0].bar(q.To_Year,-q.Loss_ha/dt,label='Endpoint loss / interval years',alpha=.8)
    axes[0].axhline(0,color='.25',lw=.8); axes[0].set_ylabel('Endpoint rate (ha/year)')
    axes[0].legend(frameon=False); axes[0].grid(axis='y',ls=':',alpha=.3); panel_label(axes[0],'A')
    plot_observed_years(axes[1],q.To_Year,q.Turnover_ha/dt,'o-',ms=3,lw=1.2,label='Endpoint turnover rate')
    plot_observed_years(axes[1],q.To_Year,q.Net_Area_Change_ha/dt,'s--',ms=3,lw=1.1,label='Endpoint net rate')
    gaps=q.Interval_Years>1
    if gaps.any():
        axes[1].scatter(q.loc[gaps,'To_Year'],(q.Turnover_ha/dt)[gaps],s=65,facecolors='none',
                        edgecolors='#D55E00',label='Interval spans missing years',zorder=5)
    axes[1].set(xlabel='Actual end year of observed interval',ylabel='Endpoint rate (ha/year)')
    axes[1].legend(frameon=False); axes[1].grid(ls=':',alpha=.3); panel_label(axes[1],'B')
    save_figure(fig,'Q1_V10_Fig09_GainLossTurnover'); plt.show()


# ==============================================================================
# 26. Q1 FIGURE SET E — CHANGE-PATCH VIOLIN/BOX + RIDGELINE
# ==============================================================================
if not annual_change_patches_df.empty:
    pdat=annual_change_patches_df.copy()
    pdat=pdat[pdat.Area_ha>0].copy()
    pdat['log10_Area_ha']=np.log10(pdat.Area_ha)
    periods=['1995–2004','2005–2014','2015–2025']

    fig,axes=plt.subplots(1,2,figsize=(10.5,4.2),constrained_layout=True)
    for j,ctype in enumerate(['Water_Gain','Water_Loss']):
        d=pdat[pdat.Change_Type==ctype]
        violin_box_jitter(axes[j],d,'Period','log10_Area_ha',order=periods,ylabel='log10 patch area (ha)')
        axes[j].set_title(ctype.replace('_',' '),loc='left')
        axes[j].tick_params(axis='x',rotation=20); axes[j].grid(axis='y',ls=':',alpha=.3)
        panel_label(axes[j],chr(65+j))
    save_figure(fig,'Q1_V10_Fig10_ChangePatch_ViolinBox')
    plt.show()

    # Ridgelines use the same patch-level area distribution, separately for gain/loss.
    q01,q99=np.nanquantile(pdat.log10_Area_ha,[.01,.99])
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.8),constrained_layout=True)
    for j,ctype in enumerate(['Water_Gain','Water_Loss']):
        d=pdat[pdat.Change_Type==ctype]
        ridge_density(axes[j],d,'Period','log10_Area_ha',periods,xlim=(q01,q99),
                      xlabel='log10 patch area (ha)',title=ctype.replace('_',' '))
        panel_label(axes[j],chr(65+j))
    save_figure(fig,'Q1_V10_Fig11_ChangePatch_Ridgelines')
    plt.show()

    # Compactness vs area: identifies elongated vs compact change patches.
    fig,ax=plt.subplots(figsize=(6.6,4.8))
    sns.scatterplot(data=pdat,x='Area_ha',y='Compactness',hue='Change_Type',style='Period',
                    alpha=.60,s=28,ax=ax)
    ax.set_xscale('log'); ax.set_xlabel('Patch area (ha, log scale)'); ax.set_ylabel('Compactness (4πA/P²)')
    ax.grid(ls=':',alpha=.25); ax.legend(frameon=False,bbox_to_anchor=(1.02,1),loc='upper left')
    save_figure(fig,'Q1_V10_Fig12_ChangePatch_AreaCompactness',folder=SUPP_DIR)
    plt.show()
else:
    print('No change patches available for distribution figures.')

# ==============================================================================
# 27. Q1 FIGURE SET F — FOCUSED STUDY-AREA MAPS + AOA/UNCERTAINTY
# V7: focused extent; Fig13 uses topology-connected gain/loss only (no river buffer).
# ==============================================================================
# Why this is necessary:
#   BOUNDARY_SHP covers the entire administrative area. If it is plotted without
#   re-setting x/y limits, GeoPandas/Matplotlib expands the axes to the whole city,
#   making the Han River results appear as a tiny patch. Here we derive ONE common
#   study extent from the multi-year river footprint and apply it AFTER plotting
#   all contextual layers. This keeps Fig13 and Fig14 directly comparable.

from matplotlib.ticker import FuncFormatter
from matplotlib.patches import Patch, Rectangle

MAIN_FIG_MAP_BUFFER_M = 1500.0  # cartographic context around the 1995–2025 river footprint


def _v61_main_map_extent(buffer_m=MAIN_FIG_MAP_BUFFER_M):
    """Return a stable river-focused extent in WORK_CRS for manuscript maps."""
    geom = None

    # Preferred source: ever-water union already produced by the planform module.
    if 'ever_water' in globals() and ever_water is not None and not ever_water.is_empty:
        geom = ever_water

    # Fallback: union of all annual water geometries.
    elif 'annual_water' in globals() and isinstance(annual_water, dict) and len(annual_water):
        valid = [g for g in annual_water.values() if g is not None and not g.is_empty]
        if valid:
            geom = unary_union(valid).buffer(0)

    # Final fallback: the end-period change polygons themselves.
    elif 'end_change_gdf' in globals() and end_change_gdf is not None and not end_change_gdf.empty:
        geom = safe_union(end_change_gdf)

    if geom is None or geom.is_empty:
        raise RuntimeError(
            'Cannot derive the river-focused map extent. Run annual planform analysis first.'
        )

    minx, miny, maxx, maxy = geom.bounds
    dx = maxx - minx
    dy = maxy - miny

    # Ensure a small relative margin even if the configured metric buffer is small.
    padx = max(float(buffer_m), 0.03 * dx)
    pady = max(float(buffer_m), 0.03 * dy)

    return (minx - padx, miny - pady, maxx + padx, maxy + pady)


V61_MAIN_MAP_EXTENT = _v61_main_map_extent()


def _v61_apply_main_extent(ax, extent=V61_MAIN_MAP_EXTENT, show_coordinates=True):
    """Lock the axes to the river study area after all vector/raster plotting."""
    minx, miny, maxx, maxy = extent
    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_aspect('equal', adjustable='box')

    if show_coordinates:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: f'{v/1000:.0f}'))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f'{v/1000:.0f}'))
        ax.set_xlabel('Easting (km)')
        ax.set_ylabel('Northing (km)')
        ax.grid(True, linestyle=':', linewidth=0.45, alpha=0.28)
    else:
        ax.set_axis_off()


def _v61_scale_length(width_m):
    candidates = np.asarray([100,200,500,1000,2000,5000,10000,20000,50000], float)
    target = max(width_m * 0.18, 100.0)
    return float(candidates[np.argmin(np.abs(candidates - target))])


def _v61_add_scale_bar(ax, location=(0.08, 0.075)):
    xmin, xmax = ax.get_xlim(); ymin, ymax = ax.get_ylim()
    width = xmax - xmin; height = ymax - ymin
    length = _v61_scale_length(width)
    x0 = xmin + location[0] * width
    y0 = ymin + location[1] * height
    tick_h = 0.010 * height
    ax.plot([x0, x0+length], [y0, y0], color='black', lw=2.2,
            solid_capstyle='butt', zorder=100)
    ax.plot([x0, x0], [y0-tick_h, y0+tick_h], color='black', lw=1.2, zorder=100)
    ax.plot([x0+length, x0+length], [y0-tick_h, y0+tick_h], color='black', lw=1.2, zorder=100)
    label = f'{length/1000:g} km' if length >= 1000 else f'{length:g} m'
    ax.text(x0+length/2, y0+0.016*height, label, ha='center', va='bottom', fontsize=7.5)


def _v61_add_north_arrow(ax, x=0.94, y=0.92, size=0.085):
    ax.annotate(
        'N', xy=(x, y), xytext=(x, y-size),
        xycoords=ax.transAxes, textcoords=ax.transAxes,
        ha='center', va='center', fontsize=10, fontweight='bold',
        arrowprops=dict(facecolor='black', edgecolor='black', width=1.5,
                        headwidth=7, headlength=7),
        zorder=110
    )


def _v61_plot_boundary_context(ax, linewidth=0.55):
    """Plot administrative boundary as context, without allowing it to define extent."""
    if not os.path.exists(BOUNDARY_SHP):
        return
    try:
        b = gpd.read_file(BOUNDARY_SHP)
        if b.empty or b.crs is None:
            return
        b = b.to_crs(WORK_CRS)
        b.boundary.plot(ax=ax, color='0.35', lw=linewidth, zorder=20)
    except Exception as e:
        print('Boundary-context warning:', repr(e))


# ------------------------------------------------------------------------------
# FIG13 — END-PERIOD PERSISTENT WATER / WATER LOSS / WATER GAIN
# ------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9.2, 6.8))

for cls in ['Persistent_Water', 'Water_Loss', 'Water_Gain']:
    sub = end_change_gdf[end_change_gdf.Class == cls]
    if not sub.empty:
        sub.plot(
            ax=ax,
            color=FIGURE_PALETTE.get(cls, '0.6'),
            edgecolor='none',
            label=cls.replace('_', ' '),
            zorder=5
        )

# Context only. IMPORTANT: extent is re-applied after this line.
_v61_plot_boundary_context(ax, linewidth=0.50)
_v61_apply_main_extent(ax, show_coordinates=True)
_v61_add_scale_bar(ax)
_v61_add_north_arrow(ax)

ax.legend(handles=[
    Patch(facecolor=FIGURE_PALETTE['Persistent_Water'], label='Persistent water'),
    Patch(facecolor=FIGURE_PALETTE['Water_Loss'], label='Water loss (river-connected)'),
    Patch(facecolor=FIGURE_PALETTE['Water_Gain'], label='Water gain (river-connected)')
], frameon=True, framealpha=0.92, loc='upper left')
panel_label(ax, 'A', x=-0.07, y=1.02)
fig.tight_layout()
ax.set_title(f'River-connected water gain/loss, {EARLIEST_YEAR}–{LATEST_YEAR}')
fig.text(0.5,0.01,'Annual water is filtered by SONGHAN-seeded connectivity before gain/loss overlay.',ha='center',fontsize=7.5)
save_figure(fig, 'Q1_V10_Fig13_EndPeriod_GainLoss_Map')
plt.show()


# ------------------------------------------------------------------------------
# FIG14 — WATER PERSISTENCE / OCCUPANCY FRACTION, 1995–2025
# ------------------------------------------------------------------------------
occ_frac_path = os.path.join(PLANFORM_DIR, 'Q1_V10_Water_Occupancy_Fraction.tif')

if os.path.exists(occ_frac_path):
    fig, ax = plt.subplots(figsize=(9.2, 6.8))

    with rasterio.open(occ_frac_path) as src:
        arr = src.read(1).astype(float)
        if src.nodata is not None and np.isfinite(src.nodata):
            arr[arr == src.nodata] = np.nan
        # Zero occupancy is background, not a scientific data class: keep it transparent.
        arr[arr <= 0] = np.nan
        extent = [src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top]
        _occ_cmap = mpl.colormaps['viridis'].copy()
        _occ_cmap.set_bad((1,1,1,0))
        im = ax.imshow(
            arr,
            extent=extent,
            origin='upper',
            cmap=_occ_cmap,
            vmin=0,
            vmax=1,
            interpolation='nearest',
            zorder=1
        )

    # Context only. The full administrative boundary must not control map limits.
    _v61_plot_boundary_context(ax, linewidth=0.45)
    _v61_apply_main_extent(ax, show_coordinates=True)
    _v61_add_scale_bar(ax)
    _v61_add_north_arrow(ax)

    cb = fig.colorbar(im, ax=ax, fraction=.032, pad=.025)
    cb.set_label('Water occupancy fraction')

    panel_label(ax, 'A', x=-0.07, y=1.02)
    fig.tight_layout()
    save_figure(fig, 'Q1_V10_Fig14_WaterPersistence_Map')
    plt.show()
else:
    print('Fig14 not generated: occupancy raster not found:', occ_frac_path)


# ------------------------------------------------------------------------------
# FIG15 — ANNUAL AOA / UNCERTAINTY (unchanged)
# ------------------------------------------------------------------------------
if 'annual_inference_qc' in globals() and {'Year','AOA_Coverage','Mean_Model_SD'}.issubset(annual_inference_qc.columns):
    q = annual_inference_qc.dropna(subset=['AOA_Coverage','Mean_Model_SD']).copy()
    if not q.empty:
        q['Acquisition_Era'] = q.Year.apply(acquisition_era)
        fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0), constrained_layout=True)
        plot_observed_years(axes[0],q.Year, q.AOA_Coverage, 'o-', ms=3, lw=1.2, label='AOA coverage')
        axes[0].set(xlabel='Year', ylabel='AOA coverage', ylim=(0,1))
        axes[0].grid(ls=':', alpha=.3)
        panel_label(axes[0], 'A')
        violin_box_jitter(
            axes[1], q, 'Acquisition_Era', 'Mean_Model_SD',
            order=list(pd.unique(q.Acquisition_Era)),
            ylabel='Mean inter-model SD'
        )
        axes[1].tick_params(axis='x', rotation=20)
        axes[1].grid(axis='y', ls=':', alpha=.3)
        panel_label(axes[1], 'B')
        save_figure(fig, 'Q1_V10_Fig15_AOA_Uncertainty')
        plt.show()

# ==============================================================================
# 28. Q1 FIGURE SET G — THRESHOLD / MMU SENSITIVITY
# ==============================================================================
if RUN_THRESHOLD_SENSITIVITY and 'threshold_sens_df' in globals() and not threshold_sens_df.empty:
    pv=threshold_sens_df.pivot(index='Threshold',columns='Year',values='Water_Area_ha').sort_index()
    fig,axes=plt.subplots(1,2,figsize=(11.0,4.0),constrained_layout=True)
    sns.heatmap(pv,cmap='viridis',ax=axes[0],cbar_kws={'label':'Water area (ha)'})
    axes[0].set_xlabel('Year'); axes[0].set_ylabel('Probability threshold'); panel_label(axes[0],'A')
    # Relative deviation from the selected deployment threshold.
    nearest=float(pv.index[np.argmin(np.abs(pv.index.to_numpy(float)-FINAL_THRESHOLD))])
    base=pv.loc[nearest]
    rel=pv.subtract(base,axis=1).div(base.replace(0,np.nan),axis=1)*100
    for th in rel.index:
        plot_observed_years(axes[1],rel.columns,rel.loc[th],lw=.8,alpha=.55)
    axes[1].axhline(0,color='0.25',lw=.8); axes[1].set_xlabel('Year'); axes[1].set_ylabel('Area deviation from selected threshold (%)')
    axes[1].grid(ls=':',alpha=.25); panel_label(axes[1],'B')
    save_figure(fig,'Q1_V10_Fig16_ThresholdSensitivity',folder=SUPP_DIR)
    plt.show()

if RUN_MMU_SENSITIVITY and 'mmu_df' in globals() and not mmu_df.empty:
    fig,ax=plt.subplots(figsize=(7.8,4.3))
    for px,g in mmu_df.groupby('MMU_pixels'):
        plot_observed_years(ax,g.Year,g.Water_Area_ha,'o-',ms=2.5,lw=1,label=f'{int(px)} pixels')
    ax.set_xlabel('Year'); ax.set_ylabel('Water area (ha)'); ax.grid(ls=':',alpha=.3); ax.legend(title='MMU',frameon=False,ncol=2)
    save_figure(fig,'Q1_V10_Fig17_MMUSensitivity',folder=SUPP_DIR)
    plt.show()

# ==============================================================================
# 30. Q1 PUBLICATION CARTOGRAPHY SUITE — 9 MAPS, NO TRANSECTS
# ==============================================================================
# This section uses the annual SONGHAN-connected outputs produced above in THIS notebook.
# It does NOT retrain models and does NOT generate cross-sections/transects.
#
# Data sources reused here:
#   - VECTOR_DIR/Water_Ensemble_<year>.shp
#   - PLANFORM_DIR/Q1_V10_Water_Occupancy_Fraction.tif
#   - PLANFORM_DIR/Q1_V10_EndPeriod_Gain_Loss_RiverConnected.gpkg
#   - RASTER_DIR/Uncertainty_ModelSD_<year>.tif
#   - RASTER_DIR/AOA_Within_<year>.tif
#   - in-memory annual_water, end_change_gdf, YEARS, EARLIEST_YEAR, LATEST_YEAR
#
# Outputs:
#   Map01 Study area
#   Map02 Multi-year water extent
#   Map03 Water persistence
#   Map04 Water gain/loss 1995–2025
#   Map05 Period-specific planform change
#   Map06 Inter-model uncertainty
#   Map07 Applicability support (AOA within/outside)
#   Map08 Final synthesis
#   Map09 Fixed 5-year planform change (six intervals)
#
# All figures are exported as PNG 600 dpi + PDF using save_figure().
# ==============================================================================

from matplotlib.patches import Patch, Rectangle
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.ticker import FuncFormatter

MAP_DIR = os.path.join(PROJECT_ROOT, '08_Publication_Maps')
MAP_VECTOR_DIR = os.path.join(MAP_DIR, 'Vectors')
MAP_TABLE_DIR = os.path.join(MAP_DIR, 'Tables')
for _d in [MAP_DIR, MAP_VECTOR_DIR, MAP_TABLE_DIR]:
    os.makedirs(_d, exist_ok=True)

MAP_KEY_YEARS_REQUESTED = [1995, 2005, 2015, 2025]
MAP_PERIODS_REQUESTED = [(1995, 2004), (2005, 2014), (2015, 2025)]
MAP_DISPLAY_BUFFER_M = 1500.0
MAP_UNCERTAINTY_QUANTILE = 0.99

# Color-blind-friendly / print-friendly palette.
MAP_COLORS = {
    'Water': '#2C7FB8',
    'Persistent_Water': '#9ECAE1',
    'Water_Loss': '#D7301F',
    'Water_Gain': '#FDAE6B',
    'Boundary': '#4D4D4D',
    'Within_AOA': '#D9D9D9',
    'Outside_AOA': '#004488'
}


def _q1_save_map(fig, stem):
    """Save publication map to the dedicated map folder using project conventions."""
    return save_figure(fig, stem, folder=MAP_DIR, dpi=600)


def _q1_boundary(crs=WORK_CRS):
    if not os.path.exists(BOUNDARY_SHP):
        return None
    b = gpd.read_file(BOUNDARY_SHP)
    if b.empty or b.crs is None:
        return None
    return b.to_crs(crs)


def _q1_nearest_available_year(target):
    yrs = np.asarray(sorted(int(y) for y in annual_water.keys()), dtype=int)
    if len(yrs) == 0:
        raise RuntimeError('annual_water is empty. Run the annual planform cells first.')
    return int(yrs[np.argmin(np.abs(yrs - int(target)))])


def _q1_key_years():
    out = []
    for y in MAP_KEY_YEARS_REQUESTED:
        yy = _q1_nearest_available_year(y)
        if yy not in out:
            out.append(yy)
    return out


def _q1_common_extent(buffer_m=MAP_DISPLAY_BUFFER_M):
    if 'ever_water' in globals() and ever_water is not None and not ever_water.is_empty:
        minx, miny, maxx, maxy = ever_water.bounds
    else:
        u = unary_union([g for g in annual_water.values() if g is not None and not g.is_empty])
        minx, miny, maxx, maxy = u.bounds
    return (minx-buffer_m, miny-buffer_m, maxx+buffer_m, maxy+buffer_m)


Q1_MAP_EXTENT = _q1_common_extent()


def _q1_set_extent(ax, extent=Q1_MAP_EXTENT):
    minx, miny, maxx, maxy = extent
    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_aspect('equal')


def _q1_km_formatter(v, pos):
    return f'{v/1000:.0f}'


def _q1_style_axis(ax, show_coordinates=True):
    ax.set_aspect('equal')
    if show_coordinates:
        ax.xaxis.set_major_formatter(FuncFormatter(_q1_km_formatter))
        ax.yaxis.set_major_formatter(FuncFormatter(_q1_km_formatter))
        ax.set_xlabel('Easting (km)')
        ax.set_ylabel('Northing (km)')
        ax.grid(True, linestyle=':', linewidth=0.45, alpha=0.30)
    else:
        ax.set_axis_off()


def _q1_north_arrow(ax, x=0.92, y=0.93, size=0.085):
    ax.annotate(
        'N', xy=(x, y), xytext=(x, y-size),
        xycoords=ax.transAxes, textcoords=ax.transAxes,
        ha='center', va='center', fontsize=10, fontweight='bold',
        arrowprops=dict(facecolor='black', edgecolor='black', width=1.5,
                        headwidth=7, headlength=7)
    )


def _q1_scale_length(width_m):
    candidates = np.asarray([100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000], float)
    target = max(width_m*0.18, 100)
    return float(candidates[np.argmin(np.abs(candidates-target))])


def _q1_scale_bar(ax, location=(0.08, 0.07)):
    xmin, xmax = ax.get_xlim(); ymin, ymax = ax.get_ylim()
    width = xmax-xmin; height = ymax-ymin
    length = _q1_scale_length(width)
    x0 = xmin + location[0]*width
    y0 = ymin + location[1]*height
    tick_h = 0.010*height
    ax.plot([x0, x0+length], [y0, y0], color='black', lw=2.2,
            solid_capstyle='butt', zorder=100)
    ax.plot([x0, x0], [y0-tick_h, y0+tick_h], color='black', lw=1.2, zorder=100)
    ax.plot([x0+length, x0+length], [y0-tick_h, y0+tick_h], color='black', lw=1.2, zorder=100)
    label = f'{length/1000:g} km' if length >= 1000 else f'{length:g} m'
    ax.text(x0+length/2, y0+0.016*height, label, ha='center', va='bottom', fontsize=7.5)


def _q1_boundary_outline(ax, crs=WORK_CRS, color=None, lw=0.6):
    b = _q1_boundary(crs)
    if b is not None:
        b.boundary.plot(ax=ax, color=color or MAP_COLORS['Boundary'], linewidth=lw, zorder=30)
    return b


def _q1_read_raster(path):
    if not os.path.exists(path):
        return None
    with rasterio.open(path) as src:
        arr = src.read(1)
        profile = src.profile.copy()
        bounds = src.bounds
        crs = src.crs
        nodata = src.nodata
    arr = np.asarray(arr)
    if nodata is not None and np.isfinite(nodata):
        arr = np.where(arr == nodata, np.nan, arr)
    return {'array':arr, 'profile':profile, 'bounds':bounds, 'crs':crs, 'path':path}


def _q1_raster_extent(r):
    b = r['bounds']
    return [b.left, b.right, b.bottom, b.top]


def _q1_available_raster_years(prefix):
    rows = []
    for p in sorted(glob.glob(os.path.join(RASTER_DIR, f'{prefix}_*.tif'))):
        m = re.search(r'_(19|20)\d{2}\.tif$', os.path.basename(p))
        if m:
            rows.append((int(m.group(0)[1:-4]), p))
    return rows


def _q1_change_gdf(year0, year1):
    y0 = _q1_nearest_available_year(year0)
    y1 = _q1_nearest_available_year(year1)
    if y0 == y1:
        return None, y0, y1
    rr = geom_pair_metrics(annual_water[y0], annual_water[y1],y0,y1)
    g = gpd.GeoDataFrame([
        {'Class':'Persistent_Water', 'Area_ha':rr['Persistent_ha'], 'geometry':rr['Stable_geom']},
        {'Class':'Water_Loss', 'Area_ha':rr['Loss_ha'], 'geometry':rr['Loss_geom']},
        {'Class':'Water_Gain', 'Area_ha':rr['Gain_ha'], 'geometry':rr['Gain_geom']}
    ], crs=WORK_CRS)
    g = g[g.geometry.notna() & ~g.geometry.is_empty].copy()
    return g, y0, y1


def _q1_period_endpoints(start_year, end_year):
    ys = [int(y) for y in YEARS if int(start_year) <= int(y) <= int(end_year)]
    if len(ys) < 2:
        return None
    return min(ys), max(ys)


# ==============================================================================
# MAP 01 — STUDY AREA
# ==============================================================================
def q1_map01_study_area():
    latest = int(LATEST_YEAR)
    geom = annual_water[latest]
    water = gpd.GeoDataFrame({'Year':[latest]}, geometry=[geom], crs=WORK_CRS)
    boundary = _q1_boundary(WORK_CRS)

    fig, ax = plt.subplots(figsize=(8.0, 8.8))
    if boundary is not None:
        boundary.plot(ax=ax, facecolor='#F2F2F2', edgecolor=MAP_COLORS['Boundary'], linewidth=0.8, zorder=1)
    water.plot(ax=ax, facecolor=MAP_COLORS['Water'], edgecolor='#145A7A', linewidth=0.20, zorder=5)
    _q1_set_extent(ax); _q1_style_axis(ax); _q1_north_arrow(ax); _q1_scale_bar(ax)
    ax.set_title(f'Study area and Han River water extent ({latest})', pad=10)
    ax.legend(handles=[
        Patch(facecolor=MAP_COLORS['Water'], edgecolor='#145A7A', label=f'Water extent ({latest})'),
        Patch(facecolor='#F2F2F2', edgecolor=MAP_COLORS['Boundary'], label='Administrative boundary')
    ], loc='upper left', frameon=True)

    # Inset: whole administrative boundary with the river-focused map extent.
    if boundary is not None:
        inset = fig.add_axes([0.64, 0.66, 0.23, 0.22])
        boundary.plot(ax=inset, facecolor='#F3F3F3', edgecolor='#666666', linewidth=0.45)
        water.plot(ax=inset, color=MAP_COLORS['Water'], edgecolor='none')
        minx, miny, maxx, maxy = Q1_MAP_EXTENT
        inset.add_patch(Rectangle((minx, miny), maxx-minx, maxy-miny,
                                  fill=False, edgecolor='#B2182B', linewidth=1.0))
        inset.set_aspect('equal'); inset.set_xticks([]); inset.set_yticks([])
        inset.set_title('Location', fontsize=8)

    fig.tight_layout()
    _q1_save_map(fig, 'Map01_Study_Area_HanRiver')
    plt.show()


# ==============================================================================
# MAP 02 — MULTI-YEAR WATER EXTENT
# ==============================================================================
def q1_map02_multiyear_extent():
    key_years = _q1_key_years()
    n = len(key_years)
    ncols = 2
    nrows = int(math.ceil(n/ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(10.8, 5.0*nrows), squeeze=False)
    axes = axes.ravel()
    boundary = _q1_boundary(WORK_CRS)

    for i, ax in enumerate(axes):
        if i >= n:
            ax.axis('off'); continue
        yr = key_years[i]
        g = gpd.GeoDataFrame({'Year':[yr]}, geometry=[annual_water[yr]], crs=WORK_CRS)
        if boundary is not None:
            boundary.boundary.plot(ax=ax, color='0.55', linewidth=0.45)
        g.plot(ax=ax, facecolor=MAP_COLORS['Water'], edgecolor='#145A7A', linewidth=0.15)
        _q1_set_extent(ax); _q1_style_axis(ax); _q1_north_arrow(ax, x=.91, y=.91, size=.075); _q1_scale_bar(ax)
        requested = MAP_KEY_YEARS_REQUESTED[min(i, len(MAP_KEY_YEARS_REQUESTED)-1)]
        title = str(yr) if yr == requested else f'{yr} (nearest to {requested})'
        ax.set_title(title)

    fig.suptitle('Multi-decadal water extent of the Han River', fontsize=13, fontweight='bold', y=.995)
    fig.tight_layout()
    _q1_save_map(fig, 'Map02_MultiYear_Water_Extent')
    plt.show()


# ==============================================================================
# MAP 03 — WATER PERSISTENCE
# ==============================================================================
def q1_map03_persistence():
    path = os.path.join(PLANFORM_DIR, 'Q1_V10_Water_Occupancy_Fraction.tif')
    r = _q1_read_raster(path)
    if r is None:
        print('[Map03] Missing occupancy raster:', path); return None
    arr = r['array'].astype(float)
    arr = np.where(np.isfinite(arr) & (arr > 0), arr, np.nan)
    r['array'] = arr
    _occ_cmap = mpl.colormaps['viridis'].copy()
    _occ_cmap.set_bad((1,1,1,0))

    fig, ax = plt.subplots(figsize=(8.2, 8.8))
    im = ax.imshow(arr, extent=_q1_raster_extent(r), origin='upper', cmap=_occ_cmap, vmin=0, vmax=1,
                   interpolation='nearest')
    _q1_boundary_outline(ax, r['crs'], color='white', lw=.55)
    _q1_set_extent(ax); _q1_style_axis(ax); _q1_north_arrow(ax); _q1_scale_bar(ax)
    cb = fig.colorbar(im, ax=ax, fraction=.035, pad=.02)
    cb.set_label('Water observations / valid observations at each pixel')
    ax.set_title(f'Water persistence, {EARLIEST_YEAR}–{LATEST_YEAR}', pad=10)
    fig.tight_layout()
    _q1_save_map(fig, 'Map03_Water_Persistence')
    plt.show()
    return r


# ==============================================================================
# MAP 04 — END-PERIOD WATER GAIN / LOSS
# ==============================================================================
def q1_map04_gain_loss():
    g = end_change_gdf.copy()
    g = g[g.geometry.notna() & ~g.geometry.is_empty].copy()
    out_gpkg = os.path.join(MAP_VECTOR_DIR, f'Water_Gain_Loss_{EARLIEST_YEAR}_{LATEST_YEAR}.gpkg')
    if not g.empty:
        g.to_file(out_gpkg, layer='gain_loss', driver='GPKG')

    fig, ax = plt.subplots(figsize=(8.2, 8.8))
    _q1_boundary_outline(ax, WORK_CRS, color='0.35', lw=.55)
    for cls in ['Persistent_Water', 'Water_Loss', 'Water_Gain']:
        sub = g[g['Class'] == cls]
        if not sub.empty:
            sub.plot(ax=ax, color=MAP_COLORS[cls], edgecolor='none', zorder=5)
    _q1_set_extent(ax); _q1_style_axis(ax); _q1_north_arrow(ax); _q1_scale_bar(ax)

    handles = []
    labels = {'Persistent_Water':'Persistent water', 'Water_Loss':'Water loss', 'Water_Gain':'Water gain'}
    for cls in ['Persistent_Water', 'Water_Loss', 'Water_Gain']:
        area = float(g.loc[g.Class == cls, 'Area_ha'].sum()) if not g.empty else 0.0
        handles.append(Patch(facecolor=MAP_COLORS[cls], label=f'{labels[cls]} ({area:.1f} ha)'))
    ax.legend(handles=handles, loc='upper left', frameon=True)
    ax.set_title(f'River-connected planform water dynamics, {EARLIEST_YEAR}–{LATEST_YEAR}', pad=10)
    fig.tight_layout()
    _q1_save_map(fig, 'Map04_Water_Gain_Loss_EndPeriod')
    plt.show()
    return g


# ==============================================================================
# MAP 05 — PERIOD-SPECIFIC PLANFORM CHANGE
# ==============================================================================
def q1_map05_periodic_change():
    valid_periods = []
    for p0, p1 in MAP_PERIODS_REQUESTED:
        ep = _q1_period_endpoints(p0, p1)
        if ep is not None:
            valid_periods.append((p0, p1, ep[0], ep[1]))
    if not valid_periods:
        print('[Map05] No periods have at least two valid annual maps.'); return pd.DataFrame()

    fig, axes = plt.subplots(1, len(valid_periods), figsize=(5.1*len(valid_periods), 6.1), squeeze=False)
    axes = axes.ravel()
    summary_rows = []

    for ax, (req0, req1, y0, y1) in zip(axes, valid_periods):
        g, _, _ = _q1_change_gdf(y0, y1)
        if g is None:
            ax.axis('off'); continue
        out_gpkg = os.path.join(MAP_VECTOR_DIR, f'Period_Change_{y0}_{y1}.gpkg')
        g.to_file(out_gpkg, layer='planform_change', driver='GPKG')
        _q1_boundary_outline(ax, WORK_CRS, color='0.55', lw=.45)
        for cls in ['Persistent_Water', 'Water_Loss', 'Water_Gain']:
            sub = g[g.Class == cls]
            if not sub.empty:
                sub.plot(ax=ax, color=MAP_COLORS[cls], edgecolor='none')
            summary_rows.append({
                'Requested_Period':f'{req0}-{req1}', 'From_Year':y0, 'To_Year':y1,
                'Class':cls, 'Area_ha':float(sub.Area_ha.sum()) if not sub.empty else 0.0
            })
        _q1_set_extent(ax); _q1_style_axis(ax); _q1_north_arrow(ax, x=.91, y=.91, size=.075); _q1_scale_bar(ax)
        title = f'{y0}–{y1}' if (y0, y1) == (req0, req1) else f'{y0}–{y1}\n(valid years in {req0}–{req1})'
        ax.set_title(title)

    fig.legend(handles=[
        Patch(facecolor=MAP_COLORS['Persistent_Water'], label='Persistent water'),
        Patch(facecolor=MAP_COLORS['Water_Loss'], label='Water loss'),
        Patch(facecolor=MAP_COLORS['Water_Gain'], label='Water gain')
    ], loc='lower center', ncol=3, bbox_to_anchor=(.5, -.01), frameon=False)
    fig.suptitle('Period-specific planform dynamics', fontsize=13, fontweight='bold', y=.99)
    fig.tight_layout(rect=[0, .045, 1, .96])
    _q1_save_map(fig, 'Map05_Periodic_Planform_Change')
    plt.show()

    summary = pd.DataFrame(summary_rows)
    save_csv(summary, os.path.join(MAP_TABLE_DIR, 'Map05_Periodic_Change_Areas.csv'))
    return summary


# ==============================================================================
# MAP 06 — INTER-MODEL UNCERTAINTY
# ==============================================================================
def q1_map06_uncertainty():
    key_years = _q1_key_years()
    rasters = {}
    pooled = []
    for yr in key_years:
        p = os.path.join(RASTER_DIR, f'Uncertainty_ModelSD_{yr}.tif')
        r = _q1_read_raster(p)
        if r is not None:
            a = r['array'].astype(float)
            a = np.where(np.isfinite(a) & (a >= 0), a, np.nan)
            r['array'] = a
            rasters[yr] = r
            v = a[np.isfinite(a)]
            if len(v): pooled.append(v)
    if not rasters:
        print('[Map06] No Uncertainty_ModelSD rasters found.'); return {}
    pooled = np.concatenate(pooled) if pooled else np.array([1.0])
    vmax = float(np.nanquantile(pooled, MAP_UNCERTAINTY_QUANTILE))
    vmax = max(vmax, 1e-6)

    n = len(key_years); ncols = 2; nrows = int(math.ceil(n/ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(10.8, 5.0*nrows), squeeze=False)
    axes = axes.ravel(); last_im = None
    for i, ax in enumerate(axes):
        if i >= n:
            ax.axis('off'); continue
        yr = key_years[i]
        if yr not in rasters:
            ax.text(.5, .5, f'{yr}\nNo raster', transform=ax.transAxes, ha='center', va='center'); ax.axis('off'); continue
        r = rasters[yr]
        last_im = ax.imshow(r['array'], extent=_q1_raster_extent(r), origin='upper', cmap='magma',
                            vmin=0, vmax=vmax, interpolation='nearest')
        _q1_boundary_outline(ax, r['crs'], color='white', lw=.45)
        _q1_set_extent(ax); _q1_style_axis(ax); _q1_north_arrow(ax, x=.91, y=.91, size=.075); _q1_scale_bar(ax)
        ax.set_title(str(yr))
    if last_im is not None:
        cb = fig.colorbar(last_im, ax=axes.tolist(), fraction=.025, pad=.02)
        cb.set_label('Inter-model probability SD')
    fig.suptitle('Spatial prediction uncertainty', fontsize=13, fontweight='bold', y=.99)
    _q1_save_map(fig, 'Map06_InterModel_Uncertainty')
    plt.show()
    return rasters


# ==============================================================================
# MAP 07 — AREA OF APPLICABILITY SUPPORT
# ==============================================================================
def q1_map07_aoa_support():
    key_years = _q1_key_years()
    rasters = {}
    rows = []
    for yr in key_years:
        p = os.path.join(RASTER_DIR, f'AOA_Within_{yr}.tif')
        r = _q1_read_raster(p)
        if r is None:
            continue
        a = r['array'].astype(float)
        # uint8 nodata=255 is converted to nan here even when _q1_read_raster did not because of dtype.
        a = np.where((a == 0) | (a == 1), a, np.nan)
        r['array'] = a
        rasters[yr] = r
        valid = a[np.isfinite(a)]
        rows.append({'Year':yr, 'AOA_Coverage':float(np.mean(valid == 1)) if len(valid) else np.nan})
    if not rasters:
        print('[Map07] No AOA_Within rasters found.'); return {}, pd.DataFrame()

    cmap = ListedColormap([MAP_COLORS['Outside_AOA'], MAP_COLORS['Within_AOA']])
    norm = BoundaryNorm([-0.5, 0.5, 1.5], cmap.N)
    n = len(key_years); ncols = 2; nrows = int(math.ceil(n/ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(10.8, 5.0*nrows), squeeze=False)
    axes = axes.ravel()

    cov_df = pd.DataFrame(rows)
    for i, ax in enumerate(axes):
        if i >= n:
            ax.axis('off'); continue
        yr = key_years[i]
        if yr not in rasters:
            ax.text(.5, .5, f'{yr}\nNo raster', transform=ax.transAxes, ha='center', va='center'); ax.axis('off'); continue
        r = rasters[yr]
        ax.imshow(r['array'], extent=_q1_raster_extent(r), origin='upper', cmap=cmap, norm=norm,
                  interpolation='nearest')
        _q1_boundary_outline(ax, r['crs'], color='black', lw=.4)
        _q1_set_extent(ax); _q1_style_axis(ax); _q1_north_arrow(ax, x=.91, y=.91, size=.075); _q1_scale_bar(ax)
        cov = cov_df.loc[cov_df.Year == yr, 'AOA_Coverage']
        cov_txt = f'{100*float(cov.iloc[0]):.1f}%' if len(cov) and np.isfinite(cov.iloc[0]) else 'NA'
        ax.set_title(f'{yr} | within AOA = {cov_txt}')

    fig.legend(handles=[
        Patch(facecolor=MAP_COLORS['Within_AOA'], label='Within applicability domain'),
        Patch(facecolor=MAP_COLORS['Outside_AOA'], label='Outside applicability domain')
    ], loc='lower center', ncol=2, bbox_to_anchor=(.5, -.005), frameon=False)
    fig.suptitle('Area of applicability support', fontsize=13, fontweight='bold', y=.99)
    fig.tight_layout(rect=[0, .045, 1, .96])
    _q1_save_map(fig, 'Map07_AOA_Support')
    plt.show()
    save_csv(cov_df, os.path.join(MAP_TABLE_DIR, 'Map07_AOA_Coverage.csv'))
    return rasters, cov_df


# ==============================================================================
# MAP 08 — FINAL SYNTHESIS
# ==============================================================================
def q1_map08_synthesis(persistence_raster, uncertainty_rasters, aoa_rasters, gain_loss_gdf):
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 11.2), constrained_layout=True)

    # A — persistence
    ax = axes[0,0]
    if persistence_raster is not None:
        a = persistence_raster['array'].astype(float)
        im = ax.imshow(a, extent=_q1_raster_extent(persistence_raster), origin='upper',
                       cmap='viridis', vmin=0, vmax=1, interpolation='nearest')
        _q1_boundary_outline(ax, persistence_raster['crs'], color='white', lw=.45)
        cb = fig.colorbar(im, ax=ax, fraction=.035, pad=.02); cb.set_label('Occurrence fraction')
    _q1_set_extent(ax); _q1_style_axis(ax); _q1_north_arrow(ax); _q1_scale_bar(ax)
    ax.set_title('(a) Water persistence')

    # B — end-period gain/loss
    ax = axes[0,1]
    _q1_boundary_outline(ax, WORK_CRS, color='0.4', lw=.5)
    if gain_loss_gdf is not None and not gain_loss_gdf.empty:
        for cls in ['Persistent_Water','Water_Loss','Water_Gain']:
            s = gain_loss_gdf[gain_loss_gdf.Class == cls]
            if not s.empty:
                s.plot(ax=ax, color=MAP_COLORS[cls], edgecolor='none')
    _q1_set_extent(ax); _q1_style_axis(ax); _q1_north_arrow(ax); _q1_scale_bar(ax)
    ax.set_title(f'(b) Water gain/loss, {EARLIEST_YEAR}–{LATEST_YEAR}')
    ax.legend(handles=[
        Patch(facecolor=MAP_COLORS['Persistent_Water'], label='Persistent water'),
        Patch(facecolor=MAP_COLORS['Water_Loss'], label='Water loss'),
        Patch(facecolor=MAP_COLORS['Water_Gain'], label='Water gain')
    ], loc='upper left', frameon=True)

    # C — uncertainty, latest available among selected key years
    ax = axes[1,0]
    if uncertainty_rasters:
        yy = max(uncertainty_rasters)
        r = uncertainty_rasters[yy]
        a = r['array']
        vmax = max(float(np.nanquantile(a[np.isfinite(a)], MAP_UNCERTAINTY_QUANTILE)), 1e-6)
        im = ax.imshow(a, extent=_q1_raster_extent(r), origin='upper', cmap='magma', vmin=0, vmax=vmax,
                       interpolation='nearest')
        _q1_boundary_outline(ax, r['crs'], color='white', lw=.45)
        cb = fig.colorbar(im, ax=ax, fraction=.035, pad=.02); cb.set_label('Probability SD')
        ax.set_title(f'(c) Inter-model uncertainty, {yy}')
    else:
        ax.set_title('(c) Inter-model uncertainty — unavailable')
    _q1_set_extent(ax); _q1_style_axis(ax); _q1_north_arrow(ax); _q1_scale_bar(ax)

    # D — AOA, latest available
    ax = axes[1,1]
    if aoa_rasters:
        yy = max(aoa_rasters)
        r = aoa_rasters[yy]
        cmap = ListedColormap([MAP_COLORS['Outside_AOA'], MAP_COLORS['Within_AOA']])
        norm = BoundaryNorm([-0.5,0.5,1.5], cmap.N)
        ax.imshow(r['array'], extent=_q1_raster_extent(r), origin='upper', cmap=cmap, norm=norm,
                  interpolation='nearest')
        _q1_boundary_outline(ax, r['crs'], color='black', lw=.4)
        ax.legend(handles=[
            Patch(facecolor=MAP_COLORS['Within_AOA'], label='Within AOA'),
            Patch(facecolor=MAP_COLORS['Outside_AOA'], label='Outside AOA')
        ], loc='upper left', frameon=True)
        ax.set_title(f'(d) Applicability support, {yy}')
    else:
        ax.set_title('(d) Applicability support — unavailable')
    _q1_set_extent(ax); _q1_style_axis(ax); _q1_north_arrow(ax); _q1_scale_bar(ax)

    fig.suptitle('Three-decadal planform dynamics and prediction reliability of the Han River',
                 fontsize=13.5, fontweight='bold')
    _q1_save_map(fig, 'Map08_Final_Synthesis')
    plt.show()




# ==============================================================================
# MAP 09 — FIXED 5-YEAR PLANFORM CHANGE (1995–2000 ... 2020–2025)
# ==============================================================================
def q1_map09_five_year_change():
    intervals = globals().get('FIVE_YEAR_INTERVALS', [])
    if not intervals:
        print('[Map09] FIVE_YEAR_INTERVALS is empty.'); return pd.DataFrame()

    valid=[]
    for y0,y1 in intervals:
        if int(y0) in annual_water and int(y1) in annual_water:
            valid.append((int(y0),int(y1)))
    if not valid:
        print('[Map09] No exact 5-year endpoint pairs available.'); return pd.DataFrame()

    ncols=3; nrows=int(math.ceil(len(valid)/ncols))
    fig,axes=plt.subplots(nrows,ncols,figsize=(15.0,5.5*nrows),squeeze=False)
    axes=axes.ravel(); rows=[]; vector_rows=[]
    boundary=_q1_boundary(WORK_CRS)

    for i,ax in enumerate(axes):
        if i>=len(valid):
            ax.axis('off'); continue
        y0,y1=valid[i]
        rr=geom_pair_metrics(annual_water[y0],annual_water[y1],y0,y1)
        items=[
            ('Persistent_Water',rr['Persistent_ha'],rr['Stable_geom']),
            ('Water_Loss',rr['Loss_ha'],rr['Loss_geom']),
            ('Water_Gain',rr['Gain_ha'],rr['Gain_geom'])
        ]
        if boundary is not None:
            boundary.boundary.plot(ax=ax,color='0.55',linewidth=.45)
        for cls,area,geom in items:
            if geom is not None and not geom.is_empty:
                gpd.GeoDataFrame({'Class':[cls]},geometry=[geom],crs=WORK_CRS).plot(
                    ax=ax,color=MAP_COLORS[cls],edgecolor='none'
                )
                vector_rows.append({'Interval':f'{y0}–{y1}','From_Year':y0,'To_Year':y1,
                                    'Class':cls,'Area_ha':float(area),'geometry':geom})
            rows.append({'Interval':f'{y0}–{y1}','From_Year':y0,'To_Year':y1,
                         'Class':cls,'Area_ha':float(area)})
        _q1_set_extent(ax); _q1_style_axis(ax); _q1_north_arrow(ax,x=.91,y=.91,size=.075); _q1_scale_bar(ax)
        net=rr['Gain_ha']-rr['Loss_ha']
        ax.set_title(f'{y0}–{y1}\nNet = {net:+.1f} ha; turnover = {rr["Turnover_ha"]:.1f} ha')

    fig.legend(handles=[
        Patch(facecolor=MAP_COLORS['Persistent_Water'],label='Persistent water'),
        Patch(facecolor=MAP_COLORS['Water_Loss'],label='Water loss'),
        Patch(facecolor=MAP_COLORS['Water_Gain'],label='Water gain')
    ],loc='lower center',ncol=3,bbox_to_anchor=(.5,-.005),frameon=False)
    fig.suptitle('Fixed 5-year planform dynamics of the Han River',fontsize=13,fontweight='bold',y=.995)
    fig.tight_layout(rect=[0,.045,1,.965])
    _q1_save_map(fig,'Map09_FiveYear_Planform_Change')
    plt.show()

    summary=pd.DataFrame(rows)
    save_csv(summary,os.path.join(MAP_TABLE_DIR,'Map09_FiveYear_Change_Areas.csv'))
    if vector_rows:
        vg=gpd.GeoDataFrame(vector_rows,geometry='geometry',crs=WORK_CRS)
        vg.to_file(os.path.join(MAP_VECTOR_DIR,'FiveYear_Planform_Change.gpkg'),layer='five_year_change',driver='GPKG')
    return summary


# ==============================================================================
# RUN THE COMPLETE PUBLICATION MAP SUITE
# ==============================================================================
print('\n' + '='*90)
print('Q1 PUBLICATION CARTOGRAPHY SUITE — START')
print('Map output folder:', MAP_DIR)
print('='*90)

q1_map01_study_area()
q1_map02_multiyear_extent()
_q1_persistence = q1_map03_persistence()
_q1_gain_loss = q1_map04_gain_loss()
_q1_periodic_stats = q1_map05_periodic_change()
_q1_uncertainty = q1_map06_uncertainty()
_q1_aoa, _q1_aoa_stats = q1_map07_aoa_support()
q1_map08_synthesis(_q1_persistence, _q1_uncertainty, _q1_aoa, _q1_gain_loss)
_q1_five_year_map_stats = q1_map09_five_year_change()

# Publication-map manifest.
map_files = sorted(glob.glob(os.path.join(MAP_DIR, 'Map*.png')))
map_manifest = pd.DataFrame([
    {'Map':os.path.splitext(os.path.basename(p))[0], 'PNG':p,
     'PDF':os.path.splitext(p)[0]+'.pdf' if os.path.exists(os.path.splitext(p)[0]+'.pdf') else None}
    for p in map_files
])
save_csv(map_manifest, os.path.join(MAP_TABLE_DIR, 'Q1_V10_Publication_Map_Manifest.csv'))
display(map_manifest)

print('\n' + '='*90)
print('Q1 PUBLICATION CARTOGRAPHY SUITE — COMPLETED')
print('Generated maps:', len(map_manifest))
print('='*90)

# ==============================================================================
# 31. MANUSCRIPT-READY TABLES + FINAL QC
# ==============================================================================
first_area=float(annual_state_df.iloc[0].Water_Area_ha)
last_area=float(annual_state_df.iloc[-1].Water_Area_ha)
area_tr=trend_df[trend_df.Variable=='Water_Area_ha']
area_cp=change_point_df[change_point_df.Variable=='Water_Area_ha']

summary_rows=[
    {'Metric':'First year','Value':int(EARLIEST_YEAR),'Unit':'year'},
    {'Metric':'Last year','Value':int(LATEST_YEAR),'Unit':'year'},
    {'Metric':'N annual observations','Value':len(YEARS),'Unit':'years'},
    {'Metric':'Common observed support fraction','Value':common_fraction,'Unit':'fraction of study domain'},
    {'Metric':'Common valid SONGHAN seed fraction','Value':COMMON_SEED_VALID_FRACTION,'Unit':'fraction of seed cells'},
    {'Metric':'Input support QC status','Value':SUPPORT_QC_STATUS,'Unit':'screening status'},
    {'Metric':'Planform spatial scope','Value':'Annual observed SONGHAN-connected water; pairwise observed support for changes','Unit':'scope'},
    {'Metric':'N requested calendar years','Value':len(REQUESTED_YEARS),'Unit':'years'},
    {'Metric':'Missing raster years','Value':';'.join(map(str,MISSING_RASTER_YEARS)) or 'none','Unit':'calendar years'},
    {'Metric':'First water area','Value':first_area,'Unit':'ha'},
    {'Metric':'Last water area','Value':last_area,'Unit':'ha'},
    {'Metric':'Full observed area difference (coverage can vary)','Value':last_area-first_area,'Unit':'ha'},
    {'Metric':'Comparable end-period net change','Value':endm['Gain_ha']-endm['Loss_ha'],'Unit':'ha'},
    {'Metric':'Endpoint persistent water','Value':endm['Persistent_ha'],'Unit':'ha'},
    {'Metric':'Endpoint pair valid fraction','Value':endm['Pair_Valid_Fraction'],'Unit':'fraction'},
    {'Metric':'Full observed area difference percent (coverage can vary)','Value':100*(last_area-first_area)/first_area if first_area else np.nan,'Unit':'%'},
    {'Metric':'End-period gross gain','Value':endm['Gain_ha'],'Unit':'ha'},
    {'Metric':'End-period gross loss','Value':endm['Loss_ha'],'Unit':'ha'},
    {'Metric':'End-period turnover','Value':endm['Turnover_ha'],'Unit':'ha'},
    {'Metric':'Persistent water all observed years','Value':persistent_all.area/10000,'Unit':'ha'},
    {'Metric':'Selected spatial dependence range','Value':SPATIAL_RANGE_M/1000,'Unit':'km'},
    {'Metric':'Final ensemble threshold','Value':FINAL_THRESHOLD,'Unit':'probability'},
    {'Metric':'AOA distance threshold','Value':AOA_DISTANCE_THRESHOLD,'Unit':'standardized NN distance'}
]
if not area_tr.empty:
    r=area_tr.iloc[0]
    summary_rows += [
        {'Metric':'Water-area Sen slope','Value':r.sen_slope,'Unit':'ha/year'},
        {'Metric':'Water-area MK q-value','Value':r.q_value,'Unit':'probability'}
    ]
if not area_cp.empty:
    r=area_cp.iloc[0]
    summary_rows += [
        {'Metric':'Water-area Pettitt change year','Value':r.cp_year,'Unit':'year'},
        {'Metric':'Water-area Pettitt q-value','Value':r.q_value,'Unit':'probability'}
    ]
summary=pd.DataFrame(summary_rows)
save_csv(summary,os.path.join(TABLE_DIR,'Q1_V10_Manuscript_Summary.csv'))


# Multi-scale temporal tables.
if 'five_year_change_df' in globals():
    save_csv(five_year_change_df,os.path.join(TABLE_DIR,'Q1_V10_Table_FiveYear_EndpointChange.csv'))
if 'five_year_trend_df' in globals():
    save_csv(five_year_trend_df,os.path.join(TABLE_DIR,'Q1_V10_Table_FiveYear_WithinWindowTrends.csv'))
if 'overall_change_df' in globals():
    save_csv(overall_change_df,os.path.join(TABLE_DIR,'Q1_V10_Table_Overall_1995_2025.csv'))

# Model table: individual models + ensemble, mean and observed fold range.
model_table_all=summarize_outer_metrics(nested_folds_df).merge(model_stability_qc_df[['Model','Eligible','QC_Reason']],on='Model',how='left')
save_csv(model_table_all,os.path.join(TABLE_DIR,'Q1_V10_Table_Candidate_Model_Performance_and_QC.csv'))
model_table=summarize_outer_metrics(pd.concat([nested_folds_df[nested_folds_df.Model.isin(DEPLOYMENT_MODEL_NAMES)],ensemble_folds_df],ignore_index=True,sort=False))
save_csv(model_table,os.path.join(TABLE_DIR,'Q1_V10_Table_Model_Performance.csv'))

# Global trend/change-point tables are copied to the manuscript-table folder.
save_csv(trend_df,os.path.join(TABLE_DIR,'Q1_V10_Table_Global_Trends.csv'))
save_csv(change_point_df,os.path.join(TABLE_DIR,'Q1_V10_Table_Global_ChangePoints.csv'))
save_csv(annual_only_turnover_df,os.path.join(TABLE_DIR,'Q1_V10_Table_Annual_GainLossTurnover.csv'))

qc=pd.DataFrame([{
    'Annual_year_count':len(YEARS),
    'Common_Valid_Fraction':common_fraction,
    'Common_Seed_Valid_Fraction':COMMON_SEED_VALID_FRACTION,
    'Configured_Common_Coverage_Threshold':MIN_COMMON_VALID_FRACTION,
    'Common_Support_Policy':COMMON_SUPPORT_POLICY,
    'Input_Support_QC_Status':SUPPORT_QC_STATUS,
    'Common_Support_Threshold_Met':COMMON_COVERAGE_OK,
    'Annual_Support_Threshold_Met':SUPPORT_COVERAGE_OK,
    'River_Seed_Source':'SONGHAN.shp', 'Reference_Centerline_Source':'SONGHAN.shp',
    'Missing_Year_Plot_Mode':'join observed points; no imputation',
    'Uses_Annual_Variable_Support':True,
    'Requested_Year_Count':len(REQUESTED_YEARS),
    'Missing_Raster_Years':';'.join(map(str,MISSING_RASTER_YEARS)),
    'Complete_Annual_Series':not MISSING_RASTER_YEARS,
    'Change_patch_count':len(change_patches_df),
    'Spatial_range_km':SPATIAL_RANGE_M/1000,
    'Buffered_outer_evaluations':len(outer_splits),
    'Final_threshold':FINAL_THRESHOLD,
    'AOA_distance_threshold':AOA_DISTANCE_THRESHOLD,
    'Sample_prevalence':SAMPLE_PREVALENCE,
    'Deployment_prevalence':DEPLOYMENT_PREVALENCE,
    'Has_reference_centerline':reference_centerline is not None,
    'Cross_sections_or_transects_used':False,
    'Deployment_models':'|'.join(DEPLOYMENT_MODEL_NAMES),
    'Connected_change_only':CONNECTED_CHANGE_ONLY,
    'Change_connectivity_mode':CHANGE_CONNECTIVITY_MODE,
    'Uses_river_buffer_for_change_filter':False,
    'Publication_map_count':len(map_manifest) if 'map_manifest' in globals() else 0,
    'Five_year_interval_count':len(five_year_change_df) if 'five_year_change_df' in globals() else 0,
    'Five_year_trend_row_count':len(five_year_trend_df) if 'five_year_trend_df' in globals() else 0
}])
save_csv(qc,os.path.join(TABLE_DIR,'Q1_V10_Final_QC.csv'))

# Figure manifest.
fig_files=[]
for folder,label in [(FIG_DIR,'Main'),(SUPP_DIR,'Supplementary')]:
    for p in sorted(glob.glob(os.path.join(folder,'Q1_V10_Fig*.png'))):
        fig_files.append({'Set':label,'Figure':os.path.basename(p),'Path':p})
if 'map_manifest' in globals() and not map_manifest.empty:
    for _,r in map_manifest.iterrows():
        fig_files.append({'Set':'PublicationMap','Figure':os.path.basename(r['PNG']),'Path':r['PNG']})
figure_manifest=pd.DataFrame(fig_files)
save_csv(figure_manifest,os.path.join(TABLE_DIR,'Q1_V10_Figure_and_Map_Manifest.csv'))

display(summary)
display(qc)
display(figure_manifest)
print('\n'+'='*90)
print('HAN RIVER Q1 V10 — ANNUAL + 5-YEAR + 1995–2025 PLANFORM / NO TRANSECTS — COMPLETED')
print('Output root:',PROJECT_ROOT)
print('='*90)


# ==============================================================================
# V6 FINAL EVIDENCE / READINESS AUDIT
# ==============================================================================
def _has_real_rows(dfobj):
    if not isinstance(dfobj,pd.DataFrame) or dfobj.empty: return False
    if 'Status' in dfobj.columns and set(dfobj.Status.dropna().astype(str).unique()).issubset({'NOT_RUN','INSUFFICIENT','ERROR'}): return False
    return True

readiness_rows=[
    {'Domain':'Nested buffered spatial validation','Status':'PASS' if len(outer_splits)>=3 else 'FAIL','Role':'Primary discrimination/generalization evidence'},
    {'Domain':'Probability calibration + threshold selection','Status':'PASS' if np.isfinite(FINAL_THRESHOLD) else 'FAIL','Role':'Probabilistic reliability and deployment threshold'},
    {'Domain':'AOA + inter-model uncertainty','Status':'PASS' if 'annual_inference_qc' in globals() and not annual_inference_qc.empty else 'FAIL','Role':'Prediction support / extrapolation awareness'},
    {'Domain':'OOF residual spatial autocorrelation','Status':'COMPUTED_REVIEW_DEPENDENCE' if _has_real_rows(residual_moran_df) else 'NOT_RUN','Role':'Check remaining spatial dependence in errors'},
    {'Domain':'Temporal holdout validation','Status':'PASS' if _has_real_rows(temporal_validation_df) else 'NOT_RUN','Role':'Temporal transferability'},
    {'Domain':'Independent point validation','Status':'PASS' if _has_real_rows(independent_point_metrics) else 'NOT_RUN','Role':'External sample validation'},
    {'Domain':'Independent map validation','Status':'PASS' if _has_real_rows(reference_map_validation) else 'NOT_RUN','Role':'Map-level IoU/Dice/area/boundary validation'},
    {'Domain':'Annual + 5-year + 1995–2025 planform analysis','Status':'PASS' if len(five_year_change_df)>=5 and len(YEARS)>=20 else 'FAIL','Role':'Core morphodynamic results'},
    {'Domain':'Planform uncertainty propagation','Status':'PASS' if _has_real_rows(uncertainty_change_df) else 'NOT_RUN','Role':'Reliability envelope on area/gain/loss/trends'},
    {'Domain':'Acquisition/support QC','Status':'PASS' if _has_real_rows(acquisition_qc_df) else 'NOT_RUN','Role':'Sensor/support consistency'},
    {'Domain':'Acquisition season metadata','Status':'PASS' if ('Median_DOY' in acquisition_qc_df.columns and acquisition_qc_df.Median_DOY.notna().sum()>=len(YEARS)*0.8) else 'NOT_RUN','Role':'Season/water-stage comparability'},
    {'Domain':'Driver analysis','Status':'PASS' if _has_real_rows(driver_lag_df) else 'NOT_RUN','Role':'Process/context associations; not causal proof'},
    {'Domain':'Intervention timeline','Status':'PASS' if _has_real_rows(intervention_df) else 'NOT_RUN','Role':'Documented human-intervention context'},
    {'Domain':'Reach-level heterogeneity','Status':'PASS' if _has_real_rows(reach_annual_df) else 'OPTIONAL','Role':'Where changes concentrate without transects'},
]
q1_readiness_df=pd.DataFrame(readiness_rows)
save_csv(q1_readiness_df,os.path.join(TABLE_DIR,'Q1_V10_Q1_Evidence_Readiness_Audit.csv'))

# Consolidated evidence-manifest for Results/Supplement drafting.
evidence_tables=[]
for p in sorted(glob.glob(os.path.join(TABLE_DIR,'Q1_V10_*.csv'))):
    evidence_tables.append({'File':os.path.basename(p),'Path':p})
for p in sorted(glob.glob(os.path.join(SUPP_DIR,'Q1_V10_*.csv'))):
    evidence_tables.append({'File':os.path.basename(p),'Path':p})
evidence_manifest=pd.DataFrame(evidence_tables)
save_csv(evidence_manifest,os.path.join(TABLE_DIR,'Q1_V10_Evidence_Table_Manifest.csv'))

display(q1_readiness_df)
print('\nInterpretation rule: NOT_RUN means the required independent/external evidence was not supplied; do not replace it with model inference or causal wording.')
print('\n'+'='*90)
print('HAN RIVER Q1 V10 — VALIDATION + MULTI-SCALE PLANFORM + UNCERTAINTY/DRIVER EVIDENCE — COMPLETED')
print('Output root:',PROJECT_ROOT)
print('='*90)

# ==============================================================================
# 32. STRICT FINAL TOPOLOGY / RASTER-VECTOR / AREA-BALANCE AUDIT
# ==============================================================================
audit=[]
for yy in YEARS:
    with rasterio.open(os.path.join(RASTER_DIR,f'WaterMask_Ensemble_{int(yy)}.tif')) as src:
        a=src.read(1)==1
    b,info=connected_water(a,valid=YEAR_VALID_MASKS[int(yy)],require_seed=True)
    vector_mask=geometry_to_mask(annual_water[int(yy)])
    raster_ha=a.sum()*PIXEL_AREA_M2/10000
    vector_ha=annual_water[int(yy)].area/10000
    row={'Year':int(yy),'All_Water_Connected':bool(np.array_equal(a,b)),
         'Raster_Vector_Equal':bool(np.array_equal(a,vector_mask)),
         'Raster_Area_ha':raster_ha,'Vector_Area_ha':vector_ha,
         'Area_Residual_ha':vector_ha-raster_ha,
         'No_Water_Outside_Annual_Support':bool(not np.any(a & ~YEAR_VALID_MASKS[int(yy)]))}
    audit.append(row)
    if not (row['All_Water_Connected'] and row['Raster_Vector_Equal'] and
            row['No_Water_Outside_Annual_Support'] and abs(row['Area_Residual_ha'])<1e-6):
        raise AssertionError(f'Final topology/area audit failed: {row}')
final_connectivity_qc=pd.DataFrame(audit)
save_csv(final_connectivity_qc,os.path.join(TABLE_DIR,'Q1_V10_Final_Connectivity_QC.csv'))
interval_audit=[]
for y0,y1 in list(FIVE_YEAR_INTERVALS)+[LONG_TERM_INTERVAL]:
    available=y0 in annual_water and y1 in annual_water
    if available: geom_pair_metrics(annual_water[y0],annual_water[y1],y0,y1)
    interval_audit.append({'From_Year':y0,'To_Year':y1,'Status':'PASS' if available else 'NOT_RUN_MISSING_ENDPOINT',
        'Observed_Years':sum(y0<=yy<=y1 for yy in ANALYSIS_YEARS),
        'Expected_Years':y1-y0+1,'Missing_Years':';'.join(str(yy) for yy in range(y0,y1+1) if yy not in ANALYSIS_YEARS)})
save_csv(pd.DataFrame(interval_audit),os.path.join(TABLE_DIR,'Q1_V10_Fixed_Interval_Availability_Audit.csv'))
main_areas=annual_geometry_df.set_index('Year').Water_Area_ha
env_areas=uncertainty_area_df.set_index('Year').Area_Central_ha
if not np.allclose(main_areas.loc[YEARS],env_areas.loc[YEARS],atol=1e-6,rtol=0):
    raise AssertionError('Main annual areas do not match central uncertainty areas.')
q1_readiness_df=pd.concat([q1_readiness_df,pd.DataFrame([
    {'Domain':'Annual SONGHAN topology + raster/vector identity','Status':'PASS','Role':'Every reported water pixel belongs to a seeded component'},
    {'Domain':'Annual observed support coverage','Status':'PASS' if SUPPORT_COVERAGE_OK else 'REVIEW_REQUIRED',
     'Role':'Maps use valid predictors of each year; review changing coverage before annual-area trend interpretation.'},
    {'Domain':'Global common support diagnostic','Status':'DIAGNOSTIC_ONLY',
     'Role':f'{common_fraction:.1%} of study domain; never used to censor annual maps.'},
    {'Domain':'Pairwise observed change support','Status':'PASS',
     'Role':'Gain/loss only where both endpoints have real predictors; uncompared water exported in pair tables.'},
    {'Domain':'SONGHAN-only seed and reference','Status':'PASS',
     'Role':f'No occupancy/V8 river reference used; centerline source = {reference_centerline_mode}.'},

    {'Domain':'Connected map independent point validation','Status':'PASS' if _has_real_rows(connected_point_metrics_df) else 'NOT_RUN','Role':'Validate the map after topology filtering'},
    {'Domain':'SONGHAN seed provenance and study reach reviewed','Status':'REVIEW_REQUIRED','Role':'Confirm independent seed, river reach limits and coastline/tributary treatment'}
])],ignore_index=True)
q1_readiness_df=pd.concat([q1_readiness_df,pd.DataFrame([
    {'Domain':'Complete requested annual raster series','Status':'PASS' if not MISSING_RASTER_YEARS else 'PARTIAL',
     'Role':f'{len(ANALYSIS_YEARS)}/{len(REQUESTED_YEARS)} years observed; missing {MISSING_RASTER_YEARS}'},
    {'Domain':'Primary time-series inference','Status':'REVIEW_REQUIRED' if MISSING_RASTER_YEARS else 'PASS',
     'Role':'No nominal MK/Pettitt p-values for gapped series; Sen slopes use actual observed years'}
])],ignore_index=True)
save_csv(q1_readiness_df,os.path.join(TABLE_DIR,'Q1_V10_Q1_Evidence_Readiness_Audit.csv'))
evidence_manifest=pd.DataFrame([{'File':p.name,'Path':str(p)} for folder in [TABLE_DIR,SUPP_DIR]
                               for p in sorted(Path(folder).glob('Q1_V10_*.csv'))])
save_csv(evidence_manifest,os.path.join(TABLE_DIR,'Q1_V10_Evidence_Table_Manifest.csv'))
display(final_connectivity_qc); display(q1_readiness_df)
print('V10 original pipeline finished: annual water connected to SONGHAN; changes on pairwise observed support.')
print('Input support QC:', SUPPORT_QC_STATUS, '| common domain:', f'{common_fraction:.1%}',
      '| common SONGHAN seed:', f'{COMMON_SEED_VALID_FRACTION:.1%}')
print('Review support truncation and independent/external evidence before manuscript use.')

# V10-A: paired method comparisons on unique outer OOF observations.
# Bootstrap intervals condition on fitted OOF predictors; they do not include refitting uncertainty.
v10_comparison_rows = []
v10_bootstrap_rows = []
if RUN_V10_EXTENSIONS:
    wp = v10_method_unique_predictions.pivot(index=['Sample_Index','y_true'], columns='Model', values='Probability').dropna()
    yp = wp.index.get_level_values('y_true').to_numpy(int)
    sample_ids = wp.index.get_level_values('Sample_Index').to_numpy(int)
    for method in wp.columns:
        v10_comparison_rows.append({'Model':method, 'Aggregation':'unique sample outer OOF',
                                    **binary_metrics(yp, wp[method].to_numpy(), 0.5),
                                    'Threshold_Interpretation':'fixed 0.5 for pooled threshold metrics; fold tables use training-only thresholds'})
    v10_comparison = pd.DataFrame(v10_comparison_rows)
    save_csv(v10_comparison, os.path.join(V10_METHOD_DIR, 'V10_A_Pooled_Method_Comparison.csv'))
    group_ids = make_block_groups_xy(XY_M[sample_ids], BLOCK_SIZE_M)
    groups = np.unique(group_ids)
    rng = np.random.default_rng(RANDOM_SEED+901)
    if len(groups) >= 6:
        indexes = {g:np.flatnonzero(group_ids==g) for g in groups}
        # Same sampled blocks for every compared method; repeated origins already averaged.
        draws = [np.concatenate([indexes[g] for g in rng.choice(groups,len(groups),replace=True)])
                 for _ in range(V10_BOOTSTRAP_REPS)]
        primary = wp.SpatialStack.to_numpy()
        for method in [m for m in wp.columns if m != 'SpatialStack']:
            alternative = wp[method].to_numpy()
            for metric in ['Brier','ROC_AUC','Average_Precision']:
                def metric_value(truth, probability):
                    if metric=='Brier':return float(np.mean((truth-probability)**2))
                    if len(np.unique(truth))<2:return np.nan
                    return roc_auc_score(truth,probability) if metric=='ROC_AUC' else average_precision_score(truth,probability)
                delta = metric_value(yp,primary)-metric_value(yp,alternative)
                boot = np.array([metric_value(yp[idx],primary[idx])-metric_value(yp[idx],alternative[idx]) for idx in draws])
                finite = boot[np.isfinite(boot)]
                v10_bootstrap_rows.append({'Primary':'SpatialStack','Comparator':method,'Metric':metric,
                    'Delta_Primary_minus_Comparator':delta,
                    'Conditional_Bootstrap_Low':float(np.quantile(finite,.025)) if len(finite) else np.nan,
                    'Conditional_Bootstrap_High':float(np.quantile(finite,.975)) if len(finite) else np.nan,
                    'N_Geographic_Blocks':len(groups),'Valid_Replicates':len(finite),
                    'Interpretation':'conditional spatial-block bootstrap on unique OOF; not refitted or independent external confirmation'})
    else:
        v10_bootstrap_rows.append({'Status':'NOT_RUN','Reason':'Fewer than six spatial blocks; avoid an unstable bootstrap interval.'})
    v10_bootstrap = pd.DataFrame(v10_bootstrap_rows)
    save_csv(v10_bootstrap, os.path.join(V10_METHOD_DIR,'V10_A_Paired_Spatial_Block_Bootstrap.csv'))
    fig, axes = plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
    for ax,metric in zip(axes,['ROC_AUC','Average_Precision','Brier']):
        order=v10_comparison.sort_values(metric,ascending=metric=='Brier')
        ax.barh(order.Model,order[metric],color=['#0072B2' if z=='SpatialStack' else '#999999' for z in order.Model])
        ax.invert_yaxis();ax.set_xlabel(metric);ax.grid(axis='x',ls=':',alpha=.3)
    save_figure(fig,'V10_A_Method_Comparison',folder=V10_METHOD_DIR);plt.show()
    display(v10_comparison);display(v10_bootstrap)


# V10-B: fixed observation support, accounting reconciliation, and temporal trajectories.
def v10_read_water(year):
    with rasterio.open(os.path.join(RASTER_DIR,f'WaterMask_Ensemble_{int(year)}.tif')) as src:
        if src.shape != GRID_SHAPE or src.transform != GRID_TRANSFORM:
            raise ValueError('Water mask grid mismatch.')
        return src.read(1)==1

V10_YEARS = sorted(map(int,ANALYSIS_YEARS))
V10_PRIMARY_MASKS = {}
V10_PAIRS = []
v10_fixed_series = pd.DataFrame()
v10_support_accounting = pd.DataFrame()
if RUN_V10_EXTENSIONS:
    V10_PRIMARY_MASKS={year:v10_read_water(year) for year in V10_YEARS}
    for year,mask in V10_PRIMARY_MASKS.items():
        if np.any(mask & ~YEAR_VALID_MASKS[year]):raise AssertionError('Water outside observed support.')
    history = fixed_support_history([V10_PRIMARY_MASKS[z] for z in V10_YEARS],
                                   [YEAR_VALID_MASKS[z] for z in V10_YEARS],V10_YEARS)
    V10_COMMON = history['Common'] & DOMAIN_MASK
    if not np.array_equal(V10_COMMON,COMMON_VALID_MASK):raise AssertionError('Common support differs from upstream audit.')
    pixel_ha=PIXEL_AREA_M2/10000
    v10_fixed_series=pd.DataFrame([{'Year':year,
        'Annual_Observed_Area_ha':V10_PRIMARY_MASKS[year].sum()*pixel_ha,
        'Fixed_Support_Area_ha':(V10_PRIMARY_MASKS[year]&V10_COMMON).sum()*pixel_ha,
        'Annual_Valid_Domain_Fraction':YEAR_VALID_MASKS[year].sum()/DOMAIN_MASK.sum(),
        'Fixed_Support_Domain_Fraction':V10_COMMON.sum()/DOMAIN_MASK.sum(),
        'Fixed_Support_Land_Area_ha':V10_COMMON.sum()*pixel_ha} for year in V10_YEARS])
    save_csv(v10_fixed_series,os.path.join(V10_METHOD_DIR,'V10_B_Fixed_Support_Annual_Series.csv'))
    fixed_sen=theilslopes(v10_fixed_series.Fixed_Support_Area_ha,v10_fixed_series.Year)[0]
    save_csv(pd.DataFrame([{'From_Year':V10_YEARS[0],'To_Year':V10_YEARS[-1],
        'Observed_Years':len(V10_YEARS),'Fixed_Sen_ha_per_year':float(fixed_sen),
        'Inference':'descriptive slope on actual years; no nominal trend significance claim',
        'Support_Fraction':float(V10_COMMON.sum()/DOMAIN_MASK.sum())}]),
        os.path.join(V10_METHOD_DIR,'V10_B_Fixed_Support_Trend.csv'))
    requested_pairs=list(FIVE_YEAR_INTERVALS)+[LONG_TERM_INTERVAL]
    V10_PAIRS=sorted({tuple(map(int,pair)) for pair in requested_pairs if all(int(z) in V10_PRIMARY_MASKS for z in pair)})
    availability=[{'From_Year':a,'To_Year':b,'Status':'AVAILABLE' if a in V10_PRIMARY_MASKS and b in V10_PRIMARY_MASKS else 'MISSING_ENDPOINT'} for a,b in requested_pairs]
    save_csv(pd.DataFrame(availability),os.path.join(V10_METHOD_DIR,'V10_B_Endpoint_Availability.csv'))
    accounting=[]
    all_pairs=sorted(set(V10_PAIRS+list(zip(V10_YEARS[:-1],V10_YEARS[1:]))))
    for a,b in all_pairs:
        support=YEAR_VALID_MASKS[a]&YEAR_VALID_MASKS[b]
        met=pair_area_metrics(V10_PRIMARY_MASKS[a],V10_PRIMARY_MASKS[b],support,pixel_ha)
        full0=V10_PRIMARY_MASKS[a].sum()*pixel_ha;full1=V10_PRIMARY_MASKS[b].sum()*pixel_ha
        outside0=full0-met['A0_ha'];outside1=full1-met['A1_ha']
        reconciliation=(full1-full0)-(met['Net_ha']+outside1-outside0)
        if abs(reconciliation)>1e-6:raise AssertionError('Annual/pair-support area reconciliation failed.')
        fixed=pair_area_metrics(V10_PRIMARY_MASKS[a],V10_PRIMARY_MASKS[b],V10_COMMON,pixel_ha)
        accounting.append({'From_Year':a,'To_Year':b,'Calendar_Interval':b-a,'Consecutive_Annual':b-a==1,
            **met,'Full_A0_ha':full0,'Full_A1_ha':full1,'Full_Difference_ha':full1-full0,
            'Uncompared_A0_ha':outside0,'Uncompared_A1_ha':outside1,'Reconciliation_Residual_ha':reconciliation,
            'Fixed_Common_Net_ha':fixed['Net_ha'],'Endpoint_Net_ha_per_year':met['Net_ha']/(b-a)})
    v10_support_accounting=pd.DataFrame(accounting)
    save_csv(v10_support_accounting,os.path.join(V10_METHOD_DIR,'V10_B_Support_and_Area_Reconciliation.csv'))
    trajectory=np.full(GRID_SHAPE,255,'uint8');trajectory[V10_COMMON]=0
    trajectory[V10_COMMON&history['Ever']]=5
    trajectory[history['Recurrent_Candidate']]=4
    trajectory[history['Terminal_Gain_Candidate']]=3
    trajectory[history['Terminal_Loss_Candidate']]=2
    trajectory[history['Always']]=1
    trajectory_names={0:'always observed dry',1:'water in all observed years',2:'endpoint loss + final three calendar years dry',
                      3:'endpoint gain + final three calendar years wet',4:'at least two observed adjacent-calendar transitions',5:'other water history'}
    write_grid(os.path.join(V10_MAP_DIR,'V10_B_Trajectory_Class.tif'),trajectory,255,'uint8')
    for key in ['First_Water_Year','Last_Water_Year']:
        write_grid(os.path.join(V10_MAP_DIR,f'V10_B_{key}.tif'),history[key],-9999,'int16')
    write_grid(os.path.join(V10_MAP_DIR,'V10_B_Adjacent_Calendar_Transitions.tif'),
               np.where(DOMAIN_MASK,history['Adjacent_Transitions'],65535),65535,'uint16')
    save_csv(pd.DataFrame([{'Class':i,'Description':desc,'Area_ha':float((trajectory==i).sum()*pixel_ha),
                           'Domain':'global common observed support','Physical_Cause_Confirmed':False}
                          for i,desc in trajectory_names.items()]),os.path.join(V10_METHOD_DIR,'V10_B_Trajectory_Areas.csv'))
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    axes[0].plot(v10_fixed_series.Year,v10_fixed_series.Annual_Observed_Area_ha,'o-',ms=3,label='annual observed support')
    axes[0].plot(v10_fixed_series.Year,v10_fixed_series.Fixed_Support_Area_ha,'o-',ms=3,label='fixed common support (diagnostic)')
    axes[0].set(xlabel='Year',ylabel='Mapped water area (ha)');axes[0].legend(frameon=False)
    axes[1].plot(v10_fixed_series.Year,v10_fixed_series.Annual_Valid_Domain_Fraction,'o-',ms=3)
    axes[1].axhline(v10_fixed_series.Fixed_Support_Domain_Fraction.iloc[0],ls='--',color='gray')
    axes[1].set(xlabel='Year',ylabel='Observed fraction of analysis domain',ylim=(0,1))
    for ax in axes:ax.grid(ls=':',alpha=.3)
    save_figure(fig,'V10_B_Fixed_Support_Comparison',folder=V10_METHOD_DIR);plt.show()
    print('Terminal-loss classes are candidates for independent interpretation, not proven permanent land conversion.')


# V10-C: coupled scenario propagation. Exactly the SAME scenario at both endpoints.
# No independent low/high endpoint pairing; no interpretation as a statistical CI.
def v10_scenario_cache_path(year):
    return os.path.join(RAW_CACHE_DIR,f'V10_Scenario_Masks_{int(year)}.npz')

def v10_read_scenario_masks(year):
    with np.load(v10_scenario_cache_path(year),allow_pickle=False) as z:
        if str(z['signature'].item()) != INPUT_SIGNATURE+METHOD_SIGNATURE:
            raise ValueError('Scenario cache belongs to a different input/method run.')
        if tuple(z['shape']) != GRID_SHAPE:
            raise ValueError('Scenario grid mismatch.')
        if not np.array_equal(z['scenario_ids'],v10_scenarios.Scenario_ID.to_numpy()):
            raise ValueError('Scenario order differs.')
        return np.unpackbits(z['packed'],axis=1,count=int(np.prod(GRID_SHAPE))).reshape((-1,)+GRID_SHAPE).astype(bool)

def v10_probability_for_method(year, method):
    kind={'SpatialStack':'Probability','UniformEnsemble':'Probability_Uniform'}.get(method,f'Probability_{method}')
    with rasterio.open(raw_prediction_path(kind,year)) as src:
        if src.shape != GRID_SHAPE or src.transform != GRID_TRANSFORM:
            raise ValueError('Probability cache grid differs.')
        return src.read(1)

def v10_pair_votes(a,b):
    support=YEAR_VALID_MASKS[a]&YEAR_VALID_MASKS[b]
    left,right=v10_read_scenario_masks(a),v10_read_scenario_masks(b)
    counts=np.zeros((4,)+GRID_SHAPE,'uint16')
    for w0,w1 in zip(left,right):
        classes=change_classes(w0,w1,support)
        for j in range(4):counts[j]+=(classes==j).astype('uint16')
    central=change_classes(V10_PRIMARY_MASKS[a],V10_PRIMARY_MASKS[b],support)
    votes=summarize_scenario_votes(counts,support,central,V10_CONSISTENCY_FRACTION)
    if not np.all(counts[:,support].sum(axis=0)==len(v10_scenarios)):
        raise AssertionError('Every supported pixel must have one state per scenario.')
    return support,central,votes

v10_scenarios=pd.DataFrame()
v10_scenario_changes=pd.DataFrame()
v10_scenario_summary=pd.DataFrame()
if RUN_V10_EXTENSIONS:
    rows=[]
    for method in V10_SCENARIO_ENSEMBLES:
        anchor=FINAL_THRESHOLD if method=='SpatialStack' else UNIFORM_FINAL_THRESHOLD
        for offset in V10_SCENARIO_OFFSETS:
            for rule in V10_SCENARIO_CONNECTIVITY:
                for mmu in V10_SCENARIO_MMUS:
                    rows.append({'Method':method,'Threshold':float(np.clip(anchor+offset,.01,.99)),
                                 'Threshold_Offset':offset,'Connectivity':int(rule),'MMU':int(mmu)})
    v10_scenarios=pd.DataFrame(rows).drop_duplicates(['Method','Threshold','Connectivity','MMU']).reset_index(drop=True)
    v10_scenarios.insert(0,'Scenario_ID',[f'S{i:03d}' for i in range(len(v10_scenarios))])
    save_csv(v10_scenarios,os.path.join(V10_METHOD_DIR,'V10_C_Scenario_Manifest.csv'))
    if len(v10_scenarios)>np.iinfo(np.uint16).max:raise ValueError('Too many scenarios for uint16 votes.')
    area_rows=[]
    for year in V10_YEARS:
        probabilities={method:v10_probability_for_method(year,method) for method in V10_SCENARIO_ENSEMBLES}
        masks=[]
        for scenario in v10_scenarios.itertuples():
            p=probabilities[scenario.Method]
            if not np.isfinite(p[YEAR_VALID_MASKS[year]]).all():raise ValueError('Scenario probability missing on annual valid support.')
            kept,audit=connected_water(p>=scenario.Threshold,valid=YEAR_VALID_MASKS[year],
                                     connectivity=scenario.Connectivity,min_pixels=scenario.MMU,require_seed=False)
            masks.append(kept)
            area_rows.append({'Year':year,'Scenario_ID':scenario.Scenario_ID,
                'Annual_Observed_Area_ha':kept.sum()*PIXEL_AREA_M2/10000,
                'Fixed_Support_Area_ha':(kept&V10_COMMON).sum()*PIXEL_AREA_M2/10000,
                'Seeded_Components':audit['Seeded_Components'],'Empty_Water_Scenario':not kept.any()})
        masks=np.stack(masks)
        np.savez_compressed(v10_scenario_cache_path(year),packed=np.packbits(masks.reshape(len(masks),-1),axis=1),
                            shape=np.asarray(GRID_SHAPE),scenario_ids=v10_scenarios.Scenario_ID.to_numpy(dtype='U10'),
                            signature=np.array(INPUT_SIGNATURE+METHOD_SIGNATURE))
        print('V10 coupled scenarios:',year,len(masks))
    v10_scenario_annual=pd.DataFrame(area_rows)
    save_csv(v10_scenario_annual,os.path.join(V10_METHOD_DIR,'V10_C_Scenario_Annual_Areas.csv'))
    trends=[]
    for sid,sub in v10_scenario_annual.groupby('Scenario_ID'):
        trends.append({'Scenario_ID':sid,'Fixed_Sen_ha_per_year':float(theilslopes(sub.Fixed_Support_Area_ha,sub.Year)[0]),
                       'N_Observed_Years':len(sub),'Interpretation':'scenario sensitivity, not trend confidence interval'})
    save_csv(pd.DataFrame(trends).merge(v10_scenarios,on='Scenario_ID'),os.path.join(V10_METHOD_DIR,'V10_C_Scenario_Fixed_Support_Trends.csv'))
    change_rows=[];summary_rows=[]
    for a,b in V10_PAIRS:
        support=YEAR_VALID_MASKS[a]&YEAR_VALID_MASKS[b]
        left,right=v10_read_scenario_masks(a),v10_read_scenario_masks(b)
        for scenario,w0,w1 in zip(v10_scenarios.itertuples(),left,right):
            metrics=pair_area_metrics(w0,w1,support,PIXEL_AREA_M2/10000)
            change_rows.append({'From_Year':a,'To_Year':b,'Scenario_ID':scenario.Scenario_ID,**metrics})
        sub=pd.DataFrame([r for r in change_rows if r['From_Year']==a and r['To_Year']==b])
        support,central,votes=v10_pair_votes(a,b)
        for j,label in [(1,'Gain'),(2,'Loss'),(3,'Persistent')]:
            write_grid(os.path.join(V10_MAP_DIR,f'V10_C_{label}_Scenario_Fraction_{a}_{b}.tif'),votes['Fractions'][j],np.nan,'float32')
        write_grid(os.path.join(V10_MAP_DIR,f'V10_C_Central_Class_Agreement_{a}_{b}.tif'),votes['Central_Agreement'],np.nan,'float32')
        write_grid(os.path.join(V10_MAP_DIR,f'V10_C_State_Entropy_{a}_{b}.tif'),votes['Entropy'],np.nan,'float32')
        write_grid(os.path.join(V10_MAP_DIR,f'V10_C_Central_Change_Class_{a}_{b}.tif'),central,255,'uint8')
        summary_rows.append({'From_Year':a,'To_Year':b,'Scenario_Count':len(sub),
            'Net_Min_ha':sub.Net_ha.min(),'Net_Max_ha':sub.Net_ha.max(),
            'Negative_Net_Scenario_Fraction':float((sub.Net_ha<0).mean()),
            'Positive_Net_Scenario_Fraction':float((sub.Net_ha>0).mean()),
            'Turnover_Min_ha':sub.Turnover_ha.min(),'Turnover_Max_ha':sub.Turnover_ha.max(),
            'Consistent_Central_Gain_ha':votes['Consistent_Gain'].sum()*PIXEL_AREA_M2/10000,
            'Consistent_Central_Loss_ha':votes['Consistent_Loss'].sum()*PIXEL_AREA_M2/10000,
            'Consistency_Threshold':V10_CONSISTENCY_FRACTION,
            'Interpretation':'paired configuration sensitivity; scenario fractions are not probabilities'})
        polygons=[]
        for kind in ['Consistent_Gain','Consistent_Loss']:
            geom=mask_geometry(votes[kind])
            if not geom.is_empty:polygons.append({'Type':kind,'From_Year':a,'To_Year':b,'geometry':geom})
        if polygons:
            gpd.GeoDataFrame(polygons,crs=WORK_CRS).to_file(
                os.path.join(V10_MAP_DIR,f'V10_C_Consistent_Change_{a}_{b}.gpkg'),layer='consistent_change',driver='GPKG')
    v10_scenario_changes=pd.DataFrame(change_rows).merge(v10_scenarios,on='Scenario_ID')
    v10_scenario_summary=pd.DataFrame(summary_rows)
    save_csv(v10_scenario_changes,os.path.join(V10_METHOD_DIR,'V10_C_Coupled_Scenario_Endpoint_Changes.csv'))
    save_csv(v10_scenario_summary,os.path.join(V10_METHOD_DIR,'V10_C_Coupled_Scenario_Summary.csv'))
    fig,ax=plt.subplots(figsize=(9,4))
    positions=np.arange(len(v10_scenario_summary));sub=v10_scenario_summary
    ax.vlines(positions,sub.Net_Min_ha,sub.Net_Max_ha,color='#0072B2',lw=3)
    central_values=[pair_area_metrics(V10_PRIMARY_MASKS[a],V10_PRIMARY_MASKS[b],YEAR_VALID_MASKS[a]&YEAR_VALID_MASKS[b],PIXEL_AREA_M2/10000)['Net_ha'] for a,b in V10_PAIRS]
    ax.plot(positions,central_values,'ko',ms=4);ax.axhline(0,color='gray',ls='--')
    ax.set_xticks(positions,[f'{a}–{b}' for a,b in V10_PAIRS],rotation=30)
    ax.set_ylabel('Net mapped-water change (ha)');ax.grid(axis='y',ls=':',alpha=.3)
    save_figure(fig,'V10_C_Coupled_Scenario_Ranges',folder=V10_METHOD_DIR);plt.show()
    display(v10_scenario_summary)


# V10-D: spatial concentration and verification priorities, without transects.
# Default cells are regular raster partitions, NOT hydrological reaches.
def v10_build_zones():
    cell_pixels=max(1,int(round(V10_GRID_TARGET_M/PIXEL_SIZE_M)))
    ids=grid_zone_ids(DOMAIN_MASK,cell_pixels)
    feats=[{'geometry':geom,'properties':{'Zone_ID':int(value)}} for geom,value in
           shapes(ids,mask=DOMAIN_MASK,transform=GRID_TRANSFORM,connectivity=4)]
    grid=gpd.GeoDataFrame.from_features(feats,crs=WORK_CRS).dissolve(by='Zone_ID',as_index=False)
    grid['Zone_Type']='regular_pixel_grid'
    grid['Actual_Cell_Size_m']=cell_pixels*PIXEL_SIZE_M
    grid.to_file(os.path.join(V10_MAP_DIR,'V10_D_Analysis_Grid.gpkg'),layer='analysis_grid',driver='GPKG')
    partitions=[('Grid',ids,grid)]
    if REACHES_SHP and os.path.isfile(REACHES_SHP):
        custom=read_required_vector(REACHES_SHP,polygon_only=True).reset_index(drop=True)
        custom.geometry=custom.geometry.intersection(RIVER_DOMAIN_GEOM)
        custom=custom[~custom.geometry.is_empty].copy().reset_index(drop=True)
        for i,geom in enumerate(custom.geometry):
            for j in custom.sindex.query(geom,predicate='intersects'):
                if j>i and geom.intersection(custom.geometry.iloc[j]).area>1e-6:
                    raise ValueError('Supplied reach polygons overlap; provide a disjoint partition.')
        custom['Zone_ID']=np.arange(1,len(custom)+1)
        custom['Zone_Type']='user_supplied_reach_polygon'
        custom_ids=rasterize([(geom,int(i)) for geom,i in zip(custom.geometry,custom.Zone_ID)],
                             out_shape=GRID_SHAPE,transform=GRID_TRANSFORM,fill=0,all_touched=False,dtype='int32')
        custom_ids=np.where(DOMAIN_MASK,custom_ids,0)
        partitions.append(('Reaches',custom_ids,custom))
    return partitions

v10_zone_stats=pd.DataFrame()
v10_zone_coverage=pd.DataFrame()
if RUN_V10_EXTENSIONS:
    partitions=v10_build_zones();all_rows=[];coverage=[]
    for partition,ids,vector in partitions:
        write_grid(os.path.join(V10_MAP_DIR,f'V10_D_{partition}_Zone_ID.tif'),np.where(DOMAIN_MASK,ids,-9999),-9999,'int32')
        for a,b in V10_PAIRS:
            support,central,votes=v10_pair_votes(a,b)
            unstable=support&np.isin(central,[1,2])&(votes['Central_Agreement']<V10_CONSISTENCY_FRACTION)
            frame=zone_pair_statistics(ids,central,PIXEL_AREA_M2/10000,
                                      votes['Consistent_Gain'],votes['Consistent_Loss'],unstable)
            frame['Partition']=partition;frame['From_Year']=a;frame['To_Year']=b
            frame['Net_ha_per_year']=frame.Net_ha/(b-a)
            frame['Net_pct_of_initial_water']=np.divide(100*frame.Net_ha,frame.A0_ha,
                out=np.full(len(frame),np.nan),where=frame.A0_ha>0)
            total_pixels=np.bincount(ids[DOMAIN_MASK].ravel(),minlength=int(ids.max())+1)
            frame['Zone_Domain_Area_ha']=total_pixels[frame.Zone_ID.to_numpy(int)]*PIXEL_AREA_M2/10000
            frame['Comparable_Fraction_of_Zone']=frame.Support_Area_ha/frame.Zone_Domain_Area_ha
            all_rows.append(frame)
            coverage.append({'Partition':partition,'From_Year':a,'To_Year':b,
                'Whole_Pair_Support_ha':support.sum()*PIXEL_AREA_M2/10000,
                'Covered_Pair_Support_ha':(support&(ids>0)).sum()*PIXEL_AREA_M2/10000,
                'Uncovered_Pair_Support_ha':(support&(ids==0)).sum()*PIXEL_AREA_M2/10000})
            if partition=='Grid' and not np.isclose(frame.Net_ha.sum(),pair_area_metrics(
                V10_PRIMARY_MASKS[a],V10_PRIMARY_MASKS[b],support,PIXEL_AREA_M2/10000)['Net_ha'],atol=1e-6):
                raise AssertionError('Grid zones do not reconcile to whole-domain change.')
            # Preserve all zones in CSV; map only zones with mapped water at either endpoint.
            map_frame=vector.merge(frame,on='Zone_ID',how='inner')
            active=map_frame[(map_frame.A0_ha+map_frame.A1_ha)>0].copy()
            if not active.empty:
                active.to_file(os.path.join(V10_MAP_DIR,f'V10_D_{partition}_Changes_{a}_{b}.gpkg'),layer='zone_changes',driver='GPKG')
                fig,axes=plt.subplots(1,2,figsize=(10.5,4),constrained_layout=True)
                active.plot(column='Consistent_Loss_ha',cmap='OrRd',legend=True,ax=axes[0])
                active.plot(column='Unstable_Central_Change_ha',cmap='Purples',legend=True,ax=axes[1])
                axes[0].set_title('Mapped loss consistent across scenarios (ha)')
                axes[1].set_title('Central change sensitive to scenarios (ha)')
                for ax in axes:ax.set_axis_off()
                save_figure(fig,f'V10_D_{partition}_Verification_Priorities_{a}_{b}',folder=V10_METHOD_DIR);plt.show()
            for priority,metric in [('Consistent_Loss','Consistent_Loss_ha'),('Verify_Unstable','Unstable_Central_Change_ha')]:
                ranked=frame[frame[metric]>0].sort_values(metric,ascending=False).head(20).copy()
                ranked['Priority_Purpose']='independent site interpretation; not a validated flood-risk score'
                save_csv(ranked,os.path.join(V10_METHOD_DIR,f'V10_D_{partition}_{priority}_Top20_{a}_{b}.csv'))
    v10_zone_stats=pd.concat(all_rows,ignore_index=True) if all_rows else pd.DataFrame()
    v10_zone_coverage=pd.DataFrame(coverage)
    save_csv(v10_zone_stats,os.path.join(V10_METHOD_DIR,'V10_D_All_Zone_Change_Statistics.csv'))
    save_csv(v10_zone_coverage,os.path.join(V10_METHOD_DIR,'V10_D_Zone_Partition_Coverage.csv'))


# V10-E1 — INDEPENDENT REFERENCE ENGINE (also runnable without training cells)
# Statistical foundation: Olofsson et al. (2014), doi:10.1016/j.rse.2014.02.015.
# Reference labels are external observations, never model predictions.
import json
import hashlib
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm

REF_CLASS_NAMES = {0: 'stable_non_connected_water', 1: 'gain',
                   2: 'loss', 3: 'persistent_connected_water'}
REF_ENGINE_VERSION = 'V10_REFERENCE_ASSESSMENT_1.0'
REF_METADATA = ['Reference_Source', 'Reference_Date0', 'Reference_Date1', 'Interpreter']


def ref_save(df, path, index=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index, encoding='utf-8-sig')


def ref_text(series):
    return series.fillna('').astype(str).str.strip()


def ref_complete_labels(design, labels, max_year_offset=0):
    """Require a response for every original sampling unit and retain its identity."""
    required = {'Sample_ID', 'Sampling_Frame_ID', 'Reference_Class', *REF_METADATA}
    missing = required - set(labels.columns)
    if missing:
        raise ValueError('Missing reference columns: ' + ', '.join(sorted(missing)))
    lab = labels.copy()
    lab['Sample_ID'] = ref_text(lab.Sample_ID)
    if lab.Sample_ID.duplicated().any():
        raise ValueError('Duplicate Sample_ID in the reference input.')
    expected, received = set(design.Sample_ID.astype(str)), set(lab.Sample_ID)
    if received != expected:
        raise ValueError(f'Incomplete/mismatched sample: missing={len(expected-received)}, extra={len(received-expected)}. No nonresponse deletion.')
    lab = lab.set_index('Sample_ID').loc[design.Sample_ID.astype(str)].reset_index()
    identity = ['Sampling_Frame_ID', 'From_Year', 'To_Year', 'Row', 'Col']
    for col in identity:
        if col in lab and col in design:
            left = ref_text(lab[col]) if col == 'Sampling_Frame_ID' else pd.to_numeric(lab[col], errors='coerce')
            right = ref_text(design[col].reset_index(drop=True)) if col == 'Sampling_Frame_ID' else design[col].to_numpy()
            if not np.asarray(left == right).all():
                raise ValueError(f'Reference input changed {col}; use its matching original design.')
    values = pd.to_numeric(lab.Reference_Class, errors='coerce')
    if not values.isin([0, 1, 2, 3]).all():
        raise ValueError('Every planned unit needs Reference_Class exactly 0, 1, 2 or 3.')
    lab['Reference_Class'] = values.astype(int)
    for col in REF_METADATA:
        if ref_text(lab[col]).eq('').any():
            raise ValueError(f'Incomplete {col}. Record independent source, actual dates and interpreter.')
    for date_col, year_col in [('Reference_Date0', 'From_Year'), ('Reference_Date1', 'To_Year')]:
        text_dates = ref_text(lab[date_col])
        dates = pd.to_datetime(text_dates, format='%Y-%m-%d', errors='coerce')
        if dates.isna().any():
            raise ValueError(f'{date_col}: use actual ISO dates YYYY-MM-DD.')
        if year_col in design:
            offset = np.abs(dates.dt.year.to_numpy() - design[year_col].to_numpy(int))
            if (offset > int(max_year_offset)).any():
                raise ValueError(f'{date_col}: reference year differs from endpoint by more than declared max_year_offset={max_year_offset}.')
    c = lab.Reference_Class.to_numpy(int)
    connected = [np.isin(c, [2, 3]).astype(int), np.isin(c, [1, 3]).astype(int)]
    for k in [0, 1]:
        col = f'Reference_Water{k}'
        if col in lab:
            numeric = pd.to_numeric(lab[col], errors='coerce')
            supplied = ref_text(lab[col]).ne('')
            if not numeric[supplied].isin([0, 1]).all():
                raise ValueError(f'{col} must be 0/1 or blank; it represents physical water before connectivity filtering.')
            if ((connected[k] == 1) & (numeric.to_numpy() == 0)).any():
                raise ValueError(f'{col}=0 contradicts a connected-water reference class.')
            lab[col] = numeric
    return lab


def ref_weighted_matrix(design, frame, mapped, truth, classes=4):
    """Area-proportion matrix and its full design covariance under stratified SRSWOR.

    Rows are mapped classes; columns are reference classes. The original change
    strata remain the sampling strata for endpoint/binary assessments as well.
    """
    k = int(classes)
    d = design.reset_index(drop=True)
    mapped, truth = np.asarray(mapped), np.asarray(truth)
    if len(d) != len(mapped) or len(d) != len(truth):
        raise ValueError('Design, predictions and reference labels have different lengths.')
    if not np.isin(mapped, np.arange(k)).all() or not np.isin(truth, np.arange(k)).all():
        raise ValueError('Invalid mapped/reference class; missing labels cannot be removed.')
    f = frame.copy()
    if f.Stratum.duplicated().any() or not set(d.Stratum).issubset(set(f.Stratum)):
        raise ValueError('Invalid/duplicate sampling strata.')
    total = int(f.Population_N.sum())
    if total <= 0:
        raise ValueError('Empty sampling frame.')
    mean, covariance = np.zeros(k*k), np.zeros((k*k, k*k))
    sample_weights = np.zeros(len(d))
    eye = np.eye(k*k)
    for row in f.itertuples():
        population, planned = int(row.Population_N), int(row.Planned_n)
        selected = np.flatnonzero(d.Stratum.to_numpy() == int(row.Stratum))
        n = len(selected)
        if n != planned or n > population or (population and not n):
            raise ValueError('Incomplete stratum or invalid sample allocation.')
        if not population:
            continue
        if n < 2 and n < population:
            raise ValueError('At least two responses are needed in each noncensus stratum for variance.')
        weight = population/total
        x = eye[mapped[selected].astype(int)*k + truth[selected].astype(int)]
        mean += weight*x.mean(axis=0)
        sample_weights[selected] = weight/n
        if n < population:
            centered = x - x.mean(axis=0)
            covariance += weight**2*(1-n/population)*(centered.T @ centered)/((n-1)*n)
    if not np.isclose(mean.sum(), 1):
        raise AssertionError('Area-proportion matrix does not sum to one.')
    return mean.reshape(k, k), covariance, sample_weights


def ref_accuracy(matrix, covariance, confidence=0.95):
    """OA and class UA/PA, with delta-method design standard errors."""
    k = matrix.shape[0]
    z = float(norm.ppf((1+confidence)/2))
    vector = matrix.ravel()
    def interval(value, gradient):
        se = float(np.sqrt(max(0., gradient @ covariance @ gradient)))
        return se, max(0., value-z*se), min(1., value+z*se)
    oa_grad = np.eye(k).ravel()
    oa = float(np.trace(matrix))
    oa_se, oa_lo, oa_hi = interval(oa, oa_grad)
    rows = []
    for c in range(k):
        record = {'Class': c, 'Overall_Accuracy': oa, 'OA_SE': oa_se,
                  'OA_CI95_Low': oa_lo, 'OA_CI95_High': oa_hi}
        for name, positions in [('Users', np.arange(c*k, (c+1)*k)),
                                ('Producers', np.arange(c, k*k, k))]:
            den, num = float(vector[positions].sum()), float(matrix[c, c])
            if den == 0:
                value, se, lo, hi = [np.nan]*4
            else:
                value = num/den
                gradient = np.zeros(k*k)
                gradient[positions] = -num/den**2
                gradient[c*k+c] += 1/den
                se, lo, hi = interval(value, gradient)
            record.update({f'{name}_Accuracy': value, f'{name}_SE': se,
                           f'{name}_CI95_Low': lo, f'{name}_CI95_High': hi})
        record['CI_Method'] = 'stratified SRSWOR; normal/delta approximation; probability limits clipped to [0,1]'
        record['Status'] = 'COMPUTED'
        rows.append(record)
    return pd.DataFrame(rows)


def ref_area_estimates(matrix, covariance, frame, pixel_ha, confidence=0.95):
    """Estimate change areas; Net variance retains gain/loss covariance."""
    area = float(frame.Population_N.sum())*float(pixel_ha)
    z = float(norm.ppf((1+confidence)/2))
    targets = {f'Class_{j}': (np.arange(4) == j).astype(float) for j in range(4)}
    targets.update(Net=np.array([0., 1., -1., 0.]), Turnover=np.array([0., 1., 1., 0.]),
                   Water0=np.array([0., 0., 1., 1.]), Water1=np.array([0., 1., 0., 1.]))
    names = {**{f'Class_{j}': REF_CLASS_NAMES[j] for j in range(4)},
             'Net': 'net_change', 'Turnover': 'gross_change',
             'Water0': 'start_connected_water', 'Water1': 'end_connected_water'}
    mapped_proportion = frame.set_index('Stratum').Population_N.reindex(range(4), fill_value=0).to_numpy()/frame.Population_N.sum()
    rows = []
    for quantity, target in targets.items():
        gradient = np.tile(target, 4)
        estimate = float(area * (matrix.ravel() @ gradient))
        se = float(area*np.sqrt(max(0., gradient @ covariance @ gradient)))
        rows.append({'Quantity': quantity, 'Quantity_Name': names[quantity],
                     'Mapped_Area_ha': float(area*(mapped_proportion @ target)),
                     'Estimate_ha': estimate, 'SE_ha': se,
                     'CI95_Low_ha': estimate-z*se, 'CI95_High_ha': estimate+z*se,
                     'Sampling_Frame_Area_ha': area,
                     'CI_Method': 'normal approximation; design-based stratified SRSWOR with finite-population correction',
                     'Status': 'COMPUTED',
                     'Caution': 'Sampling CI only; rare-class/zero-SE normal intervals need review. Reference, tide and season errors are not included.'})
    result = pd.DataFrame(rows)
    indexed = result.set_index('Quantity').Estimate_ha
    if not np.isclose(indexed['Water1']-indexed['Water0'], indexed['Net']):
        raise AssertionError('Adjusted area balance failed.')
    return result


def ref_binary_summary(matrix):
    tn, fp, fn, tp = matrix[0, 0], matrix[1, 0], matrix[0, 1], matrix[1, 1]
    def divide(x, y):
        return float(x/y) if y > 0 else np.nan
    precision, recall = divide(tp, tp+fp), divide(tp, tp+fn)
    specificity = divide(tn, tn+fp)
    return {'Accuracy': float(tn+tp), 'Balanced_Accuracy': (recall+specificity)/2,
            'Precision': precision, 'Recall': recall,
            'F1': divide(2*tp, 2*tp+fp+fn),
            'MCC': divide(tp*tn-fp*fn, np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))),
            'TN_Area_Proportion': float(tn), 'FP_Area_Proportion': float(fp),
            'FN_Area_Proportion': float(fn), 'TP_Area_Proportion': float(tp)}


def ref_progress_audit(design, labels):
    """Show unresolved labels/metadata without treating missing answers as dry."""
    columns = ['Sample_ID', 'Sampling_Frame_ID']
    audit = design[columns].copy()
    if not labels.empty and not labels.Sample_ID.duplicated().any():
        extra = [x for x in ['Reference_Class', *REF_METADATA] if x in labels]
        audit = audit.merge(labels[['Sample_ID', *extra]], on='Sample_ID', how='left', validate='one_to_one')
    issues = []
    for col in ['Reference_Class', *REF_METADATA]:
        if col not in audit:
            audit[col] = np.nan
        bad = ~pd.to_numeric(audit[col], errors='coerce').isin(range(4)) if col == 'Reference_Class' else ref_text(audit[col]).eq('')
        audit[col+'_Missing'] = bad
        issues.append(bad.to_numpy())
    audit['Needs_Reference_Completion'] = np.any(issues, axis=0)
    return audit


def ref_grid_array(path, grid=None):
    import rasterio
    with rasterio.open(path) as src:
        here = {'shape': src.shape, 'transform': src.transform, 'crs': src.crs}
        if src.crs is None:
            raise ValueError(f'Missing CRS: {path}')
        if grid is not None and any(here[x] != grid[x] for x in here):
            raise ValueError(f'Grid/CRS mismatch: {path}')
        array = src.read(1)
        valid = src.read_masks(1) > 0
    return array, valid, here


def ref_load_run(root, pairs):
    """Read existing map outputs and saved designs; no inference or training."""
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'Existing completed V10 run not found: {root}')
    years = sorted({int(y) for pair in pairs for y in pair})
    masks, support, grid = {}, {}, None
    for year in years:
        path = root/'02_Annual_Rasters'/f'WaterMask_Ensemble_{year}.tif'
        array, valid, grid = ref_grid_array(path, grid)
        if not np.isin(array[valid], [0, 1]).all():
            raise ValueError(f'Water mask must contain 0/1 on observed support: {path}')
        masks[year], support[year] = (array == 1) & valid, valid
        original_support = root/'00_Input_Support_QC'/f'Annual_Valid_Support_{year}.tif'
        if original_support.is_file():
            s, good, _ = ref_grid_array(original_support, grid)
            if not np.array_equal(valid, (s == 1) & good):
                raise ValueError(f'Water map observed support differs from annual valid support: {year}')
    if not grid['crs'].is_projected or grid['crs'].linear_units not in ['metre', 'meter', 'metres', 'meters']:
        raise ValueError('Area estimation requires a projected CRS in metres.')
    transform = grid['transform']
    pixel_ha = abs(transform.a*transform.e-transform.b*transform.d)/10000
    sample_dir = root/'09_V10_Method_and_Practice'/'Independent_Validation'
    return {'root': root, 'grid': grid, 'pixel_ha': pixel_ha, 'masks': masks,
            'support': support, 'sample_dir': sample_dir,
            'method_dir': sample_dir.parent, 'table_dir': root/'07_Tables'}


def ref_check_saved_design(context, a, b, design, frame):
    required = {'Sample_ID', 'Sampling_Frame_ID', 'Stratum', 'Row', 'Col', 'From_Year', 'To_Year'}
    if not required.issubset(design.columns):
        raise ValueError('Saved sample design is missing identity/grid fields.')
    if design.Sample_ID.duplicated().any() or design[['Row', 'Col']].duplicated().any():
        raise ValueError('Duplicate sampling units in the saved design.')
    if design.Sampling_Frame_ID.nunique() != 1 or frame.Sampling_Frame_ID.nunique() != 1:
        raise ValueError('A pair must have exactly one Sampling_Frame_ID.')
    fid = str(design.Sampling_Frame_ID.iloc[0])
    if str(frame.Sampling_Frame_ID.iloc[0]) != fid:
        raise ValueError('Saved design and sampling frame IDs differ.')
    for df in [design, frame]:
        if not (df.From_Year.eq(a).all() and df.To_Year.eq(b).all()):
            raise ValueError('Saved design belongs to different endpoint years.')
    common = context['support'][a] & context['support'][b]
    classes = np.full(common.shape, 255, dtype='uint8')
    w0, w1 = context['masks'][a], context['masks'][b]
    classes[common] = (2*w0[common]+w1[common]).astype('uint8')
    rr, cc = design.Row.to_numpy(int), design.Col.to_numpy(int)
    if ((rr < 0) | (cc < 0) | (rr >= common.shape[0]) | (cc >= common.shape[1])).any():
        raise ValueError('Sample cells outside the canonical grid.')
    if not common[rr, cc].all() or not np.array_equal(classes[rr, cc], design.Stratum.to_numpy(int)):
        raise ValueError('Sample strata no longer match the saved maps. Use the original run; do not resample.')
    if frame.Stratum.duplicated().any() or set(frame.Stratum) != set(range(4)):
        raise ValueError('The saved change frame must list all four strata, including empty strata.')
    if not np.array_equal(np.bincount(classes[common], minlength=4),
                          frame.set_index('Stratum').Population_N.reindex(range(4)).to_numpy()):
        raise ValueError('Saved frame populations differ from the current endpoint maps.')
    for row in frame.itertuples():
        sub = design[design.Stratum.eq(row.Stratum)]
        if len(sub) != int(row.Planned_n) or int(row.Planned_n) > int(row.Population_N):
            raise ValueError('Saved design has incomplete strata or an invalid sample size.')
        if len(sub) and 'Inclusion_Probability' in sub:
            if not np.allclose(sub.Inclusion_Probability, len(sub)/int(row.Population_N)):
                raise ValueError('Saved inclusion probabilities do not match SRSWOR design.')
    fingerprint = hashlib.sha256(classes.tobytes() +
        str((context['grid']['transform'], context['grid']['crs'])).encode() +
        design[['Sample_ID', 'Stratum', 'Row', 'Col']].to_csv(index=False).encode()).hexdigest()
    identity_path = context['sample_dir']/f'V10_E_Frame_Integrity_{a}_{b}.json'
    if identity_path.is_file():
        saved = json.loads(identity_path.read_text(encoding='utf-8'))
        if saved['Fingerprint'] != fingerprint:
            raise ValueError('Frozen sample/map fingerprint changed since the first assessment.')
    else:
        identity_path.write_text(json.dumps({'Sampling_Frame_ID': fid, 'Fingerprint': fingerprint,
            'Capture': 'existing canonical maps and original saved sample design'}, indent=2), encoding='utf-8')
    return classes, common, fid


def ref_read_label_files(explicit_path, sample_dir, pairs):
    """Prefer an explicitly supplied label file; otherwise merge completed templates."""
    if explicit_path and Path(explicit_path).is_file():
        files = [Path(explicit_path)]
    else:
        files = [sample_dir/f'V10_E_Label_Form_{a}_{b}.csv' for a, b in pairs]
        files += [sample_dir/f'V10_E_Blind_Reference_Template_{a}_{b}.csv' for a, b in pairs]
        files.append(sample_dir/'V10_E_All_Blind_Reference_Sites.csv')
        files = [p for p in files if p.is_file()]
    if not files:
        return pd.DataFrame(), []
    if len(files) == 1:
        result = pd.read_csv(files[0], dtype={'Sample_ID': str, 'Sampling_Frame_ID': str})
        return result, [str(files[0])]
    accumulated = {}
    for path in files:
        part = pd.read_csv(path, dtype={'Sample_ID': str, 'Sampling_Frame_ID': str})
        if not {'Sample_ID', 'Sampling_Frame_ID'}.issubset(part.columns):
            raise ValueError(f'Template missing sample identity: {path}')
        if part.Sample_ID.duplicated().any():
            raise ValueError(f'Duplicate Sample_ID: {path}')
        for row in part.to_dict('records'):
            sid = str(row['Sample_ID'])
            prior = accumulated.setdefault(sid, {})
            for col, value in row.items():
                if pd.isna(value) or str(value).strip() == '':
                    continue
                old = prior.get(col)
                numeric_equal = False
                if old is not None:
                    try:
                        numeric_equal = bool(float(old) == float(value))
                    except (TypeError, ValueError):
                        pass
                if old is not None and str(old) != str(value) and not numeric_equal:
                    raise ValueError(f'Conflicting completed templates at {sid}, column {col}. Resolve the conflict or use the explicit combined label CSV.')
                prior[col] = value
    return pd.DataFrame(list(accumulated.values())), list(map(str, files))


def ref_reference_map(row, context):
    """Load an actual independent reference map plus its explicit valid coverage.

    Vector absence is dry only INSIDE supplied coverage, never across unknown areas.
    Supplied connected-water references are not filtered by predicted water masks.
    """
    import rasterio
    from rasterio.features import rasterize
    from rasterio.warp import reproject, Resampling
    import geopandas as gpd
    grid = context['grid']
    path = Path(str(row['Reference_File'])).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f'Reference map not found: {path}')
    if path == context['root'] or context['root'] in path.parents:
        raise ValueError('A reference map must be an independently prepared external file, outside the model-output run.')
    def project_raster(p):
        with rasterio.open(p) as src:
            if src.crs is None:
                raise ValueError(f'Missing reference CRS: {p}')
            source = src.read(1)
            good = src.read_masks(1) > 0
            if not np.isin(source[good], [0, 1]).all():
                raise ValueError(f'Reference/coverage raster must have binary 0/1 values: {p}')
            source = np.where(good, source, 255).astype('uint8')
            out = np.full(grid['shape'], 255, dtype='uint8')
            reproject(source, out, src_transform=src.transform, src_crs=src.crs, src_nodata=255,
                      dst_transform=grid['transform'], dst_crs=grid['crs'], dst_nodata=255,
                      resampling=Resampling.nearest)
        return out == 1, out != 255
    def project_vector(p):
        gdf = gpd.read_file(p)
        if gdf.crs is None:
            raise ValueError(f'Missing reference CRS: {p}')
        gdf = gdf.to_crs(grid['crs'])
        if not gdf.geometry.geom_type.isin(['Polygon', 'MultiPolygon']).all():
            raise ValueError('Reference-water/coverage vectors must contain polygons.')
        if not gdf.geometry.is_valid.all():
            raise ValueError('Repair invalid reference polygons before assessment.')
        geometries = [g for g in gdf.geometry if g is not None and not g.is_empty]
        return rasterize([(g, 1) for g in geometries], out_shape=grid['shape'],
                         transform=grid['transform'], all_touched=False, dtype='uint8').astype(bool) if geometries else np.zeros(grid['shape'], bool)
    raster_suffixes = {'.tif', '.tiff'}
    if path.suffix.lower() in raster_suffixes:
        water, valid = project_raster(path)
    elif path.suffix.lower() in {'.gpkg', '.shp', '.geojson', '.json'}:
        water, valid = project_vector(path), np.ones(grid['shape'], bool)
    else:
        raise ValueError('Reference_File must be a binary GeoTIFF or polygon GPKG/SHP/GeoJSON.')
    coverage_value = str(row.get('Coverage_File', '')).strip()
    if coverage_value and coverage_value.lower() != 'nan':
        coverage_path = Path(coverage_value).expanduser()
        if not coverage_path.is_file():
            raise FileNotFoundError(f'Coverage not found: {coverage_path}')
        coverage = project_raster(coverage_path)[0] if coverage_path.suffix.lower() in raster_suffixes else project_vector(coverage_path)
        valid &= coverage
    elif path.suffix.lower() not in raster_suffixes:
        raise ValueError('Vector reference maps require Coverage_File: an independently reviewed coverage polygon or mask.')
    target = str(row.get('Reference_Target', '')).strip().lower()
    if target not in {'connected_water', 'water'}:
        raise ValueError('Reference_Target must be connected_water or water.')
    raw = water.copy() if target == 'water' else None
    if target == 'water':
        # Establish reference topology on complete reference coverage before
        # intersecting annual/pairwise predictor support. No forced seed/gap fill.
        seed_array, seed_valid, _ = ref_grid_array(context['root']/'SONGHAN_Seed_Mask.tif', grid)
        domain = seed_valid
        if (domain & ~valid).any():
            raise ValueError('Raw-water references need full study-domain coverage for connectivity. For partial surveys, supply independently confirmed connected_water labels instead.')
        from scipy.ndimage import label, generate_binary_structure
        provenance_path = context['root']/'Q1_V10_Method_Provenance.json'
        settings = json.loads(provenance_path.read_text()) if provenance_path.is_file() else {}
        connectivity, mmu = int(settings.get('Connectivity', 4)), int(settings.get('MMU_pixels', 4))
        components, _ = label(water & domain, structure=generate_binary_structure(2, 1 if connectivity == 4 else 2))
        identifiers = np.unique(components[(seed_array == 1) & water & domain])
        sizes = np.bincount(components.ravel())
        identifiers = [int(i) for i in identifiers if i and sizes[i] >= mmu]
        water = np.isin(components, identifiers)
    return {'water': water & valid, 'valid': valid, 'raw_water': raw, 'target': target,
            'source': str(row['Reference_Source']), 'date': str(row['Reference_Date']),
            'interpreter': str(row['Interpreter']), 'file': str(path)}


def ref_map_metrics(mapped, reference, valid, pixel_ha):
    m, r = mapped[valid].astype(int), reference[valid].astype(int)
    counts = np.bincount(m*2+r, minlength=4).reshape(2, 2)
    matrix = counts/counts.sum()
    tn, fn, fp, tp = counts.ravel()
    union, total_water = tp+fp+fn, 2*tp+fp+fn
    return {**ref_binary_summary(matrix), 'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp),
            'Validation_Pixels': len(m), 'Validation_Area_ha': len(m)*pixel_ha,
            'Predicted_Area_ha': (tp+fp)*pixel_ha, 'Reference_Area_ha': (tp+fn)*pixel_ha,
            'Intersection_ha': tp*pixel_ha, 'IoU': tp/union if union else np.nan,
            'Dice': 2*tp/total_water if total_water else np.nan,
            'Area_Precision': tp/(tp+fp) if tp+fp else np.nan,
            'Area_Recall': tp/(tp+fn) if tp+fn else np.nan,
            'Commission_Error': fp/(tp+fp) if tp+fp else np.nan,
            'Omission_Error': fn/(tp+fn) if tp+fn else np.nan,
            'Area_Bias_pct': 100*(fp-fn)/(tp+fn) if tp+fn else np.nan,
            'Inference': 'grid agreement on explicit independent coverage; reference-label error not quantified'}


def ref_probability_metrics(truth, probability, weights=None, threshold=0.5):
    from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
    truth, probability = np.asarray(truth, int), np.asarray(probability, float)
    if not np.isfinite(probability).all() or not ((probability >= 0) & (probability <= 1)).all():
        raise ValueError('Missing/invalid full-support probabilities; never use water-only public probabilities to assess land.')
    two_classes = len(np.unique(truth)) == 2
    return {'ROC_AUC': roc_auc_score(truth, probability, sample_weight=weights) if two_classes else np.nan,
            'Average_Precision': average_precision_score(truth, probability, sample_weight=weights) if two_classes else np.nan,
            'Brier': brier_score_loss(truth, probability, sample_weight=weights),
            'Log_Loss': log_loss(truth, np.clip(probability, 1e-12, 1-1e-12), sample_weight=weights, labels=[0, 1]),
            'Threshold': float(threshold)}


def ref_external_points(path, context, threshold, min_per_class=20):
    """Optional independently observed points; unweighted sample statistics only."""
    if not path or not Path(path).is_file():
        return [], [], pd.DataFrame()
    import rasterio
    from pyproj import Transformer
    points = pd.read_csv(path)
    required = {'Year', 'lon', 'lat', 'Reference_Source', 'Reference_Date', 'Interpreter'}
    if not required.issubset(points.columns):
        raise ValueError('Independent point CSV needs Year, lon, lat, label (physical water) and/or connected_label, Reference_Source, Reference_Date, Interpreter.')
    if not {'label', 'connected_label'} & set(points.columns):
        raise ValueError('Independent point CSV needs label and/or connected_label.')
    for col in ['Year', 'lon', 'lat']:
        points[col] = pd.to_numeric(points[col], errors='raise')
    if not np.isfinite(points[['Year', 'lon', 'lat']].to_numpy()).all() or not points.Year.eq(points.Year.astype(int)).all():
        raise ValueError('Point years and coordinates must be finite; years must be integers.')
    if not points.lon.between(-180, 180).all() or not points.lat.between(-90, 90).all():
        raise ValueError('Point lon/lat must use EPSG:4326.')
    for col in ['Reference_Source', 'Reference_Date', 'Interpreter']:
        if ref_text(points[col]).eq('').any():
            raise ValueError('Independent point source/date/interpreter metadata is incomplete.')
    dates = pd.to_datetime(points.Reference_Date, format='%Y-%m-%d', errors='coerce')
    if dates.isna().any() or not np.array_equal(dates.dt.year.to_numpy(), points.Year.to_numpy()):
        raise ValueError('Independent point Reference_Date must be an actual YYYY-MM-DD date in its endpoint year.')
    if points[['Year', 'lon', 'lat']].duplicated().any():
        raise ValueError('Duplicate point/year units; resolve duplicates before point assessment.')
    for col in ['label', 'connected_label']:
        if col in points and not pd.to_numeric(points[col], errors='coerce').isin([0, 1]).all():
            raise ValueError(f'Independent point {col} must be complete 0/1 values.')
    transformer = Transformer.from_crs('EPSG:4326', context['grid']['crs'], always_xy=True)
    x, y = transformer.transform(points.lon.to_numpy(), points.lat.to_numpy())
    rr, cc = rasterio.transform.rowcol(context['grid']['transform'], x, y)
    points['Row'], points['Col'] = rr, cc
    raw_rows, connected_rows, audit_rows = [], [], []
    for year, part in points.groupby('Year'):
        year = int(year)
        local = dict(context)
        if year not in context['masks']:
            try:
                mask, support, _ = ref_grid_array(context['root']/'02_Annual_Rasters'/f'WaterMask_Ensemble_{year}.tif', context['grid'])
                local['masks'] = {year: (mask == 1) & support}
                local['support'] = {year: support}
            except (FileNotFoundError, OSError):
                audit_rows.append({'Year': year, 'Input_Points': len(part), 'Status': 'MISSING_ANNUAL_MAP'})
                continue
        r, c = part.Row.to_numpy(int), part.Col.to_numpy(int)
        inside = (r >= 0) & (c >= 0) & (r < context['grid']['shape'][0]) & (c < context['grid']['shape'][1])
        good = inside.copy()
        good[inside] &= local['support'][year][r[inside], c[inside]]
        audit_rows.append({'Year': year, 'Input_Points': len(part), 'Valid_Support_Points': int(good.sum()),
                           'Excluded_Outside_Observed_Support': int((~good).sum()), 'Status': 'COMPUTED'})
        d = part.loc[good].copy()
        r, c = d.Row.to_numpy(int), d.Col.to_numpy(int)
        for col, rows in [('label', raw_rows), ('connected_label', connected_rows)]:
            if col not in d:
                continue
            truth = d[col].to_numpy(int)
            meta = {'Year': year, 'Scope': f'External_Points_{year}', 'N': len(d),
                    'N_Class0': int((truth == 0).sum()), 'N_Class1': int((truth == 1).sum()),
                    'Weighting': 'unweighted external sample; no area-adjusted inference'}
            if min(meta['N_Class0'], meta['N_Class1']) < min_per_class:
                rows.append({**meta, 'Status': 'INSUFFICIENT', 'Reason': f'Need at least {min_per_class} points per reference class.'})
                continue
            if col == 'label':
                if threshold is None:
                    rows.append({**meta, 'Status': 'NOT_RUN', 'Reason': 'Original deployment threshold is unavailable.'})
                    continue
                try:
                    probabilities, probability_valid, _ = ref_grid_array(context['root']/'_computational_cache'/f'Probability_{year}.tif', context['grid'])
                    if not probability_valid[r, c].all():
                        raise ValueError('Raw probabilities are incomplete at external points.')
                    p = probabilities[r, c]
                    predicted = (p >= threshold).astype(int)
                    probability_metrics = ref_probability_metrics(truth, p, threshold=threshold)
                except (ValueError, OSError) as error:
                    rows.append({**meta, 'Status': 'NOT_RUN', 'Reason': str(error)})
                    continue
            else:
                predicted = local['masks'][year][r, c].astype(int)
                probability_metrics = {}
            matrix = np.bincount(predicted*2+truth, minlength=4).reshape(2, 2)/len(truth)
            rows.append({**meta, **ref_binary_summary(matrix), **probability_metrics, 'Status': 'COMPUTED'})
    return raw_rows, connected_rows, pd.DataFrame(audit_rows)


def ref_status_frame(rows, reason):
    return pd.DataFrame(rows) if rows else pd.DataFrame([{'Status': 'NOT_RUN', 'Reason': reason}])


def ref_update_readiness(context, statuses, point_table, connected_table, map_table):
    path = context['table_dir']/'Q1_V10_Q1_Evidence_Readiness_Audit.csv'
    base = pd.read_csv(path) if path.is_file() else pd.DataFrame(columns=['Domain', 'Status', 'Role'])
    updates = []
    for name, table in [('Independent point validation', point_table),
                        ('Connected map independent point validation', connected_table),
                        ('Independent map validation', map_table)]:
        done = table.Status.eq('COMPUTED').sum() if 'Status' in table else 0
        status = 'COMPUTED' if done and table.Status.eq('COMPUTED').all() else ('PARTIAL' if done else 'NOT_RUN')
        updates.append({'Domain': name, 'Status': status,
                        'Role': 'Calculation status only; inspect each endpoint/scope and reference provenance.'})
    for row in statuses.to_dict('records'):
        for name in ['Independent change reference assessment', 'Area-weighted OA/UA/PA and error-adjusted areas']:
            updates.append({'Domain': f'{name} {row["From_Year"]}-{row["To_Year"]}',
                            'Status': row['Status'], 'Role': row['Reason']})
    extra = pd.DataFrame(updates)
    base = base[~base.Domain.isin(extra.Domain)]
    ref_save(pd.concat([base, extra], ignore_index=True), path)
    ledger_path = context['method_dir']/'V10_G_Manuscript_Claim_Evidence_Ledger.csv'
    if ledger_path.is_file():
        ledger = pd.read_csv(ledger_path)
        done = int(statuses.Status.eq('COMPUTED').sum())
        summary = 'COMPUTED' if done == len(statuses) and done else ('PARTIALLY_COMPUTED' if done else 'NOT_READY')
        ledger.loc[ledger.Claim.eq('Design-based error-adjusted area'), 'Status'] = summary
        ref_save(ledger, ledger_path)


def run_reference_assessment(run_root, labels_path=None, map_manifest=None, point_path=None,
                             pairs=((1995, 2025), (2020, 2025)), threshold=None,
                             max_year_offset=0, min_external_per_class=20, figures=True):
    """Run all independent assessments from an existing V10 run, without refitting.

    Filled blind forms or real independent maps are mandatory for change accuracy
    and area estimates. Physical-water labels are separate from connected-water
    labels. A sample assessment cannot establish full reference-map agreement.
    """
    pairs = [tuple(map(int, pair)) for pair in pairs]
    if not pairs or len(set(pairs)) != len(pairs) or any(a >= b for a, b in pairs):
        raise ValueError('Declare unique endpoint pairs with start < end.')
    if int(max_year_offset) != max_year_offset or max_year_offset < 0:
        raise ValueError('max_year_offset must be a declared nonnegative integer.')
    context = ref_load_run(run_root, pairs)
    method, sample, tables = context['method_dir'], context['sample_dir'], context['table_dir']
    if not sample.is_dir():
        raise FileNotFoundError('Original V10-E sampling design directory is missing. Run sample preparation once before labeling.')
    data_dir = context['root'].parents[1]
    labels_path = labels_path or data_dir/'HanRiver_V10_Independent_Change_Labels.csv'
    map_manifest = Path(map_manifest or data_dir/'HanRiver_V10_Reference_Maps.csv')
    point_path = point_path or data_dir/'HanRiver_Independent_Validation_Points.csv'
    if threshold is None:
        p = method/'V10_G_Method_and_Practice_Provenance.json'
        if p.is_file():
            threshold = json.loads(p.read_text()).get('Final_Threshold')
    if threshold is not None and not (np.isfinite(threshold) and 0 <= threshold <= 1):
        raise ValueError('Use the original prespecified deployment threshold in [0,1].')
    manifest_columns = ['Year', 'Reference_File', 'Coverage_File', 'Reference_Target',
                        'Reference_Source', 'Reference_Date', 'Interpreter']
    if not map_manifest.is_file():
        # A blank input template is informational; never fabricate a reference map.
        ref_save(pd.DataFrame(columns=manifest_columns), sample/'Template_Independent_Reference_Maps.csv')
        manifest = pd.DataFrame(columns=manifest_columns)
    else:
        manifest = pd.read_csv(map_manifest).fillna('')
        if not set(manifest_columns).issubset(manifest.columns):
            raise ValueError('Reference-map manifest missing required columns: ' + ', '.join(manifest_columns))
        if manifest.Year.duplicated().any():
            raise ValueError('Declare one reviewed reference map per year in the manifest.')
    references, map_rows = {}, []
    for record in manifest.to_dict('records'):
        try:
            year = int(record['Year'])
            if year not in context['masks']:
                continue
            for col in ['Reference_Source', 'Reference_Date', 'Interpreter']:
                if not str(record[col]).strip():
                    raise ValueError(f'Missing reference-map {col}.')
            date = pd.to_datetime(record['Reference_Date'], format='%Y-%m-%d', errors='raise')
            if abs(date.year-year) > max_year_offset:
                raise ValueError('Reference-map date differs from the declared endpoint year.')
            reference = ref_reference_map(record, context)
            valid = context['support'][year] & reference['valid']
            if not valid.any():
                raise ValueError('Reference coverage has no overlap with observed predictor support.')
            references[year] = reference
            map_rows.append({'Year': year, 'Status': 'COMPUTED',
                **ref_map_metrics(context['masks'][year], reference['water'], valid, context['pixel_ha']),
                'Observed_Support_Coverage_Fraction': float(valid.sum()/context['support'][year].sum()),
                'Reference_Source': reference['source'], 'Reference_Date': reference['date'],
                'Reference_File': reference['file'], 'Validation_Target': 'SONGHAN-connected water; topology before support intersection'})
        except (ValueError, OSError, KeyError) as error:
            map_rows.append({'Year': record.get('Year'), 'Status': 'INVALID_REFERENCE_INPUT', 'Reason': str(error)})
    reported_years = set()
    for row in map_rows:
        try:
            reported_years.add(int(row['Year']))
        except (ValueError, TypeError):
            pass
    for year in sorted(context['masks']):
        if year not in reported_years:
            map_rows.append({'Year': year, 'Status': 'NOT_RUN',
                             'Reason': 'No independently sourced reference map and explicit coverage supplied for this endpoint.'})
    map_table = ref_status_frame(map_rows, 'Supply the independent reference-map manifest plus valid coverage; point labels alone do not provide map-level IoU/Dice.')
    ref_save(map_table, tables/'Q1_V10_Table_Independent_Map_Validation.csv')
    input_error = None
    try:
        labels, input_files = ref_read_label_files(labels_path, sample, pairs)
        if not labels.empty and not {'Sample_ID', 'Sampling_Frame_ID'}.issubset(labels.columns):
            raise ValueError('Reference label file is missing Sample_ID/Sampling_Frame_ID.')
    except (ValueError, OSError) as error:
        input_error, labels, input_files = str(error), pd.DataFrame(), []
    statuses, all_area, all_accuracy, raw_rows, connected_rows, used_labels = [], [], [], [], [], []
    for a, b in pairs:
        status = {'From_Year': a, 'To_Year': b, 'Status': 'NOT_READY',
                  'Reason': 'Complete independent reference labels and provenance for every planned site.'}
        # Overwrite only derived result tables to prevent stale numbers after invalid inputs.
        pair_outputs = [method/f'V10_E_{stem}_{a}_{b}.csv' for stem in
                        ['Error_Adjusted_Area', 'Design_Weighted_Accuracy', 'Area_Proportion_Error_Matrix']]
        derived_outputs = pair_outputs + [method/f'V10_E_Error_Matrix_Covariance_{a}_{b}.csv',
            sample/f'V10_E_Used_Reference_Labels_{a}_{b}.csv', sample/f'V10_E_Reference_From_Maps_{a}_{b}.csv']
        for year in [a, b]:
            derived_outputs += [method/f'V10_E_Connected_Endpoint_Accuracy_{a}_{b}_{year}.csv',
                                method/f'V10_E_Classifier_Endpoint_Accuracy_{a}_{b}_{year}.csv']
        for output in derived_outputs:
            ref_save(pd.DataFrame([status]), output)
        for suffix in ['png', 'pdf']:
            old_figure = method/f'V10_E_Independent_Assessment_{a}_{b}.{suffix}'
            if old_figure.is_file():
                old_figure.unlink()
        try:
            if input_error:
                raise ValueError(input_error)
            design = pd.read_csv(sample/f'V10_E_Design_{a}_{b}.csv', dtype={'Sample_ID': str, 'Sampling_Frame_ID': str})
            frame = pd.read_csv(sample/f'V10_E_Sampling_Frame_{a}_{b}.csv', dtype={'Sampling_Frame_ID': str})
            classes, common, fid = ref_check_saved_design(context, a, b, design, frame)
            status.update(Sampling_Frame_ID=fid, Planned_Sites=len(design),
                          Sampling_Frame_Area_ha=float(common.sum()*context['pixel_ha']))
            form_path = sample/f'V10_E_Label_Form_{a}_{b}.csv'
            if not form_path.is_file():
                form = design[[x for x in ['Sample_ID', 'Sampling_Frame_ID', 'From_Year', 'To_Year',
                    'lon', 'lat', 'X_UTM', 'Y_UTM', 'Row', 'Col'] if x in design]].copy()
                for col in ['Reference_Class', *REF_METADATA, 'Reference_Notes', 'Reference_Water0', 'Reference_Water1']:
                    form[col] = ''
                ref_save(form, form_path)
            subset = labels.loc[labels.Sampling_Frame_ID.astype(str).eq(fid)].copy() if not labels.empty else pd.DataFrame()
            if not subset.empty and subset.Sample_ID.duplicated().any():
                raise ValueError('Duplicate Sample_ID in reference labels.')
            r, c = design.Row.to_numpy(int), design.Col.to_numpy(int)
            if a in references and b in references:
                ref0, ref1 = references[a], references[b]
                covered = ref0['valid'][r, c] & ref1['valid'][r, c]
                auto = design[['Sample_ID', 'Sampling_Frame_ID', 'From_Year', 'To_Year', 'Row', 'Col']].copy()
                auto['Reference_Class'] = 2*ref0['water'][r, c].astype(int)+ref1['water'][r, c].astype(int)
                auto['Reference_Source'] = ref0['source']+' | '+ref1['source']
                auto['Reference_Date0'], auto['Reference_Date1'] = ref0['date'], ref1['date']
                auto['Interpreter'] = ref0['interpreter']+' | '+ref1['interpreter']
                for j, ref in enumerate([ref0, ref1]):
                    if ref['raw_water'] is not None:
                        auto[f'Reference_Water{j}'] = ref['raw_water'][r, c].astype(int)
                auto = auto.loc[covered].copy()
                ref_save(auto, sample/f'V10_E_Reference_From_Maps_{a}_{b}.csv')
                if subset.empty:
                    subset = auto
                else:
                    if subset.Sample_ID.duplicated().any():
                        raise ValueError('Duplicate Sample_ID in reference labels.')
                    # Keep human labels authoritative; fill only entirely unlabelled units.
                    has_class = pd.to_numeric(subset.get('Reference_Class', pd.Series(index=subset.index, dtype=float)), errors='coerce').notna()
                    manual = subset.loc[has_class].copy()
                    subset = pd.concat([manual, auto.loc[~auto.Sample_ID.isin(manual.Sample_ID)]], ignore_index=True)
            audit = ref_progress_audit(design, subset)
            ref_save(audit, sample/f'V10_E_Reference_Completeness_Audit_{a}_{b}.csv')
            status.update(Labelled_Sites=int((~audit.Reference_Class_Missing).sum()),
                          Complete_Reference_Sites=int((~audit.Needs_Reference_Completion).sum()))
            if audit.Needs_Reference_Completion.any():
                status['Reason'] = f'{status["Complete_Reference_Sites"]}/{len(design)} complete independent responses. Fill V10_E_Label_Form_{a}_{b}.csv; no deletion/substitution.'
                statuses.append(status)
                continue
            lab = ref_complete_labels(design, subset, max_year_offset=max_year_offset)
            matrix, covariance, weights = ref_weighted_matrix(design, frame, design.Stratum.to_numpy(int), lab.Reference_Class.to_numpy(int))
            adjusted = ref_area_estimates(matrix, covariance, frame, context['pixel_ha'])
            accuracy = ref_accuracy(matrix, covariance)
            for df in [adjusted, accuracy]:
                df['From_Year'], df['To_Year'], df['Sampling_Frame_ID'] = a, b, fid
            accuracy['Class_Name'] = accuracy.Class.map(REF_CLASS_NAMES)
            ref_save(adjusted, pair_outputs[0]); ref_save(accuracy, pair_outputs[1])
            ref_save(pd.DataFrame(matrix, index=[f'Mapped_{REF_CLASS_NAMES[i]}' for i in range(4)],
                                  columns=[f'Reference_{REF_CLASS_NAMES[i]}' for i in range(4)]), pair_outputs[2], index=True)
            ref_save(pd.DataFrame(covariance), method/f'V10_E_Error_Matrix_Covariance_{a}_{b}.csv')
            ref_save(lab, sample/f'V10_E_Used_Reference_Labels_{a}_{b}.csv')
            all_area.append(adjusted); all_accuracy.append(accuracy); used_labels.append(lab)
            for j, year in enumerate([a, b]):
                connected_truth = np.isin(lab.Reference_Class.to_numpy(int), [2, 3] if j == 0 else [1, 3]).astype(int)
                mapped = context['masks'][year][r, c].astype(int)
                binary_matrix, binary_covariance, _ = ref_weighted_matrix(design, frame, mapped, connected_truth, classes=2)
                binary_accuracy = ref_accuracy(binary_matrix, binary_covariance)
                ref_save(binary_accuracy, method/f'V10_E_Connected_Endpoint_Accuracy_{a}_{b}_{year}.csv')
                connected_rows.append({'From_Year': a, 'To_Year': b, 'Year': year, 'N': len(design),
                    'Scope': f'Frame_{a}_{b}_Year_{year}', 'Sampling_Frame_ID': fid, 'Status': 'COMPUTED',
                    'Weighting': 'design area weighted; endpoint on original pair support',
                    **ref_binary_summary(binary_matrix),
                    'OA_SE': float(binary_accuracy.OA_SE.iloc[0]),
                    'OA_CI95_Low': float(binary_accuracy.OA_CI95_Low.iloc[0]),
                    'OA_CI95_High': float(binary_accuracy.OA_CI95_High.iloc[0])})
                raw_meta = {'From_Year': a, 'To_Year': b, 'Year': year, 'N': len(design),
                            'Scope': f'Frame_{a}_{b}_Year_{year}', 'Sampling_Frame_ID': fid,
                            'Weighting': 'design area weighted; physical water before connectivity'}
                col = f'Reference_Water{j}'
                if col not in lab or lab[col].isna().any():
                    raw_rows.append({**raw_meta, 'Status': 'NOT_RUN', 'Reason': f'Complete {col} independently for physical-water classifier assessment; connected-water zeros may contain detached water.'})
                    continue
                try:
                    if threshold is None:
                        raise ValueError('Original deployment threshold missing; pass threshold explicitly.')
                    pgrid, pvalid, _ = ref_grid_array(context['root']/'_computational_cache'/f'Probability_{year}.tif', context['grid'])
                    if not pvalid[r, c].all():
                        raise ValueError('Full-support probability cache is incomplete.')
                    p, truth = pgrid[r, c], lab[col].to_numpy(int)
                    probability_metrics = ref_probability_metrics(truth, p, weights, threshold)
                    classifier_matrix, classifier_cov, _ = ref_weighted_matrix(design, frame, (p >= threshold).astype(int), truth, classes=2)
                    ref_save(ref_accuracy(classifier_matrix, classifier_cov), method/f'V10_E_Classifier_Endpoint_Accuracy_{a}_{b}_{year}.csv')
                    raw_rows.append({**raw_meta, **ref_binary_summary(classifier_matrix), **probability_metrics, 'Status': 'COMPUTED'})
                except (ValueError, OSError) as error:
                    raw_rows.append({**raw_meta, 'Status': 'NOT_RUN', 'Reason': str(error)})
            status.update(Status='COMPUTED', Reason='Complete independent reference responses; original frozen sample; stratified SRSWOR with finite-population correction.')
            if figures:
                try:
                    ref_plot_pair(adjusted, matrix, a, b, method)
                except (OSError, ImportError, ValueError) as error:
                    warnings.warn('Assessment tables were computed; figure export failed: '+str(error))
        except (ValueError, OSError, KeyError, TypeError) as error:
            status.update(Status='INVALID_REFERENCE_INPUT', Reason=str(error))
            all_area = [df for df in all_area if not (df.From_Year.eq(a).all() and df.To_Year.eq(b).all())]
            all_accuracy = [df for df in all_accuracy if not (df.From_Year.eq(a).all() and df.To_Year.eq(b).all())]
            used_labels = [df for df in used_labels if not (df.From_Year.eq(a).all() and df.To_Year.eq(b).all())]
            raw_rows = [row for row in raw_rows if (row.get('From_Year'), row.get('To_Year')) != (a, b)]
            connected_rows = [row for row in connected_rows if (row.get('From_Year'), row.get('To_Year')) != (a, b)]
            for output in derived_outputs:
                ref_save(pd.DataFrame([status]), output)
        statuses.append(status)
    try:
        extra_raw, extra_connected, point_audit = ref_external_points(point_path, context, threshold, min_external_per_class)
        raw_rows += extra_raw; connected_rows += extra_connected
        if not point_audit.empty:
            ref_save(point_audit, tables/'Q1_V10_Independent_Point_Domain_Audit.csv')
        else:
            ref_save(pd.DataFrame([{'Status': 'NOT_RUN', 'Reason': 'No external point input; original design-based endpoint samples are reported separately.'}]),
                     tables/'Q1_V10_Independent_Point_Domain_Audit.csv')
    except (ValueError, OSError, KeyError) as error:
        raw_rows.append({'Scope': 'External_Points', 'Status': 'INVALID_REFERENCE_INPUT', 'Reason': str(error)})
    statuses = pd.DataFrame(statuses)
    for row in statuses.to_dict('records'):
        if row['Status'] != 'COMPUTED':
            for year in [row['From_Year'], row['To_Year']]:
                pending = {**row, 'Year': year, 'Scope': f'Frame_{row["From_Year"]}_{row["To_Year"]}_Year_{year}'}
                raw_rows.append(pending.copy()); connected_rows.append(pending.copy())
    area_table = pd.concat(all_area, ignore_index=True) if all_area else statuses.copy()
    accuracy_table = pd.concat(all_accuracy, ignore_index=True) if all_accuracy else statuses.copy()
    point_table = ref_status_frame(raw_rows, 'No independently labelled physical-water points yet. Fill Reference_Water0/1 or supply the point CSV.')
    connected_table = ref_status_frame(connected_rows, 'Complete the independently interpreted change-reference labels for both endpoints.')
    for name, df in [('V10_E_Independent_Reference_Status.csv', statuses),
                     ('V10_E_All_Error_Adjusted_Areas.csv', area_table),
                     ('V10_E_All_Design_Weighted_Accuracy.csv', accuracy_table)]:
        ref_save(df, method/name)
    for name, df in [('Q1_V10_Table_Error_Adjusted_Change_Areas.csv', area_table),
                     ('Q1_V10_Table_Area_Weighted_Accuracy.csv', accuracy_table),
                     ('Q1_V10_Table_Independent_Change_Validation.csv', statuses),
                     ('Q1_V10_Table_Independent_Point_Validation.csv', point_table),
                     ('Q1_V10_Table_Connected_Map_Point_Validation.csv', connected_table)]:
        ref_save(df, tables/name)
    ref_save(pd.concat(used_labels, ignore_index=True) if used_labels else statuses.copy(), sample/'V10_E_All_Used_Reference_Labels.csv')
    ref_update_readiness(context, statuses, point_table, connected_table, map_table)
    provenance = {'Version': REF_ENGINE_VERSION, 'Run_Root': str(context['root']),
        'Reference_Inputs': input_files, 'Reference_Maps': str(map_manifest),
        'Point_Input': str(point_path), 'Threshold': threshold, 'Pairs': pairs,
        'Reference_Max_Year_Offset': int(max_year_offset),
        'Protocol': 'Same raster cell is reference unit. Pixel centre for vector/raster alignment; independently review mixed pixels and historical dates.',
        'Predicted_Labels_Auto_Generated': False, 'Retrained_Models': False,
        'Reference_Input_Contract': 'Externally interpreted independent observations; independence/source quality needs scientific review and cannot be guaranteed by code.',
        'Sampling_CI': 'normal/delta stratified SRSWOR; covariance retained for Net; no reference/tide/season error included',
        'Status': statuses.to_dict('records')}
    (method/'V10_E_Independent_Assessment_Provenance.json').write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding='utf-8')
    manifest_df = pd.DataFrame([{'Relative_Path': str(p.relative_to(context['root'])), 'Bytes': p.stat().st_size}
                               for p in sorted(method.rglob('*')) if p.is_file() and p.name != 'V10_G_Output_Manifest.csv'])
    ref_save(manifest_df, method/'V10_G_Output_Manifest.csv')
    evidence_manifest = pd.DataFrame([{'File': p.name, 'Path': str(p)}
        for folder in [tables, context['root']/'06_Supplementary'] for p in sorted(folder.glob('Q1_V10_*.csv'))
        if p.name != 'Q1_V10_Evidence_Table_Manifest.csv'])
    ref_save(evidence_manifest, tables/'Q1_V10_Evidence_Table_Manifest.csv')
    print('Independent reference assessment:', str(method))
    print(statuses.to_string(index=False))
    return {'status': statuses, 'area': area_table, 'accuracy': accuracy_table,
            'point': point_table, 'connected_point': connected_table, 'map': map_table}


def ref_plot_pair(adjusted, matrix, a, b, folder):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    selected = adjusted.set_index('Quantity').loc[['Class_1', 'Class_2', 'Net']]
    estimate = selected.Estimate_ha.to_numpy()
    axes[0].errorbar(range(3), estimate,
        yerr=np.vstack([estimate-selected.CI95_Low_ha.to_numpy(), selected.CI95_High_ha.to_numpy()-estimate]),
        fmt='o', color='#004488', capsize=4)
    axes[0].set_xticks(range(3), ['Gain', 'Loss', 'Net'])
    axes[0].set_ylabel('Reference-adjusted area (ha), sampling CI95')
    axes[0].axhline(0, color='grey', lw=.8)
    image = axes[1].imshow(matrix, vmin=0, vmax=1, cmap='Blues')
    axes[1].set_xticks(range(4), ['Stable', 'Gain', 'Loss', 'Persistent'], rotation=30)
    axes[1].set_yticks(range(4), ['Stable', 'Gain', 'Loss', 'Persistent'])
    axes[1].set_xlabel('Independent reference class'); axes[1].set_ylabel('Mapped class')
    for i in range(4):
        for j in range(4):
            axes[1].text(j, i, f'{matrix[i,j]:.3f}', ha='center', va='center',
                         color='white' if matrix[i,j] > .5 else 'black', fontsize=8)
    fig.colorbar(image, ax=axes[1], label='Area proportion')
    for suffix in ['png', 'pdf']:
        fig.savefig(Path(folder)/f'V10_E_Independent_Assessment_{a}_{b}.{suffix}', dpi=300, bbox_inches='tight')
    plt.close(fig)


# V10-E2 — PRESERVE/CREATE ORIGINAL SAMPLE, THEN ASSESS INDEPENDENT REFERENCE
# Existing sample IDs and completed forms are never overwritten or resampled.
V10_CLASS_NAMES = {0:'stable_dry', 1:'gain', 2:'loss', 3:'persistent_water'}
v10_validation_status = pd.DataFrame()
if RUN_V10_EXTENSIONS:
    prepared_blind, prepared_design, prepared_frame = [], [], []
    for a, b in V10_VALIDATION_PAIRS:
        a, b = int(a), int(b)
        if (a, b) not in V10_PAIRS:
            raise ValueError(f'Missing endpoint maps for independent reference pair {a}-{b}.')
        support = YEAR_VALID_MASKS[a] & YEAR_VALID_MASKS[b]
        classes = change_classes(V10_PRIMARY_MASKS[a], V10_PRIMARY_MASKS[b], support)
        design, frame = stratified_pixel_sample(classes, V10_VALIDATION_ALLOCATIONS, RANDOM_SEED+a*10000+b)
        frame_id = hashlib.sha256((INPUT_SIGNATURE+METHOD_SIGNATURE+str((a,b))+
            json.dumps(V10_VALIDATION_ALLOCATIONS, sort_keys=True)).encode()+classes.tobytes()).hexdigest()[:16]
        design['Sample_ID'] = [f'{frame_id}_{int(r)}_{int(c)}' for r,c in zip(design.Row, design.Col)]
        design['Sampling_Frame_ID'] = frame_id
        design['From_Year'], design['To_Year'] = a, b
        xs, ys = rasterio.transform.xy(GRID_TRANSFORM, design.Row.to_numpy(int), design.Col.to_numpy(int), offset='center')
        design['X_UTM'], design['Y_UTM'] = xs, ys
        design['Map_Class_Name'] = design.Stratum.map(V10_CLASS_NAMES)
        trr, trc = rasterio.transform.rowcol(GRID_TRANSFORM, XY_M[:,0], XY_M[:,1])
        training_pixels = set(zip(np.asarray(trr,int), np.asarray(trc,int)))
        design['Training_Pixel_Flag'] = [(int(r),int(c)) in training_pixels for r,c in zip(design.Row,design.Col)]
        point_frame = gpd.GeoDataFrame(design.copy(), geometry=gpd.points_from_xy(design.X_UTM,design.Y_UTM), crs=WORK_CRS)
        geographic = point_frame.to_crs('EPSG:4326')
        design['lon'], design['lat'] = geographic.geometry.x.to_numpy(), geographic.geometry.y.to_numpy()
        frame['Sampling_Frame_ID'] = frame_id
        frame['From_Year'], frame['To_Year'] = a, b
        design_path = Path(V10_SAMPLE_DIR)/f'V10_E_Design_{a}_{b}.csv'
        frame_path = Path(V10_SAMPLE_DIR)/f'V10_E_Sampling_Frame_{a}_{b}.csv'
        if design_path.exists() != frame_path.exists():
            raise ValueError('A saved design exists without its matching sampling frame, or conversely. Restore the original pair; do not resample.')
        if design_path.exists():
            saved_design = pd.read_csv(design_path, dtype={'Sample_ID':str,'Sampling_Frame_ID':str})
            saved_frame = pd.read_csv(frame_path, dtype={'Sampling_Frame_ID':str})
            identity = ['Sample_ID','Sampling_Frame_ID','Row','Col','Stratum']
            old = saved_design[identity].sort_values('Sample_ID').reset_index(drop=True)
            new = design[identity].sort_values('Sample_ID').reset_index(drop=True)
            frame_cols = ['Stratum','Population_N','Planned_n','Sampling_Frame_ID','From_Year','To_Year']
            old_frame = saved_frame[frame_cols].sort_values('Stratum').reset_index(drop=True)
            new_frame = frame[frame_cols].sort_values('Stratum').reset_index(drop=True)
            if not old.equals(new) or not old_frame.equals(new_frame):
                raise ValueError(f'{a}-{b}: existing sample differs from this full run. Use V10-R with the original completed run instead of recreating its samples.')
            design, frame = saved_design, saved_frame
        else:
            ref_save(design, design_path)
            ref_save(frame, frame_path)
        blind = design[['Sample_ID','Sampling_Frame_ID','From_Year','To_Year','lon','lat','X_UTM','Y_UTM','Row','Col']].copy()
        for column in ['Reference_Class','Reference_Source','Reference_Date0','Reference_Date1','Interpreter','Reference_Notes','Reference_Water0','Reference_Water1']:
            blind[column] = ''
        blind_path = Path(V10_SAMPLE_DIR)/f'V10_E_Blind_Reference_Template_{a}_{b}.csv'
        if not blind_path.exists():
            ref_save(blind, blind_path)
        else:
            # Retain annotations already entered into the original blind template.
            blind = pd.read_csv(blind_path, dtype={'Sample_ID':str,'Sampling_Frame_ID':str})
        gpkg_path = Path(V10_SAMPLE_DIR)/f'V10_E_Reference_Sites_{a}_{b}.gpkg'
        if not gpkg_path.exists():
            point_frame.to_file(gpkg_path, layer='sampling_sites', driver='GPKG')
        prepared_blind.append(blind); prepared_design.append(design); prepared_frame.append(frame)
    for name, frames in [('V10_E_All_Blind_Reference_Sites.csv',prepared_blind),
                         ('V10_E_All_Sampling_Designs.csv',prepared_design),
                         ('V10_E_All_Sampling_Frames.csv',prepared_frame)]:
        combined_path = Path(V10_SAMPLE_DIR)/name
        if frames and not combined_path.exists():
            ref_save(pd.concat(frames, ignore_index=True), combined_path)
    ref_result = run_reference_assessment(PROJECT_ROOT,
        labels_path=V10_REFERENCE_LABELS_CSV, map_manifest=REF_MAP_MANIFEST_CSV,
        point_path=INDEPENDENT_VALIDATION_CSV, pairs=V10_VALIDATION_PAIRS,
        threshold=FINAL_THRESHOLD, max_year_offset=REF_MAX_YEAR_OFFSET,
        min_external_per_class=REF_MIN_EXTERNAL_POINTS_PER_CLASS, figures=True)
    v10_validation_status = ref_result['status']
    independent_point_metrics = ref_result['point']
    reference_map_validation = ref_result['map']
    connected_point_metrics_df = ref_result['connected_point']
    _REFERENCE_FULL_RUN_COMPLETED = True
    display(v10_validation_status)
    if v10_validation_status.Status.eq('COMPUTED').any():
        display(ref_result['accuracy']); display(ref_result['area'])
    print('For later independent assessment, restart the session and run only V10-E1 and V10-R. Training cells are not required.')


# V10-F: optional associations using fixed-support mapped area and exact calendar lags.
# No interpolation, no lagging by row position, no claim of causal identification.
v10_fixed_driver_results=pd.DataFrame()
if RUN_V10_EXTENSIONS:
    rows=[]
    if DRIVER_CSV and os.path.isfile(DRIVER_CSV):
        drivers=pd.read_csv(DRIVER_CSV)
        if 'Year' not in drivers or drivers.Year.duplicated().any():
            raise ValueError('Driver CSV needs a unique Year column.')
        drivers['Year']=pd.to_numeric(drivers.Year,errors='raise').astype(int)
        numeric=[c for c in drivers.columns if c!='Year' and pd.to_numeric(drivers[c],errors='coerce').notna().sum()>=DRIVER_MIN_N]
        for column in numeric:
            driver=pd.to_numeric(drivers[column],errors='coerce')
            for lag in DRIVER_LAGS_YEARS:
                shifted=pd.DataFrame({'Year':drivers.Year+int(lag),'Driver_Value':driver})
                merged=v10_fixed_series[['Year','Fixed_Support_Area_ha']].merge(shifted,on='Year',how='inner').dropna()
                if len(merged)<DRIVER_MIN_N or merged.Driver_Value.nunique()<2:continue
                rho,p=spearmanr(merged.Fixed_Support_Area_ha,merged.Driver_Value)
                rows.append({'Driver':column,'Lag_Calendar_Years':int(lag),'N':len(merged),'Spearman_rho':rho,
                    'p_nominal_exploratory':p,'Inference':'exploratory association; serial correlation and common trends unresolved'})
        if rows:
            v10_fixed_driver_results=pd.DataFrame(rows)
            valid=np.isfinite(v10_fixed_driver_results.p_nominal_exploratory)
            v10_fixed_driver_results['q_exploratory_BH']=np.nan
            v10_fixed_driver_results.loc[valid,'q_exploratory_BH']=multipletests(
                v10_fixed_driver_results.loc[valid,'p_nominal_exploratory'],method='fdr_bh')[1]
        else:
            v10_fixed_driver_results=pd.DataFrame([{'Status':'INSUFFICIENT','Reason':'No driver/lag with enough observed calendar matches.'}])
    else:
        v10_fixed_driver_results=pd.DataFrame([{'Status':'NOT_RUN','Reason':'Independent dated driver data not supplied; no causes inferred from spectra/SHAP.'}])
    save_csv(v10_fixed_driver_results,os.path.join(V10_METHOD_DIR,'V10_F_Fixed_Support_Driver_Associations.csv'))


# V10-G: provenance, conservation checks, and an evidence ledger for manuscript claims.
if RUN_V10_EXTENSIONS:
    checks=[]
    for row in v10_support_accounting.itertuples():
        checks.append({'Check':'pairwise_area_balance','From_Year':row.From_Year,'To_Year':row.To_Year,
                       'Residual_ha':row.Balance_Residual_ha,'Passed':abs(row.Balance_Residual_ha)<1e-6})
        checks.append({'Check':'full_vs_comparable_reconciliation','From_Year':row.From_Year,'To_Year':row.To_Year,
                       'Residual_ha':row.Reconciliation_Residual_ha,'Passed':abs(row.Reconciliation_Residual_ha)<1e-6})
    for row in v10_zone_coverage.itertuples():
        residual=row.Whole_Pair_Support_ha-row.Covered_Pair_Support_ha-row.Uncovered_Pair_Support_ha
        checks.append({'Check':f'{row.Partition}_support_partition','From_Year':row.From_Year,'To_Year':row.To_Year,
                       'Residual_ha':residual,'Passed':abs(residual)<1e-6})
    checks=pd.DataFrame(checks)
    if not checks.empty and not checks.Passed.all():raise AssertionError('V10 conservation/partition checks failed.')
    save_csv(checks,os.path.join(V10_METHOD_DIR,'V10_G_Numerical_Conservation_QC.csv'))
    full=v10_scenario_summary[(v10_scenario_summary.From_Year==LONG_TERM_INTERVAL[0])&(v10_scenario_summary.To_Year==LONG_TERM_INTERVAL[1])]
    long_term_direction='NOT_AVAILABLE'
    if not full.empty:
        long_term_direction='NEGATIVE_IN_ALL_DECLARED_SCENARIOS' if full.Net_Max_ha.iloc[0]<0 else (
            'POSITIVE_IN_ALL_DECLARED_SCENARIOS' if full.Net_Min_ha.iloc[0]>0 else 'SCENARIO_DEPENDENT_OR_ZERO')
    ledger=pd.DataFrame([
        {'Claim':'Algorithmic superiority of SpatialStack','Status':'REVIEW_COMPARISON','Evidence':'V10_A method tables and paired conditional bootstrap; confirm externally'},
        {'Claim':'Whole-period mapped-water direction','Status':long_term_direction,'Evidence':'V10_C matched-scenario summary; no physical-error guarantee'},
        {'Claim':'Where mapped loss concentrates','Status':'DESCRIPTIVE_SPATIAL_RESULT','Evidence':'V10_D zones and consistent-loss maps'},
        {'Claim':'Permanent conversion to land / cause','Status':'NOT_ESTABLISHED','Evidence':'Trajectory candidates require independent dated reference/intervention data'},
        {'Claim':'Design-based error-adjusted area','Status':('COMPUTED' if not v10_validation_status.empty and v10_validation_status.Status.eq('COMPUTED').all() else ('PARTIALLY_COMPUTED' if not v10_validation_status.empty and v10_validation_status.Status.eq('COMPUTED').any() else 'NOT_READY')),
         'Evidence':'V10_E independent reference labels and SRSWOR estimator'},
        {'Claim':'All residual spatial dependence removed','Status':'CHECK_MORAN_RESULT','Evidence':'Corrected KNN graph; COMPUTED is not independent residuals'},
        {'Claim':'Q1 acceptance or globally first method','Status':'NOT_ASSERTED','Evidence':'Requires literature comparison, independent validation and journal assessment'},
    ])
    save_csv(ledger,os.path.join(V10_METHOD_DIR,'V10_G_Manuscript_Claim_Evidence_Ledger.csv'))
    provenance={'Version':V10_VERSION,'Input_Signature':INPUT_SIGNATURE,'Method_Signature':METHOD_SIGNATURE,
        'Primary_Method':'nonnegative ridge-shrunk ensemble weights trained only on outer-training OOF',
        'Candidates_Prespecified':DEPLOYMENT_MODEL_NAMES,'Final_Weights':dict(zip(DEPLOYMENT_MODEL_NAMES,map(float,FINAL_WEIGHTS))),
        'Final_Threshold':float(FINAL_THRESHOLD),'Uniform_Threshold':float(UNIFORM_FINAL_THRESHOLD),
        'Outer_Block_m':BLOCK_SIZE_M,'Outer_Buffer_m':BUFFER_M,'Full_Data_Variogram_Controls_Outer_Design':False,
        'Historical_Map_Target':'annual raster water components touching SONGHAN; no forced seed or gap filling',
        'Scenario_Count':len(v10_scenarios),'Scenario_Fractions_Are_Probabilities':False,
        'Support_Order':'annual topology first, observation-support intersection second; never relabel topology after clipping',
        'Trajectory_Claims':'observed map histories; terminal dryness candidates, not confirmed permanent land conversion',
        'DI_Interpretation':'equal-feature standardized cross-block distances; no canonical AOA or error guarantee',
        'Missing_Years':MISSING_RASTER_YEARS,'External_Reference_Path':V10_REFERENCE_LABELS_CSV,
        'Independent_Reference_Status':v10_validation_status.to_dict(orient='records')}
    Path(os.path.join(V10_METHOD_DIR,'V10_G_Method_and_Practice_Provenance.json')).write_text(json.dumps(provenance,indent=2,ensure_ascii=False),encoding='utf-8')
    manifest=pd.DataFrame([{'Relative_Path':str(p.relative_to(PROJECT_ROOT)),'Bytes':p.stat().st_size}
                          for p in sorted(Path(V10_METHOD_DIR).rglob('*')) if p.is_file()])
    save_csv(manifest,os.path.join(V10_METHOD_DIR,'V10_G_Output_Manifest.csv'))
    display(ledger)
    print('V10 finished. Read V10_G_Manuscript_Claim_Evidence_Ledger before writing conclusions.')
    print('Results:',PROJECT_ROOT)

