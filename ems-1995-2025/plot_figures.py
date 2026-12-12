# Han River: publication-quality analytical figures (legacy numbering; see reproduce.py).
# Manuscript numbering: Figures 3-17 and S1-S6 (21 figures).
# Read-only access to archived V10 research inputs; all output goes to a new folder.
# No training, interpolation, AI image synthesis, or raster upsampling of old figures.
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
import argparse, json, hashlib, os, warnings, traceback
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import shapes
from affine import Affine
import geopandas as gpd
from shapely.geometry import shape, LineString, Point
from shapely.ops import unary_union
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, MaxNLocator, FormatStrFormatter
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score, brier_score_loss
from sklearn.calibration import calibration_curve
from scipy.stats import gaussian_kde
from PIL import Image

DEFAULT_ROOT = Path('data/archived_outputs')
HISTORICAL_RUN = 'run_20261123_141422_235616_UTC'
ALL_FIGURES = [str(i) for i in range(3,18)] + [f'S{i}' for i in range(1,7)]
# 600 DPI for maps/combined art; 1000 DPI for raster line art.
# PDF keeps axes, text and lines as vector objects; raster panels retain their original grid.
DPI_COMBINATION = 600
DPI_LINE_ART = 1000
DPI_OVERRIDE = None  # test only: set e.g. 180; keep None for journal exports
EXPORT_TABLES = True
EXPORT_FORMATS = ('png','tif','pdf')
SHOW_PREVIEWS = False
FONT_SCALE = 1.0  # increase if a different target layout is needed
EXPORT_LOG = []


def set_style():
    s=FONT_SCALE
    plt.rcParams.update({
      'font.family':'serif', 'font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],
      'font.size':13*s, 'axes.labelsize':13*s, 'axes.titlesize':14*s,
      'xtick.labelsize':12*s, 'ytick.labelsize':12*s, 'legend.fontsize':11*s,
      'axes.titleweight':'normal', 'axes.linewidth':0.85, 'lines.linewidth':1.7,
      'xtick.major.size':4, 'ytick.major.size':4, 'xtick.major.width':0.8, 'ytick.major.width':0.8,
      'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white',
      'savefig.bbox':'tight','savefig.pad_inches':0.12,'pdf.fonttype':42,'ps.fonttype':42,
      'hatch.linewidth':0.45, 'axes.unicode_minus':True,
    })


def require(root, relative):
    p=Path(root)/relative
    if not p.is_file():
        raise FileNotFoundError(f'Required input is missing: {p}. Do not replace with a different run.')
    return p


def save_figure(fig, stem, out_dir, dpi=None):
    dpi = int(DPI_OVERRIDE or dpi or DPI_COMBINATION)
    for ext in EXPORT_FORMATS:
        path=out_dir/f'{stem}.{ext}'
        kw={'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tif' else {}
        fig.savefig(path,dpi=dpi,bbox_inches='tight',pad_inches=0.12,**kw)
        if ext in ('png','tif'):
            with Image.open(path) as im:
                w,h=im.size
                EXPORT_LOG.append({'figure':stem,'file':path.name,'width_px':w,'height_px':h,'export_dpi':dpi,
                                  'effective_dpi_at_180mm_width':round(w/(180/25.4),1),
                                  'effective_dpi_at_90mm_width':round(w/(90/25.4),1)})
        else:
            EXPORT_LOG.append({'figure':stem,'file':path.name,'export_dpi':dpi,'note':'Vector text and lines; raster layers rendered at export dpi.'})
    if SHOW_PREVIEWS and 'png' in EXPORT_FORMATS:
        from IPython.display import display
        with Image.open(out_dir/f'{stem}.png') as im:
            preview=im.copy(); preview.thumbnail((1200,1200)); display(preview)
    plt.close(fig)
    print('Saved:',stem, f'({dpi} DPI raster; PDF when enabled)')

COLORS = {
    "always_nonwater": "#E5E5E5",        # light gray
    "persistent_water": "#9ECAE1",       # Figure 10 style light blue
    "persistent_water_fixed": "#74A9CF", # Figure 17 style blue if preferred
    "always_water": "#176C9B",           # Figure 14 bar/map style
    "loss": "#CC3D33",                   # red
    "gain": "#E0A33A",                   # orange
    "dry_excursion": "#72ABC3",          # light blue
    "wet_excursion": "#A7C77B",          # light green
    "recurrent": "#735097",              # purple
    "no_common_support": "#A6A6A6",      # medium gray
    "shared_nonwater_bg": "#F7F7F7",     # very pale gray for Figure 10 background
    "domain_outline": "#BDBDBD",
}

def area_ha(mask, pixel_area_ha):
    return float(np.count_nonzero(mask) * pixel_area_ha)

def load_stack(raster_dir, support_file):
    files = sorted(raster_dir.glob("WaterMask_Ensemble_*.tif"))
    if not files:
        raise FileNotFoundError(f"No rasters found in: {raster_dir}")

    years = np.array([int(f.stem.split("_")[-1]) for f in files])
    expected_years = sorted(set(range(1995, 2026)) - {2002, 2003, 2012})
    if list(years) != expected_years:
        raise ValueError(f"Unexpected years: {list(years)}")

    with rasterio.open(files[0]) as src:
        profile = src.profile.copy()
        transform = src.transform
        crs = src.crs
        bounds = src.bounds
        shape = src.shape

    if crs is None or crs.to_epsg() != 32648:
        raise ValueError(f"Expected EPSG:32648; received {crs}")
    if not (np.isclose(transform.a, 30) and np.isclose(transform.e, -30)
            and np.isclose(transform.b, 0) and np.isclose(transform.d, 0)):
        raise ValueError(f"Expected north-up 30 m grid: {transform}")
    stack = []
    for f in files:
        with rasterio.open(f) as src:
            if src.shape != shape or src.transform != transform or src.crs != crs:
                raise ValueError(f"Raster grid mismatch: {f.name}")
            if src.nodata != 255:
                raise ValueError(f"Unexpected NoData: {f.name}, {src.nodata}")
            data = src.read(1)
            if not np.isin(data, [0, 1, 255]).all():
                raise ValueError(f"Unexpected values in {f.name}")
            stack.append(data)
    stack = np.stack(stack, axis=0)

    with rasterio.open(support_file) as src:
        if src.nodata != 255:
            raise ValueError(f"Unexpected support NoData: {src.nodata}")
        support = src.read(1)
        if src.shape != shape or src.transform != transform or src.crs != crs:
            raise ValueError("Support raster grid mismatch")
        if not np.isin(support, [0, 1, 255]).all():
            raise ValueError("Unexpected support raster values")

    water = stack == 1
    valid = stack != 255
    domain = support != 255
    fixed_support = support == 1
    no_common_support = domain & (~fixed_support)
    if not np.array_equal(fixed_support, valid.all(axis=0)):
        raise ValueError("Common_Valid_Support does not match intersection of all 28 annual supports")
    if np.any(valid.any(axis=0) & ~domain):
        raise ValueError("Valid annual observations outside the study domain")

    # pixel centers in km
    rows, cols = shape
    xs = transform.c + (np.arange(cols) + 0.5) * transform.a
    ys = transform.f + (np.arange(rows) + 0.5) * transform.e
    X_km, Y_km = np.meshgrid(xs / 1000.0, ys / 1000.0)
    extent = [bounds.left / 1000, bounds.right / 1000, bounds.bottom / 1000, bounds.top / 1000]
    pixel_area_ha = abs(transform.a * transform.e) / 10000.0

    year_to_index = {int(y): i for i, y in enumerate(years)}

    return {
        "files": files,
        "years": years,
        "year_to_index": year_to_index,
        "stack": stack,
        "water": water,
        "valid": valid,
        "support": support,
        "domain": domain,
        "fixed_support": fixed_support,
        "no_common_support": no_common_support,
        "profile": profile,
        "transform": transform,
        "crs": crs,
        "bounds": bounds,
        "shape": shape,
        "extent": extent,
        "X_km": X_km,
        "Y_km": Y_km,
        "pixel_area_ha": pixel_area_ha,
    }

def draw_north_arrow(ax, x, y, dy=1.5):
    ax.annotate('', xy=(x,y), xytext=(x,y-dy*0.48),
                arrowprops=dict(arrowstyle='-|>',lw=1.0,color='black',mutation_scale=12*FONT_SCALE))
    ax.text(x,y-dy*0.66,'N',ha='center',va='top',fontsize=11*FONT_SCALE)


def draw_scale_bar(ax, x0, y0, length_km=2.0, text_offset=0.18):
    ax.plot([x0, x0 + length_km], [y0, y0], color="black", linewidth=2)
    ax.text(x0 + length_km / 2, y0 + text_offset, f"{int(length_km)} km", ha="center", fontsize=11*FONT_SCALE)

def set_map_axes(ax, extent):
    ax.set_xlabel("Easting (km)")
    ax.set_ylabel("Northing (km)")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.xaxis.set_major_locator(MultipleLocator(3))
    ax.yaxis.set_major_locator(MultipleLocator(4))

def polygon_series(mask, data):
    """Exact cell-boundary polygons in the map's km units."""
    km_transform = Affine.scale(0.001, 0.001) * data["transform"]
    geoms = [shape(geom) for geom, value in shapes(mask.astype("uint8"),
             mask=mask, transform=km_transform, connectivity=4) if value == 1]
    return gpd.GeoSeries(geoms)

def plot_domain_outline(ax, data):
    polygon_series(data["domain"], data).boundary.plot(
        ax=ax, color=COLORS["domain_outline"], linewidth=0.45, aspect=None, zorder=4)

def hatch_missing(ax, mask, data):
    if mask.any():
        polygon_series(mask, data).plot(
            ax=ax, facecolor="#D9D9D9", edgecolor="#929292",
            linewidth=0.12, hatch="////", aspect=None, zorder=3)

def check_partition(classified, data, nclasses):
    if not np.all(classified[~data["domain"]] == 255):
        raise AssertionError("Outside-domain pixels must remain NoData")
    if not np.all(classified[data["domain"]] < nclasses):
        raise AssertionError("Unclassified or invalid domain pixels")
    if sum(np.count_nonzero(classified == i) for i in range(nclasses)) != np.count_nonzero(data["domain"]):
        raise AssertionError("Area conservation failed")

def export_geotiff(path, classified, data, labels, colors):
    profile = data["profile"].copy()
    profile.update(driver="GTiff", dtype="uint8", count=1, nodata=255, compress="lzw")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(classified, 1)
        palette = {i: tuple(bytes.fromhex(c.lstrip("#"))) + (255,) for i, c in enumerate(colors)}
        palette[255] = (255, 255, 255, 0)
        dst.write_colormap(1, palette)
        dst.update_tags(**{f"class_{i}": label for i, label in enumerate(labels)},
                        class_255="Outside study domain")

def format_area_1dp(value, signed=False):
    """Round the exact 0.01-ha reported area to 0.1 ha, ties away from zero.
    The first quantization removes floating-point noise from the 0.09-ha grid.
    """
    exact = Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    shown = exact.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    if shown == 0:
        shown = abs(shown)
    return format(shown, "+.1f" if signed else ".1f")

def make_figure_10(data, out_dir):
    year_pairs = [(1995, 2000), (2000, 2005), (2005, 2010), (2010, 2015), (2015, 2020), (2020, 2025)]
    water = data["water"]
    valid = data["valid"]
    domain = data["domain"]
    extent = data["extent"]
    pixel_area_ha = data["pixel_area_ha"]
    year_to_index = data["year_to_index"]

    fig, axes = plt.subplots(2, 3, figsize=(10.0, 11.0))
    axes = axes.ravel()
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.15, top=0.88, wspace=0.28, hspace=0.55)

    summary_rows = []

    # Colors for persistent/loss/gain; shared stable non-water kept very pale
    fig10_colors = [COLORS["shared_nonwater_bg"], COLORS["persistent_water"], COLORS["loss"], COLORS["gain"], "#D9D9D9"]
    cmap = ListedColormap(fig10_colors)
    norm = BoundaryNorm(np.arange(-0.5, 5.5, 1), len(fig10_colors))

    for ax, (y0, y1) in zip(axes, year_pairs):
        i0 = year_to_index[y0]
        i1 = year_to_index[y1]
        w0 = water[i0]
        w1 = water[i1]
        v0 = valid[i0]
        v1 = valid[i1]

        shared = v0 & v1 & domain
        no_shared = domain & (~shared)

        persistent = shared & w0 & w1
        loss = shared & w0 & (~w1)
        gain = shared & (~w0) & w1
        stable_nonwater = shared & (~w0) & (~w1)

        classified = np.full(data["shape"], 255, dtype=np.uint8)
        classified[stable_nonwater] = 0
        classified[persistent] = 1
        classified[loss] = 2
        classified[gain] = 3
        classified[no_shared] = 4
        check_partition(classified, data, 5)
        assert np.count_nonzero(classified < 4) == np.count_nonzero(shared)
        export_geotiff(out_dir / f"Figure_10_classes_{y0}_{y1}.tif", classified, data,
                       ["Stable non-water", "Persistent water", "Water loss", "Water gain", "No common observation support"], fig10_colors)

        display_map = np.ma.masked_where(classified == 255, classified)
        ax.imshow(display_map, cmap=cmap, norm=norm, extent=extent, interpolation="nearest")

        # Render exact raster-cell polygons, with visible hatching (no interpolation).
        hatch_missing(ax, no_shared, data)
        plot_domain_outline(ax, data)

        # Titles and panel stats
        gain_ha = area_ha(gain, pixel_area_ha)
        loss_ha = area_ha(loss, pixel_area_ha)
        net_ha = gain_ha - loss_ha
        turnover_ha = gain_ha + loss_ha

        ax.set_title(f"{y0}\u2013{y1}", fontsize=15*FONT_SCALE, fontweight="bold", y=1.15, pad=2)
        ax.text(0.5, 1.012, f"Net = {format_area_1dp(net_ha, signed=True)} ha\nTurnover = {format_area_1dp(turnover_ha)} ha",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=11*FONT_SCALE)

        set_map_axes(ax, extent)
        draw_north_arrow(ax, x=extent[1] - 1.1, y=extent[3] - 1.2, dy=1.2)
        draw_scale_bar(ax, x0=extent[0] + 0.8, y0=extent[2] + 1.1, length_km=2.0)

        summary_rows.append({
            "From_Year": y0,
            "To_Year": y1,
            "Shared_Footprint_ha": round(area_ha(shared, pixel_area_ha), 2),
            "Start_Water_ha": round(area_ha(shared & w0, pixel_area_ha), 2),
            "End_Water_ha": round(area_ha(shared & w1, pixel_area_ha), 2),
            "Persistent_Water_ha": round(area_ha(persistent, pixel_area_ha), 2),
            "Loss_ha": round(loss_ha, 2),
            "Gain_ha": round(gain_ha, 2),
            "Net_ha": round(net_ha, 2),
            "Turnover_ha": round(turnover_ha, 2),
            "No_Common_Support_ha": round(area_ha(no_shared, pixel_area_ha), 2),
            "Stable_Nonwater_ha": round(area_ha(stable_nonwater, pixel_area_ha), 2),
            "Net_Display_ha": format_area_1dp(net_ha, signed=True),
            "Turnover_Display_ha": format_area_1dp(turnover_ha),
        })

    fig.suptitle("Five-year wetted-planform dynamics of the Han River", fontsize=17*FONT_SCALE, fontweight="bold", y=0.99)
    # Matplotlib fills legend columns first: the top row contains the three
    # water-transition classes; the bottom row explains the map background.
    legend_handles = [
        Patch(facecolor=COLORS["persistent_water"], edgecolor="none", label="Persistent water"),
        Patch(facecolor=COLORS["shared_nonwater_bg"], edgecolor="#BDBDBD", linewidth=0.6, label="Stable non-water"),
        Patch(facecolor=COLORS["loss"], edgecolor="none", label="Water loss"),
        Patch(facecolor="#D9D9D9", edgecolor="#929292", hatch="////", label="No common observation support"),
        Patch(facecolor=COLORS["gain"], edgecolor="none", label="Water gain"),
        Patch(facecolor="white", edgecolor="#BDBDBD", linewidth=0.6, label="Outside study domain"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.045), fontsize=11*FONT_SCALE,
               columnspacing=2.0, handlelength=2.0, labelspacing=0.8)
    fig.text(0.5, 0.024,
             "Each comparison uses its own shared footprint. Net and turnover are rounded to 0.1 ha.",
             ha="center", va="center", fontsize=11*FONT_SCALE)

    summary = pd.DataFrame(summary_rows)
    # Check all eight reported Table 4 quantities, in the original interval order.
    cols = ["Start_Water_ha", "End_Water_ha", "Persistent_Water_ha", "Loss_ha",
            "Gain_ha", "Net_ha", "Turnover_ha", "Shared_Footprint_ha"]
    expected_table4 = np.array([
        [1587.15, 1587.51, 1404.99, 182.16, 182.52,    0.36, 364.68, 7506.99],
        [1587.51, 1287.09, 1155.87, 431.64, 131.22, -300.42, 562.86, 7506.99],
        [1151.82, 1060.11,  982.35, 169.47,  77.76,  -91.71, 247.23, 7053.12],
        [1060.11,  998.73,  902.52, 157.59,  96.21,  -61.38, 253.80, 7053.12],
        [1116.09, 1082.34, 1011.33, 104.76,  71.01,  -33.75, 175.77, 7506.99],
        [1082.34, 1080.27, 1035.63,  46.71,  44.64,   -2.07,  91.35, 7506.99],
    ])
    np.testing.assert_allclose(summary[cols].to_numpy(dtype=float), expected_table4, atol=0.001, rtol=0)
    for actual, expected in [
        (summary["Start_Water_ha"], summary["Persistent_Water_ha"] + summary["Loss_ha"]),
        (summary["End_Water_ha"], summary["Persistent_Water_ha"] + summary["Gain_ha"]),
        (summary["Net_ha"], summary["Gain_ha"] - summary["Loss_ha"]),
        (summary["Turnover_ha"], summary["Gain_ha"] + summary["Loss_ha"]),
        (summary["Shared_Footprint_ha"], summary["Persistent_Water_ha"] + summary["Loss_ha"] + summary["Gain_ha"] + summary["Stable_Nonwater_ha"]),
        (summary["Shared_Footprint_ha"] + summary["No_Common_Support_ha"], area_ha(domain, pixel_area_ha)),
    ]:
        np.testing.assert_allclose(actual, expected, atol=0.001, rtol=0)
    print("Figure 10: Table 4 and area-conservation checks PASSED.")
    save_figure(fig, "Figure_10_five_year_endpoint_transitions", out_dir)

    if EXPORT_TABLES:
        summary.to_csv(out_dir / "Figure_10_five_year_endpoint_transitions.csv", index=False)
    caption = (
        "Figure 10. Five-year endpoint transitions in the Han River. Blue denotes water at both dates, "
        "red denotes water loss, orange denotes water gain, and very light gray denotes stable non-water. "
        "Gray hatching marks areas without common observation support; white denotes areas outside the study domain. "
        "Each comparison uses its own pairwise common observation footprint. Net change and turnover are displayed "
        "to one decimal place (round-half-up from the two-decimal mapped areas reported in Table 4)."
    )
    (out_dir / "Figure_10_caption.txt").write_text(caption + "\n", encoding="utf-8")

def make_figure_14(data, out_dir):
    water = data["water"]
    domain = data["domain"]
    fixed_support = data["fixed_support"]
    no_common_support = data["no_common_support"]
    extent = data["extent"]
    pixel_area_ha = data["pixel_area_ha"]

    ntrans = np.count_nonzero(water[1:] != water[:-1], axis=0)
    start_water = water[0]

    masks = [
        (ntrans == 0) & (~start_water),
        (ntrans == 0) & start_water,
        (ntrans == 1) & start_water,
        (ntrans == 1) & (~start_water),
        (ntrans == 2) & start_water,
        (ntrans == 2) & (~start_water),
        (ntrans >= 3),
    ]
    labels = [
        "Always non-water",
        "Always water",
        "Single observed loss",
        "Single observed gain",
        "One dry excursion",
        "One wet excursion",
        "Recurrent (3+ transitions)",
        "No common observation support",
    ]
    colors = [
        COLORS["always_nonwater"],
        COLORS["always_water"],
        COLORS["loss"],
        COLORS["gain"],
        COLORS["dry_excursion"],
        COLORS["wet_excursion"],
        COLORS["recurrent"],
        COLORS["no_common_support"],
    ]

    classified = np.full(data["shape"], 255, dtype=np.uint8)
    classified[no_common_support] = 7
    for i, m in enumerate(masks):
        classified[fixed_support & m] = i

    check_partition(classified, data, 8)
    areas = np.array([area_ha(classified == i, pixel_area_ha) for i in range(8)])
    assert np.isclose(areas[:7].sum(), area_ha(fixed_support, pixel_area_ha))
    expected = [4120.47, 668.70, 354.51, 53.46, 72.81, 387.54, 634.23, 5261.31]
    np.testing.assert_allclose(areas, expected, atol=0.001, rtol=0)
    export_geotiff(out_dir / "Figure_14_State_history_with_support.tif", classified, data, labels, colors)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.1, 6.2), gridspec_kw={"width_ratios": [1, 1.22]}, layout="constrained")

    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, 8.5, 1), len(colors))
    display_map = np.ma.masked_where(classified == 255, classified)

    ax.imshow(display_map, cmap=cmap, norm=norm, extent=extent, interpolation="nearest")
    ax.set_title("(a) Observed state histories")
    set_map_axes(ax, extent)
    ax.xaxis.set_major_locator(MultipleLocator(3))
    ax.yaxis.set_major_locator(MultipleLocator(4))
    draw_north_arrow(ax, x=extent[1] - 1.3, y=extent[3] - 1.0, dy=1.4)
    draw_scale_bar(ax, x0=extent[0] + 1.0, y0=extent[2] + 1.2, length_km=2.0)

    plot_ids = np.arange(1, 7)
    plot_areas = areas[plot_ids]
    plot_labels = [labels[i] for i in plot_ids]
    plot_colors = [colors[i] for i in plot_ids]
    positions = np.arange(len(plot_ids))
    bx.barh(positions, plot_areas, color=plot_colors)
    bx.set_yticks(positions, plot_labels)
    bx.invert_yaxis()
    bx.set_title("(b) Areas on fixed support")
    bx.set_xlabel("Mapped area (ha)")
    bx.set_xlim(0, max(plot_areas) * 1.28)
    bx.grid(axis="x", alpha=0.2)
    bx.set_axisbelow(True)

    for i, value in enumerate(plot_areas):
        bx.text(value + 12, i, f"{value:,.2f}", va="center", fontsize=11*FONT_SCALE)

    bx.text(0.02, -0.13, f"Always non-water: {areas[0]:,.2f} ha (light gray in a)", transform=bx.transAxes, fontsize=11*FONT_SCALE, va="top")
    bx.legend(handles=[Patch(facecolor=colors[7], label="No common observation support")],
              loc="upper left", bbox_to_anchor=(0, -0.21), frameon=False, borderaxespad=0)

    save_figure(fig, "Figure_14_common_support", out_dir)

    if EXPORT_TABLES:
        pd.DataFrame({"Class": labels, "Area_ha": np.round(areas, 2)}).to_csv(out_dir / "Figure_14_state_history_areas.csv", index=False)

def make_figure_17(data, out_dir):
    water = data["water"]
    fixed_support = data["fixed_support"]
    no_common_support = data["no_common_support"]
    domain = data["domain"]
    extent = data["extent"]
    year_to_index = data["year_to_index"]
    Y_km = data["Y_km"]
    pixel_area_ha = data["pixel_area_ha"]

    w0 = water[year_to_index[1995]]
    w1 = water[year_to_index[2025]]

    persistent = fixed_support & w0 & w1
    loss = fixed_support & w0 & (~w1)
    gain = fixed_support & (~w0) & w1
    stable_nonwater = fixed_support & (~w0) & (~w1)

    classified = np.full(data["shape"], 255, dtype=np.uint8)
    classified[stable_nonwater] = 0
    classified[persistent] = 1
    classified[loss] = 2
    classified[gain] = 3
    classified[no_common_support] = 4
    check_partition(classified, data, 5)
    assert np.count_nonzero(classified < 4) == np.count_nonzero(fixed_support)
    np.testing.assert_allclose([area_ha(persistent, pixel_area_ha), area_ha(loss, pixel_area_ha), area_ha(gain, pixel_area_ha)],
                               [803.79, 560.43, 117.00], atol=0.001, rtol=0)
    export_geotiff(out_dir / "Figure_17_endpoint_classes.tif", classified, data,
                   ["Stable non-water", "Persistent water", "Loss", "Gain", "No common observation support"],
                   [COLORS["always_nonwater"], COLORS["persistent_water_fixed"], COLORS["loss"], COLORS["gain"], COLORS["no_common_support"]])

    # Four projected northing bands
    band_masks = {
        "<1770": fixed_support & (Y_km < 1770),
        "1770-1775": fixed_support & (Y_km >= 1770) & (Y_km < 1775),
        "1775-1780": fixed_support & (Y_km >= 1775) & (Y_km < 1780),
        ">=1780": fixed_support & (Y_km >= 1780),
    }
    band_order_top_to_bottom = [">=1780", "1775-1780", "1770-1775", "<1770"]

    loss_by_band = [area_ha(loss & band_masks[b], pixel_area_ha) for b in band_order_top_to_bottom]
    gain_by_band = [area_ha(gain & band_masks[b], pixel_area_ha) for b in band_order_top_to_bottom]

    np.testing.assert_allclose(loss_by_band, [183.42, 93.51, 254.61, 28.89], atol=0.001, rtol=0)
    np.testing.assert_allclose(gain_by_band, [0.72, 1.53, 99.09, 15.66], atol=0.001, rtol=0)
    assert np.isclose(sum(loss_by_band), area_ha(loss, pixel_area_ha))
    assert np.isclose(sum(gain_by_band), area_ha(gain, pixel_area_ha))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.0, 5.8), gridspec_kw={"width_ratios": [1.0, 1.15]})
    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.23, top=0.93, wspace=0.48)

    cmap = ListedColormap([
        COLORS["always_nonwater"],
        COLORS["persistent_water_fixed"],
        COLORS["loss"],
        COLORS["gain"],
        COLORS["no_common_support"],
    ])
    norm = BoundaryNorm(np.arange(-0.5, 5.5, 1), 5)
    display_map = np.ma.masked_where(classified == 255, classified)

    ax.imshow(display_map, cmap=cmap, norm=norm, extent=extent, interpolation="nearest")
    plot_domain_outline(ax, data)

    # Band lines
    for yline in [1770, 1775, 1780]:
        ax.axhline(yline, color="gray", linestyle="--", linewidth=0.7)

    ax.set_title("(a) Fixed geographic bands")
    set_map_axes(ax, extent)
    ax.xaxis.set_major_locator(MultipleLocator(3))
    ax.yaxis.set_major_locator(MultipleLocator(4))
    draw_scale_bar(ax, x0=extent[0] + 0.8, y0=extent[2] + 1.1, length_km=2.0)
    draw_north_arrow(ax, x=extent[1] - 1.1, y=extent[3] - 1.2, dy=1.2)

    # Diverging bar chart: loss to left (negative), gain to right (positive)
    ypos = np.arange(len(band_order_top_to_bottom))
    bx.barh(ypos, -np.array(loss_by_band), color=COLORS["loss"], label="Loss")
    bx.barh(ypos, gain_by_band, color=COLORS["gain"], label="Gain")
    bx.axvline(0, color="black", linewidth=0.8)
    bx.set_yticks(ypos, band_order_top_to_bottom)
    bx.invert_yaxis()
    bx.grid(axis="x", alpha=0.2)
    bx.set_axisbelow(True)
    bx.set_xlabel("Mapped area (ha)")
    bx.set_ylabel("Northing band (km)")
    bx.set_title("(b) 1995-2025 exchange")

    maxv = max(max(loss_by_band), max(gain_by_band))
    bx.set_xlim(-max(loss_by_band) * 1.12, max(gain_by_band) * 1.20)
    bx.xaxis.set_major_locator(MultipleLocator(50))

    fig.legend(handles=[
        Patch(facecolor=COLORS["persistent_water_fixed"], label="Persistent water"),
        Patch(facecolor=COLORS["loss"], label="Loss"),
        Patch(facecolor=COLORS["gain"], label="Gain"),
        Patch(facecolor=COLORS["always_nonwater"], label="Stable non-water"),
        Patch(facecolor=COLORS["no_common_support"], label="No common observation support"),
    ], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.01))

    save_figure(fig, "Figure_17_geographic_differentiation_fixed_footprint", out_dir)

    if EXPORT_TABLES:
        pd.DataFrame({
            "Northing_band_km": band_order_top_to_bottom,
            "Loss_ha": np.round(loss_by_band, 2),
            "Gain_ha": np.round(gain_by_band, 2),
        }).to_csv(out_dir / "Figure_17_gain_loss_by_band.csv", index=False)

# Figure 3: unique-site OOF probabilities, not in-sample predictions.
def make_figure_3(root,out):
    d=pd.read_csv(require(root,'01_ML/Q1_V10_Outer_Ensemble_UniqueSample_OOF.csv'))
    assert len(d)==1874 and d.Sample_Index.is_unique
    y=d.y_true.to_numpy(dtype=int); p=d.Ensemble_Prob.to_numpy(dtype=float)
    assert np.isin(y,[0,1]).all() and np.isfinite(p).all() and ((0<=p)&(p<=1)).all()
    auc=roc_auc_score(y,p); ap=average_precision_score(y,p); brier=brier_score_loss(y,p)
    np.testing.assert_allclose([auc,ap,brier],[.98892,.99041,.02649],atol=5.1e-6,rtol=0)
    fig,axs=plt.subplots(2,2,figsize=(8.7,7.7),layout='constrained');ax,bx,cx,dx=axs.ravel()
    fpr,tpr,_=roc_curve(y,p);precision,recall,_=precision_recall_curve(y,p)
    ax.plot(fpr,tpr,c='#172b40',lw=2);ax.plot([0,1],[0,1],'--',c='.65',lw=1)
    ax.set(xlabel='False positive rate',ylabel='True positive rate',title='(a) ROC curve',xlim=(0,1),ylim=(0,1.03));ax.text(.96,.06,f'AUC = {auc:.3f}',ha='right',transform=ax.transAxes)
    bx.plot(recall,precision,c='#172b40',lw=2);bx.axhline(y.mean(),ls='--',c='.65',lw=1)
    bx.set(xlabel='Recall',ylabel='Precision',title='(b) Precision–recall',xlim=(0,1),ylim=(max(0,y.mean()-.05),1.03));bx.text(.04,.06,f'AP = {ap:.3f}',transform=bx.transAxes)
    observed,mean_pred=calibration_curve(y,p,n_bins=10,strategy='uniform');cx.plot([0,1],[0,1],'--',c='.65',lw=1);cx.plot(mean_pred,observed,'o-',c='#172b40',ms=5)
    cx.set(xlabel='Mean predicted probability',ylabel='Observed frequency',title='(c) Calibration',xlim=(0,1),ylim=(0,1.03))
    xx=np.linspace(0,1,501)
    for k,col,lab in [(0,'#729fc4','Non-water'),(1,'#d18b5c','Water')]:
        density=gaussian_kde(p[y==k])(xx);dx.fill_between(xx,0,density,color=col,alpha=.5,label=lab);dx.plot(xx,density,color=col)
    dx.axvline(.5,ls='--',c='.45',lw=1);dx.set(xlabel='Calibrated ensemble probability',ylabel='Density',title='(d) Probability densities',xlim=(0,1));dx.legend(loc='upper center',frameon=False)
    for a in axs.ravel():a.grid(alpha=.15)
    pd.DataFrame([{'n':len(y),'ROC_AUC':auc,'AP':ap,'Brier':brier}]).to_csv(out/'Figure_03_metrics.csv',index=False)
    save_figure(fig,'Figure_03_ROC_PR_calibration_density',out,DPI_LINE_ART)

# Figure 9: exact archived sensitivity bounds, not confidence intervals.
def make_figure_9(root,out):
    d=pd.read_csv(require(root,'07_Tables/Q1_V10_Table_FiveYear_EndpointChange.csv')).sort_values('From_Year')
    b=pd.read_csv(require(root,'07_Tables/Q1_V10_Table_FiveYear_LongTerm_Uncertainty_Envelope.csv'));b=b[b.To_Year-b.From_Year==5].sort_values('From_Year')
    assert len(d)==len(b)==6 and np.array_equal(d[['From_Year','To_Year']].values,b[['From_Year','To_Year']].values)
    g=d.Gain_ha.to_numpy();l=d.Loss_ha.to_numpy();net=d.Net_Area_Change_ha.to_numpy();turn=d.Turnover_ha.to_numpy()
    np.testing.assert_allclose(net,g-l,atol=1e-8);np.testing.assert_allclose(turn,g+l,atol=1e-8);np.testing.assert_allclose(b[['Gain_Central_ha','Loss_Central_ha']].values,np.column_stack((g,l)),atol=1e-8)
    np.testing.assert_allclose(net,[.36,-300.42,-91.71,-61.38,-33.75,-2.07],atol=.001)
    x=np.arange(6);labs=[f'{a}–{z}' for a,z in d[['From_Year','To_Year']].values];blue='#7399bc';orange='#dba17c'
    fig,(ax,bx,cx)=plt.subplots(3,1,figsize=(8.7,9.0),sharex=True,layout='constrained')
    ax.bar(x,g,.67,color=blue,label='Water gain');ax.bar(x,-l,.67,color=orange,label='Water loss');ax.plot(x,net,'o-',color='#222222',label='Net area change',ms=4)
    ax.set(ylabel='Area change (ha)',title='(a) Gain, loss and net change');handles,labels=ax.get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='outside upper center',frameon=False)
    bx.bar(x,turn/5,.67,color=blue,label='Gross turnover rate');bx.plot(x,net/5,'o--',color='#222222',ms=4,label='Net rate');bx.set(ylabel='Annualized rate (ha/yr)',title='(b) Annualized change');bx.legend(loc='upper right',frameon=False)
    gl=b.Gain_Lower_ha.to_numpy();gu=b.Gain_Upper_ha.to_numpy();ll=b.Loss_Lower_ha.to_numpy();lu=b.Loss_Upper_ha.to_numpy()
    cx.errorbar(x-.06,g,yerr=[g-gl,gu-g],fmt='o',color='#2b78a5',capsize=4,elinewidth=1.6,label='Connected gain');cx.errorbar(x+.06,-l,yerr=[lu-l,l-ll],fmt='o',color='#c46d32',capsize=4,elinewidth=1.6,label='Connected loss')
    cx.set(ylabel='Area (ha; loss negative)',xlabel='Five-year interval',title='(c) Connected-mask sensitivity bounds');cx.legend(loc='lower right',frameon=False)
    for a in (ax,bx,cx):a.axhline(0,color='.45',lw=.8);a.grid(axis='y',alpha=.18);a.set_axisbelow(True);a.set_xlim(-.55,5.55)
    cx.set_xticks(x,labs,rotation=20,ha='right')
    save_figure(fig,'Figure_09_five_year_balances',out,DPI_LINE_ART)

# Figure 11: exact original rasters, including no-observation support.
def read_aligned(path,data):
    with rasterio.open(path) as src:
        assert src.crs==data['crs'] and src.transform==data['transform'] and src.shape==data['shape'],f'Grid mismatch: {path}'
        return src.read(1)

def draw_base(ax,data,valid):
    m=np.full(data['shape'],255,np.uint8);m[data['domain']]=1;m[valid&data['domain']]=0
    ax.imshow(np.ma.masked_where(m==255,m),cmap=ListedColormap(['#F7F7F7','#A6A6A6']),norm=BoundaryNorm([-.5,.5,1.5],2),extent=data['extent'],interpolation='nearest')

def decorate_map(ax,data):
    e=data['extent'];set_map_axes(ax,e);draw_north_arrow(ax,e[1]-1.2,e[3]-1.2,dy=1.4);draw_scale_bar(ax,e[0]+.8,e[2]+1.0,2.0)

def make_figure_11(root,data,out):
    W,V,dom=data['water'],data['valid'],data['domain'];i,j=data['year_to_index'][1995],data['year_to_index'][2025]
    w0,w1=W[i],W[j];shared=V[i]&V[j];count=V.sum(0);wetcount=W.sum(0)
    occupancy=read_aligned(require(root,'04_Planform_Dynamics/Q1_V10_Water_Occupancy_Fraction.tif'),data);occ_ok=np.isfinite(occupancy);assert np.array_equal(occ_ok,count>=8)
    occ_calc=np.divide(wetcount,count,out=np.full(count.shape,np.nan),where=count>0);np.testing.assert_allclose(occupancy[occ_ok],occ_calc[occ_ok],atol=1e-7)
    sd=read_aligned(require(root,'02_Annual_Rasters/Uncertainty_ModelSD_2025.tif'),data);aoa=read_aligned(require(root,'02_Annual_Rasters/AOA_Within_2025.tif'),data)
    assert np.array_equal(np.isfinite(sd),w1) and np.array_equal(aoa!=255,w1) and np.isin(aoa,[0,1,255]).all()
    fig,axs=plt.subplots(2,2,figsize=(9.4,11.0),layout='constrained');ax,bx,cx,dx=axs.ravel()
    draw_base(ax,data,occ_ok);im=ax.imshow(np.ma.masked_where(~occ_ok|(occupancy<=0),occupancy),cmap='viridis',vmin=0,vmax=1,extent=data['extent'],interpolation='nearest');fig.colorbar(im,ax=ax,shrink=.78,pad=.025,label='Water occurrence fraction');ax.set_title('(a) Water occurrence')
    cc=np.full(data['shape'],255,np.uint8);cc[dom&~shared]=4;cc[shared&~w0&~w1]=0;cc[shared&w0&w1]=1;cc[shared&w0&~w1]=2;cc[shared&~w0&w1]=3
    cols=['#F7F7F7',COLORS['persistent_water'],COLORS['loss'],COLORS['gain'],COLORS['no_common_support']];check_partition(cc,data,5);a=[area_ha(cc==k,data['pixel_area_ha']) for k in range(5)];np.testing.assert_allclose(a[1:4],[950.13,637.02,130.14],atol=.001,rtol=0)
    bx.imshow(np.ma.masked_where(cc==255,cc),cmap=ListedColormap(cols),norm=BoundaryNorm(np.arange(-.5,5.5),5),extent=data['extent'],interpolation='nearest');bx.set_title('(b) Water gain/loss, 1995–2025');bx.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(cols[1:4],['Persistent water','Water loss','Water gain'])],loc='upper center',bbox_to_anchor=(.5,-.15),ncol=2,frameon=False,fontsize=9*FONT_SCALE,handlelength=1.1,handletextpad=.4,borderpad=.3,labelspacing=.25)
    draw_base(cx,data,V[j]);vmax=float(np.nanpercentile(sd,99));im=cx.imshow(np.ma.masked_invalid(sd),cmap='magma',vmin=0,vmax=vmax,extent=data['extent'],interpolation='nearest');fig.colorbar(im,ax=cx,shrink=.78,pad=.025,extend='max',label='Probability SD');cx.set_title('(c) Inter-model SD, 2025')
    draw_base(dx,data,V[j]);dx.imshow(np.ma.masked_where(aoa==255,aoa),cmap=ListedColormap(['#1e5b91','#b1b8bd']),norm=BoundaryNorm([-.5,.5,1.5],2),extent=data['extent'],interpolation='nearest');dx.set_title('(d) Predictor applicability, 2025');dx.legend(handles=[Patch(facecolor='#b1b8bd',label='Within AOA'),Patch(facecolor='#1e5b91',label='Outside AOA')],loc='upper center',bbox_to_anchor=(.5,-.15),ncol=2,frameon=False,fontsize=9*FONT_SCALE,handlelength=1.1,handletextpad=.4,borderpad=.3,labelspacing=.25)
    for a_ in axs.ravel():decorate_map(a_,data)
    fig.legend(handles=[Patch(facecolor='#F7F7F7',edgecolor='.7',label='Observed background / not retained water'),Patch(facecolor='#A6A6A6',label='No common / insufficient observation support'),Patch(facecolor='white',edgecolor='.7',label='Outside study domain')],loc='outside lower center',ncol=1,frameon=False,fontsize=11*FONT_SCALE)
    export_geotiff(out/'Figure_11_endpoint_classes_1995_2025.tif',cc,data,['Stable non-water','Persistent water','Water loss','Water gain','No common observation support'],cols)
    pd.DataFrame({'Class':['Stable non-water','Persistent water','Water loss','Water gain','No common observation support'],'Area_ha':np.round(a,2)}).to_csv(out/'Figure_11_endpoint_areas.csv',index=False)
    (out/'Figure_11_caption.txt').write_text('Figure 11. Persistence and spatial variation in mapping conditions. (a) Water occurrence relative to valid annual observations; at least eight observations are required. (b) Endpoint persistence, loss and gain on the shared 1995–2025 footprint. (c) Inter-model probability SD and (d) predictor applicability for retained water in 2025. Very light gray denotes observed background (zero occurrence in a; stable non-water in b; pixels not retained as river-connected water in c–d). Medium gray denotes insufficient support for each panel, and white denotes locations outside the study domain. The SD color scale extends above its 99th percentile; no values are removed from the raster.\n',encoding='utf-8')
    save_figure(fig,'Figure_11_persistence_and_mapping_conditions',out)

# Figure 15: all 378 year pairs on fixed and pairwise supports.
def make_figure_15(data,out):
    years=data['years'];W,V,F=data['water'],data['valid'],data['fixed_support'];n=len(years);mat=np.eye(n);rows=[]
    for i in range(n):
        for j in range(i+1,n):
            for mode,Q in [('Fixed',F),('Pairwise',V[i]&V[j])]:
                both=np.count_nonzero(Q&W[i]&W[j]);union=np.count_nonzero(Q&(W[i]|W[j]));jac=both/union if union else np.nan
                rows.append({'support':mode,'from':years[i],'to':years[j],'lag':years[j]-years[i],'jaccard':jac})
                if mode=='Fixed':mat[i,j]=mat[j,i]=jac
    pairs=pd.DataFrame(rows);assert len(pairs)==756
    lag=pairs.groupby(['support','lag']).jaccard.agg(n='count',median='median',q25=lambda x:x.quantile(.25),q75=lambda x:x.quantile(.75)).reset_index()
    test=lag[(lag.support=='Fixed')&lag.lag.isin([1,2,5,10,15,20,30])];np.testing.assert_allclose(test['median'],[.894,.874,.792,.691,.618,.582,.543],atol=.00051,rtol=0)
    pairs.to_csv(out/'Figure_15_pairwise_overlap.csv',index=False);lag.to_csv(out/'Figure_15_lag_overlap.csv',index=False)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(9.0,4.8),layout='constrained',gridspec_kw={'width_ratios':[1,1.15]});im=ax.imshow(mat,origin='lower',vmin=.45,vmax=1,cmap='viridis',interpolation='nearest')
    ticks=np.unique(np.r_[np.arange(0,n,5),n-1]);ax.set_xticks(ticks,years[ticks],rotation=45,ha='right');ax.set_yticks(ticks,years[ticks]);ax.set(xlabel='Observed year',ylabel='Observed year',title='(a) Fixed-support Jaccard similarity');cb=fig.colorbar(im,ax=ax,shrink=.85,pad=.025);cb.ax.set_title('J',fontsize=12*FONT_SCALE)
    for mode,col,style in [('Fixed','#16688e','-'),('Pairwise','#b86124','--')]:
        d=lag[lag.support==mode];x=d.lag.to_numpy();md=d['median'].to_numpy();bx.plot(x,md,style,c=col,label=mode,lw=2);bx.fill_between(x,d.q25.to_numpy(),d.q75.to_numpy(),color=col,alpha=.17);bx.scatter(x,md,c=col,s=np.maximum(12,d.n.to_numpy()*2),alpha=.85)
    bx.set(xlabel='Elapsed years',ylabel='Jaccard overlap',title='(b) Lag-conditioned overlap',ylim=(.4,1),xlim=(0,31));bx.legend(frameon=False);bx.grid(alpha=.2)
    save_figure(fig,'Figure_15_temporal_overlap',out)

# Figure 16: compensation and contiguous widths using the archived reference.
def mask_poly(mask,transform):
    return unary_union([shape(g) for g,v in shapes(mask.astype('uint8'),mask=mask,transform=transform) if v==1])

def line_segments(geom):
    if geom.geom_type=='LineString':return [geom] if not geom.is_empty else []
    if hasattr(geom,'geoms'):return [s for g in geom.geoms for s in line_segments(g)]
    return []

def get_widths(root,data):
    path=require(root,'04_Planform_Dynamics/Q1_V10_Reference_Centerline.gpkg');gdf=gpd.read_file(path);assert gdf.crs==data['crs'] and len(gdf)==1
    ref=gdf.geometry.iloc[0];assert ref.geom_type=='LineString' and abs(ref.length-4940.008943745152)<.05
    stations=np.arange(150,ref.length-149,150);rows=[]
    for yr,w,v in zip(data['years'],data['water'],data['valid']):
        wp=mask_poly(w,data['transform']);vp=mask_poly(v,data['transform'])
        for s in stations:
            pt=ref.interpolate(s);x,y=pt.x,pt.y;p=ref.interpolate(s-60);q=ref.interpolate(s+60);dx=q.x-p.x;dy=q.y-p.y;n=np.hypot(dx,dy);nx=-dy/n;ny=dx/n
            transect=LineString([(x-1000*nx,y-1000*ny),(x+1000*nx,y+1000*ny)]);candidates=[seg for seg in line_segments(wp.intersection(transect)) if seg.distance(pt)<1e-6];width=np.nan;status='reference station not within water'
            if len(candidates)==1:
                seg=candidates[0];a,b=sorted([transect.project(Point(seg.coords[0])),transect.project(Point(seg.coords[-1]))])
                if a>15 and b<1985:
                    outside=[transect.interpolate(a-15),transect.interpolate(b+15)]
                    if all(vp.covers(k) and not wp.covers(k) for k in outside):width=seg.length;status='valid'
                    else:status='margin lacks observed non-water'
                else:status='transect truncated'
            elif len(candidates)>1:status='ambiguous central segment'
            rows.append({'year':int(yr),'station_m':int(s),'tangent_half_length_m':60,'width_m':width,'status':status})
    return pd.DataFrame(rows),stations

def make_figure_16(root,data,out):
    W,F=data['water'],data['fixed_support'];ys=data['year_to_index'];pair=[(1995,2000),(2000,2005),(2005,2010),(2010,2015),(2015,2020),(2020,2025)]
    rr,cc=np.indices(F.shape);groups=(rr//17)*((F.shape[1]+16)//17)+cc//17;rows=[]
    for a,b in pair:
        w0,w1=W[ys[a]],W[ys[b]];g=F&~w0&w1;l=F&w0&~w1;ng=g.sum();nl=l.sum();t=ng+nl
        if not t:raise ValueError('Zero turnover, compensation undefined')
        cg=np.bincount(groups[g],minlength=groups.max()+1);cl=np.bincount(groups[l],minlength=groups.max()+1);within=2*np.minimum(cg,cl).sum()/t;total=1-abs(ng-nl)/t
        rows.append({'from':a,'to':b,'turnover_ha':t*data['pixel_area_ha'],'within':within,'between':total-within,'total':total,'uncompensated':1-total})
    c=pd.DataFrame(rows);np.testing.assert_allclose(100*c.total,[96.99,48.97,64.69,72.55,75.89,95.16],atol=.0051,rtol=0);np.testing.assert_allclose(100*c.within,[19.52,7.02,15.26,21.39,20.56,28.57],atol=.0051,rtol=0)
    widths,stations=get_widths(root,data);ww=widths.pivot(index='station_m',columns='year',values='width_m');paired=ww[[1995,2025]].dropna();complete=ww.dropna();assert len(ww)==31 and len(paired)==28 and len(complete)==8
    np.testing.assert_allclose([paired[1995].median(),paired[2025].median(),(paired[2025]-paired[1995]).median()],[601.0134900467,512.5503683048,-90.1520235070],atol=.01,rtol=0)
    widths.to_csv(out/'Figure_16_widths.csv',index=False);c.to_csv(out/'Figure_16_compensation.csv',index=False)
    fig,(ax,bx)=plt.subplots(2,1,figsize=(8.9,7.2),layout='constrained',gridspec_kw={'height_ratios':[1,1.18]});i=np.arange(6)
    ax.bar(i,100*c.within,color='#267b9d',label='Within 510 m cells');ax.bar(i,100*c.between,bottom=100*c.within,color='#e29d43',label='Between cells');ax.bar(i,100*c.uncompensated,bottom=100*c.total,color='#dedede',label='Uncompensated');ax.set_xticks(i,[f'{a}–{b}' for a,b in pair],rotation=15,ha='right');ax.set(ylabel='Turnover fraction (%)',ylim=(0,100),title='(a) Compensation on full-series support');ax.legend(loc='upper center',bbox_to_anchor=(.5,-.27),ncol=3,frameon=False)
    image=ww.reindex(columns=np.arange(1995,2026)).values;cm=mpl.colormaps['viridis'].copy();cm.set_bad('#e4e4e4');im=bx.imshow(image,aspect='auto',interpolation='nearest',extent=[1994.5,2025.5,stations[-1]/1000+.075,stations[0]/1000-.075],cmap=cm)
    bx.set(xlabel='Year',ylabel='Distance along reference (km)',title='(b) Contiguous wetted width at fixed main-channel transects');bx.set_xticks([1995,2000,2005,2010,2015,2020,2025]);fig.colorbar(im,ax=bx,label='Wetted width (m)',shrink=.90,pad=.02)
    save_figure(fig,'Figure_16_compensation_and_width',out)

# Figure S3: pooled historical ROC and PR, identical point-years.
def make_figure_S3(root,out):
    d=pd.read_csv(require(root,f'10_Comprehensive_Accuracy/{HISTORICAL_RUN}/probability_at_points_long.csv'));d=d[d.used.astype(str).str.lower().isin(['true','1'])].copy()
    models=['Ensemble','Uniform','CatBoost','LightGBM','HistGB','MNDWI','NDWI'];names=['SpatialStack','UniformEnsemble','CatBoost','LightGBM','HistGB','MNDWI','NDWI'];colors=['#172b40','#5695ba','#cf7045','#56a482','#8e77b4','#d0a737','#747474'];styles=['-','--','-','-','-.',':','--']
    ref=d[d.method=='Ensemble'].set_index('row_id').sort_index();assert len(ref)==7640 and ref.index.is_unique and int(ref.ref_water.sum())==3345
    fig,(ax,bx)=plt.subplots(1,2,figsize=(9.0,4.7),layout='constrained');rows=[]
    for m,name,col,style in zip(models,names,colors,styles):
        q=d[d.method==m].set_index('row_id').sort_index();assert q.index.equals(ref.index) and q.ref_water.equals(ref.ref_water)
        y=q.ref_water.to_numpy();p=q.probability.to_numpy();assert np.isfinite(p).all();fpr,tpr,_=roc_curve(y,p);pre,rec,_=precision_recall_curve(y,p);auc=roc_auc_score(y,p);ap=average_precision_score(y,p)
        ax.plot(fpr,tpr,color=col,ls=style,lw=1.7,label=f'{name} ({auc:.3f})');bx.plot(rec,pre,color=col,ls=style,lw=1.7,label=f'{name} ({ap:.3f})');rows.append({'Method':name,'n':len(q),'Pooled_ROC_AUC':auc,'Pooled_AP':ap})
    ax.plot([0,1],[0,1],ls=':',c='.65',lw=1);bx.axhline(ref.ref_water.mean(),ls=':',c='.65',lw=1)
    ax.set(xlabel='False positive rate',ylabel='True positive rate',title='(a) Pooled ROC curves',xlim=(0,1),ylim=(0,1.03));bx.set(xlabel='Recall',ylabel='Precision',title='(b) Pooled precision–recall curves',xlim=(0,1),ylim=(0,1.03));ax.legend(loc='lower right',fontsize=10*FONT_SCALE,frameon=True);bx.legend(loc='lower left',fontsize=10*FONT_SCALE,frameon=True)
    for a in (ax,bx):a.grid(alpha=.16)
    pd.DataFrame(rows).to_csv(out/'Figure_S3_pooled_metrics.csv',index=False);save_figure(fig,'Figure_S3_pooled_ROC_PR',out,DPI_LINE_ART)

# Figure S4: exact archived deployment-model TreeSHAP sample.
def make_figure_S4(root,out):
    import joblib, shap
    # Load ONLY this trusted user-owned archived model, never an unknown joblib file.
    bundle=joblib.load(require(root,'01_ML/HanRiver_Q1_V10_Final_Ensemble.joblib'));assert bundle['method_signature']=='b252ad27a169e7d0137adf4322695b385b1035ecfb431fb3ac98eb837c7ca242'
    features=bundle['features'];assert features==['Blue','Green','Red','NIR','SWIR1','SWIR2','Elevation','Slope']
    # The archived AOA nearest-neighbor fit retains the standardized training matrix.
    X=bundle['aoa_scaler'].inverse_transform(bundle['aoa_nn']._fit_X);assert X.shape==(1874,8) and np.isfinite(X).all()
    idx=np.random.RandomState(42).choice(len(X),800,replace=False);xx=pd.DataFrame(X[idx],columns=features)
    ref=pd.read_csv(require(root,'01_ML/Q1_V10_SHAP_By_Model.csv'));rows=[];explanations=[]
    for name in ['CatBoost','HistGB','LightGBM']:
        v=shap.TreeExplainer(bundle['models'][name]).shap_values(xx)
        if isinstance(v,list):v=v[1]
        v=np.asarray(v)
        if v.ndim==3:v=v[:,:,1]
        assert v.shape==xx.shape and np.isfinite(v).all()
        imp=np.abs(v).mean(axis=0);imp/=imp.sum();expected=ref[ref.Model==name].set_index('Feature').loc[features,'Normalized_MeanAbsSHAP'].to_numpy()
        np.testing.assert_allclose(imp,expected,atol=1e-6,rtol=0,err_msg=f'{name}: archived SHAP values do not match. Check model or library versions.')
        for f,a,b in zip(features,imp,expected):rows.append({'Model':name,'Feature':f,'Recomputed':a,'Archived':b,'Abs_difference':abs(a-b)})
        explanations.append((name,shap.Explanation(values=v,data=xx.to_numpy(),feature_names=features)));pd.DataFrame(v,columns=features).assign(Sample_Index=idx).to_csv(out/f'Figure_S4_signed_SHAP_{name}.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'Figure_S4_SHAP_audit.csv',index=False)
    fig,axes=plt.subplots(3,1,figsize=(8.7,10.9),layout='constrained')
    for i,(ax,(name,exp)) in enumerate(zip(axes,explanations)):
        np.random.seed(42);shap.plots.beeswarm(exp,ax=ax,show=False,plot_size=None,max_display=8,s=12,alpha=.85,color_bar=True,color_bar_label='Feature value')
        ax.set_title(f'({chr(97+i)}) {name}',fontsize=15*FONT_SCALE);ax.set_xlabel('SHAP value (contribution to model output)',fontsize=13*FONT_SCALE);ax.tick_params(labelsize=12*FONT_SCALE)
    for ax in fig.axes:ax.tick_params(labelsize=12*FONT_SCALE);ax.xaxis.label.set_size(13*FONT_SCALE);ax.yaxis.label.set_size(13*FONT_SCALE)
    save_figure(fig,'Figure_S4_signed_SHAP',out)

# Figure S5: archived K4/K8 and connectivity/size audit.
def make_figure_S5(root,data,out):
    d=pd.read_csv(require(root,'07_Tables/Q1_V10_SONGHAN_Connectivity_Audit.csv')).sort_values('Year');k=pd.read_csv(require(root,'06_Supplementary/Q1_V10_Connectivity_4_vs_8_Sensitivity.csv'))
    q=k.pivot(index='Year',columns='Connectivity',values='Water_Area_ha').sort_index();assert np.array_equal(q.index.values,data['years']) and np.array_equal(d.Year.values,data['years']);np.testing.assert_allclose(d.Raw_Area_ha,d.Connected_Area_ha+d.Excluded_Detached_Area_ha,atol=.001)
    np.testing.assert_allclose(d.Connected_Area_ha,[area_ha(w,data['pixel_area_ha']) for w in data['water']],atol=.001);np.testing.assert_allclose(q[4],d.Connected_Area_ha,atol=.001);assert (q[8]>=q[4]-1e-9).all()
    fig,(ax,bx)=plt.subplots(2,1,figsize=(8.7,6.6),sharex=True,layout='constrained');years=d.Year.to_numpy();ax.plot(years,d.Connected_Area_ha,'o-',ms=4,c='#267b9d',label='Retained river-connected water');ax.plot(years,d.Excluded_Detached_Area_ha,'s-',ms=4,c='#c46d32',label='Excluded candidate water');ax.set(ylabel='Water area (ha)',title='(a) River-seed connectivity and size audit');ax.legend(frameon=False,ncol=2,loc='upper right')
    bx.plot(q.index,q[4],'o-',ms=4,c='#267b9d',label='K4 connectivity');bx.plot(q.index,q[8],'s--',ms=4,c='#c46d32',label='K8 connectivity');bx.set(xlabel='Year',ylabel='Retained water area (ha)',title='(b) Four- versus eight-neighbor adjacency');bx.legend(frameon=False,loc='upper right');bx.set_xticks([1995,2000,2005,2010,2015,2020,2025])
    for a in (ax,bx):a.grid(alpha=.2);a.set_axisbelow(True)
    save_figure(fig,'Figure_S5_connectivity_audit',out,DPI_LINE_ART)

# Additional manuscript figures: 4, 5, 6, 7, 8, 12, 13, S1, S2, S6.
# All inputs are archived V10 data, not values digitized from the manuscript figures.
BASE_MODELS=['LightGBM','CatBoost','HistGB']
HIST_METHODS=['Ensemble','Uniform','CatBoost','LightGBM','HistGB','MNDWI','NDWI']
HIST_NAMES=['SpatialStack','UniformEnsemble','CatBoost','LightGBM','HistGB','MNDWI','NDWI']
MODEL_COLORS=['#D3AD62','#5DAE9F','#C493B4','#555555']


def historical_data(root):
    # Use identical observations across methods (not per-method independent subsets).
    d=pd.read_csv(require(root,f'10_Comprehensive_Accuracy/{HISTORICAL_RUN}/probability_at_points_long.csv'))
    d=d[d.used.astype(str).str.lower().isin(['true','1'])].copy()
    ref=d[d.method=='Ensemble'].set_index('row_id').sort_index()
    assert len(ref)==7640 and ref.index.is_unique and int(ref.ref_water.sum())==3345
    rows=[]
    for method,name in zip(HIST_METHODS,HIST_NAMES):
        q=d[d.method==method].set_index('row_id').sort_index()
        assert q.index.equals(ref.index) and q.ref_water.equals(ref.ref_water) and q.year.equals(ref.year)
        for year,a in q.groupby('year'):
            y=a.ref_water.to_numpy();p=a.probability.to_numpy()
            assert np.isin(y,[0,1]).all() and len(np.unique(y))==2 and np.isfinite(p).all() and ((0<=p)&(p<=1)).all()
            rows.append(dict(Year=int(year),Method=name,N=len(a),ROC_AUC=roc_auc_score(y,p),AP=average_precision_score(y,p),Brier=brier_score_loss(y,p)))
    df=pd.DataFrame(rows);assert len(df)==112 and df.Year.nunique()==16
    a=df.groupby('Method')[['ROC_AUC','AP','Brier']].mean().loc[HIST_NAMES]
    np.testing.assert_allclose(a.values,[[.96542,.95422,.07550],[.96543,.95427,.07540],[.96477,.95237,.07545],[.96292,.94128,.07312],[.96447,.95145,.08211],[.95145,.94709,.09708],[.88222,.88625,.13787]],atol=5.1e-6,rtol=0)
    return df


def annual_state(root):
    d=pd.read_csv(require(root,'04_Planform_Dynamics/Q1_V10_Annual_Planform_State.csv')).sort_values('Year')
    assert list(d.Year)==sorted(set(range(1995,2026))-{2002,2003,2012})
    return d


def violin_box(ax,groups,positions,colors,width=.7,points=True):
    rng=np.random.default_rng(42)
    for x,y,color in zip(positions,groups,colors):
        y=np.asarray(y,dtype=float);y=y[np.isfinite(y)]
        if not len(y):raise ValueError('Empty violin group')
        if len(y)>1 and np.ptp(y)>0:
            v=ax.violinplot(y,positions=[x],widths=width,showmeans=False,showmedians=False,showextrema=False)
            for body in v['bodies']:body.set_facecolor(color);body.set_edgecolor(color);body.set_alpha(.55)
        ax.boxplot([y],positions=[x],widths=width*.29,patch_artist=True,showfliers=False,manage_ticks=False,boxprops={'facecolor':'white','edgecolor':'#555555'},medianprops={'color':'#222222','linewidth':1.4},whiskerprops={'color':'#555555'},capprops={'color':'#555555'})
        if points:ax.scatter(x+rng.uniform(-width*.11,width*.11,len(y)),y,s=10,color='#333333',alpha=.55,zorder=4)


def make_figure_4(root,out):
    d=pd.read_csv(require(root,'01_ML/Q1_V10_Method_Comparison_Outer_Folds.csv'))
    base=pd.read_csv(require(root,'01_ML/Q1_V10_Nested_Buffered_Fold_Metrics.csv'))
    names=BASE_MODELS+['SpatialStack'];d=pd.concat([base[base.Model.isin(BASE_MODELS)],d[d.Model=='SpatialStack']],ignore_index=True)
    assert set(d.Model)==set(names) and (d.groupby('Model').size()==9).all()
    np.testing.assert_allclose(d.loc[d.Model=='SpatialStack',['ROC_AUC','Average_Precision','F1','MCC']].mean(),[.98797,.98952,.96745,.92407],atol=5.1e-6,rtol=0)
    metrics=[('ROC_AUC','ROC-AUC'),('Average_Precision','Average precision'),('Brier','Brier score'),('ECE','Expected calibration error'),('F1','F1 score'),('MCC','MCC')]
    fig,axs=plt.subplots(2,3,figsize=(10.5,7.6),layout='constrained')
    for i,(ax,(key,label)) in enumerate(zip(axs.ravel(),metrics)):
        violin_box(ax,[d.loc[d.Model==m,key] for m in names],np.arange(4),MODEL_COLORS)
        ax.set_xticks(np.arange(4),names,rotation=35,ha='right');ax.set_ylabel(label);ax.set_title(f'({chr(97+i)}) {label}');ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(5))
    d.to_csv(out/'Figure_04_outer_fold_metrics.csv',index=False)
    save_figure(fig,'Figure_04_spatial_fold_performance',out,DPI_LINE_ART)


def make_figure_5(root,out):
    d=pd.read_csv(require(root,f'10_Comprehensive_Accuracy/{HISTORICAL_RUN}/accuracy_final_and_threshold_by_year.csv'))
    d=d[(d.scope=='final_raster')&(d.status=='computed')].sort_values('year').copy()
    assert len(d)==16 and int(d.n_evaluated.sum())==7640
    a=d[['TN','FP','FN','TP']].sum().to_numpy(dtype=int);np.testing.assert_array_equal(a,[3879,416,191,3154])
    np.testing.assert_array_equal(d.n_evaluated,d.TN+d.FP+d.FN+d.TP)
    mat=a.reshape(2,2);yr=d.year.to_numpy();full=d.set_index('year').reindex(range(2009,2026));
    fig=plt.figure(figsize=(9.5,8.1),layout='constrained');gs=fig.add_gridspec(2,2,height_ratios=[1.05,1]);ax=fig.add_subplot(gs[0,:]);bx=fig.add_subplot(gs[1,0]);cx=fig.add_subplot(gs[1,1]);
    for col,label,c,m in [('OA_pct','OA','#266b96','o'),('PA_water_recall_pct','Water PA','#4c9c87','s'),('UA_water_precision_pct','Water UA','#b47a41','^'),('F1_water_pct','Water F1','#7668a5','D')]:ax.plot(full.index,full[col],marker=m,ms=5,color=c,label=label)
    ax.axvspan(2011.5,2012.5,color='#E5E5E5');ax.text(2012,67,'No reference',rotation=90,ha='center',va='bottom',fontsize=10*FONT_SCALE)
    ax.set(title='(a) Annual final-map agreement',ylabel='Agreement (%)',ylim=(65,101),xticks=range(2009,2026));ax.tick_params(axis='x',rotation=45);ax.legend(loc='lower center',ncol=4,frameon=False);ax.grid(axis='y',alpha=.2)
    bx.imshow(mat,cmap='Blues',vmin=0,vmax=mat.max());
    for (i,j),v in np.ndenumerate(mat):bx.text(j,i,f'{v:,}',ha='center',va='center',weight='bold',fontsize=18*FONT_SCALE,color='white' if v>mat.max()*.55 else '#14344c')
    bx.set(xticks=[0,1],yticks=[0,1],xticklabels=['Non-water','Water'],yticklabels=['Non-water','Water'],xlabel='Mapped class',ylabel='Reference class',title='(b) Pooled confusion counts')
    cx.bar(yr,d.n_reference_land,color='#97B9CC',label='Non-water');cx.bar(yr,d.n_reference_water,bottom=d.n_reference_land,color='#286D93',label='Water');cx.set(xlabel='Year',ylabel='Valid observations',title='(c) Reference sample size',xticks=[2009,2012,2015,2018,2021,2025]);cx.tick_params(axis='x',rotation=30);cx.legend(frameon=False,loc='upper right');cx.grid(axis='y',alpha=.15);cx.set_axisbelow(True)
    d.to_csv(out/'Figure_05_historical_agreement.csv',index=False);save_figure(fig,'Figure_05_historical_map_agreement',out,DPI_LINE_ART)


def make_figure_6(root,out):
    df=historical_data(root);d=df.groupby('Method')[['ROC_AUC','AP','Brier']].mean().loc[HIST_NAMES]
    fig,axes=plt.subplots(1,3,figsize=(10.5,5.0),sharey=True,layout='constrained');y=np.arange(7)
    colors=['#163E5C','#397AA2','#CB7950','#4A9C87','#8871A9','#C2A14B','#888888']
    for i,(ax,col,label) in enumerate(zip(axes,['ROC_AUC','AP','Brier'],['ROC-AUC','Average precision','Brier score'])):
        vals=d[col].to_numpy();ax.scatter(vals,y,c=colors,s=42,zorder=3)
        span=max(vals)-min(vals);lo=min(vals)-span*.1;hi=max(vals)+span*.43
        ax.set_xlim(lo,hi);ax.set_yticks(y,HIST_NAMES);ax.set_xlabel('Mean across 16 years');ax.set_title(f'({chr(97+i)}) {label}')
        for v,yy in zip(vals,y):ax.annotate(f'{v:.5f}',(v,yy),xytext=(5,0),textcoords='offset points',va='center',fontsize=11*FONT_SCALE)
        ax.grid(alpha=.2);ax.set_axisbelow(True);ax.xaxis.set_major_locator(MaxNLocator(4))
    axes[0].invert_yaxis();df.to_csv(out/'Figure_06_historical_probability_by_year.csv',index=False);d.to_csv(out/'Figure_06_equal_year_means.csv');save_figure(fig,'Figure_06_historical_probability_scores',out,DPI_LINE_ART)


def make_figure_7(root,out):
    d=pd.read_csv(require(root,'01_ML/Q1_V10_SHAP_By_Model.csv'));e=pd.read_csv(require(root,'01_ML/Q1_V10_SHAP_Ensemble_Importance.csv')).sort_values('Normalized_MeanAbsSHAP',ascending=False)
    features=['Blue','Elevation','Green','NIR','Red','SWIR1','SWIR2','Slope'];m=d.pivot(index='Model',columns='Feature',values='Normalized_MeanAbsSHAP').loc[BASE_MODELS,features]
    np.testing.assert_allclose(m.sum(axis=1),1,atol=1e-8);w=d.groupby('Feature').Weighted_Proxy.sum();np.testing.assert_allclose(e.Normalized_MeanAbsSHAP,e.Feature.map(w),atol=1e-8)
    a=annual_state(root);fig,axs=plt.subplots(2,2,figsize=(10.0,8.2),layout='constrained');ax,bx,cx,dx=axs.ravel()
    im=ax.imshow(m.values,cmap='viridis',aspect='auto',vmin=0,vmax=.5);ax.set(xticks=np.arange(8),xticklabels=features,yticks=np.arange(3),yticklabels=BASE_MODELS,title='(a) Model-specific importance');ax.tick_params(axis='x',rotation=40);fig.colorbar(im,ax=ax,label='Normalized mean |SHAP|',shrink=.86)
    bx.barh(np.arange(8),e.Normalized_MeanAbsSHAP,color='#416C83');bx.set(yticks=np.arange(8),yticklabels=e.Feature,xlabel='Weighted normalized mean |SHAP|',title='(b) Deployment-weighted proxy');bx.invert_yaxis();bx.grid(axis='x',alpha=.15);bx.set_axisbelow(True)
    cx.plot(a.Year,a.AOA_Coverage,'o-',color='#356F90',ms=4);cx.set(xlabel='Year',ylabel='AOA coverage',title='(c) Retained water within predictor support',ylim=(0,1.04),xticks=[1995,2000,2005,2010,2015,2020,2025]);cx.tick_params(axis='x',rotation=30);cx.grid(alpha=.18)
    periods=[(1995,1998),(1999,2012),(2013,2021),(2022,2025)];groups=[a.loc[a.Year.between(lo,hi),'Mean_Model_SD'] for lo,hi in periods];violin_box(dx,groups,np.arange(4),['#799DB9']*4)
    dx.set(xticks=np.arange(4),xticklabels=[f'{lo}–{hi}' for lo,hi in periods],ylabel='Mean inter-model SD',title='(d) Annual mean probability SD');dx.tick_params(axis='x',rotation=35);dx.grid(axis='y',alpha=.15);dx.yaxis.set_major_locator(MaxNLocator(5))
    save_figure(fig,'Figure_07_SHAP_and_predictor_support',out,DPI_COMBINATION)


def make_figure_8(root,out):
    from scipy.stats import theilslopes
    a=annual_state(root);trend=pd.read_csv(require(root,'04_Planform_Dynamics/Q1_V10_Global_MK_Sen_Trends.csv')).set_index('Variable')
    fields=[('Water_Area_ha','Water area (ha)'),('Water_Perimeter_km','Water perimeter (km)'),('N_Polygon_Components','Polygon count'),('Sinuosity','Sinuosity')];fig,axs=plt.subplots(2,2,figsize=(9.3,7.3),layout='constrained');rows=[]
    for i,(ax,(key,label)) in enumerate(zip(axs.ravel(),fields)):
        z=a[['Year',key]].dropna();x=z.Year.to_numpy();v=z[key].to_numpy();sl=float(theilslopes(v,x).slope);np.testing.assert_allclose(sl,float(trend.loc[key,'sen_slope']),atol=1e-10,rtol=1e-7)
        inter=np.median(v-sl*x);ax.plot(x,v,'o-',color='#303030',ms=4);ax.plot(x,inter+sl*x,'--',color='#5D8EB4',label=f'Sen slope = {sl:.3g}');ax.set(title=f'({chr(97+i)}) {label}',ylabel=label,xlabel='Year',xticks=[1995,2000,2005,2010,2015,2020,2025]);ax.tick_params(axis='x',rotation=30);ax.legend(frameon=False,loc='best');ax.grid(alpha=.17);rows.append({'Variable':key,'Sen_slope':sl,'n':len(z)})
    pd.DataFrame(rows).to_csv(out/'Figure_08_Sen_slopes.csv',index=False);save_figure(fig,'Figure_08_annual_wetted_geometry',out,DPI_LINE_ART)


def make_figure_12(root,out):
    d=pd.read_csv(require(root,'07_Tables/Q1_V10_Observed_Interval_GainLossTurnover.csv')).sort_values('To_Year');p=pd.read_csv(require(root,'07_Tables/Q1_V10_Annual_Only_Change_Patches.csv'));p=p[(p.Interval_Years==1)&(p.Area_ha>=.36-1e-10)].copy()
    assert len(d)==27 and (d.Interval_Years>1).sum()==2 and len(p)==1266 and (p.Change_Type=='Water_Gain').sum()==584
    y=d.To_Year;g=d.Gain_ha/d.Interval_Years;l=d.Loss_ha/d.Interval_Years;n=(d.Gain_ha-d.Loss_ha)/d.Interval_Years;t=(d.Gain_ha+d.Loss_ha)/d.Interval_Years
    fig=plt.figure(figsize=(10,10.0),layout='constrained');gs=fig.add_gridspec(3,2);ax=fig.add_subplot(gs[0,:]);bx=fig.add_subplot(gs[1,:]);cx=fig.add_subplot(gs[2,0]);dx=fig.add_subplot(gs[2,1]);
    ax.bar(y,g,.68,color='#7298BD',label='Endpoint gain / interval years');ax.bar(y,-l,.68,color='#D99C79',label='Endpoint loss / interval years');ax.axhline(0,c='.5',lw=.8);ax.set(title='(a) Annualized gain and loss',ylabel='Endpoint rate (ha/yr)');ax.set_ylim(-float(l.max())*1.12,float(g.max())*1.40);ax.legend(frameon=False,ncol=2,loc='upper center');ax.grid(axis='y',alpha=.15)
    bx.plot(y,t,'o-',ms=4,c='#497DA5',label='Endpoint turnover rate');bx.plot(y,n,'o--',ms=4,c='#B66F42',label='Endpoint net rate');gap=d.Interval_Years>1;bx.scatter(y[gap],t[gap],s=72,facecolors='none',edgecolors='#B66F42',linewidth=1.6,zorder=5,label='Interval spans missing years');bx.axhline(0,c='.5',lw=.8);bx.set(title='(b) Annualized turnover and net change',xlabel='Actual end year of observed interval',ylabel='Endpoint rate (ha/yr)');bx.set_ylim(float(n.min())*1.12,float(t.max())*1.42);bx.legend(frameon=False,ncol=2,loc='upper center');bx.grid(alpha=.15)
    for a in (ax,bx):a.set_xlim(1995,2026);a.set_xticks([1995,2000,2005,2010,2015,2020,2025])
    periods=[(1995,2004),(2005,2014),(2015,2025)];rows=[]
    for i,(a,typ,title) in enumerate([(cx,'Water_Gain','Water gain'),(dx,'Water_Loss','Water loss')]):
        groups=[]
        for lo,hi in periods:
            v=p.loc[(p.Change_Type==typ)&p.To_Year.between(lo,hi),'Area_ha'].to_numpy();groups.append(np.log10(v));rows.append({'Period':f'{lo}–{hi}','Type':typ,'N':len(v),'Median_ha':np.median(v),'Max_ha':max(v)})
        violin_box(a,groups,np.arange(3),['#9AB1C5']*3,width=.75);a.set(title=f'({chr(99+i)}) {title}',xticks=np.arange(3),xticklabels=[f'{lo}–{hi}' for lo,hi in periods],ylabel='log10 patch area (ha)');a.tick_params(axis='x',rotation=25);a.grid(axis='y',alpha=.15)
    summary=pd.DataFrame(rows);np.testing.assert_array_equal(summary.N,[241,190,153,213,285,184]);np.testing.assert_allclose(summary.Max_ha,[45.18,60.21,15.39,82.71,54.36,16.11],atol=.001);summary.to_csv(out/'Figure_12_patch_summary.csv',index=False)
    save_figure(fig,'Figure_12_successive_exchange_and_patches',out,DPI_COMBINATION)


def priority_panels(root,data,fig,axes,a,b,offset=0):
    from matplotlib.lines import Line2D
    from shapely.affinity import scale
    p=require(root,f'09_V10_Method_and_Practice/Maps/V10_D_Grid_Changes_{a}_{b}.gpkg');g=gpd.read_file(p);assert g.crs.to_epsg()==32648 and g.Zone_ID.is_unique and (g.Actual_Cell_Size_m==510).all()
    expected={(1995,2025):(565.83,84.87),(2000,2005):(368.37,92.43),(2020,2025):(21.69,47.61)}[(a,b)]
    np.testing.assert_allclose(g[['Consistent_Loss_ha','Unstable_Central_Change_ha']].sum(),expected,atol=.001,rtol=0)
    i,j=data['year_to_index'][a],data['year_to_index'][b];W=data['water'];V=data['valid'];shared=V[i]&V[j]
    np.testing.assert_allclose([g.Gain_ha.sum(),g.Loss_ha.sum()],[area_ha(shared&~W[i]&W[j],data['pixel_area_ha']),area_ha(shared&W[i]&~W[j],data['pixel_area_ha'])],atol=.001)
    # The archive's actual cell geometries (not reconstructed grid IDs).
    g=g.copy();g.geometry=g.geometry.map(lambda z:scale(z,xfact=.001,yfact=.001,origin=(0,0)))
    p0=polygon_series(W[i],data);p1=polygon_series(W[j],data);summaries=[]
    for k,(ax,col,cmap,title) in enumerate(zip(axes,['Consistent_Loss_ha','Unstable_Central_Change_ha'],['YlOrRd','Purples'],['Consistent mapped loss','Configuration-sensitive change'])):
        p1.plot(ax=ax,color='#C9E5EE',aspect=None,zorder=1);z=g[g[col]>0].copy();vmax=float(z[col].max());norm=mpl.colors.Normalize(0,vmax)
        z.plot(ax=ax,column=col,cmap=cmap,norm=norm,edgecolor='none',alpha=.82,aspect=None,zorder=2)
        p0.boundary.plot(ax=ax,color='#888888',ls='--',linewidth=.65,aspect=None,zorder=3);p1.boundary.plot(ax=ax,color='#23648B',linewidth=.7,aspect=None,zorder=4)
        # Match archive's published top-20 rankings explicitly; check sums, and use exact IDs.
        kind='Consistent_Loss' if k==0 else 'Verify_Unstable'
        ranking=pd.read_csv(require(root,f'09_V10_Method_and_Practice/V10_D_Grid_{kind}_Top20_{a}_{b}.csv'))
        ids=ranking.Zone_ID.astype(int).tolist();top=z[z.Zone_ID.isin(ids)].copy();assert len(top)==len(ids)==20
        top.boundary.plot(ax=ax,color='#555555',linewidth=.65,aspect=None,zorder=5)
        for zid in ids[:3]:
            row=top[top.Zone_ID==zid].iloc[0];pt=row.geometry.representative_point();ax.annotate(str(zid),(pt.x,pt.y),xytext=(4,4),textcoords='offset points',fontsize=10*FONT_SCALE,color='#222222',zorder=6)
        cb=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cmap),ax=ax,shrink=.72,pad=.02,label='Area per grid cell (ha)');cb.locator=MaxNLocator(5);cb.update_ticks()
        ax.set_title(f'({chr(97+offset+k)}) {a}–{b}: {title}',fontsize=13*FONT_SCALE);decorate_map(ax,data)
        summaries.append({'From_Year':a,'To_Year':b,'Metric':col,'Total_ha':float(z[col].sum()),'Top20_ha':float(top[col].sum()),'Top20_share_pct':float(100*top[col].sum()/z[col].sum())})
    handles=[Patch(facecolor='#C9E5EE',label=f'{b} water extent'),Line2D([0],[0],c='#888888',ls='--',label=f'{a} water edge'),Line2D([0],[0],c='#23648B',label=f'{b} water edge'),Patch(facecolor='none',edgecolor='#555555',label='Top 20 priority cells')]
    # A row-level legend below the maps avoids obscuring small water patches.
    return handles,summaries


def make_figure_13(root,data,out):
    fig,axs=plt.subplots(1,2,figsize=(10.2,7.1),layout='constrained');handles,rows=priority_panels(root,data,fig,axs,1995,2025)
    fig.legend(handles=handles,loc='outside lower center',ncol=2,frameon=False);np.testing.assert_allclose([r['Top20_ha'] for r in rows],[287.10,35.82],atol=.001);pd.DataFrame(rows).to_csv(out/'Figure_13_grid_priority_audit.csv',index=False);save_figure(fig,'Figure_13_spatial_verification_priorities',out,DPI_COMBINATION)


def make_figure_S6(root,data,out):
    from matplotlib.lines import Line2D
    fig,axs=plt.subplots(2,2,figsize=(10.6,12.5),layout='constrained');rows=[]
    for i,(a,b) in enumerate([(2000,2005),(2020,2025)]):
        _,rr=priority_panels(root,data,fig,axs[i],a,b,offset=2*i);rows+=rr
    fig.legend(handles=[Patch(facecolor='#C9E5EE',label='Later endpoint water extent'),Line2D([0],[0],c='#888888',ls='--',label='Earlier endpoint water edge'),Line2D([0],[0],c='#23648B',label='Later endpoint water edge'),Patch(facecolor='none',edgecolor='#555555',label='Top 20 priority cells')],loc='outside lower center',ncol=2,frameon=False)
    pd.DataFrame(rows).to_csv(out/'Figure_S6_grid_priority_audit.csv',index=False);save_figure(fig,'Figure_S6_five_year_verification_priorities',out,DPI_COMBINATION)


def make_figure_S1(root,out):
    import joblib
    from scipy.spatial import cKDTree
    from scipy.spatial.distance import pdist
    from scipy.optimize import nnls
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.linear_model import LinearRegression
    s=pd.read_csv(require(root,'01_ML/Q1_V10_SpatialCV_Samples.csv')).sort_values('Sample_Index');o=pd.read_csv(require(root,'01_ML/Q1_V10_Outer_Ensemble_UniqueSample_OOF.csv')).sort_values('Sample_Index');assert np.array_equal(s.Sample_Index,o.Sample_Index) and np.array_equal(s.reference_class,o.y_true) and len(s)==1874
    xy=s[['x_m','y_m']].to_numpy();y=o.y_true.to_numpy();res=y-o.Ensemble_Prob.to_numpy();bundle=joblib.load(require(root,'01_ML/HanRiver_Q1_V10_Final_Ensemble.joblib'));assert bundle['method_signature']=='b252ad27a169e7d0137adf4322695b385b1035ecfb431fb3ac98eb837c7ca242'
    X=bundle['aoa_scaler'].inverse_transform(bundle['aoa_nn']._fit_X);assert X.shape==(1874,8) and bundle['features'][0]=='Blue'
    # Second-degree spatial trend; reconstructed exactly against archived RMSE/R2.
    design=PolynomialFeatures(2).fit_transform((xy-xy.mean(0))/1000);blue=X[:,0]-LinearRegression().fit(design,X[:,0]).predict(design)
    dist=pdist(xy);edges=np.linspace(0,dist.max(),21);bins=np.digitize(dist,edges)-1;counts=np.bincount(bins,minlength=21)[:20];h=edges[1:];assert counts.sum()==1755000
    def empirical(v):return np.bincount(bins,.5*pdist(v[:,None],metric='sqeuclidean'),minlength=21)[:20]/counts
    def sph(x,R,S,N):z=np.minimum(np.asarray(x)/R,1);return N+(S-N)*(1.5*z-.5*z**3)
    diag=pd.read_csv(require(root,'01_ML/Q1_V10_Spatial_Range_Diagnostics.csv')).set_index('Diagnostic')
    fig,axs=plt.subplots(3,2,figsize=(10.3,11.7),layout='constrained');ax,bx,cx,dx,ex,fx=axs.ravel();rows=[];xx=np.linspace(0,h.max(),600)
    for i,(a,v,key,label) in enumerate([(ax,y,'Binary_response_indicator','Binary response'),(bx,blue,'Detrended_Blue','Detrended Blue')]):
        emp=empirical(v);r=diag.loc[key];R,S,N=float(r.Effective_Range_m),float(r.Sill),float(r.Nugget);pred=sph(h,R,S,N);rmse=np.sqrt(np.mean((emp-pred)**2));r2=1-np.sum((emp-pred)**2)/np.sum((emp-emp.mean())**2);np.testing.assert_allclose([rmse,r2],[r.RMSE,r.Empirical_Fit_R2],atol=2e-9,rtol=1e-7)
        a.scatter(h,emp,s=22,color='#40678B',label='Empirical');a.plot(xx,sph(xx,R,S,N),color='#C98C65',label='Spherical fit');a.axvline(R,color='.55',ls='--',lw=1);a.set(title=f'({chr(97+i)}) {label}',xlabel='Lag distance (m)',ylabel='Semivariance');a.xaxis.set_major_locator(MaxNLocator(5));a.grid(alpha=.14)
        a.text(.97,.05,f'Range = {R/1000:.3f} km\nSill = {S:.6g}\nNugget = {N:.3g}\nRMSE = {rmse:.4g}\n$R^2$ = {r2:.3f}\nLag bins = 20',transform=a.transAxes,ha='right',va='bottom',fontsize=10.5*FONT_SCALE,bbox=dict(facecolor='white',alpha=.9,edgecolor='.8',boxstyle='round,pad=.3'))
        rows.extend({'Diagnostic':key,'Lag_upper_m':hh,'Pairs':int(n),'Empirical_semivariance':ee,'Fitted_semivariance':pp} for hh,n,ee,pp in zip(h,counts,emp,pred))
    # Row-standardized 8-nearest-neighbor residual weights and archived RNG.
    idx=cKDTree(xy).query(xy,k=9)[1][:,1:];z=res-res.mean();moran=lambda zz:float(np.sum(zz*zz[idx].mean(axis=1))/np.sum(zz**2));obs=moran(z);rng=np.random.default_rng(42);perm=np.array([moran(rng.permutation(z)) for _ in range(999)]);null=-1/(len(z)-1);pval=(1+np.count_nonzero(np.abs(perm-null)>=abs(obs-null)))/(len(perm)+1)
    m=pd.read_csv(require(root,'07_Tables/Q1_V10_Table_OOF_Residual_MoransI.csv')).iloc[0];np.testing.assert_allclose([obs,perm.mean(),perm.std(ddof=1),pval],[m.Moran_I,m.Permutation_Mean,m.Permutation_SD,m.p_perm],atol=1e-12)
    cx.hist(perm,bins=30,color='#6B91B4',edgecolor='white',linewidth=.35);cx.axvline(obs,color='#2B5373',ls='--',label=f'Observed I = {obs:.3f}');cx.axvline(null,color='.55',ls=':',label='Null expectation');cx.set(title='(c) OOF residual spatial autocorrelation',xlabel="Moran's I under permutation",ylabel='Frequency');cx.legend(frameon=False,fontsize=10*FONT_SCALE);pd.DataFrame({'Moran_I_permutation':perm}).to_csv(out/'Figure_S1_Moran_permutations.csv',index=False)
    # Residual range is archived. Recover sill/nugget by nonnegative least squares at that range,
    # rather than silently choosing another local optimum; audit exact empirical points.
    rr=pd.read_csv(require(root,'07_Tables/Q1_V10_Table_OOF_Residual_Variogram.csv')).iloc[0];R=float(rr.Residual_Variogram_Range_m);emp=empirical(res);q=np.minimum(h/R,1);part=1.5*q-.5*q**3;coef,_=nnls(np.column_stack([part,np.ones(len(h))]),emp);S=float(coef.sum());N=float(coef[1]);pred=sph(h,R,S,N)
    dx.scatter(h,emp,s=22,c='#40678B',label='Empirical');dx.plot(xx,sph(xx,R,S,N),color='#C98C65',label='Spherical fit');dx.axvline(float(rr.Selected_CV_Buffer_m),color='.5',ls='--',label='Outer buffer');dx.set(title='(d) OOF residual variogram',xlabel='Lag distance (m)',ylabel='Residual semivariance');dx.legend(frameon=False,fontsize=10*FONT_SCALE);dx.xaxis.set_major_locator(MaxNLocator(5));dx.grid(alpha=.14)
    rows.extend({'Diagnostic':'OOF_residual','Lag_upper_m':hh,'Pairs':int(n),'Empirical_semivariance':ee,'Fitted_semivariance':pp} for hh,n,ee,pp in zip(h,counts,emp,pred));pd.DataFrame(rows).to_csv(out/'Figure_S1_variogram_points.csv',index=False)
    pd.DataFrame([{'Moran_I':obs,'Null_expectation':null,'Permutation_mean':perm.mean(),'Permutation_SD':perm.std(ddof=1),'p_perm':pval,'Residual_archived_range_m':R,'Residual_sill_conditional_fit':S,'Residual_nugget_conditional_fit':N}]).to_csv(out/'Figure_S1_diagnostic_audit.csv',index=False)
    r=pd.read_csv(require(root,'06_Supplementary/Q1_V10_RandomCV_Diagnostic.csv'));sp=pd.read_csv(require(root,'01_ML/Q1_V10_Nested_Buffered_Fold_Metrics.csv'))
    for k,(a,key,label) in enumerate([(ex,'ROC_AUC','ROC-AUC'),(fx,'Average_Precision','Average precision')]):
        groups=[];positions=[];colors=[]
        for i,name in enumerate(BASE_MODELS):groups.extend([r.loc[r.Model==name,key],sp.loc[sp.Model==name,key]]);positions.extend([i-.19,i+.19]);colors.extend(['#8CA9C3','#DBAB92'])
        violin_box(a,groups,positions,colors,width=.35,points=False);a.set(title=f'({chr(101+k)}) {label}',xticks=np.arange(3),xticklabels=BASE_MODELS,ylabel=label);a.legend(handles=[Patch(facecolor='#8CA9C3',label='Random CV'),Patch(facecolor='#DBAB92',label='Buffered spatial CV')],loc='lower left',frameon=False,fontsize=10*FONT_SCALE);a.grid(axis='y',alpha=.14)
    save_figure(fig,'Figure_S1_spatial_evaluation_diagnostics',out,DPI_COMBINATION)


def make_figure_S2(root,out):
    d=historical_data(root);m=d.pivot(index='Year',columns='Method',values='ROC_AUC').loc[:,HIST_NAMES];assert m.shape==(16,7) and not m.isna().any().any()
    fig,ax=plt.subplots(figsize=(9.0,9.1),layout='constrained');im=ax.imshow(m.values,cmap='YlGnBu',vmin=.75,vmax=1,aspect='auto');ax.set(xticks=np.arange(7),xticklabels=HIST_NAMES,yticks=np.arange(16),yticklabels=m.index,ylabel='Reference year');ax.tick_params(axis='x',rotation=40);plt.setp(ax.get_xticklabels(),ha='right')
    for (i,j),v in np.ndenumerate(m.values):ax.text(j,i,f'{v:.3f}',ha='center',va='center',fontsize=12*FONT_SCALE,color='white' if v>=.935 else '#1E2C36')
    ax.set_xticks(np.arange(-.5,7,1),minor=True);ax.set_yticks(np.arange(-.5,16,1),minor=True);ax.grid(which='minor',color='white',linewidth=.65);ax.tick_params(which='minor',bottom=False,left=False);fig.colorbar(im,ax=ax,label='ROC-AUC',shrink=.86,ticks=[.75,.80,.85,.90,.95,1.0]);m.to_csv(out/'Figure_S2_annual_ROC_AUC.csv');save_figure(fig,'Figure_S2_annual_ROC_AUC',out,DPI_COMBINATION)

# Run all figures; preserve successful outputs, never substitute missing inputs.
def run_all(root=DEFAULT_ROOT,out=None,figures=None):
    root=Path(root);out=Path(out) if out else root/'Publication_Figures_Q1_All_21';out.mkdir(parents=True,exist_ok=True)
    figures=ALL_FIGURES if figures is None else [str(f).upper() for f in figures]
    if any(f not in ALL_FIGURES for f in figures):raise ValueError(f'Choose figure numbers from {ALL_FIGURES}')
    set_style();EXPORT_LOG.clear();data=None
    if any(f in figures for f in ['10','11','13','14','15','16','17','S5','S6']):
        data=load_stack(root/'02_Annual_Rasters',require(root,'Common_Valid_Support.tif'))
        np.testing.assert_allclose([area_ha(data[k],data['pixel_area_ha']) for k in ['domain','fixed_support','no_common_support']],[11553.03,6291.72,5261.31],atol=.001,rtol=0)
        print('28 annual masks, 30 m grid, EPSG:32648 and common support: PASS')
    funcs={'3':lambda:make_figure_3(root,out),'9':lambda:make_figure_9(root,out),'10':lambda:make_figure_10(data,out),'11':lambda:make_figure_11(root,data,out),'14':lambda:make_figure_14(data,out),'15':lambda:make_figure_15(data,out),'16':lambda:make_figure_16(root,data,out),'17':lambda:make_figure_17(data,out),'S3':lambda:make_figure_S3(root,out),'S4':lambda:make_figure_S4(root,out),'S5':lambda:make_figure_S5(root,data,out)}
    funcs.update({'4':lambda:make_figure_4(root,out),'5':lambda:make_figure_5(root,out),'6':lambda:make_figure_6(root,out),'7':lambda:make_figure_7(root,out),'8':lambda:make_figure_8(root,out),'12':lambda:make_figure_12(root,out),'13':lambda:make_figure_13(root,data,out),'S1':lambda:make_figure_S1(root,out),'S2':lambda:make_figure_S2(root,out),'S6':lambda:make_figure_S6(root,data,out)})
    statuses=[]
    for f in figures:
        try:
            print('\nGenerating manuscript Figure',f,flush=True);set_style();funcs[f]();statuses.append({'Figure':f,'Status':'PASS','Error':''})
        except Exception as exc:
            plt.close('all');statuses.append({'Figure':f,'Status':'FAILED','Error':str(exc)});traceback.print_exc()
    pd.DataFrame(statuses).to_csv(out/'Figure_run_status.csv',index=False);pd.DataFrame(EXPORT_LOG).to_csv(out/'Figure_resolution_audit.csv',index=False)
    (out/'Figure_14_caption.txt').write_text('Figure 14. Observed pixel-state trajectories on the fixed footprint. (a) Seven classes based on 28 available observations. Light gray denotes always non-water, medium gray indicates areas without common observation support, and white represents locations outside the study domain. (b) Areas of the six classes containing water in at least one observation; the always non-water area is given below the panel. Areas lacking common observation support are excluded from trajectory classification and area calculations.\n',encoding='utf-8')
    (out/'Figure_17_caption.txt').write_text('Figure 17. Geographic differentiation of endpoint change on the fixed footprint. (a) Four projected northing bands, endpoint-persistent water (blue), loss (red), gain (orange), stable non-water (light gray), and areas without common observation support (medium gray). (b) Gain and loss areas in each band. The spatial reporting boundaries are not hydrological reach boundaries.\n',encoding='utf-8')
    print('\n',pd.DataFrame(statuses).to_string(index=False));print('Output:',out)
    if any(s['Status']=='FAILED' for s in statuses):raise RuntimeError('Some figures failed; inspect Figure_run_status.csv. Successful outputs remain available.')
    return out


def main():
    global DPI_OVERRIDE,EXPORT_FORMATS,SHOW_PREVIEWS,FONT_SCALE
    parser=argparse.ArgumentParser(description='Reconstruct all 21 requested manuscript figures from the exact V10 archive.')
    parser.add_argument('--root',type=Path,default=DEFAULT_ROOT);parser.add_argument('--out',type=Path);parser.add_argument('--figures',nargs='+',default=ALL_FIGURES);parser.add_argument('--dpi-test',type=int,default=None);parser.add_argument('--formats',nargs='+',choices=['png','tif','pdf'],default=['png','tif','pdf']);parser.add_argument('--show-previews',action='store_true');parser.add_argument('--font-scale',type=float,default=1.0)
    args=parser.parse_args();DPI_OVERRIDE=args.dpi_test;EXPORT_FORMATS=tuple(args.formats);SHOW_PREVIEWS=args.show_previews;FONT_SCALE=args.font_scale;run_all(args.root,args.out,args.figures)

if __name__=='__main__':main()
