"""Annual, pairwise-support and fixed-support Han River GIS summaries.

The analysis consumes classified or separately seed-selected BYTE masks; it never
loads a complete eleven-band predictor stack. Water gain/loss is mapped change,
not independently verified erosion/accretion. An all-year common footprint is a
separate diagnostic: annual maps retain observed support and interval changes use
pairwise common support. No absent year is synthesized.
"""
from __future__ import annotations

from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import uuid

import numpy as np
import pandas as pd

import hanriver_geo as geo
from hanriver_legend import add_legend, add_shared_legend, place_legends

DEFAULT_PAIRS = [(2016, 2020), (2020, 2025), (2016, 2025)]
COLORS = {"other": "#E5E5E2", "water": "#3182BD", "persistent": "#A6CEE3",
          "gain": "#009E73", "loss": "#D55E00", "old_edge": "#222222", "new_edge": "#9A1F80"}


def _write_json(path, obj):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    try:
        temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _write_csv(frame, path):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    try:
        frame.to_csv(temp, index=False, encoding='utf-8-sig')
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _scope(src):
    return ('seed_selected_river_water' if src.tags().get('product') ==
            'river_connected_water_for_GIS_only' else 'all_classified_water')


def _same_grid(src, reference):
    return src.crs == reference.crs and src.transform == reference.transform and src.shape == reference.shape


def _coverage_and_areas(records, destination, model, overwrite, study_area=None):
    """Windowed occupancy, observed-year count, fixed support and area sums."""
    import rasterio
    n = len(records)
    if n > 65534:
        raise ValueError('Too many annual masks for uint16 observed-year counts.')
    safe = geo._safe_name(model)
    files = {'occupancy': destination/f'WaterOccurrence_{safe}.tif',
             'n_observed': destination/f'ObservedYearCount_{safe}.tif',
             'common_support': destination/f'CommonAllYearSupport_{safe}.tif'}
    if not overwrite:
        for path in files.values():
            if path.exists():
                raise FileExistsError(path)
    temp = {key: path.with_name(path.name+'.tmp-'+uuid.uuid4().hex+'.tif') for key,path in files.items()}
    valid_counts = np.zeros(n, dtype=np.int64)
    water_counts = np.zeros(n, dtype=np.int64)
    raw_water_counts = np.zeros(n, dtype=np.int64)
    fixed_water_counts = np.zeros(n, dtype=np.int64)
    common_total = union_total = 0
    observed_histogram = np.zeros(n+1, dtype=np.int64)
    try:
        with rasterio.Env(GDAL_CACHEMAX=geo.GDAL_CACHE_BYTES, GDAL_NUM_THREADS='1'):
            with ExitStack() as stack:
                sources = [stack.enter_context(rasterio.open(r['analysis_mask'])) for r in records]
                raw = [stack.enter_context(rasterio.open(r.get('raw_mask') or r['analysis_mask'])) for r in records]
                reference = sources[0]
                meta = geo._grid_metadata(reference)
                domain = study_area.mask if study_area is not None else np.ones(reference.shape, dtype=bool)
                if study_area is not None:
                    study_area.check_grid(reference)
                domain_count = int(domain.sum())
                scopes = {_scope(src) for src in sources}
                if len(scopes) != 1:
                    raise ValueError('Annual masks mix all-water and seed-selected river-water scopes.')
                water_scope = scopes.pop()
                for src in sources+raw:
                    if src.count != 1 or not _same_grid(src, reference):
                        raise ValueError('Planform masks require one band and exactly identical native grids.')
                writers = {
                    'occupancy': stack.enter_context(rasterio.open(temp['occupancy'],'w',**geo._output_profile(reference,'float32',geo.PROB_NODATA))),
                    'n_observed': stack.enter_context(rasterio.open(temp['n_observed'],'w',**geo._output_profile(reference,'uint16',0))),
                    'common_support': stack.enter_context(rasterio.open(temp['common_support'],'w',**geo._output_profile(reference,'uint8',geo.MASK_NODATA)))
                }
                for key, writer in writers.items():
                    writer.set_band_description(1, {'occupancy':'water_years_divided_by_observed_years',
                        'n_observed':'number_of_years_with_valid_classification',
                        'common_support':'0_observed_some_years_1_observed_all_years'}[key])
                    writer.update_tags(model=model, years=','.join(str(r['year']) for r in records),
                        n_years=n, water_scope=water_scope, absent_years_imputed='false',
                        common_support_role='diagnostic_only')
                for window in geo._windows(reference.width,reference.height,256):
                    within = domain[window.toslices()]
                    count=np.zeros((int(window.height),int(window.width)),np.uint16)
                    wet_count=np.zeros_like(count)
                    wet_by_year=[]
                    for i,(src,rawsrc) in enumerate(zip(sources,raw)):
                        data,valid=geo._read_class_window(src,window)
                        rawdata,rawvalid=geo._read_class_window(rawsrc,window)
                        if not np.array_equal(valid,rawvalid):
                            raise ValueError(f"Raw and analysis masks have different valid footprints for {records[i]['year']}.")
                        if np.any(valid & ~within):
                            raise RuntimeError(f"{records[i]['year']}: planform includes pixels outside the study area.")
                        water=valid & (data==1)
                        if np.any(water & (rawdata!=1)):
                            raise ValueError('Analysis mask introduced water absent from its original ML mask.')
                        valid_counts[i]+=int(valid.sum())
                        water_counts[i]+=int(water.sum())
                        raw_water_counts[i]+=int((rawvalid & (rawdata==1)).sum())
                        count+=valid.astype(np.uint16)
                        wet_count+=water.astype(np.uint16)
                        wet_by_year.append(water)
                    common=count==n
                    observed=count>0
                    common_total+=int(common.sum())
                    union_total+=int(observed.sum())
                    observed_histogram+=np.bincount(count[within],minlength=n+1)
                    for i,water in enumerate(wet_by_year):
                        fixed_water_counts[i]+=int((water & common).sum())
                    occupancy=np.full(count.shape,geo.PROB_NODATA,np.float32)
                    occupancy[observed]=wet_count[observed]/count[observed]
                    common_image=np.full(count.shape,geo.MASK_NODATA,np.uint8)
                    common_image[observed]=common[observed].astype(np.uint8)
                    writers['occupancy'].write(occupancy,1,window=window)
                    writers['n_observed'].write(count,1,window=window)
                    writers['common_support'].write(common_image,1,window=window)
            # Reopen after all writers are closed. Check counts, masks and ranges.
            checked_common=checked_union=0
            checked_hist=np.zeros(n+1,np.int64)
            with rasterio.open(temp['occupancy']) as occ, rasterio.open(temp['n_observed']) as obs, rasterio.open(temp['common_support']) as com:
                for window in geo._windows(occ.width,occ.height,256):
                    p=occ.read(1,window=window,masked=True)
                    c=obs.read(1,window=window)
                    m=com.read(1,window=window)
                    visible=c>0
                    if not np.array_equal(~np.ma.getmaskarray(p),visible) or not np.array_equal(m!=255,visible):
                        raise RuntimeError('Occupancy/read-count/common-support masks differ after write.')
                    if not np.isfinite(p.data[visible]).all() or (p.data[visible]<0).any() or (p.data[visible]>1).any():
                        raise RuntimeError('Occurrence raster failed probability-range readback.')
                    if not np.array_equal(m==1,c==n):
                        raise RuntimeError('Common-support raster disagrees with observed-year counts.')
                    checked_common+=int((m==1).sum())
                    checked_union+=int(visible.sum())
                    checked_hist+=np.bincount(c[domain[window.toslices()]],minlength=n+1)
            if checked_common!=common_total or checked_union!=union_total or not np.array_equal(checked_hist,observed_histogram):
                raise RuntimeError('Coverage outputs failed readback counts.')
        for key,path in files.items():os.replace(temp[key],path)
    finally:
        for path in temp.values():path.unlink(missing_ok=True)
    area=meta['pixel_area_m2']
    annual=[];fixed=[]
    for i,record in enumerate(records):
        annual.append(dict(year=int(record['year']),model=model,water_scope=water_scope,
            valid_pixels=int(valid_counts[i]),water_pixels=int(water_counts[i]),
            raw_classified_water_pixels=int(raw_water_counts[i]),
            excluded_water_pixels=int(raw_water_counts[i]-water_counts[i]),
            valid_area_m2=float(valid_counts[i]*area),water_area_m2=float(water_counts[i]*area),
            raw_classified_water_area_m2=float(raw_water_counts[i]*area),
            water_area_ha=float(water_counts[i]*area/10000),
            valid_area_ha=float(valid_counts[i]*area/10000),
            valid_fraction_of_export_rectangle=float(valid_counts[i]/(meta['width']*meta['height'])),
            domain_pixels=domain_count,
            valid_fraction_of_map_domain=float(valid_counts[i]/domain_count),
            water_fraction_of_valid=float(water_counts[i]/valid_counts[i]) if valid_counts[i] else None,
            area_support='annual_observed_pixels'))
        fixed.append(dict(year=int(record['year']),model=model,water_scope=water_scope,
            common_all_year_pixels=common_total,common_all_year_area_m2=common_total*area,
            water_pixels=int(fixed_water_counts[i]),water_area_m2=float(fixed_water_counts[i]*area),
            water_area_ha=float(fixed_water_counts[i]*area/10000),
            fraction_of_annual_valid=float(common_total/valid_counts[i]) if valid_counts[i] else None,
            area_support='intersection_valid_all_available_years_diagnostic_only'))
    metadata=dict(model=model,years=[int(r['year']) for r in records],water_scope=water_scope,
        raster_metadata=meta,common_all_year_pixels=common_total,union_valid_pixels=union_total,
        map_domain_pixels=domain_count, map_domain='study_polygon' if study_area is not None else 'export_grid',
        observed_year_count_histogram={str(i):int(v) for i,v in enumerate(observed_histogram)},
        readback_verified=True,**{key:str(path) for key,path in files.items()})
    return annual,fixed,metadata


def _plotting():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,
        'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,
        'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.6,'savefig.facecolor':'white'})
    return plt


def _save_figure(fig,path_stem,dpi):
    plt=_plotting()
    place_legends(fig)
    paths=[]
    for extension in ('.png','.pdf'):
        path=Path(str(path_stem)+extension)
        temp=path.with_name(path.stem+'.tmp-'+uuid.uuid4().hex+extension)
        fig.savefig(temp,dpi=dpi,bbox_inches='tight',facecolor='white')
        os.replace(temp,path)
        paths.append(str(path))
    plt.close(fig)
    return paths


def _display_raster(path,max_side=1200):
    """Display-only nearest reduction; analysis rasters are never resampled."""
    import rasterio
    from rasterio.enums import Resampling
    with rasterio.Env(GDAL_CACHEMAX=geo.GDAL_CACHE_BYTES,GDAL_NUM_THREADS='1'):
        with rasterio.open(path) as src:
            ratio=min(1.,max_side/max(src.height,src.width))
            h,w=max(1,round(src.height*ratio)),max(1,round(src.width*ratio))
            image=src.read(1,masked=True,out_shape=(h,w),resampling=Resampling.nearest)
            extent=(src.bounds.left/1000,src.bounds.right/1000,src.bounds.bottom/1000,src.bounds.top/1000)
            return image,extent,src.crs


def _draw_geometry(ax,geometry,color,lw=.5):
    if geometry is None or geometry.is_empty:return
    if geometry.geom_type in ('LineString','LinearRing'):
        coords=np.asarray(geometry.coords)
        ax.plot(coords[:,0]/1000,coords[:,1]/1000,color=color,lw=lw,zorder=5)
    elif geometry.geom_type in ('MultiLineString','GeometryCollection'):
        for part in geometry.geoms:_draw_geometry(ax,part,color,lw)
    elif geometry.geom_type in ('Polygon','MultiPolygon'):
        _draw_geometry(ax,geometry.boundary,color,lw)


def _shorelines(record,max_pixels):
    """Read verified line products, or derive edges excluding NoData boundaries."""
    import geopandas as gpd
    import rasterio
    path=record.get('shoreline_gpkg')
    if path and Path(path).is_file():
        lines=gpd.read_file(path,engine='pyogrio')
        with rasterio.open(record['analysis_mask']) as src:
            if lines.crs is None or lines.crs!=src.crs:
                raise ValueError('Shoreline CRS differs from the corresponding annual mask.')
        return list(lines.geometry)
    from scipy.ndimage import binary_erosion
    from shapely.ops import unary_union
    with rasterio.open(record['analysis_mask']) as src:
        if src.width*src.height>max_pixels:
            return []
        data,valid=geo._read_class_window(src)
        polys=geo._polygon_records(data,valid&(data==1),src.transform,4)
        interior=binary_erosion(valid,structure=np.ones((3,3),bool),border_value=0)
        support=unary_union(geo._polygon_records(interior.astype(np.uint8),interior,src.transform,4))
        return [p.boundary.intersection(support) for p in polys]


def _annual_maps(records,destination,model,config,edges):
    from matplotlib.colors import ListedColormap,BoundaryNorm
    from matplotlib.patches import Patch
    plt=_plotting()
    n=len(records);cols=min(4,n);rows=math.ceil(n/cols)
    figure_height=2.8*rows+.7
    fig,axes=plt.subplots(rows,cols,figsize=(3.7*cols,figure_height),squeeze=False)
    cmap=ListedColormap([COLORS['other'],COLORS['water']]);cmap.set_bad('white')
    for i,record in enumerate(records):
        ax=axes.flat[i]
        image,extent,crs=_display_raster(record['analysis_mask'],config.get('display_max_side',1200))
        ax.imshow(image,cmap=cmap,norm=BoundaryNorm([-.5,.5,1.5],2),extent=extent,origin='upper',interpolation='nearest')
        for edge in edges[int(record['year'])]:_draw_geometry(ax,edge,'#18374A',.3)
        ax.set_title(str(record['year']),loc='left',fontweight='bold')
        ax.set_aspect('equal')
        if i//cols==rows-1:ax.set_xlabel('Easting (km)')
        if i%cols==0:ax.set_ylabel('Northing (km)')
        ax.tick_params(length=2)
    for ax in list(axes.flat)[n:]:ax.set_visible(False)
    fig.suptitle(f'Annual mapped water — {model}',y=.995,fontsize=13)
    add_shared_legend(fig, [Patch(facecolor=COLORS['water'],label='Mapped water'),
        Patch(facecolor=COLORS['other'],label='Other valid pixels'),
        Patch(facecolor='white',edgecolor='.7',label='NoData')])
    fig.text(.5,.05/figure_height,'Each panel uses its own observed support; mapped edges are not surveyed banklines.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.28/figure_height,1,.97))
    return _save_figure(fig,destination/f'Annual_Water_Maps_{geo._safe_name(model)}',int(config.get('dpi',300)))


def _coverage_map(metadata,destination,model,config):
    plt=_plotting()
    fig,axes=plt.subplots(1,2,figsize=(11,4.6))
    for ax,key,title,cmap,vmax,label in [
        (axes[0],'occupancy','Water occurrence','Blues',1,'Water years / observed years'),
        (axes[1],'n_observed','Observation support','viridis',len(metadata['years']),'Number of observed years')]:
        image,extent,_=_display_raster(metadata[key],config.get('display_max_side',1200))
        color=plt.get_cmap(cmap).copy();color.set_bad('white')
        im=ax.imshow(image,extent=extent,origin='upper',interpolation='nearest',cmap=color,vmin=0,vmax=vmax)
        ax.set(title=title,xlabel='Easting (km)',ylabel='Northing (km)')
        cb=fig.colorbar(im,ax=ax,fraction=.046,pad=.04);cb.set_label(label)
    fig.suptitle(f'Available-year water occurrence and support — {model}',fontsize=12)
    fig.text(.5,-.015,'Occurrence summarizes available yearly composites; missing years are not interpolated.',ha='center',fontsize=8)
    fig.tight_layout()
    return _save_figure(fig,destination/f'Water_Occurrence_Support_{geo._safe_name(model)}',int(config.get('dpi',300)))


def _trend_table(annual,fixed,include_p=False):
    from scipy.stats import kendalltau,theilslopes
    records=[]
    for support,frame in [('annual_observed',annual),('fixed_common_all_year',fixed)]:
        for model,one in frame.groupby('model',sort=True):
            x=one.year.to_numpy(float);y=one.water_area_m2.to_numpy(float)
            valid=np.isfinite(x)&np.isfinite(y)
            x,y=x[valid],y[valid]
            sufficient=len(x)>=3 and len(np.unique(x))>=3
            if support=='fixed_common_all_year' and one.common_all_year_pixels.max()==0:sufficient=False
            slope=float(theilslopes(y,x)[0]) if sufficient else np.nan
            if sufficient and np.ptp(y)>0:
                tau,p=kendalltau(x,y);tau,p=float(tau),float(p)
            else:tau,p=np.nan,np.nan
            records.append(dict(model=model,support=support,n_years=len(x),
                start_year=int(x.min()) if len(x) else None,end_year=int(x.max()) if len(x) else None,
                sen_slope_m2_per_year=slope,sen_slope_ha_per_year=slope/10000,
                kendall_tau=tau,kendall_p_naive=p if include_p else np.nan,
                interpretation='descriptive_only_no_serial_dependence_correction',
                p_value_exported=bool(include_p),status='descriptive' if sufficient else 'insufficient_support'))
    return pd.DataFrame(records)


def _area_figure(annual,fixed,destination,model,config):
    from matplotlib.ticker import FuncFormatter
    plt=_plotting()
    fig,axes=plt.subplots(2,1,figsize=(9,6.5),sharex=True,gridspec_kw={'height_ratios':[2,1]})
    ax=axes[0]
    ax.plot(annual.year,annual.water_area_ha,'o-',color='#0072B2',ms=4,lw=1.3,label='Annual observed support')
    if fixed.common_all_year_pixels.max()>0:
        ax.plot(fixed.year,fixed.water_area_ha,'s--',color='#D55E00',ms=3.5,lw=1.1,label='Fixed all-year common support (diagnostic)')
    ax.set_ylabel('Mapped water area (ha)')
    add_legend(ax)
    ax.set_title(f'Annual water area and observation support — {model}',loc='left')
    ax.grid(axis='y',ls=':',alpha=.3)
    axes[1].plot(annual.year,annual.valid_area_ha,'o-',color='.35',ms=3,lw=1)
    if fixed.common_all_year_pixels.max()>0:
        axes[1].axhline(fixed.common_all_year_area_m2.iloc[0]/10000,color='#D55E00',ls='--',lw=1)
    axes[1].set(xlabel='Year',ylabel='Valid support (ha)')
    axes[1].set_xticks(annual.year);axes[1].tick_params(axis='x',rotation=45)
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda value,position:f'{int(value)}'))
    axes[1].grid(axis='y',ls=':',alpha=.3)
    fig.text(.5,.010,'Annual totals reflect changing valid coverage. Trend summaries are descriptive; no causal or significance claim is made.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.055,1,1))
    return _save_figure(fig,destination/f'Water_Area_Support_{geo._safe_name(model)}',int(config.get('dpi',300)))


def _change_figure(selected_changes,destination,model,config,edges):
    if not selected_changes:return []
    from matplotlib.colors import ListedColormap,BoundaryNorm
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    plt=_plotting();n=len(selected_changes);cols=min(2,n);rows=math.ceil(n/cols)
    figure_height=4.7*rows+.8
    fig,axes=plt.subplots(rows,cols,figsize=(6*cols,figure_height),squeeze=False)
    cmap=ListedColormap([COLORS['other'],COLORS['persistent'],COLORS['gain'],COLORS['loss']]);cmap.set_bad('white')
    for i,change in enumerate(selected_changes):
        ax=axes.flat[i];a,b=int(change['year_a']),int(change['year_b'])
        image,extent,_=_display_raster(change['change_raster'],config.get('display_max_side',1200))
        ax.imshow(image,extent=extent,origin='upper',interpolation='nearest',cmap=cmap,norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4))
        for geometry in edges[a]:_draw_geometry(ax,geometry,COLORS['old_edge'],.45)
        for geometry in edges[b]:_draw_geometry(ax,geometry,COLORS['new_edge'],.45)
        duration=f'{b-a} year' if b-a==1 else f'{b-a} years'
        ax.set(title=f'{a}–{b} ({duration})',ylabel='Northing (km)')
        if i//cols==rows-1:ax.set_xlabel('Easting (km)')
    for ax in list(axes.flat)[n:]:ax.set_visible(False)
    handles=[Patch(facecolor=COLORS['gain'],label='Mapped water gain'),Patch(facecolor=COLORS['loss'],label='Mapped water loss'),
        Patch(facecolor=COLORS['persistent'],label='Persistent water'),Patch(facecolor=COLORS['other'],label='Stable other valid'),
        Line2D([0],[0],color=COLORS['old_edge'],lw=1,label='Start-year mapped edge'),
        Line2D([0],[0],color=COLORS['new_edge'],lw=1,label='End-year mapped edge')]
    add_shared_legend(fig,handles,ncol=2 if cols==1 else 3)
    fig.suptitle(f'Mapped water changes on pairwise common support — {model}',y=.995,fontsize=12)
    fig.text(.5,.05/figure_height,
        'Changes describe classified water extent; erosion/accretion requires independent evidence.\n'
        'White = unavailable comparison; lines show the mapped edges of both endpoint years.',
        ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.4/figure_height,1,.94),h_pad=3.,w_pad=2.5)
    return _save_figure(fig,destination/f'Interval_Water_Change_{geo._safe_name(model)}',int(config.get('dpi',300)))


def _combined_shorelines(records,edges,destination,model,metadata):
    import geopandas as gpd
    data=[];geometries=[]
    def append(geometry,year):
        if geometry.is_empty:return
        if geometry.geom_type=='LineString':
            data.append(dict(year=year,model=model,water_scope=metadata['water_scope']));geometries.append(geometry)
        elif geometry.geom_type in ('MultiLineString','GeometryCollection'):
            for part in geometry.geoms:append(part,year)
    for record in records:
        for geometry in edges[int(record['year'])]:append(geometry,int(record['year']))
    if not geometries:return None
    frame=gpd.GeoDataFrame(data,geometry=geometries,crs=metadata['raster_metadata']['crs'])
    output=destination/f'Annual_Shorelines_{geo._safe_name(model)}.gpkg'
    temporary=output.with_name(output.stem+'.tmp-'+uuid.uuid4().hex+'.gpkg')
    try:
        frame.to_file(temporary,layer='annual_shorelines',driver='GPKG',engine='pyogrio')
        checked=gpd.read_file(temporary,engine='pyogrio')
        if len(checked)!=len(frame) or checked.crs!=frame.crs:
            raise RuntimeError('Combined shorelines failed feature-count/CRS readback.')
        os.replace(temporary,output)
    finally:temporary.unlink(missing_ok=True)
    return str(output)


def build_planform(records,out_dir,config=None,*,study_area=None):
    """Build tables, GIS products and English PNG/PDF figures from annual masks.

    records: list of {year,model,analysis_mask,raw_mask,probability,
                      shoreline_gpkg(optional)}.
    config: models=['SpatialStack'], pairs=DEFAULT_PAIRS,
    include_consecutive=True, export_vectors=True, overwrite=False, dpi=300,
    make_figures=True, combine_shorelines=True, max_map_pixels=20_000_000,
    display_max_side=1200, include_descriptive_p=False.
    Returns JSON-safe output paths and metadata; tabular results are CSV files.
    """
    config=dict(config or {})
    destination=Path(out_dir);destination.mkdir(parents=True,exist_ok=True)
    manifest=destination/'Planform_Manifest.json'
    if manifest.exists() and not config.get('overwrite',False):raise FileExistsError(manifest)
    selected_models=list(config.get('models',['SpatialStack']))
    if not selected_models or len(set(selected_models))!=len(selected_models):
        raise ValueError('Planform models must be unique and nonempty.')
    records=[dict(r) for r in records if r.get('model') in selected_models]
    if not records:raise ValueError('No annual inference records for selected GIS models.')
    seen=set()
    for record in records:
        record['year']=int(record['year'])
        key=(record['model'],record['year'])
        if key in seen:raise ValueError(f'Duplicate annual GIS record: {key}')
        seen.add(key)
        for field in ('analysis_mask','raw_mask'):
            if field not in record or not Path(record[field]).is_file():
                raise FileNotFoundError(f'Missing {field} for {key}: {record.get(field)}')
    warnings=[];all_annual=[];all_fixed=[];all_changes=[];models={};figures=[]
    requested_pairs=[tuple(map(int,p)) for p in config.get('pairs',DEFAULT_PAIRS)]
    if any(len(p)!=2 or p[0]>=p[1] for p in requested_pairs):raise ValueError('Each pair must contain increasing start/end years.')
    for model in selected_models:
        group=sorted([r for r in records if r['model']==model],key=lambda r:r['year'])
        if not group:
            warnings.append(f'No annual records for model {model}; skipped.')
            continue
        years=[r['year'] for r in group];by_year={r['year']:r for r in group}
        md=destination/geo._safe_name(model);md.mkdir(exist_ok=True)
        annual,fixed,meta=_coverage_and_areas(group,md,model,bool(config.get('overwrite',False)),
                                             study_area=study_area)
        all_annual.extend(annual);all_fixed.extend(fixed)
        if meta['common_all_year_pixels']==0:
            warnings.append(f'{model}: no pixels observed in every available year; fixed-support area has no inferential meaning.')
        pairs=set(zip(years[:-1],years[1:])) if config.get('include_consecutive',True) else set()
        valid_requested=[]
        for pair in requested_pairs:
            if pair[0] in by_year and pair[1] in by_year:
                pairs.add(pair);valid_requested.append(pair)
            else:warnings.append(f'{model}: requested interval {pair[0]}–{pair[1]} skipped because an endpoint is absent.')
        changes=[]
        for a,b in sorted(pairs):
            result=geo.compare_years(by_year[a]['analysis_mask'],by_year[b]['analysis_mask'],md/f'change_{a}_{b}',a,b,
                {'model':model,'export_vectors':bool(config.get('export_vectors',True)),
                 'overwrite':bool(config.get('overwrite',False)),
                 'max_vector_pixels':int(config.get('max_map_pixels',20_000_000)),
                 'connectivity':4})
            changes.append(result)
            row={k:v for k,v in result.items() if not isinstance(v,(dict,list))}
            row['interpretation']='mapped_water_extent_change_not_verified_erosion_or_accretion'
            all_changes.append(row)
        meta['changes']=changes
        meta['figures']=[]
        if config.get('make_figures',True) or config.get('combine_shorelines',True):
            edges={r['year']:_shorelines(r,int(config.get('max_map_pixels',20_000_000))) for r in group}
            if config.get('make_figures',True):
                meta['figures'].extend(_annual_maps(group,md,model,config,edges))
                meta['figures'].extend(_coverage_map(meta,md,model,config))
                meta['figures'].extend(_area_figure(pd.DataFrame(annual),pd.DataFrame(fixed),md,model,config))
                changes_by_pair={(c['year_a'],c['year_b']):c for c in changes}
                chosen=[changes_by_pair[pair] for pair in valid_requested]
                if not chosen and changes:chosen=[changes[0],changes[-1]] if len(changes)>1 else changes
                meta['figures'].extend(_change_figure(chosen,md,model,config,edges))
            if config.get('combine_shorelines',True):
                meta['combined_shorelines']=_combined_shorelines(group,edges,md,model,meta)
        models[model]=meta;figures.extend(meta['figures'])
    annual_frame=pd.DataFrame(all_annual);fixed_frame=pd.DataFrame(all_fixed)
    trend_frame=_trend_table(annual_frame,fixed_frame,bool(config.get('include_descriptive_p',False)))
    files={'annual_csv':destination/'Annual_Water_Area_ObservedSupport.csv',
        'fixed_support_csv':destination/'Annual_Water_Area_FixedSupport_Diagnostic.csv',
        'change_csv':destination/'Mapped_Water_Change_PairwiseSupport.csv',
        'trend_csv':destination/'Descriptive_Area_Trends.csv'}
    for frame,key in [(annual_frame,'annual_csv'),(fixed_frame,'fixed_support_csv'),
                      (pd.DataFrame(all_changes),'change_csv'),(trend_frame,'trend_csv')]:
        _write_csv(frame,files[key])
    result={'status':'complete','models':models,'figures':figures,'warnings':warnings,
        'manifest_json':str(manifest),**{key:str(path) for key,path in files.items()},
        'notes':['Water gain/loss is classified extent change, not independently established erosion/accretion.',
                 'Annual areas use observed support; pairwise changes use shared valid support.',
                 'The intersection across all available years is a separate fixed-support diagnostic.',
                 'Missing years are not imputed; interval rates use actual elapsed years.',
                 'Theil-Sen slopes and Kendall tau are descriptive; naive p values are disabled by default.',
                 'Mapped shorelines exclude a one-pixel margin along NoData and raster boundaries.']}
    _write_json(manifest,result)
    return result


__all__=['DEFAULT_PAIRS','build_planform']
