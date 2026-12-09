"""Unified Han River V14: fresh inputs -> one fingerprinted, resumable RUN.
All annual methods share the exact same held-out observations. No historical RUN is read.
"""
from __future__ import annotations
import gc, json, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import rasterio
import hanriver_pipeline as pipe
import hanriver_ml as ml
import hanriver_geo as geo
import hanriver_benchmark as bm
import hanriver_extensions as ext
import hanriver_reports as rep
from hanriver_study_area import StudyArea

VERSION='HanRiver_V14_SHAN_20261205'


def checked_config(user):
    c=pipe.merge_config(user)
    if c['execution_mode'] not in ('FULL','CHECK_ONLY'):
        raise ValueError('V14 supports FULL (resumable) and CHECK_ONLY only.')
    b=bm.cfg_of(c)
    if set(b['indexes'])!=set(bm.INDEXES) or set(c['ml']['model_names'])!=set(bm.ML_NAMES[:3]):
        raise ValueError('V14 requires three original indices and three base ML models.')
    e={**ext.DEFAULT,**c.get('robustness',{})}
    if e['strict_folds']<2 or e['strict_inner_folds']<2 or e['bootstrap_reps']<0 or e['n_jobs']<1 or not e['strict_buffers'] or any(x<=0 for x in e['strict_buffers']) or not e['strict_origin_shifts'] or any(x<=0 for x in e['bootstrap_blocks']):
        raise ValueError('Invalid robustness configuration')
    if len(set(map(tuple,e['strict_origin_shifts'])))!=len(e['strict_origin_shifts']):raise ValueError('Duplicate strict origins')
    if c['expected_crs']!='EPSG:32649':raise ValueError('V14 preserves original EPSG:32649 grid')
    e['otsu_bins']=b['otsu_bins'];e['n_jobs']=c['ml']['n_jobs'];e['figure_dpi']=b['figure_dpi'];e['seed']=c['ml']['seed']
    # All GIS and external choices have exactly one source of truth.
    for key in ('make_maps','connected_maps','export_vectors','external_csv','external_note','external_min_distance_m','river_seed'):
        e.pop(key,None)
    c['benchmark']=b;c['robustness']=e;c['gis_models']=list(ext.ALL);c['use_river_seed']=bool(b['connected_gis'])
    if b['external_reference_csv']:
        p=Path(b['external_reference_csv'])
        if not p.is_file() or not b['external_reference_note'].strip():raise ValueError('External CSV requires a real file and provenance note')
        b['external_reference_sha256']=pipe.sha256(p)
    return c,b,e


def save(out,name,data):return bm.save(out,name,data)
def js(out,name,data):return bm.js(out,name,data)


def deployment(frame,S,base_cuts,eff,b,e,md,signature):
    """Full development fit only; area Otsu equals scene Otsu when no fold held out."""
    cut=dict(base_cuts);sc=ext.scores_from_frame(frame,b)
    for i in ext.INDEXES:
        cut[f'{i}_sceneOtsu']=S['thresholds'][i];cut[f'{i}_areaOtsu']=S['thresholds'][i]
    cut.update(AWEI_sh_zero=0.,AWEI_sh_otsu=bm.otsu(sc['AWEI_sh'],e['otsu_bins'])[0],AWEI_sh_opt=bm.opt_threshold(sc['AWEI_sh'],frame.label)[0])
    checkpoint=md/'logistic_deployment.joblib';old=ml._load_matching(checkpoint,signature)
    if old is None:
        lr=ext.logistic(ml._validate_data(frame),ml._normalise_config(eff),eff['origin_shifts'][0],eff['seed']+900001)
        ml._atomic_joblib({'fingerprint':signature,'result':lr},checkpoint)
    else:lr=old['result']
    _,cal,t,C,tune=lr;cut['Logistic_spectral6']=t
    save(md,'Logistic_deployment_tuning.csv',tune.assign(selected=tune.C==C));js(md,'Logistic_deployment.json',{'C':C,'calibration':cal,'threshold':t,'scope':'full_development_fit_not_OOF'})
    return cut,lr


def frozen_transfer(frames,bundles,logistics,cuts,b,e,out):
    """Frozen model and cut from anchor year; never adapts to target labels.
    Scene/area Otsu variants here intentionally use the anchor cut, not target scene.
    """
    a=int(b['anchor_year']);rows=[];details=[]
    if not b['temporal_transfer'] or a not in bundles:
        js(out,'Temporal_status.json',{'status':'disabled_or_anchor_missing','anchor_year':a});return pd.DataFrame()
    tree=cKDTree(frames[a][['x_m','y_m']].to_numpy(float));model=bundles[a];lr=logistics[a]
    for yr,d in sorted(frames.items()):
        if yr==a:continue
        dist=tree.query(d[['x_m','y_m']].to_numpy(float))[0];sc=ext.scores_from_frame(d,b);prob=ml.predict_methods(model,d[ml.PREDICTORS]);prob['Logistic_spectral6']=ext.lr_predict(lr[0],lr[1],d,e)
        for name in ext.ALL:
            isindex=bm.is_index(name);s=sc[name.rsplit('_',1)[0]] if isindex else prob[name];t=cuts[a][name] if name in cuts[a] else model['thresholds'][name]
            for scope,mask in [('all_target_year_samples',np.ones(len(d),bool)),('distance_filtered',dist>=b['temporal_buffer_m'])]:
                rows.append(dict(anchor_year=a,year=yr,model=name,scope=scope,threshold=t,**bm.metric(d.label.to_numpy()[mask],s[mask],(s[mask]>=t).astype(int),None if isindex else s[mask])))
            z=d[['sample_id','year','label','x_m','y_m']].copy();z['model']=name;z['anchor_year']=a;z['distance_to_anchor_training_m']=dist;z['score']=s;z['threshold']=t;z['prediction']=(s>=t).astype(int);details.append(z)
    save(out,'Frozen_anchor_temporal_metrics.csv',rows);save(out,'Frozen_anchor_point_predictions.csv',pd.concat(details,ignore_index=True) if details else pd.DataFrame())
    js(out,'Temporal_status.json',{'status':'computed' if rows else 'no_other_years','anchor_year':a,'distance_m':b['temporal_buffer_m'],'scene_and_area_otsu':'frozen anchor image threshold; not target-adaptive','not_temporal_independent_survey':True,'not_LOYO':True})
    return pd.DataFrame(rows)


def gis_year(yr,meta,c,b,out,study_area):
    """Common native GIS layout for all 26 methods, with per-method checkpoint.
    Both alias maps are materialized; aliases are explicitly identified in manifest.
    """
    records=[]
    for m in ext.ALL:
        folder=out/'04_River_GIS'/m/str(yr);folder.mkdir(parents=True,exist_ok=True);raw=meta['mask_paths'][m];selected=raw
        # A GIS checkpoint includes the input hashes and verifies all generated files.
        mark=folder/'GIS_checkpoint.json';fingerprint=pipe.sha256(raw)
        if mark.is_file():
            old=json.loads(mark.read_text());hh=old.get('hashes',{})
            if old.get('raw_sha256')==fingerprint and hh and all(Path(p).is_file() and pipe.sha256(p)==h for p,h in hh.items()):
                records.append(old['record']);continue
        if b['connected_gis']:
            selected=geo.apply_river_seed(raw,c['river_seed'],folder/f'RiverMask_{m}_{yr}.tif',year=yr,model=m,connectivity=c['connectivity'],min_pixels=c['minimum_patch_pixels'],repair_seed_geometry=True,overwrite=True,allow_empty_selected=True)['mask']
            with rasterio.open(raw) as a,rasterio.open(selected) as s:
                q=a.read(1);z=s.read(1)
                if not np.array_equal(q!=255,z!=255) or ((z==1)&(q!=1)).any():raise AssertionError('Connected mask added water or modified support')
        vector = (geo.export_vectors(selected,folder,yr,m,connectivity=c['connectivity'],
                                     clip_geometry=study_area.geometry) if b['vector_export'] else {})
        if b['connected_gis'] and b['vector_export']:
            geo.export_vectors(raw,folder/'Raw',yr,m,connectivity=c['connectivity'],
                               clip_geometry=study_area.geometry)
        key=m.rsplit('_',1)[0] if bm.is_index(m) else m
        record=dict(year=yr,model=m,raw_mask=raw,analysis_mask=selected,score=meta['score_paths'][key],probability=meta['score_paths'][key] if not bm.is_index(m) else None,threshold=meta['thresholds'][m],shoreline_gpkg=vector.get('shoreline',{}).get('gpkg'),water_gpkg=vector.get('water',{}).get('gpkg'),vector_status=vector.get('status','disabled'),deployment_alias_of=m.replace('_areaOtsu','_sceneOtsu') if m.endswith('_areaOtsu') else None)
        hashes={str(p):pipe.sha256(p) for p in folder.rglob('*') if p.is_file() and p!=mark}
        # Raw-only with vectors disabled has no generated GIS file; still hash raw.
        hashes[str(raw)]=fingerprint
        js(folder,mark.name,{'raw_sha256':fingerprint,'record':record,'hashes':hashes});records.append(record)
    return records


def run(config=None):
    c,b,e=checked_config(config);validated=pipe.validate_inputs(c);c=validated['config'];b=c['benchmark'];e=c['robustness']
    template = validated['inventory'][0]['raster']
    study_area = StudyArea.open(c['study_area_path'], template, int(e['max_raster_pixels']))
    validated['study_area_files'] = study_area.files
    out,signature=pipe._open_run(validated);audit=out/'00_Audit';acc=out/'02_Accuracy';figout=out/'07_Publication_Figures';spout=out/'08_Spatial_Error';temout=out/'09_Temporal_Transfer';strictout=temout/'Crossed'
    completion=audit/'Completion.json'
    if c['execution_mode']=='FULL':completion.unlink(missing_ok=True)
    js(audit,'Run_status.json',{'status':'preflight','run_dir':str(out),'signature':signature});print('ONE RUN:',out,flush=True)
    try:
        study_area.write_mask(template,audit/'Study_area_native_grid.tif')
        js(audit,'Study_area_QA.json',{**study_area.audit,'mask_sha256':study_area.fingerprint,
                                      'reference_scope':'original development corridor',
                                      'map_scope':'study area on the original raster grid'})
        return execute(validated,c,b,e,out,signature,audit,acc,figout,spout,temout,strictout,study_area)
    except BaseException as exc:
        js(audit,'Run_status.json',{'status':'interrupted_or_failed','error':str(exc),'resume_with_same_config':True,'run_dir':str(out)})
        (audit/'Failure_latest.txt').write_text(traceback.format_exc(),encoding='utf-8');raise


def study_area_support(study_area, inventory, report):
    rows = []
    size = study_area.audit['study_area_pixels']
    for item in inventory:
        with rasterio.open(item['raster']) as src:
            window, _ = study_area.display_window(src)
            features, valid = geo._valid_features(src.read(window=window, masked=True))
            inside = study_area.mask[window.toslices()]
        candidates = features[:, valid & inside].T
        _, common = bm.index_scores(candidates, report)
        n = int(common.sum())
        if not n:
            raise ValueError(f"{item['year']}: SONGHAN không có pixel chung hợp lệ cho các biến và chỉ số.")
        rows.append(dict(year=item['year'],study_area_pixels=size,
                         valid_all_11_in_study_area=len(candidates),
                         common_observed_pixels_in_study_area=n,
                         unobserved_study_area_pixels=size-n,
                         common_observed_area_ha=n*study_area.audit['pixel_area_m2']/10000))
    return pd.DataFrame(rows).set_index('year')


def execute(validated,c,b,e,out,signature,audit,acc,figout,spout,temout,strictout,study_area):
    # V12 base learner functions keep their original three indices. The unified
    # reporting and deployment view contains all four indices and 26 methods.
    report={**b,'indexes':list(ext.INDEXES),'all_methods':list(ext.ALL)}
    save(audit,'Input_QA_by_year.csv',validated['summary']);save(audit,'Raw_points_row_audit.csv',validated['raw_audit']);js(audit,'Input_inventory.json',validated['inventory']);js(audit,'Raster_metadata.json',validated['metadata'])
    support_in_area = study_area_support(study_area, validated['inventory'], report)
    save(audit,'Study_area_support_by_year.csv',support_in_area.reset_index())
    area_points, reference_counts = [], []
    sup=[];removed=[];design=[]
    for yr,frame in validated['frames'].items():
        sc,good=bm.index_scores(frame,report)
        sup.append(dict(year=yr,n_source_gee=len(frame),n_common=int(good.sum()),n_removed=int((~good).sum()),n_land=int((frame.label[good]==0).sum()),n_water=int((frame.label[good]==1).sum()),max_abs_MNDWI_legacy_difference=float(np.max(np.abs(sc['MNDWI'][good]-frame.MNDWI[good]))) if good.any() else np.nan))
        z=frame.loc[~good,['year','sample_id','label','x_m','y_m']].copy();z['reason']='undefined_selected_spectral_score';removed.append(z)
        frame=frame.loc[good].reset_index(drop=True);validated['frames'][yr]=frame
        if set(frame.label)!={0,1}:raise ValueError(f'{yr}: insufficient common support classes')
        inside = study_area.mask[frame.raster_row.to_numpy(int), frame.raster_col.to_numpy(int)]
        in_area = frame.loc[inside, ['year','sample_id','label']]
        area_points.append(in_area[['year','sample_id']])
        reference_counts.append(dict(year=yr,n_reference_corridor=len(frame),n_in_study_area=len(in_area),
                                     n_land_in_study_area=int(in_area.label.eq(0).sum()),
                                     n_water_in_study_area=int(in_area.label.eq(1).sum()),
                                     n_outside_study_area=len(frame)-len(in_area)))
        save(audit,f'Validated_training_{yr}.csv',frame)
        try:q=ml.check_spatial_design(frame,pipe.year_config(c,yr));q['year']=yr;design.append(q)
        except ml.SpatialCVError as exc:save(audit,f'Spatial_design_FAILED_{yr}.csv',exc.audit);raise
    save(audit,'Common_sample_support_by_year.csv',sup);save(audit,'Excluded_spectral_samples.csv',pd.concat(removed,ignore_index=True));save(audit,'Spatial_design_preflight.csv',pd.concat(design,ignore_index=True))
    save(audit,'Study_area_reference_counts_by_year.csv',reference_counts)
    all_d,strict_plans,strict_audit,membership=ext.strict_design(validated['frames'],e,c)
    save(audit,'Crossed_design_preflight.csv',strict_audit);save(audit,'Crossed_fold_membership.csv',membership)
    print(f'Preflight: {len(all_d)} sample-years, {len(strict_plans)} feasible crossed folds.',flush=True)
    print(f"Study area: {study_area.audit['study_area_pixels']:,} native pixels; "
          f"{sum(r['n_in_study_area'] for r in reference_counts):,} reference records in SONGHAN.",flush=True)
    if c['execution_mode']=='CHECK_ONLY':
        js(audit,'Run_status.json',{'status':'checked_only','run_dir':str(out),'signature':signature});return dict(status='checked_only',run_dir=str(out),years=validated['years'],signature=signature)
    js(audit,'Run_status.json',{'status':'running','run_dir':str(out),'signature':signature})
    all_oof=[];all_ab=[];all_fold=[];all_thresholds=[];new_audit=[];logit_tune=[];times=[];bundles={};logistics={};cuts={};rasters={};records=[];status=[];scene_cuts={};contexts=[]
    for item in validated['inventory']:
        yr=item['year'];frame=validated['frames'][yr];eff=pipe.year_config(c,yr);md=out/'01_Models'/str(yr);md.mkdir(parents=True,exist_ok=True);print(f'===== {yr}: 26 methods, matched spatial OOF and native GIS =====',flush=True)
        try:
            t0=time.perf_counter();fitted=ml.fit_year(frame,eff,md);times.append(dict(year=yr,task='ML_fit_or_cache_read_total',seconds=time.perf_counter()-t0,cache_or_resume_possible=True));bundle=fitted['bundle'];bundles[yr]=bundle
            cache=md/'paired_benchmark.joblib';fp=signature+'_'+bundle['fingerprint'];old=ml._load_matching(cache,fp)
            if old is not None:p,ab,cut,ta,ti=old['result']
            else:
                p,ab,cut,ta,ti=bm.paired_oof(frame,fitted,eff,b,md);ml._atomic_joblib({'fingerprint':fp,'result':(p,ab,cut,ta,ti)},cache)
            all_thresholds.append(ta);times.extend(ti.to_dict('records'));all_fold.append(fitted['fold_metrics'])
            if not ab.empty:all_ab.append(ab)
            # Scene context is computed from ORIGINAL input raster, not prior outputs.
            S=ext.scene(yr,frame,item,e,b);scene_cuts[yr]=S['thresholds'];contexts.append(S['context'])
            plans,pa=ext.design_annual({yr:frame},c,p)
            save(md,'Unified_annual_design.csv',pa)
            new,na,lt=ext.annual_new(yr,plans[yr],S,b,e,md/'Additional_methods');new_audit.extend(na);logit_tune.extend(lt)
            combined=pd.concat([p,new],ignore_index=True,sort=False)
            u=ext.aggregate(combined,ext.ALL)
            if len(u)!=len(frame)*len(ext.ALL):raise AssertionError('Annual 26-method paired sample count differs')
            all_oof.append(combined);save(md,'OOF_all_26_repeated.csv',combined)
            dc,lr=deployment(frame,S,cut,eff,b,e,md,fp);logistics[yr]=lr;cuts[yr]=dc
            js(md,'Final_deployment_thresholds.json',{**bundle['thresholds'],**dc});js(md,'Spatial_config.json',eff)
            if b['make_shap']:rep.shap_year(bundle,frame,out/'06_SHAP'/str(yr),{**c['reports'],'report_dpi':b['figure_dpi']})
            meta=bm.raster_products(item,bundle,dc,report,out/'03_Rasters'/str(yr),c,
                                    logistic=lr,study_area=study_area)
            with rasterio.open(meta['support']) as ss:
                expected = S['valid'] & study_area.mask
                if not np.array_equal(ss.read(1)==1, expected):
                    raise AssertionError('Deployment support must equal valid scene pixels intersected with SONGHAN.')
                if meta['valid_pixels'] != support_in_area.at[yr,'common_observed_pixels_in_study_area']:
                    raise AssertionError('Deployment does not match the preflight SONGHAN support.')
            rasters[yr]=meta;records.extend(gis_year(yr,meta,c,b,out,study_area));del S,fitted,combined,u
            status.append(dict(year=yr,status='complete',n_samples=len(frame),n_methods=len(ext.ALL)));save(audit,'Year_status.csv',status)
        except Exception as exc:
            status.append(dict(year=yr,status='failed',error=str(exc)));save(audit,'Year_status.csv',status);(audit/f'Failure_{yr}.txt').write_text(traceback.format_exc(),encoding='utf-8');raise
        gc.collect()
    print('Aggregating all 26 methods and paired statistical diagnostics...',flush=True)
    long=pd.concat(all_oof,ignore_index=True);oof=ext.aggregate(long,ext.ALL);save(acc,'OOF_repeated.csv',long);save(acc,'OOF_unique_common_support.csv',oof)
    annual,macro=ext.macro_tables(oof,acc);pooled=ext.metric_table(oof,('model',)).assign(interpretation='pooled_descriptive_only');save(acc,'Outer_fold_metrics_all_methods.csv',ext.metric_table(long,('year','repeat','fold','model')))
    area_oof = oof.merge(pd.concat(area_points, ignore_index=True), on=['year','sample_id'],
                         validate='many_to_one')
    area_acc = acc/'SONGHAN_OOF_subset'
    if not area_oof.empty:
        save(area_acc,'OOF_unique_in_study_area.csv',area_oof)
        ext.macro_tables(area_oof,area_acc)
    js(area_acc,'Reference_scope.json',{'n_point_years':len(area_oof[['year','sample_id']].drop_duplicates()),
        'scope':'pre-existing outer predictions at reference pixels within SONGHAN',
        'fit_scope':'original development corridor; nested spatial splits remain fixed',
        'independent_field_validation':False})
    fold=pd.concat(all_fold,ignore_index=True);save(acc,'Outer_ML_fold_metrics.csv',fold);save(acc,'Spectral_threshold_audit.csv',pd.concat([pd.concat(all_thresholds,ignore_index=True),pd.DataFrame(new_audit)],ignore_index=True,sort=False));save(acc,'Logistic_tuning.csv',logit_tune)
    save(acc,'Scene_Otsu_thresholds.csv',[dict(year=y,index=i,threshold=t,scope='unlabelled full target image') for y,cs in scene_cuts.items() for i,t in cs.items()]);save(audit,'Timing.csv',times)
    rank=annual.copy()
    for k in ('F1_water','IoU_water','ROC_AUC','BA','Average_Precision'):rank['rank_'+k]=rank.groupby('year')[k].rank(ascending=False,method='min')
    save(acc,'Ranks_by_year.csv',rank);orig=ext.metric_table(long,('year','repeat','model'));save(acc,'Accuracy_by_origin_year.csv',orig);save(acc,'Origin_macro.csv',orig.groupby(['repeat','model'])[['F1_water','IoU_water','BA','ROC_AUC']].mean().reset_index())
    bins=[]
    for (year,m),q in oof[oof.model.isin(ext.ML)].groupby(['year','model']):
        for r in rep._calibration_rows(q.label,q.probability):bins.append(dict(year=year,model=m,**r))
    save(acc,'Calibration_bins_ML_only.csv',bins)
    delta=bm.paired_bootstrap(oof,report,acc);ext.bootstrap(oof,e,acc);sens=bm.threshold_sensitivity(long,report,acc);errors=bm.spatial_errors(oof,validated['frames'],report,spout);bm.paired_transitions(oof,acc);ext.context_metrics(oof,pd.concat(contexts,ignore_index=True),spout/'Context')
    aba=pd.DataFrame()
    if all_ab:
        abdir=out/'12_Ablation';ablong=pd.concat(all_ab,ignore_index=True);ab=bm.aggregate(ablong,list(bm.AB_NAMES));aba=bm.metrics_table(ab);save(abdir,'OOF_repeated.csv',ablong);save(abdir,'OOF_unique.csv',ab);save(abdir,'Accuracy_by_year.csv',aba);save(abdir,'Accuracy_macro_equal_years.csv',bm.summarize(aba));bm.paired_bootstrap(ab,report,abdir);ext.bootstrap(ab,e,abdir,contrasts=[(bm.AB_NAMES[1],bm.AB_NAMES[0]),(bm.AB_NAMES[2],bm.AB_NAMES[0]),(bm.AB_NAMES[2],bm.AB_NAMES[1])])
    temporal=frozen_transfer(validated['frames'],bundles,logistics,cuts,b,e,temout)
    # Each crossed result explicitly has 22 methods: no area-Otsu in this regime.
    strict=ext.strict_run(all_d,strict_plans,strict_audit,scene_cuts,b,e,strictout)
    for (mode,buf),(uu,aa,mm,sub) in strict.items():ext.bootstrap(uu,e,sub)
    if b['spatial_cv_maps']:
        import hanriver_comprehensive as comp
        comp.spatial_cv_maps(long,fold,validated,out,{'make_plots':b['make_figures'],'dpi':b['figure_dpi'],'plot_all_folds':False,'export_points_gpkg':True})
    save(audit,'Analysis_raster_index.csv',records);save(audit,'Raster_support_QC.csv',[{k:v for k,v in m.items() if k in ['year','valid_pixels','valid_all_11_pixels','excluded_by_index_denominator','pixel_area_m2','readback_verified']} for m in rasters.values()]);area,_=bm.compare_maps(rasters,records,report,out/'04_River_GIS');bm.map_point_diagnostics(validated['raw_points'],validated['frames'],rasters,records,report,out/'10_Map_diagnostics')
    if b['external_reference_csv']:
        external,ea=geo.read_points(b['external_reference_csv'],metric_crs=c['expected_crs']);save(out/'13_External_reference','Input_audit.csv',ea);bm.map_point_diagnostics(external,validated['frames'],rasters,records,report,out/'13_External_reference',external=True)
        js(out/'13_External_reference','Status.json',{'status':'computed_user_supplied_labels','independence_certified_by_code':False,'provenance_note':b['external_reference_note']})
    else:js(out/'13_External_reference','Status.json',{'status':'not_provided','no_independent_validation_claim':True})
    if b['make_planform']:
        import hanriver_planform as pf
        pf.build_planform(records,out/'05_Planform',
                          {**c['planform'],'models':list(ext.ALL),'overwrite':True,
                           'make_figures':False,'combine_shorelines':False,
                           'export_vectors':False,'dpi':b['figure_dpi']},
                          study_area=study_area)
    bm.figures(annual,macro,pooled,delta,sens,errors,temporal,rasters,area,report,figout,
               study_area=study_area);bm.extra_figures(oof,annual,pooled,aba,report,figout)
    if b['make_figures']:ext.make_plots(annual,macro,strict,figout,e,acc)
    js(audit,'Interpretation_and_limits.json',dict(version=VERSION,period=validated['years'],primary='paired unique annual spatial OOF in the original labelled corridor: 26 methods; equal-year means; pooled descriptive',spectral='4 indices x 5 cut rules; sample Otsu and supervised BA fitted only on training; areaOtsu excludes held-out spatial blocks and buffer; sceneOtsu uses unlabelled full target image (transductive)',support='maps and mapped area intersect the fixed study polygon, finite 11 predictors and valid index denominators',ML='3 base models, Uniform, SpatialStack (simplex weights from inner OOF), spectral-six Logistic Regression; calibration and thresholds training-only',ablation='same fixed CatBoost candidate across feature sets, not tuned-vs-untuned',temporal='frozen anchor plus LOYO_space and forward_space (22 methods; areaOtsu not evaluated in crossed regimes); adaptive scene Otsu explicitly separate from frozen model',statistics='conditional paired bootstrap across fixed OOF and years; approximate simultaneous intervals per scale/metric/contrast family; not equivalence or full-refit uncertainty',reference='manual D/N labels are not automatically field observations; optional external references never trained upon',GIS='strict study-area support is applied before prediction and before seed connectivity; exact polygon clipping for vector water footprints; change and area statistics use in-domain native pixels',rank_curves='threshold variants of each index have identical ROC-AUC/AP; not 26 independent rank-score families'))
    expected_regimes=[('LOYO_space',float(x)) for x in e['strict_buffers']]+([('forward_space',float(x)) for x in e['strict_buffers'] if any(y>=e['forward_start'] and y>min(validated['years']) for y in validated['years'])] if e['forward'] else [])
    missing=[list(k) for k in expected_regimes if k not in strict]
    bad_origins=strict_audit.loc[~strict_audit.status.isin(['ready','empty_test_fold']),['regime','buffer_m','origin']].drop_duplicates().to_dict('records')
    complete=not missing and not bad_origins
    final_status='completed' if complete else 'completed_with_infeasible_designs'
    js(audit,'Experiment_coverage.json',{'annual_methods':len(ext.ALL),'annual_years':validated['years'],'crossed_methods_per_design':22,'expected_crossed_designs':[list(x) for x in expected_regimes],'computed_crossed_designs':[list(x) for x in strict],'missing_crossed_designs':missing,'infeasible_crossed_origins':bad_origins,'n_annual_maps':len(records),'all_annual_maps_verified':len(records)==len(ext.ALL)*len(validated['years']),'external_reference_supplied':bool(b['external_reference_csv'])})
    (out/'READ_ME_RESULTS.txt').write_text(
        'HAN RIVER V14 — SHAN GEE INPUTS AND SONGHAN STUDY AREA\n'
        '00_Audit/Input_inventory.json lists the actual annual CSV and GeoTIFF files.\n'
        '00_Audit/Study_area_native_grid.tif: 1 inside SONGHAN, 0 outside.\n'
        '03_Rasters/04_River_GIS/05_Planform: maps, area and change inside SONGHAN.\n'
        'Source grid and pixel size are preserved. Outside the polygon is NoData.\n'
        'Raster areas count full retained cells. Water vector polygons are clipped to the exact boundary.\n'
        'Roadmap for figures: 07_Publication_Figures/Fig09 and Fig10 show only the study area.\n'
        '02_Accuracy: 26-method spatial OOF in the original reference corridor.\n'
        '02_Accuracy/SONGHAN_OOF_subset: metrics at held-out points inside SONGHAN from the same folds.\n'
        '09_Temporal_Transfer: frozen anchor and crossed space-time validation on the reference corridor.\n'
        'Annual model fitting, calibration, scene Otsu and SHAP retain their original evidence and input scope.\n'
        'See 00_Audit/Interpretation_and_limits.json and Experiment_coverage.json.\n',
        encoding='utf-8')
    save(audit,'Output_file_index.csv',[dict(file=str(p.relative_to(out)),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name not in ('Output_file_index.csv','Completion.json','Run_status.json')])
    js(audit,'Completion.json',dict(status=final_status,version=VERSION,signature=signature,years=validated['years'],n_sample_years=int(oof.drop_duplicates(['year','sample_id']).shape[0]),methods=list(ext.ALL),crossed_methods=22,crossed_complete=complete,missing_crossed_designs=missing,infeasible_crossed_origins=bad_origins,independent_reference_confirmed=False));js(audit,'Run_status.json',{'status':final_status,'run_dir':str(out),'signature':signature,'crossed_complete':complete});print('Completed ONE RUN:',out,flush=True)
    if not complete:print('WARNING: some crossed designs unavailable; see Experiment_coverage.json; no random fallback.',flush=True)
    return dict(status=final_status,run_dir=str(out),years=validated['years'],signature=signature)
