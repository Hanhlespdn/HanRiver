"""Han River V14: shared paired spectral-index / ML benchmarking utilities.

Uses the audited V11.3 GEE inputs and nested spatial ML engine. All output is
new. Labels are interpreted as manual development labels, not field truth.
"""
from __future__ import annotations
import gc, itertools, json, math, os, shutil, time, traceback
from pathlib import Path
from contextlib import ExitStack
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import expit
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from sklearn.metrics import balanced_accuracy_score
import rasterio
import hanriver_ml as ml
import hanriver_geo as geo
import hanriver_pipeline as pipe
import hanriver_reports as rep
from hanriver_legend import add_legend, add_shared_legend, place_legends

VERSION = 'HanRiver_V14_Unified_20261204'
INDEXES = ('NDWI','MNDWI','AWEI_nsh')
RULES = ('zero','otsu','opt')
ML_NAMES = ('LightGBM','CatBoost','HistGB','Uniform','SpatialStack')
AB_NAMES = ('CatBoost_spectral6','CatBoost_spectral_indices9','CatBoost_full11')
RATE = ['OA','BA','Precision_water','Recall_water','Specificity_land','F1_water','IoU_water','Kappa','MCC','ROC_AUC','Average_Precision','Brier','LogLoss','ECE_5bins','Omission_water','Commission_water']
PRIMARY = ('F1_water','IoU_water','BA','ROC_AUC','Recall_water','Precision_water')
DEFAULT_BENCH = dict(indexes=list(INDEXES), denominator_eps=1e-6, otsu_bins=256,
    bootstrap_reps=1000, bootstrap_block_m=1500., min_bootstrap_groups=6,
    ablation=True, temporal_transfer=True, anchor_year=2021, temporal_buffer_m=300.,
    threshold_deltas=[-0.15,-0.10,-0.05,0.,0.05,0.10,0.15],
    make_figures=True, figure_dpi=600, map_years=[2016,2020,2025],
    external_reference_csv='', external_reference_note='', external_min_distance_m=300.,
    vector_export=True, connected_gis=True, make_planform=True, make_shap=True, max_boundary_pixels=20000000,
    spatial_cv_maps=True, zip_results=False)


def cfg_of(c):
    b={**DEFAULT_BENCH,**c.get('benchmark',{})}
    if not b['indexes'] or len(set(b['indexes']))!=len(b['indexes']) or not set(b['indexes'])<=set(INDEXES):
        raise ValueError('indexes must be a unique nonempty subset of NDWI, MNDWI, AWEI_nsh')
    if not np.isfinite(b['denominator_eps']) or b['denominator_eps']<=0: raise ValueError('denominator_eps must be positive')
    if b['bootstrap_reps']<0 or b['bootstrap_block_m']<=0 or b['min_bootstrap_groups']<2: raise ValueError('Invalid bootstrap configuration')
    if b['otsu_bins']<2 or b['temporal_buffer_m']<0 or b['external_min_distance_m']<0: raise ValueError('Invalid configuration')
    return b


def methods(b): return list(b.get('all_methods') or (list(ML_NAMES)+[f'{i}_{r}' for i in b['indexes'] for r in RULES]))


def is_index(m): return any(m.startswith(i+'_') for i in (*INDEXES,'AWEI_sh'))


def save(out,name,data):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    return pipe.write_csv(out/name,pd.DataFrame(data))


def js(out,name,data): return pipe.write_json(Path(out)/name,data)


def index_scores(X, b):
    """Recompute both normalized indices on the same composite reflectances.
    Denominator <= epsilon is excluded from ALL methods, not converted to land.
    AWEI_nsh is the non-shadow formulation; reflectance units must be scaled.
    The source 11-band ML features remain unchanged (MNDWI source aggregation
    can differ from recomputed MNDWI). No score is clipped or called probability.
    """
    if isinstance(X,pd.DataFrame): X=X[ml.PREDICTORS].to_numpy(dtype=np.float64)
    else: X=np.asarray(X,dtype=np.float64)
    green,nir,swir1,swir2=(X[:,ml.PREDICTORS.index(k)] for k in ('Green','NIR','SWIR1','SWIR2'))
    def nd(a,z):
        den=a+z
        return np.divide(a-z,den,out=np.full(len(den),np.nan),where=den>b['denominator_eps'])
    all_scores={'NDWI':nd(green,nir),'MNDWI':nd(green,swir1),
                'AWEI_nsh':4*(green-swir1)-(.25*nir+2.75*swir2),
                'AWEI_sh':X[:,ml.PREDICTORS.index('Blue')]+2.5*green-1.5*(nir+swir1)-.25*swir2}
    scores={k:all_scores[k] for k in b['indexes']}
    valid=np.isfinite(X).all(axis=1)&(X!=-9999).all(axis=1)
    for s in scores.values(): valid &= np.isfinite(s)
    return scores,valid


def otsu(s,bins):
    """Unsupervised histogram threshold from outer-training samples only.
    This is NOT a full-scene Otsu threshold; label-free but sample-dependent.
    """
    s=np.asarray(s,float)
    if not len(s) or not np.isfinite(s).all(): raise ValueError('Invalid Otsu sample')
    if s.min()==s.max(): return float(s[0]),'constant_score'
    h,e=np.histogram(s,bins=bins); p=h/h.sum(); centers=(e[:-1]+e[1:])/2
    w=np.cumsum(p)[:-1]; mu=np.cumsum(p*centers)[:-1]; total=(p*centers).sum()
    between=np.divide((total*w-mu)**2,w*(1-w),out=np.full(len(w),-np.inf),where=(w>0)&(w<1))
    k=int(np.argmax(between)); return float(e[k+1]),'ok'


def opt_threshold(s,y):
    """Max BA on supplied training labels. All unique decision splits; ties near 0.
    No access to outer-test labels. Includes all-positive/all-negative rules.
    """
    s=np.asarray(s,float); y=np.asarray(y,int)
    if set(y)!={0,1} or not np.isfinite(s).all(): raise ValueError('Threshold fit requires finite scores and both classes')
    u=np.unique(s); hi=np.nextafter(u[-1],np.inf)
    cand=np.unique(np.r_[u[0],(u[:-1]+u[1:])/2,hi,0.])
    order=np.argsort(s); z=s[order]; yy=y[order]; pos=np.r_[0,np.cumsum(yy)]; neg=np.r_[0,np.cumsum(1-yy)]
    k=np.searchsorted(z,cand,side='left'); val=.5*((pos[-1]-pos[k])/pos[-1]+neg[k]/neg[-1])
    best=np.flatnonzero(np.isclose(val,val.max(),atol=1e-12,rtol=0)); j=best[np.argmin(np.abs(cand[best]))]
    return float(cand[j]),float(val[j])


def spectral_thresholds(df,b):
    sc,ok=index_scores(df,b)
    if not ok.all(): raise ValueError('Spectral support filter was not applied before training')
    thresholds={}; audit=[]
    for idx,s in sc.items():
        o,ostatus=otsu(s,int(b['otsu_bins'])); t,ba=opt_threshold(s,df.label)
        for rule,cut,status in [('zero',0.,'fixed'),('otsu',o,ostatus),('opt',t,'training_BA')]:
            name=f'{idx}_{rule}';thresholds[name]=cut
            audit.append(dict(model=name,index=idx,rule=rule,threshold=cut,n_train=len(df),train_BA=balanced_accuracy_score(df.label,s>=cut),status=status,train_min=float(s.min()),train_max=float(s.max()),fit_scope='training_only'))
    return thresholds,audit


def metric(y,score,pred,probability=None):
    y=np.asarray(y,int); score=np.asarray(score,float); pred=np.asarray(pred,int)
    if not len(y): return {'n':0,**{m:np.nan for m in RATE},'status':'no_samples'}
    p=np.asarray(probability,float) if probability is not None else np.zeros(len(y))
    v=rep._binary_metrics(y,p,pred,score=score,probabilistic=probability is not None)
    v['Omission_water']=1-v['Recall_water'];v['Commission_water']=v['FP']/(v['FP']+v['TP']) if v['FP']+v['TP'] else np.nan
    # No positive reference class: water F1/IoU not interpretable as class accuracy.
    if v['n_water']==0:
        for key in ('F1_water','IoU_water','Recall_water','Omission_water'):v[key]=np.nan
    return v


def frame_predictions(d,split,repeat,fold,name,score,threshold,prob=None):
    z=d.iloc[split['test']][['sample_id','year','label','x_m','y_m']].copy()
    z['group']=split['groups'][split['test']];z['repeat']=repeat;z['fold']=fold;z['model']=name
    z['score']=np.asarray(score,float);z['probability']=np.nan if prob is None else np.asarray(prob,float)
    z['threshold']=float(threshold);z['prediction']=(z.score>=threshold).astype(int)
    z['decision_scale']='raw_index' if prob is None else 'calibrated_probability'
    return z


def ablation_fold(d,split,c,shift,repeat):
    """Matched folds, fixed candidate #1 across feature sets; same inner calibration.
    Isolates feature-set effects without comparing a tuned model to an untuned one.
    """
    train,test=split['train'],split['test']; tr=d.iloc[train].reset_index(drop=True)
    y=tr.label.to_numpy(int); fold=split['fold']; seed=c['seed']+repeat*100003+fold*1009
    inner,_=ml._spatial_splits(tr,c,c['inner_folds'],shift,seed,{'scope':'ablation_inner','repeat':repeat,'fold':fold})
    rows=[]
    for name,features in zip(AB_NAMES,[ml.PREDICTORS[:6],ml.PREDICTORS[:9],ml.PREDICTORS]):
        candidate=ml._candidates('CatBoost',c,seed)[0]; raw=np.full(len(tr),np.nan)
        for s in inner:
            a,t=s['train'],s['test'];model=ml._make_model('CatBoost',candidate,c,seed+s['fold'])
            ml._fit_model(model,tr.iloc[a][features],y[a],c['n_jobs']);raw[t]=ml._raw_probability(model,tr.iloc[t][features],c['n_jobs'])
        cal=ml._fit_sigmoid(y,raw); threshold=ml._threshold(y,ml._apply_sigmoid(cal,raw))
        model=ml._make_model('CatBoost',candidate,c,seed+50021);ml._fit_model(model,tr[features],y,c['n_jobs'])
        p=ml._apply_sigmoid(cal,ml._raw_probability(model,d.iloc[test][features],c['n_jobs']))
        rows.append(frame_predictions(d,split,repeat,fold,name,p,threshold,p))
    return rows


def paired_oof(frame,fitted,c,b,out):
    """Reuse exactly the ML fold membership and audit train/test counts."""
    d=ml._validate_data(frame); design,_=ml._build_spatial_design(d,ml._normalise_config(c))
    original=fitted['oof'].copy(); original['score']=original.probability;original['decision_scale']='calibrated_probability'
    pieces=[original]; audit=[]; ab=[]; times=[]; all_sc,_=index_scores(d,b)
    for repeat,shift,splits,_ in design:
        for s in splits:
            t0=time.perf_counter(); fold=s['fold'];tr,te=s['train'],s['test']
            check=original[(original.model=='SpatialStack')&(original.repeat==repeat)&(original.fold==fold)]
            if set(check.sample_id)!=set(d.iloc[te].sample_id): raise AssertionError('Spectral fold differs from ML OOF')
            thresholds,rows=spectral_thresholds(d.iloc[tr],b)
            for r in rows:audit.append(dict(year=int(d.year.iloc[0]),repeat=repeat,fold=fold,n_test=len(te),**r))
            for name,t in thresholds.items():
                idx=name.rsplit('_',1)[0];pieces.append(frame_predictions(d,s,repeat,fold,name,all_sc[idx][te],t))
            times.append(dict(year=int(d.year.iloc[0]),repeat=repeat,fold=fold,task='all_spectral_thresholds_and_test',seconds=time.perf_counter()-t0))
            if b['ablation']:
                t0=time.perf_counter();ab.extend(ablation_fold(d,s,c,shift,repeat));times.append(dict(year=int(d.year.iloc[0]),repeat=repeat,fold=fold,task='3_fixed_CatBoost_ablation_variants',seconds=time.perf_counter()-t0))
    combined=pd.concat(pieces,ignore_index=True,sort=False)
    deployment,rows=spectral_thresholds(d,b)
    for r in rows:audit.append(dict(year=int(d.year.iloc[0]),repeat=0,fold=0,n_test=0,**{**r,'fit_scope':'full_development_for_deployment'}))
    save(out,'Spectral_threshold_audit.csv',audit);save(out,'Timing_spectral_ablation.csv',times)
    save(out,'OOF_paired_repeated.csv',combined)
    if ab:save(out,'OOF_ablation_repeated.csv',pd.concat(ab,ignore_index=True))
    return combined,(pd.concat(ab,ignore_index=True) if ab else pd.DataFrame()),deployment,pd.DataFrame(audit),pd.DataFrame(times)


def aggregate(long,names):
    """One unique sample-year-method. Average fold-specific decision margins.
    Raw index thresholds stay raw; probabilities stay probabilities; no expit trick.
    ML average margin = average p minus average training-only threshold.
    """
    x=long.copy(); keys=['year','sample_id','model']; x['sample_id']=x.sample_id.astype(str)
    if set(x.model)!=set(names) or x.duplicated(keys+['repeat']).any():raise ValueError('Missing method or duplicate OOF prediction')
    if not np.isfinite(x[['score','threshold']]).all().all():raise ValueError('Missing score or threshold')
    x=x.sort_values(keys+['repeat']); counts=x.groupby(keys).repeat.nunique()
    expected=x.groupby('year').repeat.nunique()
    if not (counts.to_numpy()==counts.index.get_level_values('year').map(expected).to_numpy()).all():raise ValueError('Unequal repeats')
    invariant=x.groupby(['year','sample_id'])[['label','x_m','y_m']].nunique()
    if (invariant>1).any().any():raise ValueError('Reference mismatch')
    x['margin']=x.score-x.threshold
    g=x.groupby(keys,as_index=False).agg(label=('label','first'),x_m=('x_m','first'),y_m=('y_m','first'),group=('group','first'),score=('score','mean'),probability=('probability','mean'),threshold=('threshold','mean'),margin=('margin','mean'),n_repeats=('repeat','nunique'),repeat_water_vote=('prediction','mean'))
    if (g.groupby(['year','sample_id']).model.nunique()!=len(names)).any():raise ValueError('Unequal common support; no silent dropping')
    if (g.groupby(['year','sample_id']).group.nunique()!=1).any():raise ValueError('Unequal canonical spatial groups')
    g['prediction']=(g.margin>=0).astype(int);g['decision_scale']=np.where(g.model.map(is_index),'raw_index','calibrated_probability')
    return g


def metrics_table(d,group_keys=('year','model')):
    rows=[]
    for key,g in d.groupby(list(group_keys),sort=True):
        if not isinstance(key,tuple):key=(key,)
        m=str(g.model.iloc[0]); pr=None if is_index(m) else g.probability.to_numpy(float)
        rows.append({**dict(zip(group_keys,key)),**metric(g.label,g.score,g.prediction,pr)})
    return pd.DataFrame(rows)


def summarize(annual):
    rows=[]
    for name,g in annual.groupby('model'):
        r={'model':name,'n_years':g.year.nunique(),'n_sample_years':int(g.n.sum())}
        for k in RATE:
            v=g[k];r[k]=v.mean();r[k+'_SD']=v.std();r[k+'_n_years']=v.notna().sum();r[k+'_min']=v.min();r[k+'_max']=v.max()
        rows.append(r)
    return pd.DataFrame(rows).sort_values('F1_water',ascending=False)


def fast_metrics(y,s,p):
    """Lightweight vector of six prespecified metrics, used in paired bootstrap."""
    tn,fp,fn,tp=np.bincount(y*2+p,minlength=4);div=lambda a,b:a/b if b else np.nan
    rec=div(tp,tp+fn);prec=div(tp,tp+fp);spec=div(tn,tn+fp)
    return np.array([div(2*tp,2*tp+fp+fn),div(tp,tp+fp+fn),(rec+spec)/2,roc_auc_score(y,s) if len(np.unique(y))==2 else np.nan,rec,prec])


def paired_bootstrap(d,b,out):
    """Resample common spatial blocks identically for all years and methods.
    Same block draw across years preserves repeated-site dependence approximately.
    CIs are conditional on saved OOF predictions, not full model/refit or survey CI.
    Predeclared comparisons: CatBoost and SpatialStack vs each index rule, and
    each optimized vs its own zero/Otsu. No best-on-test model selection.
    """
    B=int(b['bootstrap_reps']); names=sorted(d.model.unique()); years=sorted(d.year.unique()); coords=d.drop_duplicates(['year','sample_id'])[['year','sample_id','x_m','y_m','label']].copy()
    coords=coords.sort_values(['year','sample_id']).reset_index(drop=True)
    coords['block']=np.floor(coords.x_m/b['bootstrap_block_m']).astype(int).astype(str)+':'+np.floor(coords.y_m/b['bootstrap_block_m']).astype(int).astype(str)
    keys=['year','sample_id'];base=pd.MultiIndex.from_frame(coords[keys]); y=coords.label.to_numpy(int)
    s=d.pivot(index=keys,columns='model',values='score').reindex(base)[names].to_numpy(float)
    p=d.pivot(index=keys,columns='model',values='prediction').reindex(base)[names].to_numpy(int)
    blocks=coords.block.unique(); block_idx={k:np.flatnonzero(coords.block.to_numpy()==k) for k in blocks};yr=coords.year.to_numpy()
    pairs=[(m,j) for m in ('CatBoost','SpatialStack') if m in names for j in names if is_index(j)]
    pairs += [(f'{i}_opt',f'{i}_{r}') for i in b['indexes'] for r in ('zero','otsu') if f'{i}_opt' in names and f'{i}_{r}' in names]
    if all(x in names for x in AB_NAMES):pairs += [(AB_NAMES[2],AB_NAMES[0]),(AB_NAMES[2],AB_NAMES[1]),(AB_NAMES[1],AB_NAMES[0])]
    pairs += [('CatBoost','SpatialStack')] if {'CatBoost','SpatialStack'}<=set(names) else []
    yi=[np.flatnonzero(yr==a) for a in years]; observed=np.array([[fast_metrics(y[t],s[t,k],p[t,k]) for k in range(len(names))] for t in yi]); draws=np.full((B,len(years),len(names),len(PRIMARY)),np.nan,dtype=np.float32)
    eligible={a:len(set(coords.block.iloc[t]))>=b['min_bootstrap_groups'] for a,t in zip(years,yi)}
    if len(blocks)>=b['min_bootstrap_groups']:
        rng=np.random.default_rng(42)
        for r in range(B):
            idx=np.concatenate([block_idx[k] for k in rng.choice(blocks,len(blocks),replace=True)])
            for j,a in enumerate(years):
                t=idx[yr[idx]==a]
                if not eligible[a] or len(np.unique(y[t]))<2:continue
                for k in range(len(names)):draws[r,j,k]=fast_metrics(y[t],s[t,k],p[t,k])
    rows=[]; marginal=[]
    def ci(v):
        v=v[np.isfinite(v)];n=len(v);ok=n>=max(20,math.ceil(.8*B))
        return (float(np.quantile(v,.025)),float(np.quantile(v,.975)),n,'ok_conditional' ) if ok else (np.nan,np.nan,n,'insufficient_valid_draws_or_blocks')
    for j,year in enumerate(years):
        for k,name in enumerate(names):
            for q,met in enumerate(PRIMARY):
                lo,hi,n,status=ci(draws[:,j,k,q]);marginal.append(dict(year=year,model=name,metric=met,estimate=observed[j,k,q],ci_low=lo,ci_high=hi,n_valid=n,status=status))
        for a,z in pairs:
            i,k=names.index(a),names.index(z)
            for q,met in enumerate(PRIMARY):
                lo,hi,n,status=ci(draws[:,j,i,q]-draws[:,j,k,q]);rows.append(dict(scope='annual',year=year,method=a,baseline=z,metric=met,delta=observed[j,i,q]-observed[j,k,q],ci_low=lo,ci_high=hi,n_valid=n,status=status))
    # Require every year in a draw for the equal-year estimand. No changing year weights.
    for a,z in pairs:
        i,k=names.index(a),names.index(z)
        for q,met in enumerate(PRIMARY):
            v=(draws[:,:,i,q]-draws[:,:,k,q]).mean(axis=1);lo,hi,n,status=ci(v);rows.append(dict(scope='macro_equal_years',year='all',method=a,baseline=z,metric=met,delta=float(np.mean(observed[:,i,q]-observed[:,k,q])),ci_low=lo,ci_high=hi,n_valid=n,status=status))
    save(out,'Paired_spatial_block_deltas.csv',rows);save(out,'Annual_conditional_block_CI.csv',marginal)
    js(out,'Bootstrap_design.json',{'reps':B,'blocks':len(blocks),'block_m':b['bootstrap_block_m'],'same_block_draw_all_years_and_methods':True,'eligible_years':eligible,'min_groups':b['min_bootstrap_groups'],'conditional_on_OOF':True,'multiple_comparisons':'pointwise 95% intervals; exploratory, not familywise significance claims'})
    return pd.DataFrame(rows)


def threshold_sensitivity(long,b,out):
    x=long[long.model.map(is_index)].copy();rows=[]
    for (year,model),g in x.groupby(['year','model']):
        h=g.groupby('sample_id',as_index=False).agg(label=('label','first'),score=('score','mean'),threshold=('threshold','mean'))
        for delta in b['threshold_deltas']:
            pred=(h.score>=h.threshold+float(delta)).astype(int);rows.append(dict(year=year,model=model,offset_from_training_threshold=delta,**metric(h.label,h.score,pred)))
    save(out,'Threshold_sensitivity_OUTER_TEST_DESCRIPTIVE.csv',rows)
    return pd.DataFrame(rows)


def temporal_transfer(frames,bundles,spectral,c,b,out):
    """Frozen anchor model and thresholds, no refit on target year. Exclude anchor
    training locations by metric distance as sensitivity; still not field survey.
    """
    a=int(b['anchor_year']); rows=[]; detail=[]
    if not b['temporal_transfer'] or a not in bundles:
        js(out,'Temporal_status.json',{'status':'disabled_or_anchor_missing','anchor_year':a});return pd.DataFrame()
    ref=frames[a]; tree=cKDTree(ref[['x_m','y_m']].to_numpy(float)); model=bundles[a]
    for yr,d in sorted(frames.items()):
        if yr==a:continue
        dist=tree.query(d[['x_m','y_m']].to_numpy(float))[0]; sc,valid=index_scores(d,b); prob=ml.predict_methods(model,d[ml.PREDICTORS]);
        for name in methods(b):
            score=sc[name.rsplit('_',1)[0]] if is_index(name) else prob[name];t=spectral[a][name] if is_index(name) else model['thresholds'][name]
            for scope,mask in [('all_target_year_samples',valid),('distance_filtered',valid&(dist>=b['temporal_buffer_m']))]:
                rows.append(dict(anchor_year=a,year=yr,model=name,scope=scope,threshold=t,**metric(d.label.to_numpy()[mask],score[mask],(score[mask]>=t).astype(int),None if is_index(name) else score[mask])))
            z=d[['sample_id','year','label','x_m','y_m']].copy();z['model']=name;z['anchor_year']=a;z['distance_to_anchor_training_m']=dist;z['score']=score;z['threshold']=t;z['prediction']=(score>=t).astype(int);detail.append(z)
    save(out,'Frozen_anchor_temporal_metrics.csv',rows);save(out,'Frozen_anchor_point_predictions.csv',pd.concat(detail,ignore_index=True) if detail else pd.DataFrame())
    js(out,'Temporal_status.json',{'status':'computed' if rows else 'no_other_years','anchor_year':a,'distance_m':b['temporal_buffer_m'],'not_temporal_independent_survey':True,'not_LOYO':True,'retrospective_and_prospective_target_years':True})
    return pd.DataFrame(rows)


def raster_products(item,bundle,thresholds,b,out,c,logistic=None,study_area=None):
    """One pass, native grid, same support for all methods, no invented pixels.
    Index rasters are raw float scores. ML rasters are sample-calibrated scores.
    Mask values 0/1/255 (NoData); classification uses the written float32 score.
    """
    out=Path(out);out.mkdir(parents=True,exist_ok=True);year=int(item['year']);names=methods(b)
    cuts={**bundle['thresholds'],**thresholds}; score_names=list(ML_NAMES)+(['Logistic_spectral6'] if logistic is not None else [])+list(b['indexes'])
    path_score={m:out/f'{"Index" if m in b["indexes"] else "WaterProb"}_{m}_{year}.tif' for m in score_names}
    path_mask={m:out/f'WaterMask_{m}_{year}.tif' for m in names}
    support=out/f'CommonSupport_{year}.tif'; disagree=out/f'MethodDisagreementCount_{year}.tif'
    allpaths=list(path_score.values())+list(path_mask.values())+[support,disagree]
    stamp=out/'Raster_manifest.json'
    area_id=study_area.fingerprint if study_area is not None else None
    if stamp.is_file():
        old=json.loads(stamp.read_text())
        if old.get('source_sha256')==item['raster_sha256'] and old.get('fingerprint')==bundle['fingerprint'] and old.get('study_area_sha256')==area_id and old.get('thresholds')==cuts and all(p.is_file() for p in allpaths):
            if all(pipe.sha256(p)==old.get('output_sha256',{}).get(str(p)) for p in allpaths):return old
    tmp=out/'.partial';shutil.rmtree(tmp,ignore_errors=True);tmp.mkdir()
    area={m:0 for m in names};num=0;num_raw=0
    try:
        with rasterio.Env(GDAL_CACHEMAX=geo.GDAL_CACHE_BYTES,GDAL_NUM_THREADS='1'), rasterio.open(item['raster']) as src, ExitStack() as stack:
            if study_area is not None:
                study_area.check_grid(src)
            def openwriter(p,dtype,nodata):return stack.enter_context(rasterio.open(tmp/p.name,'w',**geo._output_profile(src,dtype,nodata)))
            sw={m:openwriter(p,'float32',geo.PROB_NODATA) for m,p in path_score.items()};mw={m:openwriter(p,'uint8',255) for m,p in path_mask.items()};sp=openwriter(support,'uint8',255);dw=openwriter(disagree,'uint8',255)
            for m,w in sw.items():w.set_band_description(1,'raw_spectral_index' if m in b['indexes'] else 'sample_calibrated_water_probability');w.update_tags(year=year,method=m)
            dw.update_tags(role='descriptive_minority_vote_count',excluded_duplicate_deployment_rules='areaOtsu',n_votes=sum(not m.endswith('_areaOtsu') for m in names))
            for m,w in mw.items():w.set_band_description(1,'0_land_1_water_255_nodata');w.update_tags(year=year,method=m,threshold=cuts[m],scope='raw_water_classification')
            if study_area is not None:
                for writer in (*sw.values(), *mw.values(), sp, dw):
                    writer.update_tags(study_area_sha256=area_id, spatial_support='study_polygon_and_valid_predictors')
            for window in geo._windows(src.width,src.height,int(c['inference']['window_size'])):
                vals,valid=geo._valid_features(src.read(window=window,masked=True))
                if study_area is not None:
                    valid &= study_area.mask[window.toslices()]
                num_raw+=int(valid.sum());flat=vals.reshape(len(ml.PREDICTORS),-1).T;candidate=np.flatnonzero(valid.ravel());X=flat[candidate];sc,v=index_scores(X,b);sel=candidate[v];num+=len(sel);shape=valid.shape
                scores={m:np.full(valid.size,geo.PROB_NODATA,dtype=np.float32) for m in score_names}
                for idx,score in sc.items():scores[idx][sel]=score[v].astype(np.float32)
                bs=int(c['inference']['batch_size'])
                for k in range(0,len(sel),bs):
                    subset=sel[k:k+bs];ps=ml.predict_methods(bundle,flat[subset]);
                    for m in ML_NAMES:scores[m][subset]=np.asarray(ps[m],np.float32)
                    if logistic is not None:
                        from hanriver_extensions import lr_predict
                        model,cal,_,_,_=logistic
                        Xlr=pd.DataFrame(flat[subset,:6],columns=ml.PREDICTORS[:6])
                        scores['Logistic_spectral6'][subset]=np.asarray(lr_predict(model,cal,Xlr,c['ml']),np.float32)
                votes=np.zeros(len(sel),np.uint8)
                for m in score_names:sw[m].write(scores[m].reshape(shape),1,window=window)
                for m in names:
                    key=m.rsplit('_',1)[0] if is_index(m) else m;mask=np.full(valid.size,255,np.uint8);z=(scores[key][sel].astype(float)>=cuts[m]).astype(np.uint8);mask[sel]=z;area[m]+=int(z.sum());votes+=z if not m.endswith('_areaOtsu') else 0;mw[m].write(mask.reshape(shape),1,window=window)
                sv=np.full(valid.size,255,np.uint8);sv[sel]=1;sp.write(sv.reshape(shape),1,window=window)
                dv=np.full(valid.size,255,np.uint8);dv[sel]=np.minimum(votes,sum(not m.endswith('_areaOtsu') for m in names)-votes);dw.write(dv.reshape(shape),1,window=window)
            pixel_area=abs(src.transform.a*src.transform.e-src.transform.b*src.transform.d)
        if num==0:raise ValueError(f'{year}: no common valid pixels in the configured map domain')
        # Readback native windows: all outputs share support, mask corresponds to score.
        with ExitStack() as stack:
            ref=stack.enter_context(rasterio.open(tmp/support.name));ss={m:stack.enter_context(rasterio.open(tmp/p.name)) for m,p in path_score.items()};ms={m:stack.enter_context(rasterio.open(tmp/p.name)) for m,p in path_mask.items()};ds=stack.enter_context(rasterio.open(tmp/disagree.name))
            check_n=0;counts={m:0 for m in names}
            for window in geo._windows(ref.width,ref.height,256):
                v=ref.read(1,window=window)==1;check_n+=int(v.sum());score={m:r.read(1,window=window,masked=True) for m,r in ss.items()}
                if study_area is not None and np.any(v & ~study_area.mask[window.toslices()]):
                    raise RuntimeError(f'{year}: output support extends outside the study polygon')
                for m,z in score.items():
                    if not np.array_equal(~np.ma.getmaskarray(z),v) or not np.isfinite(z.data[v]).all():raise RuntimeError('Score support readback failed')
                if not np.array_equal(~np.ma.getmaskarray(ds.read(1,window=window,masked=True)),v):raise RuntimeError('Disagreement support readback failed')
                for m,r in ms.items():
                    z=r.read(1,window=window);k=m.rsplit('_',1)[0] if is_index(m) else m
                    if not np.array_equal(z!=255,v) or not np.array_equal(z[v],(score[k].data[v].astype(float)>=cuts[m]).astype(np.uint8)):raise RuntimeError('Mask/score readback failed')
                    counts[m]+=int((z[v]==1).sum())
            if check_n!=num or counts!=area:raise RuntimeError('Raster area conservation failed')
        for p in allpaths:os.replace(tmp/p.name,p)
    finally:shutil.rmtree(tmp,ignore_errors=True)
    result={'year':year,'source_sha256':item['raster_sha256'],'fingerprint':bundle['fingerprint'],'study_area_sha256':area_id,'spatial_support':'study_polygon_and_valid_predictors' if study_area is not None else 'source_image','thresholds':cuts,'areaOtsu_deployment_alias':'sceneOtsu','disagreement_excludes_areaOtsu_aliases':True,'score_paths':{k:str(v) for k,v in path_score.items()},'mask_paths':{k:str(v) for k,v in path_mask.items()},'support':str(support),'disagreement':str(disagree),'valid_pixels':num,'valid_all_11_pixels':num_raw,'excluded_by_index_denominator':num_raw-num,'pixel_area_m2':pixel_area,'water_pixels':area,'output_sha256':{str(p):pipe.sha256(p) for p in allpaths},'readback_verified':True}
    js(out,'Raster_manifest.json',result);return result



def boundary_agreement(rasters,records,b,out):
    """Symmetric distances between method edge-pixel centres, not bank truth.
    Require all neighbours observed; omit artificial data/ROI boundaries.
    Distances are Euclidean in metres; no assertion of independent positional accuracy.
    """
    from scipy.ndimage import binary_erosion, distance_transform_edt
    names=methods(b); rec={(r['year'],r['model']):r for r in records};rows=[]
    comparisons=list(itertools.combinations(names,2))
    kernel=np.array([[0,1,0],[1,1,1],[0,1,0]],bool)
    for yr,meta in rasters.items():
        for scope in ['raw']+(['connected'] if b['connected_gis'] else []):
            with rasterio.open(meta['support']) as ref:
                if ref.width*ref.height>b['max_boundary_pixels']:
                    rows.append(dict(year=yr,scope=scope,status='skipped_explicit_memory_limit'));continue
                valid=ref.read(1)==1;interior=binary_erosion(valid,structure=kernel,border_value=0);pixel_size=abs(ref.transform.a)
            edges={}
            for m in set([x for p in comparisons for x in p]):
                path=meta['mask_paths'][m] if scope=='raw' else rec[(yr,m)]['analysis_mask']
                with rasterio.open(path) as src:z=src.read(1)
                w=z==1;edges[m]=w&~binary_erosion(w,structure=kernel,border_value=0)&interior
            # Keep one EDT at a time to bound memory.
            a2b={}
            for m,edge in edges.items():
                if not edge.any():continue
                dist=distance_transform_edt(~edge,sampling=pixel_size)
                for a,q in comparisons:
                    other=q if a==m else (a if q==m else None)
                    if other is not None and edges[other].any():a2b[other,m]=dist[edges[other]].astype(np.float32)
                del dist
            for a,q in comparisons:
                d,e=a2b.get((a,q)),a2b.get((q,a));row=dict(year=yr,scope=scope,method_a=a,method_b=q,n_edge_a=int(edges[a].sum()),n_edge_b=int(edges[q].sum()),interpretation='intermethod_edge_pixel_disagreement_not_positional_accuracy')
                if d is None or e is None:row['status']='one_or_both_edges_empty'
                else:
                    v=np.r_[d,e];row.update(status='computed',mean_a_to_b_m=float(d.mean()),mean_b_to_a_m=float(e.mean()),symmetric_mean_m=float((d.mean()+e.mean())/2),symmetric_RMSE_m=float(np.sqrt((np.mean(d**2)+np.mean(e**2))/2)),HD95_m=float(max(np.quantile(d,.95),np.quantile(e,.95))),Hausdorff_m=float(max(d.max(),e.max())),pooled_median_m=float(np.median(v)))
                rows.append(row)
    save(out,'Pairwise_boundary_disagreement_m.csv',rows)


def sample_native(path,points):
    if not len(points):return np.empty(0,dtype=float)
    with rasterio.open(path) as src:
        xy=points[['x_m','y_m']].to_numpy(float);rr,cc=rasterio.transform.rowcol(src.transform,xy[:,0],xy[:,1]);rr,cc=np.asarray(rr),np.asarray(cc);good=(rr>=0)&(cc>=0)&(rr<src.height)&(cc<src.width);a=np.full(len(points),np.nan)
        for j,v in zip(np.flatnonzero(good),src.sample(xy[good],indexes=1,masked=True)):
            if not np.ma.getmaskarray(v)[0] and np.isfinite(v.data[0]):a[j]=float(v.data[0])
        return a


def compare_maps(rasters,records,b,out):
    """Common-support area and spatial agreement with fixed comparator; NOT accuracy."""
    rows=[];areas=[];pairrows=[];rec={(r['year'],r['model']):r for r in records};names=methods(b)
    for year,meta in rasters.items():
        for scope in ('raw','connected'):
            masks={m:(meta['mask_paths'][m] if scope=='raw' else rec[(year,m)]['analysis_mask']) for m in names}
            if scope=='connected' and not b['connected_gis']:continue
            with ExitStack() as stack:
                rr={m:stack.enter_context(rasterio.open(p)) for m,p in masks.items()};ref=rr[names[0]];counts={m:0 for m in names};pairs=list(itertools.combinations(names,2));ct={p:np.zeros(4,dtype=np.int64) for p in pairs};n=0
                for window in geo._windows(ref.width,ref.height,256):
                    zz={m:r.read(1,window=window) for m,r in rr.items()};v=zz[names[0]]!=255
                    if any(not np.array_equal(z!=255,v) for z in zz.values()):raise RuntimeError('Map support differs among methods')
                    n+=int(v.sum())
                    for m,z in zz.items():counts[m]+=int((z[v]==1).sum())
                    for a,z in pairs:ct[a,z]+=np.bincount(2*zz[a][v]+zz[z][v],minlength=4)
                ha=meta['pixel_area_m2']/10000
                for m in names:areas.append(dict(year=year,model=m,scope=scope,common_support_ha=n*ha,mapped_water_ha=counts[m]*ha,water_pixels=counts[m]))
                for (a,z),(tn,fp,fn,tp) in ct.items():pairrows.append(dict(year=year,scope=scope,method_a=a,method_b=z,shared_water_ha=tp*ha,a_only_water_ha=fn*ha,b_only_water_ha=fp*ha,symmetric_difference_ha=(fp+fn)*ha,water_IoU=tp/(tp+fp+fn) if tp+fp+fn else np.nan,agreement=(tn+tp)/n,interpretation='intermethod_agreement_not_reference_accuracy'))
    save(out,'Mapped_water_area_by_year_method.csv',areas);save(out,'Pairwise_map_agreement.csv',pairrows)
    boundary_agreement(rasters,records,b,out)
    return pd.DataFrame(areas),pd.DataFrame(pairrows)


def map_point_diagnostics(points,frames,rasters,records,b,out,external=False):
    """Same sites across all methods. Full-fit development maps are descriptive.
    External file is never used for training. Spatial separation is audited but
    exact dates, independent annotation and probability sampling need evidence.
    """
    names=methods(b);rows=[];details=[];audit=[];rec={(r['year'],r['model']):r for r in records}
    for yr,g0 in points.groupby('year'):
        if yr not in rasters:
            audit.append(dict(year=yr,n_input=len(g0),status='no_raster_for_year'));continue
        g=g0.copy().reset_index(drop=True);meta=rasters[yr]
        dist=cKDTree(frames[yr][['x_m','y_m']].to_numpy(float)).query(g[['x_m','y_m']].to_numpy(float))[0]
        g['distance_to_training_m']=dist
        # Deduplicate by raster pixel; contradictory reference pixels are excluded, not majority-voted.
        with rasterio.open(meta['support']) as src:
            rr,cc=rasterio.transform.rowcol(src.transform,g.x_m,g.y_m);g['pixel_row']=rr;g['pixel_col']=cc
        conflict=g.groupby(['pixel_row','pixel_col']).label.transform('nunique')>1;dupe=g.duplicated(['pixel_row','pixel_col']);support=sample_native(meta['support'],g)==1
        valid=~conflict&~dupe&support;status=np.select([conflict,dupe,~support],['conflicting_pixel_labels','duplicate_pixel','outside_common_support'],default='eligible');g['status']=status
        audit.extend(g[['sample_id','year','label','pixel_row','pixel_col','distance_to_training_m','status']].to_dict('records'))
        for scope,mask in [('all_valid',valid),('spatially_separated',valid&(dist>=b['external_min_distance_m']))]:
            d=g.loc[mask].copy();
            for m in names:
                key=m.rsplit('_',1)[0] if is_index(m) else m;s=sample_native(meta['score_paths'][key],d);p=sample_native(meta['mask_paths'][m],d)
                if not (np.isfinite(s).all() and np.isin(p,[0,1]).all()):raise RuntimeError('Common point support failure')
                rows.append(dict(year=yr,model=m,scope=scope,map_scope='raw',evidence='external_user_supplied_unverified_provenance' if external else 'full_fit_development_descriptive',**metric(d.label,s,p.astype(int),None if is_index(m) else s)))
                z=d[['sample_id','year','label','x_m','y_m','distance_to_training_m']].copy();z['model']=m;z['scope']=scope;z['score']=s;z['prediction']=p;z['error_type']=np.select([(z.label==0)&(p==0),(z.label==1)&(p==1),(z.label==0)&(p==1)],['TN','TP','FP'],default='FN');details.append(z)
                if b['connected_gis']:
                    r=sample_native(rec[(yr,m)]['analysis_mask'],d)
                    if not np.isin(r,[0,1]).all():raise RuntimeError('Connected mask support failure')
                    mm=metric(d.label,s,r.astype(int),None);mm.update({k:np.nan for k in ('ROC_AUC','Average_Precision','Brier','LogLoss','ECE_5bins')});rows.append(dict(year=yr,model=m,scope=scope,map_scope='seed_connected',evidence='target_definition_may_differ_from_physical_water',**mm))
    save(out,'Map_point_accuracy.csv',rows);save(out,'Map_point_audit.csv',audit);save(out,'Map_point_details.csv',pd.concat(details,ignore_index=True) if details else pd.DataFrame())
    js(out,'Reference_scope.json',{'external_file':b['external_reference_csv'] if external else None,'external_provenance_user_note':b['external_reference_note'] if external else None,'independence_established_by_code':False,'distance_filter_m':b['external_min_distance_m'],'area_adjusted':False,'boundary_positional_accuracy':False,'connected_mask_is_different_target':True})
    return pd.DataFrame(rows)


def spatial_errors(d,frames,b,out):
    """OOF errors, not full-fit map errors. Stratify with reference-independent
    spectral agreement and fixed 1.5-km blocks, not a predicted bank as truth.
    """
    parts=[]
    for yr,frame in frames.items():
        sc,_=index_scores(frame,b);x=frame[['sample_id','year']].copy();
        for k,s in sc.items():x[k]=s
        if {'NDWI','MNDWI'}<=set(sc):x['spectral_stratum']=np.where((sc['NDWI']>=0)==(sc['MNDWI']>=0),'indices_agree_at_zero','indices_disagree_at_zero')
        else:x['spectral_stratum']='not_available'
        parts.append(x)
    joined=d.merge(pd.concat(parts,ignore_index=True),on=['year','sample_id'],validate='many_to_one');joined['error_type']=np.select([(joined.label==0)&(joined.prediction==0),(joined.label==1)&(joined.prediction==1),(joined.label==0)&(joined.prediction==1)],['TN','TP','FP'],default='FN');joined['correct']=(joined.label==joined.prediction).astype(int)
    joined['block_id']=np.floor(joined.x_m/b['bootstrap_block_m']).astype(int).astype(str)+':'+np.floor(joined.y_m/b['bootstrap_block_m']).astype(int).astype(str)
    save(out,'OOF_error_points.csv',joined);save(out,'Error_by_spectral_stratum.csv',metrics_table(joined,('year','model','spectral_stratum')))
    block=joined.groupby(['year','model','block_id','error_type']).size().unstack(fill_value=0).reindex(columns=['TN','FP','FN','TP'],fill_value=0).reset_index();block['n']=block[['TN','FP','FN','TP']].sum(axis=1);block['error_fraction']=(block.FP+block.FN)/block.n;save(out,'OOF_error_by_spatial_block.csv',block)
    import geopandas as gpd
    path=Path(out)/'OOF_errors.gpkg';path.unlink(missing_ok=True);gpd.GeoDataFrame(joined,geometry=gpd.points_from_xy(joined.x_m,joined.y_m),crs='EPSG:32649').to_file(path,driver='GPKG',layer='oof_errors',index=False)
    return joined


def paired_transitions(d,out):
    """At coordinates rounded to 0.01 m across years, not area-adjusted.
    Only actual labelled gain/loss allows detection metrics; otherwise NA.
    """
    x=d.copy();x['site']=x.x_m.round(2).astype(str)+':'+x.y_m.round(2).astype(str);years=sorted(x.year.unique());rows=[]
    for m,z in x.groupby('model'):
        for a,c in sorted(set(zip(years[:-1],years[1:]))|({(years[0],years[-1])} if len(years)>1 else set())):
            l=z[z.year==a];r=z[z.year==c];l=l[~l.site.duplicated(False)];r=r[~r.site.duplicated(False)];j=l.merge(r,on='site',suffixes=('_a','_b'));truth=2*j.label_a.to_numpy(int)+j.label_b.to_numpy(int);pred=2*j.prediction_a.to_numpy(int)+j.prediction_b.to_numpy(int);cm=np.bincount(4*truth+pred,minlength=16).reshape(4,4)
            v=dict(model=m,year_a=a,year_b=c,n=len(j),n_reference_gain=int(cm[1].sum()),n_reference_loss=int(cm[2].sum()),OA=float((truth==pred).mean()) if len(j) else np.nan,status='computed' if len(j) else 'no_common_sites')
            for k,lab in enumerate(('stable_land','gain','loss','stable_water')):
                den=cm[k].sum()+cm[:,k].sum();v['F1_'+lab]=2*cm[k,k]/den if cm[k].sum()>0 and den else np.nan
            rows.append(v)
    save(out,'Paired_site_transition_OOF.csv',rows)


def draw_water_disagreement(ax, first, second, study_area):
    """Display disagreement on SONGHAN without painting the outside as missing data."""
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    with rasterio.open(first) as left, rasterio.open(second) as right:
        study_area.check_grid(right)
        window, extent = study_area.display_window(left)
        inside = study_area.mask[window.toslices()]
        u, v = left.read(1, window=window), right.read(1, window=window)
    valid = inside & (u != 255) & (v != 255)
    codes = np.full(inside.shape, 4, dtype=np.uint8)
    codes[valid] = 2 * u[valid] + v[valid]
    colors = ['#f1eee8', '#E69F00', '#CC6677', '#2686ae', '#bdbdbd']
    labels = ['Both land', 'MNDWI_opt only', 'CatBoost only', 'Both water',
              'No common\nobservation support']
    ax.imshow(np.ma.array(codes, mask=~inside), extent=extent, interpolation='nearest',
              cmap=ListedColormap(colors), norm=BoundaryNorm(np.arange(-.5, 5), 5))
    study_area.draw_outline(ax)
    west_padding = .14 * (extent[1] - extent[0])
    ax.set(xlim=(extent[0] - west_padding, extent[1]), ylim=extent[2:], aspect='equal',
           xlabel='Easting (km)', ylabel='Northing (km)')
    add_legend(ax, handles=[Patch(facecolor=c, edgecolor='none', label=l)
                           for c, l in zip(colors, labels)], fontsize=7.5)


def figures(annual,macro,pooled,delta,sens,errors,temporal,rasters,area,b,out,*,study_area):
    if not b['make_figures']:return
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    from matplotlib.colors import ListedColormap,BoundaryNorm
    from matplotlib.lines import Line2D
    out=Path(out);out.mkdir(parents=True,exist_ok=True);dpi=int(b['figure_dpi']);names=methods(b)
    mpl.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
    color={m:c for m,c in zip((*ML_NAMES,'Logistic_spectral6'),['#0072B2','#D55E00','#009E73','#777777','#6A3D9A','#332288'])};color.update({f'{i}_{r}':c for i,c in zip(b['indexes'],['#E69F00','#56B4E9','#8C564B','#CC79A7']) for r in (*RULES,'sceneOtsu','areaOtsu')})
    ls={'zero':':','otsu':'--','opt':'-','sceneOtsu':'-.','areaOtsu':(0,(5,2,1,2))}
    def style(m):return dict(color=color.get(m,'#555555'),linestyle=ls.get(m.rsplit('_',1)[-1],'-'))
    def savefig(fig,name):
        place_legends(fig)
        fig.savefig(out/(name+'.png'),dpi=dpi,bbox_inches='tight',facecolor='white');fig.savefig(out/(name+'.pdf'),bbox_inches='tight',facecolor='white');fig.savefig(out/(name+'.tiff'),dpi=dpi,bbox_inches='tight',facecolor='white',pil_kwargs={'compression':'tiff_lzw'});plt.close(fig)
    # Figures selected for main manuscript; complete yearly confusion counts in CSV.
    order=macro.sort_values('F1_water').model.tolist();fig,axs=plt.subplots(1,3,figsize=(12,max(5.4,len(names)*.27)),sharey=True)
    for ax,k in zip(axs,['F1_water','IoU_water','ROC_AUC']):
        v=macro.set_index('model').loc[order,k];ax.barh(order,v,color=[color[m] for m in order]);ax.set(xlim=(0,1.05),xlabel=k.replace('_',' '));ax.grid(axis='x',alpha=.2)
    savefig(fig,'Fig03_Macro_performance')
    fig,axs=plt.subplots(1,2,figsize=(12,max(5.5,len(names)*.27)),sharey=True)
    for ax,k in zip(axs,['F1_water','ROC_AUC']):
        h=annual.pivot(index='model',columns='year',values=k).reindex(names);im=ax.imshow(h,aspect='auto',vmin=0.4,vmax=1,cmap='viridis');ax.set(xticks=range(len(h.columns)),xticklabels=h.columns,yticks=range(len(h.index)),yticklabels=h.index,title=k.replace('_',' '));ax.tick_params(axis='x',rotation=45)
        for i,j in np.ndindex(h.shape):ax.text(j,i,f'{h.iloc[i,j]:.2f}',ha='center',va='center',fontsize=6,color='white' if h.iloc[i,j]<.73 else 'black')
    fig.colorbar(im,ax=axs.ravel().tolist(),fraction=.02);savefig(fig,'Fig04_Annual_heatmap')
    # Unique index ranking curves (threshold variants have identical ROC/PR scores).
    show=[m for m in (*ML_NAMES,'Logistic_spectral6',*[f'{i}_opt' for i in b['indexes']]) if m in methods(b)]
    for year,g in errors.groupby('year'):
        fig,axs=plt.subplots(1,2,figsize=(9,3.8))
        for m in show:
            q=g[g.model==m];f,t,_=roc_curve(q.label,q.score);pr,re,_=precision_recall_curve(q.label,q.score);axs[0].plot(f,t,label=f'{m} ({roc_auc_score(q.label,q.score):.3f})',**style(m));axs[1].plot(re,pr,label=f'{m} ({average_precision_score(q.label,q.score):.3f})',**style(m))
        axs[0].plot([0,1],[0,1],ls=':',color='gray');axs[1].axhline(g[g.model==show[0]].label.mean(),ls=':',color='gray');axs[0].set(xlabel='False-positive rate',ylabel='True-positive rate');axs[1].set(xlabel='Water recall',ylabel='Water precision');
        for ax in axs:
            ax.set(xlim=(0,1),ylim=(0,1.02));ax.grid(alpha=.15)
            add_legend(ax, fontsize=7, preferred='lower right' if ax is axs[0] else 'lower left',
                       dock_title='ROC curves' if ax is axs[0] else 'Precision–recall curves')
        savefig(fig,f'FigS_ROC_PR_{year}')
    fig,axs=plt.subplots(1,2,figsize=(10,4.5),sharey=True);v=macro.set_index('model').loc[order];
    for ax,ss,title in [(axs[0],[m for m in order if is_index(m)],'Spectral rules'),(axs[1],[m for m in order if not is_index(m)],'Machine learning')]:
        for m in ss:ax.scatter(v.loc[m,'Recall_water'],v.loc[m,'Precision_water'],c=color[m],s=27,marker={'zero':'s','otsu':'^','opt':'o','sceneOtsu':'D','areaOtsu':'P'}.get(m.rsplit('_',1)[-1],'o'),label=m)
        ax.set(xlabel='Mean annual water recall',ylabel='Mean annual water precision',title=title,xlim=(0,1.02),ylim=(0,1.02));ax.grid(alpha=.2)
        add_legend(ax, fontsize=7, ncol=2 if len(ss)>10 else 1, preferred='lower left')
    fig.tight_layout();savefig(fig,'Fig05_Omission_commission_tradeoff')
    if len(delta):
        q=delta[(delta.scope=='macro_equal_years')&(delta.metric=='F1_water')&(delta.method.isin(['CatBoost','SpatialStack']))&(delta.baseline.isin(['NDWI_opt','MNDWI_opt','AWEI_nsh_opt','AWEI_sh_opt','AWEI_nsh_sceneOtsu','AWEI_sh_sceneOtsu']))].copy();q['pair']=q.method+' − '+q.baseline;q=q.sort_values('delta');fig,ax=plt.subplots(figsize=(8,max(5.5,len(q)*.20)));p=np.arange(len(q));ax.scatter(q.delta,p,color='#0072B2');good=q.ci_low.notna()&q.ci_high.notna();ax.hlines(p[good],q.loc[good,'ci_low'],q.loc[good,'ci_high'],color='#0072B2');ax.axvline(0,color='gray',ls='--');ax.set(yticks=p,yticklabels=q.pair,xlabel='Difference in mean annual F1 (conditional 95% CI)');savefig(fig,'Fig06_Paired_effect_sizes')
    if len(sens):
        q=sens.groupby(['model','offset_from_training_threshold']).F1_water.mean().reset_index();fig,axs=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True);
        for ax,i in zip(axs.flat,b['indexes']):
            for m,g in q[q.model.str.startswith(i+'_')].groupby('model'):
                ax.plot(g.offset_from_training_threshold,g.F1_water,'o',ms=3,label=m.rsplit('_',1)[-1],**style(m))
            ax.set(title=i,xlabel='Raw-index threshold offset',ylabel='Mean annual water F1');ax.axvline(0,color='gray',ls=':')
            add_legend(ax, fontsize=7, preferred='lower right')
        fig.suptitle('Descriptive outer-test threshold sensitivity (not threshold selection)');fig.tight_layout();savefig(fig,'Fig07_Threshold_sensitivity')
    if len(temporal):
        fig,axs=plt.subplots(1,2,figsize=(10,4),sharey=True)
        for ax,scope in zip(axs,['all_target_year_samples','distance_filtered']):
            for m,g in temporal[(temporal.scope==scope)&temporal.model.isin(show)].groupby('model'):ax.plot(g.year,g.F1_water,'o',ms=3,label=m,**style(m))
            ax.set(xlabel='Target year',ylabel='Water F1',title=scope.replace('_',' '),ylim=(0,1.02));ax.tick_params(axis='x',rotation=45)
        handles, labels = axs[0].get_legend_handles_labels()
        add_shared_legend(fig, handles, labels, fontsize=8, ncol=4)
        savefig(fig,'Fig08_Frozen_temporal_transfer')
    # Restrict the viewport to SONGHAN while keeping the exported native grid.
    cmap=ListedColormap(['#f0eee9','#2686ae','#bdbdbd'])
    for year in sorted(set(rasters)&set(b['map_years'])):
        meta=rasters[year];shown=[m for m in ['NDWI_zero','NDWI_opt','MNDWI_zero','MNDWI_opt','AWEI_nsh_opt','AWEI_nsh_sceneOtsu','AWEI_sh_opt','AWEI_sh_sceneOtsu','CatBoost','SpatialStack','Uniform','Logistic_spectral6'] if m in names];ncol=4;nrow=math.ceil(len(shown)/ncol);fig,axs=plt.subplots(nrow,ncol,figsize=(11,3.7*nrow),squeeze=False)
        for ax,m in zip(axs.flat,shown):
            with rasterio.open(meta['mask_paths'][m]) as src:
                window, extent = study_area.display_window(src)
                inside = study_area.mask[window.toslices()]
                data = src.read(1, window=window)
            z = np.ma.array(np.where(data == 255, 2, data), mask=~inside)
            ax.imshow(z,extent=extent,cmap=cmap,norm=BoundaryNorm([-.5,.5,1.5,2.5],3),
                      interpolation='nearest')
            study_area.draw_outline(ax)
            ax.set(title=m,xlabel='Easting (km)',ylabel='Northing (km)',aspect='equal',
                   xlim=extent[:2],ylim=extent[2:]);ax.tick_params(labelsize=7)
        for ax in list(axs.flat)[len(shown):]:ax.set_visible(False)
        add_shared_legend(fig, [Line2D([0],[0],marker='s',linestyle='',color=c,label=l)
                               for c,l in [('#f0eee9','Land'),('#2686ae','Mapped water'),
                                           ('#bdbdbd','No common observation support')]])
        fig.tight_layout();savefig(fig,f'Fig09_River_water_maps_{year}')
        a,z = 'CatBoost','MNDWI_opt'
        fig,ax = plt.subplots(figsize=(5.4,6.6))
        draw_water_disagreement(ax, meta['mask_paths'][a], meta['mask_paths'][z], study_area)
        ax.set_title(f'{a} vs {z}, {year} | SONGHAN')
        fig.tight_layout()
        savefig(fig,f'Fig10_Map_disagreement_{year}')
        q=errors[(errors.year==year)&errors.model.isin([a,z])];fig,axs=plt.subplots(1,2,figsize=(8,5),sharex=True,sharey=True)
        for ax,m in zip(axs,[a,z]):
            t=q[q.model==m]
            for e,col in [('TN','#a9a9a9'),('TP','#2686ae'),('FP','#E69F00'),('FN','#CC6677')]:
                p=t[t.error_type==e];ax.scatter(p.x_m/1000,p.y_m/1000,s=9 if e in ('TN','TP') else 18,c=col,label=f'{e} ({len(p)})',alpha=.8)
            ax.set(xlabel='Easting (km)',ylabel='Northing (km)',title=m);ax.set_aspect('equal')
            add_legend(ax, fontsize=7)
        fig.suptitle(f'Out-of-fold errors in the source reference corridor | {year}')
        savefig(fig,f'Fig11_OOF_error_locations_{year}')
    if len(area):
        fig,ax=plt.subplots(figsize=(8,4));
        for m,g in area[(area.scope=='raw')&area.model.isin(show)].groupby('model'):ax.plot(g.year,g.mapped_water_ha,'o',ms=3,label=m,**style(m))
        ax.set(xlabel='Year',ylabel='Mapped water area (ha; annual common support)')
        add_legend(ax, ncol=2,fontsize=7);savefig(fig,'FigS_Annual_area_comparison')


def reference_samples_figure(points):
    import matplotlib.pyplot as plt

    years = sorted(points.year.unique())
    ncol = min(5, len(years))
    nrow = math.ceil(len(years) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.8*ncol, 4*nrow),
                             sharex=True, sharey=True, squeeze=False)
    for panel, (ax, year) in enumerate(zip(axes.flat, years)):
        yearly = points[points.year == year]
        counts = []
        for label, color, title in [(0,'#aa7950','Land'), (1,'#2686ae','Water')]:
            group = yearly[yearly.label == label]
            counts.append(len(group))
            ax.scatter(group.x_m/1000, group.y_m/1000, c=color, s=5, label=title)
        ax.set_title(f'{year}\nLand {counts[0]}  ·  Water {counts[1]}', fontsize=9)
        ax.set_aspect('equal')
        if panel + ncol >= len(years):
            ax.set_xlabel('Easting (km)')
            ax.tick_params(labelbottom=True)
        if panel % ncol == 0:
            ax.set_ylabel('Northing (km)')
    for ax in list(axes.flat)[len(years):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    add_shared_legend(fig, handles, labels, fontsize=8, ncol=2)
    fig.tight_layout()
    return fig


def extra_figures(oof,annual,pooled,ab,b,out):
    if not b['make_figures']:return
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    out=Path(out);out.mkdir(exist_ok=True,parents=True);dpi=b['figure_dpi'];mpl.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],'font.size':9,'pdf.fonttype':42})
    def savefig(fig,n):
        place_legends(fig)
        fig.savefig(out/(n+'.png'),dpi=dpi,bbox_inches='tight');fig.savefig(out/(n+'.pdf'),bbox_inches='tight');fig.savefig(out/(n+'.tiff'),dpi=dpi,bbox_inches='tight',pil_kwargs={'compression':'tiff_lzw'});plt.close(fig)
    # Equal-year averaged curves for visual display; reported macro AUC/AP are
    # means of exact annual metrics, not areas under interpolated mean curves.
    grid=np.linspace(0,1,201);show=[m for m in (*ML_NAMES,'Logistic_spectral6',*[f'{i}_opt' for i in b['indexes']]) if m in methods(b)]
    fig,axs=plt.subplots(1,2,figsize=(9,4))
    for m in show:
        fprcurves=[];prcurves=[]
        for yr,g in oof[oof.model==m].groupby('year'):
            if g.label.nunique()!=2:continue
            f,t,_=roc_curve(g.label,g.score);pr,re,_=precision_recall_curve(g.label,g.score)
            # Collapse repeated x to the maximal ordinate; interpolation used only for display.
            a=pd.DataFrame({'x':f,'y':t}).groupby('x').y.max();v=pd.DataFrame({'x':re,'y':pr}).groupby('x').y.max()
            fprcurves.append(np.interp(grid,a.index,a.values));prcurves.append(np.interp(grid,v.index,v.values))
        if not fprcurves:continue
        q=annual[annual.model==m];axs[0].plot(grid,np.mean(fprcurves,axis=0),label=f'{m} ({q.ROC_AUC.mean():.3f})');axs[1].plot(grid,np.mean(prcurves,axis=0),label=f'{m} ({q.Average_Precision.mean():.3f})')
    axs[0].plot([0,1],[0,1],ls=':',color='gray');axs[0].set(xlabel='False-positive rate',ylabel='True-positive rate');axs[1].set(xlabel='Water recall',ylabel='Water precision')
    for ax in axs:
        ax.set(xlim=(0,1),ylim=(0,1.02));ax.grid(alpha=.15)
        add_legend(ax, fontsize=7, preferred='lower right' if ax is axs[0] else 'lower left',
                   dock_title='ROC curves' if ax is axs[0] else 'Precision–recall curves')
    fig.tight_layout();savefig(fig,'Fig02_Mean_annual_ROC_PR_display')
    fig,axs=plt.subplots(1,2,figsize=(9,3.9))
    axs[0].plot([0,1],[0,1],'--',color='gray')
    for m in [x for x in (*ML_NAMES,'Logistic_spectral6') if x in set(oof.model)]:
        g=oof[oof.model==m];cal=pd.DataFrame(rep._calibration_rows(g.label,g.probability));axs[0].plot(cal.mean_probability,cal.observed_water_fraction,'o-',ms=3,label=m)
        q=annual[annual.model==m];axs[1].plot(q.year,q.Brier,'o-',ms=3,label=m)
    axs[0].set(xlabel='Mean predicted probability',ylabel='Observed water fraction (sample)',title='Pooled descriptive reliability');axs[1].set(xlabel='Year',ylabel='Brier score',title='Annual spatial OOF')
    handles, labels = axs[1].get_legend_handles_labels()
    add_shared_legend(fig, handles, labels, fontsize=8, ncol=3)
    fig.tight_layout();savefig(fig,'FigS_ML_calibration')
    points = oof.drop_duplicates(['year','sample_id'])
    savefig(reference_samples_figure(points),'Fig01_Reference_samples')
    show=[m for m in ['NDWI_zero','NDWI_opt','MNDWI_zero','MNDWI_opt','AWEI_nsh_opt','AWEI_nsh_sceneOtsu','AWEI_sh_opt','AWEI_sh_sceneOtsu','CatBoost','SpatialStack','Uniform','Logistic_spectral6'] if m in set(pooled.model)];ncol=min(4,len(show));nrow=math.ceil(len(show)/ncol);fig,axs=plt.subplots(nrow,ncol,figsize=(2.7*ncol,2.6*nrow),squeeze=False)
    for ax,m in zip(axs.flat,show):
        a=pooled.set_index('model').loc[m];cm=np.array([[a.TN,a.FP],[a.FN,a.TP]],int);f=cm/cm.sum(axis=1,keepdims=True);ax.imshow(f,vmin=0,vmax=1,cmap='Blues');
        for i,j in np.ndindex(cm.shape):ax.text(j,i,f'{cm[i,j]}\n{f[i,j]:.1%}',ha='center',va='center',color='white' if f[i,j]>.55 else 'black')
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Land','Water'],yticklabels=['Land','Water'],xlabel='Predicted',ylabel='Reference',title=m)
    for ax in list(axs.flat)[len(show):]:ax.set_visible(False)
    fig.tight_layout();savefig(fig,'FigS_Pooled_confusion_descriptive')
    if len(ab):
        fig,axs=plt.subplots(1,2,figsize=(8,3.5),sharey=True)
        for ax,k in zip(axs,['F1_water','ROC_AUC']):
            for m,g in ab.groupby('model'):ax.plot(g.year,g[k],marker='o',ms=3,label=m)
            ax.set(xlabel='Year',ylabel=k.replace('_',' '),ylim=(0,1.02))
        handles, labels = axs[0].get_legend_handles_labels()
        add_shared_legend(fig, handles, labels, fontsize=8, ncol=3)
        fig.tight_layout();savefig(fig,'FigS_CatBoost_feature_ablation')

