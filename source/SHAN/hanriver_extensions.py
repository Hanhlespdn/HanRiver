"""Shared V14 extension methods, integrated from the supplied V13 notebook."""
from __future__ import annotations
import argparse, hashlib, json, math, os, time, warnings
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
import rasterio
from scipy.spatial import cKDTree
from scipy.ndimage import convolve
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hanriver_ml as ml
import hanriver_benchmark as bm
import hanriver_geo as geo
import hanriver_pipeline as pipe
from hanriver_legend import add_legend, add_shared_legend, place_legends

VERSION='HanRiver_V14_Unified_20261204'
INDEXES=('NDWI','MNDWI','AWEI_nsh','AWEI_sh')
BASE=tuple(bm.methods(bm.DEFAULT_BENCH))
ML=tuple(bm.ML_NAMES)+('Logistic_spectral6',)
NEW=tuple(f'{i}_{r}' for i in INDEXES for r in ('sceneOtsu','areaOtsu'))+('AWEI_sh_zero','AWEI_sh_otsu','AWEI_sh_opt','Logistic_spectral6')
ALL=BASE+NEW
KEY=['year','sample_id']
DEFAULT=dict(max_raster_pixels=3000000,otsu_bins=256,n_jobs=2,bootstrap_reps=2000,bootstrap_blocks=[1000.,1500.,2000.,3000.],min_bootstrap_blocks=6,strict_buffers=[300.],strict_folds=4,strict_inner_folds=3,strict_candidates=3,strict_iterations=160,strict_origin_shifts=[[0.,0.]],forward=True,forward_start=2021,make_maps=True,connected_maps=True,export_vectors=True,figure_dpi=600,external_min_distance_m=300.,external_csv='',external_note='',seed=42)


def sha(p): return pipe.sha256(Path(p))
def jread(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(path, d):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);pipe.write_csv(p,pd.DataFrame(d))
def js(path,d):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);pipe.write_json(p,d)
def read(p): return pd.read_csv(p,dtype={'sample_id':str},float_precision='round_trip')
def checked_checkpoint_rows(z, expected, names):
    """CSV checkpoint must represent precisely the same held-out observations.
    Pandas float round-trip parser preserves binary64 values; canonicalize verified
    metadata to the in-memory original. Do not round scores or thresholds.
    """
    names=set(names);z=z.copy();z['sample_id']=z.sample_id.astype(str)
    ref=expected[KEY+['label','x_m','y_m']].copy();ref['sample_id']=ref.sample_id.astype(str)
    if len(z)!=len(ref)*len(names) or z.duplicated(KEY+['model']).any() or set(z.model)!=names or set(map(tuple,z[KEY].to_numpy()))!=set(map(tuple,ref[KEY].to_numpy())):raise ValueError('Checkpoint held-out key/method mismatch')
    check=z[KEY+['label','x_m','y_m']].merge(ref,on=KEY,suffixes=('_saved','_ref'),validate='many_to_one')
    if not np.array_equal(check.label_saved,check.label_ref) or not np.allclose(check[['x_m_saved','y_m_saved']],check[['x_m_ref','y_m_ref']],rtol=0,atol=1e-7):raise ValueError('Checkpoint reference mismatch')
    for k in ('label','x_m','y_m'):z[k]=check[k+'_ref'].to_numpy()
    if not np.isfinite(z[['score','threshold']]).all().all() or not np.array_equal(z.prediction.to_numpy(),(z.score>=z.threshold).astype(int).to_numpy()):raise ValueError('Checkpoint score/threshold mismatch')
    return z


def grid(src): return (str(src.crs),src.width,src.height,tuple(src.transform))
def scores_from_frame(d, b):
    q,ok=bm.index_scores(d,{**b,'indexes':list(INDEXES[:3])});q['AWEI_sh']=d.Blue.to_numpy()+2.5*d.Green.to_numpy()-1.5*(d.NIR.to_numpy()+d.SWIR1.to_numpy())-.25*d.SWIR2.to_numpy()
    if not ok.all() or not all(np.isfinite(v).all() for v in q.values()):raise ValueError('Nonfinite scores on common support')
    return q


def scene(yr,d,item,c,b):
    """Read the original native predictor raster; no prior V12/V13 run needed."""
    with rasterio.open(item['raster']) as src:
        if src.width*src.height>c['max_raster_pixels']:raise MemoryError('Native raster exceeds max_raster_pixels; no automatic downsampling')
        g=grid(src);transform=src.transform;profile=src.profile.copy()
        if g[0]!='EPSG:32649' or transform.b!=0 or transform.d!=0:raise ValueError('Unexpected native grid')
        vals,raw=geo._valid_features(src.read(masked=True))
    flat=vals.reshape(len(ml.PREDICTORS),-1).T
    candidate=np.flatnonzero(raw.ravel());score,ok=bm.index_scores(flat[candidate],{**b,'indexes':list(INDEXES)})
    sel=candidate[ok];v=np.zeros(raw.size,bool);v[sel]=True;v=v.reshape(raw.shape)
    if not v.any():raise ValueError('No common spectral support')
    sc={}
    for i in INDEXES:
        q=np.full(raw.size,np.nan,np.float32);q[sel]=score[i][ok].astype(np.float32);sc[i]=q.reshape(raw.shape)
    rr=d.raster_row.to_numpy(int);cc=d.raster_col.to_numpy(int)
    if not v[rr,cc].all():raise ValueError('Reference points outside common spectral support')
    ps=scores_from_frame(d,b)
    for i in INDEXES:
        if not np.allclose(ps[i],sc[i][rr,cc],rtol=5e-5,atol=2e-5):raise ValueError(f'{yr} {i} raster/point score mismatch')
    vr,vc=np.where(v);x,y=rasterio.transform.xy(transform,vr,vc,offset='center');xy=np.column_stack([x,y])
    values={i:sc[i][v] for i in INDEXES};cuts={i:bm.otsu(values[i],int(c['otsu_bins']))[0] for i in INDEXES}
    q=np.where(v,sc['AWEI_nsh'],0.).astype(float);k=np.ones((3,3),float);n=convolve(v.astype(float),k,mode='constant',cval=0);su=convolve(q,k,mode='constant',cval=0);sq=convolve(q*q,k,mode='constant',cval=0)
    mu=np.divide(su,n,out=np.zeros_like(su),where=n>0);sd=np.sqrt(np.maximum(0,np.divide(sq,n,out=np.zeros_like(sq),where=n>0)-mu**2))
    context=d[KEY+['label','n_obs']].copy();context['local_AWEI_nsh_SD_3x3']=np.where(n[rr,cc]>=5,sd[rr,cc],np.nan);context['local_valid_neighbors']=n[rr,cc].astype(int)
    return dict(values=values,valid=v,xy=xy,thresholds=cuts,context=context,grid=g,predictor_path=item['raster'])


def split_rows(frame,split,repeat,fold,name,score,cut,prob=False):
    z=bm.frame_predictions(frame,split,repeat,fold,name,score,cut,score if prob else None)
    return z


def logistic(train,c,shift,seed):
    """Regularized linear baseline, standardized inside inner train only."""
    y=train.label.to_numpy(int); feats=ml.PREDICTORS[:6]
    splits,audit=ml._spatial_splits(train,c,c['inner_folds'],shift,seed,{'scope':'logistic_inner'})
    choices=[.1,1.,10.];best=None;rows=[]
    def model(C):return make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=2000,random_state=seed))
    with threadpool_limits(limits=c['n_jobs']):
        for C in choices:
            p=np.full(len(train),np.nan);auc=[]
            for s in splits:
                tr,te=s['train'],s['test'];m=model(C).fit(train.iloc[tr][feats],y[tr]);p[te]=m.predict_proba(train.iloc[te][feats])[:,1];auc.append(roc_auc_score(y[te],p[te]))
            if not np.isfinite(p).all():raise AssertionError('Incomplete logistic inner OOF')
            key=(float(np.mean(auc)),-float(np.mean((p-y)**2)),-C);rows.append(dict(C=C,inner_auc=key[0],inner_brier=-key[1]))
            if best is None or key>best[0]:best=(key,C,p.copy())
        _,C,p=best;cal=ml._fit_sigmoid(y,p);t=ml._threshold(y,ml._apply_sigmoid(cal,p));m=model(C).fit(train[feats],y)
    return m,cal,t,C,pd.DataFrame(rows)


def lr_predict(m,cal,d,c):
    with threadpool_limits(limits=c['n_jobs']):return ml._apply_sigmoid(cal,m.predict_proba(d[ml.PREDICTORS[:6]])[:,1])


def design_annual(frames,effective,repeated):
    plans={};audits=[]
    for yr,d in frames.items():
        eff=ml._normalise_config(pipe.year_config(effective,yr));d=ml._validate_data(d)
        plan,audit=ml._build_spatial_design(d,eff);audit['year']=yr;audits.append(audit);plans[yr]=(d,eff,plan)
        for r,shift,splits,_ in plan:
            for s in splits:
                q=repeated[(repeated.year==yr)&(repeated.repeat==r)&(repeated.fold==s['fold'])&(repeated.model=='CatBoost')]
                if set(q.sample_id)!=set(d.iloc[s['test']].sample_id):raise ValueError(f'Fold mismatch with base ML OOF {yr}/{r}/{s["fold"]}')
    return plans,pd.concat(audits,ignore_index=True)


def annual_new(yr,plan,scene_info,b,c,out):
    d,eff,design=plan;sc=scores_from_frame(d,b);pieces=[];audit=[];tuning=[]
    for repeat,shift,splits,_ in design:
        for s in splits:
            tr,te=s['train'],s['test'];f=s['fold'];base=out/'checkpoints'/f'annual_{yr}_{repeat}_{f}.csv';ap=base.with_suffix('.audit.csv');tp=base.with_suffix('.tuning.csv')
            if all(p.is_file() for p in (base,ap,tp)):
                old=read(base);a=read(ap);t=read(tp)
                old=checked_checkpoint_rows(old,d.iloc[te],NEW)
                pieces.append(old);audit.extend(a.to_dict('records'));tuning.extend(t.to_dict('records'));continue
            fold_rows=[];a=[];t0=time.perf_counter();groups,ij=ml._block_ids(d[['x_m','y_m']].to_numpy(),eff['block_m'],shift)
            # Exclude entire test blocks and their metric buffer from unlabelled raster training area.
            ok=ml._distance_to_blocks(scene_info['xy'],ij[te],eff['block_m'],shift)>=eff['buffer_m']
            if not ok.any():raise ValueError('No training-area raster pixels')
            for i in INDEXES:
                vals=scene_info['values'][i]; area_cut=bm.otsu(vals[ok],c['otsu_bins'])[0]
                rules=[('sceneOtsu',scene_info['thresholds'][i],'unlabelled_target_image_all_support',len(vals)),('areaOtsu',area_cut,'unlabelled_image_outside_test_blocks_and_buffer',int(ok.sum()))]
                if i=='AWEI_sh':rules.extend([('zero',0.,'fixed',0),('otsu',bm.otsu(sc[i][tr],c['otsu_bins'])[0],'outer_training_samples',len(tr)),('opt',bm.opt_threshold(sc[i][tr],d.label.to_numpy()[tr])[0],'outer_training_labels_BA',len(tr))])
                for r,cut,scope,nfit in rules:
                    name=f'{i}_{r}';fold_rows.append(split_rows(d,s,repeat,f,name,sc[i][te],cut));a.append(dict(year=yr,repeat=repeat,fold=f,model=name,threshold=cut,fit_scope=scope,n_fit=nfit,n_test=len(te)))
            m,cal,cut,C,t=logistic(d.iloc[tr].reset_index(drop=True),eff,shift,eff['seed']+repeat*100003+f*1009)
            score=lr_predict(m,cal,d.iloc[te],eff);fold_rows.append(split_rows(d,s,repeat,f,'Logistic_spectral6',score,cut,True));a.append(dict(year=yr,repeat=repeat,fold=f,model='Logistic_spectral6',threshold=cut,fit_scope='outer_training_nested_spatial_OOF',n_fit=len(tr),n_test=len(te),C=C,seconds=time.perf_counter()-t0));t=t.assign(year=yr,repeat=repeat,fold=f,selected=t.C==C)
            z=pd.concat(fold_rows,ignore_index=True);save(ap,a);save(tp,t);save(base,z);pieces.append(z);audit.extend(a);tuning.extend(t.to_dict('records'))
    return pd.concat(pieces,ignore_index=True),audit,tuning


def aggregate(long,names):
    z=bm.aggregate(long,names);z['decision_scale']=np.where(z.model.isin(ML),'calibrated_probability','raw_index');return z


def metric_table(d,keys=('year','model')):
    rows=[]
    for k,g in d.groupby(list(keys),sort=True):
        if not isinstance(k,tuple):k=(k,)
        pr=g.probability.to_numpy(float) if g.model.iloc[0] in ML else None
        rows.append({**dict(zip(keys,k)),**bm.metric(g.label,g.score,g.prediction,pr)})
    return pd.DataFrame(rows)


def macro_tables(d,out):
    annual=metric_table(d);macro=bm.summarize(annual);save(out/'Accuracy_by_year.csv',annual);save(out/'Accuracy_macro_equal_years.csv',macro);save(out/'Accuracy_pooled_DESCRIPTIVE.csv',metric_table(d,('model',)).assign(interpretation='pooled_descriptive_only'));return annual,macro


def strict_design(frames,c,effective):
    """Crossed holdout: target year excluded in entirety AND target blocks + buffer
    excluded from all remaining years. Fold assignment uses coordinates/counts only.
    """
    all_d=pd.concat(frames.values(),ignore_index=True).sort_values(KEY).reset_index(drop=True)
    plans=[];audit=[];membership=[];xy=all_d[['x_m','y_m']].to_numpy();years=sorted(frames);yy=all_d.label.to_numpy(int)
    for shift_id,shift in enumerate(c['strict_origin_shifts'],1):
        group,ij=ml._block_ids(xy,effective['ml']['block_m'],shift)
        splitter=GroupKFold(n_splits=c['strict_folds']);part=list(splitter.split(xy,groups=group));fold_by_group={}
        for f,(_,test) in enumerate(part,1):
            for g in np.unique(group[test]):fold_by_group[g]=f
        fold=np.array([fold_by_group[g] for g in group]);membership.extend(dict(year=int(r.year),sample_id=r.sample_id,origin=shift_id,group=g,fold=int(f)) for r,g,f in zip(all_d.itertuples(),group,fold))
        for buffer in c['strict_buffers']:
            cfg=ml._normalise_config({**effective['ml'],'buffer_m':float(buffer),'inner_folds':int(c['strict_inner_folds']),'n_candidates':int(c['strict_candidates']),'candidate_iterations':int(c['strict_iterations']),'n_jobs':int(c['n_jobs'])})
            for mode in ['LOYO_space']+(['forward_space'] if c['forward'] else []):
                for yr in years:
                    if mode=='forward_space' and (yr<c['forward_start'] or not any(z<yr for z in years)):continue
                    for f in range(1,c['strict_folds']+1):
                        te=np.flatnonzero((all_d.year.to_numpy()==yr)&(fold==f));before=np.flatnonzero((all_d.year.to_numpy()!=yr) if mode=='LOYO_space' else (all_d.year.to_numpy()<yr));test_blocks=ij[fold==f]
                        dist=ml._distance_to_blocks(xy[before],test_blocks,cfg['block_m'],shift);tr=before[dist>=buffer]
                        record=dict(regime=mode,year=yr,origin=shift_id,fold=f,buffer_m=buffer,n_train=len(tr),n_test=len(te),train_land=int((yy[tr]==0).sum()),train_water=int((yy[tr]==1).sum()),test_land=int((yy[te]==0).sum()),test_water=int((yy[te]==1).sum()),training_years='|'.join(map(str,sorted(all_d.year.iloc[tr].unique()))),min_distance_to_heldout_blocks_m=float(dist[dist>=buffer].min()) if len(tr) else np.nan,status='ready')
                        if not len(te):record['status']='empty_test_fold';audit.append(record);continue
                        if min(record['train_land'],record['train_water'])<cfg['min_train_class']:record['status']='insufficient_training_classes';audit.append(record);continue
                        assert not set(group[tr])&set(group[te]) and yr not in set(all_d.year.iloc[tr])
                        seed=cfg['seed']+100003*shift_id+1009*f+yr*17
                        try:ml._spatial_splits(all_d.iloc[tr].reset_index(drop=True),cfg,cfg['inner_folds'],shift,seed,{'scope':'strict_inner_preflight','year':yr,'fold':f})
                        except ml.SpatialCVError as e:record['status']='infeasible_inner_spatial_design';record['reason']=str(e);audit.append(record);continue
                        audit.append(record);plans.append((mode,yr,shift_id,shift,buffer,f,tr,te,cfg,seed,group))
    return all_d,plans,pd.DataFrame(audit),pd.DataFrame(membership)


def strict_run(all_d,plans,audit,scene_cuts,b,c,out):
    # Do not silently rank incomplete year/regime/buffer/origin designs.
    bad=audit.loc[~audit.status.isin(['ready','empty_test_fold'])];bad_keys=set(map(tuple,bad[['regime','buffer_m','origin']].to_numpy()))
    scores=scores_from_frame(all_d,b);pieces=[];tune=[];fold_audit=[];expected=[]
    for mode,yr,origin,shift,buffer,f,tr,te,cfg,seed,group in plans:
        if (mode,buffer,origin) in bad_keys:continue
        p=out/'checkpoints'/f'{mode}_{buffer:g}_{yr}_{origin}_{f}.csv';tp=p.with_suffix('.tuning.csv');ap=p.with_suffix('.inner.csv')
        if p.is_file() and tp.is_file() and ap.is_file():
            z=read(p)
            z=checked_checkpoint_rows(z,all_d.iloc[te],set(ML)|{f'{i}_{r}' for i in INDEXES for r in ('zero','otsu','opt','sceneOtsu')})
            pieces.append(z);tune.append(read(tp));fold_audit.append(read(ap));continue
        print(f'STRICT {mode} buffer={buffer:g} year={yr} origin={origin} fold={f}',flush=True)
        train=all_d.iloc[tr].reset_index(drop=True);test=all_d.iloc[te];y=train.label.to_numpy();ctx=dict(regime=mode,year=yr,origin=origin,outer_fold=f,buffer_m=buffer)
        layer,t,inn=ml._fit_layer(train,cfg,shift,seed,ctx);prob=ml.predict_methods(layer,test);s={'test':te,'groups':group};rows=[]
        for name,pr in prob.items():rows.append(split_rows(all_d,s,origin,f,name,pr,layer['thresholds'][name],True))
        lr,cal,cut,C,lr_t=logistic(train,cfg,shift,seed);rows.append(split_rows(all_d,s,origin,f,'Logistic_spectral6',lr_predict(lr,cal,test,cfg),cut,True));lr_t=lr_t.assign(**ctx,model='Logistic_spectral6',selected=lr_t.C==C);t=pd.concat([t,lr_t],ignore_index=True,sort=False)
        for i in INDEXES:
            for r,cut in [('zero',0.),('otsu',bm.otsu(scores[i][tr],c['otsu_bins'])[0]),('opt',bm.opt_threshold(scores[i][tr],y)[0]),('sceneOtsu',scene_cuts[yr][i])]:rows.append(split_rows(all_d,s,origin,f,f'{i}_{r}',scores[i][te],cut))
        z=pd.concat(rows,ignore_index=True).assign(regime=mode,buffer_m=buffer);save(tp,t);save(ap,inn);save(p,z);pieces.append(z);tune.append(t);fold_audit.append(inn)
    if not pieces:js(out/'Status.json',{'status':'no_feasible_complete_design','reason':'See preflight; no fallback'});return {}
    long=pd.concat(pieces,ignore_index=True);save(out/'OOF_repeated.csv',long);save(out/'Inner_tuning.csv',pd.concat(tune,ignore_index=True));save(out/'Inner_fold_audit.csv',pd.concat(fold_audit,ignore_index=True));results={}
    for (mode,buffer),g in long.groupby(['regime','buffer_m']):
        # Use common set of feasible origins across every year; if a configured origin failed report it.
        names=sorted(g.model.unique());expected_names=set(ML)|{f'{i}_{r}' for i in INDEXES for r in ('zero','otsu','opt','sceneOtsu')}
        if set(names)!=expected_names:raise AssertionError('Missing strict method')
        yrs=sorted(g.year.unique());required=[z for z in sorted(all_d.year.unique()) if mode=='LOYO_space' or (z>=c['forward_start'] and any(a<z for a in all_d.year.unique()))]
        if yrs!=required:raise AssertionError('Incomplete target years')
        for yr,q in g.groupby('year'):
            if set(q.sample_id)!=set(all_d.loc[all_d.year.eq(yr),'sample_id']):raise AssertionError('Incomplete target-year support')
        u=aggregate(g,names);sub=out/f'{mode}_buffer_{buffer:g}';save(sub/'OOF_unique.csv',u);a,m=macro_tables(u,sub);results[(mode,buffer)]=(u,a,m,sub)
    js(out/'Status.json',{'status':'computed','failed_regime_buffer_origins':[list(k) for k in sorted(bad_keys)],'scope':'LOYO uses other years including future; forward uses only earlier years; sceneOtsu uses unlabelled target image; no independent reference claim'})
    return results


def bootstrap(d,c,out,contrasts=None):
    """Paired, common spatial block draws across all years. Exact weighted AUC
    via block-pair concordance including ties. Pointwise percentile and simultaneous
    centered-max intervals per metric/scale. Conditional on fixed OOF, exploratory.
    """
    names=sorted(d.model.unique());years=sorted(d.year.unique());base=d.drop_duplicates(KEY).sort_values(KEY).reset_index(drop=True)
    index=pd.MultiIndex.from_frame(base[KEY]);p=d.pivot(index=KEY,columns='model',values='prediction').reindex(index)[names].to_numpy(int);s=d.pivot(index=KEY,columns='model',values='score').reindex(index)[names].to_numpy(float);y=base.label.to_numpy(int)
    if not np.isfinite(s).all():raise ValueError('Bootstrap scores missing')
    if contrasts is None:contrasts=[('CatBoost',m) for m in ('NDWI_opt','MNDWI_opt','AWEI_nsh_opt','AWEI_nsh_otsu','AWEI_sh_opt','AWEI_nsh_sceneOtsu','AWEI_sh_sceneOtsu','AWEI_nsh_areaOtsu','Logistic_spectral6','SpatialStack') if m in names]+[(f'{i}_opt',f'{i}_zero') for i in INDEXES if f'{i}_opt' in names and f'{i}_zero' in names]
    contrasts=[(a,b) for a,b in contrasts if a in names and b in names]
    if not contrasts or c['bootstrap_reps']==0:return
    B=int(c['bootstrap_reps']);res=[];audit=[];metrics=('F1_water','IoU_water','BA','ROC_AUC')
    for block_m in c['bootstrap_blocks']:
        gids=np.floor(base[['x_m','y_m']].to_numpy()/block_m).astype(int);_,gi=np.unique(gids,axis=0,return_inverse=True);G=int(gi.max()+1);nblocks=[len(np.unique(gi[base.year.to_numpy()==yr])) for yr in years]
        if G<c['min_bootstrap_blocks'] or min(nblocks)<c['min_bootstrap_blocks']:
            audit.append(dict(block_m=block_m,blocks=G,min_year_blocks=min(nblocks),complete_draws=0,status='too_few_blocks'));continue
        rng=np.random.default_rng(c['seed']);W=rng.multinomial(G,np.full(G,1/G),size=B);W=np.vstack([np.ones(G,int),W]);draws=np.full((B+1,len(years),len(names),4),np.nan)
        for j,yr in enumerate(years):
            take=np.flatnonzero(base.year.to_numpy()==yr);g=gi[take];yy=y[take];pos=np.bincount(g,weights=yy,minlength=G);neg=np.bincount(g,weights=1-yy,minlength=G);P=W@pos;N=W@neg;both=(P>0)&(N>0)
            for k in range(len(names)):
                pp=p[take,k];ss=s[take,k];cnt=np.zeros((G,4));np.add.at(cnt,(g,2*yy+pp),1);tn,fp,fn,tp=(W@cnt).T
                def div(a,b):return np.divide(a,b,out=np.full(len(a),np.nan),where=b>0)
                draws[:,j,k,0]=div(2*tp,2*tp+fp+fn);draws[:,j,k,1]=div(tp,tp+fp+fn);draws[:,j,k,2]=(div(tp,tp+fn)+div(tn,tn+fp))/2
                # One entry C[i,j] per positive block i and negative block j.
                C=np.zeros((G,G));
                for h in np.unique(g[yy==0]):
                    negscores=np.sort(ss[(yy==0)&(g==h)]);z=ss[yy==1];wins=(np.searchsorted(negscores,z,'left')+np.searchsorted(negscores,z,'right'))/2;C[:,h]=np.bincount(g[yy==1],weights=wins,minlength=G)
                draws[:,j,k,3]=div(np.einsum('bi,ij,bj->b',W,C,W,optimize=True),P*N);draws[~both,j,k,:]=np.nan
                if both[0] and not np.isclose(draws[0,j,k,3],roc_auc_score(yy,ss),rtol=0,atol=1e-10):raise AssertionError('Weighted AUC audit failed')
        avg=np.mean(draws,axis=1);D=np.stack([avg[:,names.index(a)]-avg[:,names.index(b)] for a,b in contrasts],axis=1)
        # Require all years and all comparisons within each metric for simultaneous interval.
        for q,met in enumerate(metrics):
            z=D[1:,:,q];obs=D[0,:,q];complete=np.isfinite(z).all(axis=1);n=int(complete.sum());ok=n>=max(20,math.ceil(.8*B));crit=float(np.quantile(np.max(np.abs(z[complete]-obs),axis=1),.95)) if ok else np.nan
            for k,(a,b) in enumerate(contrasts):
                vv=z[:,k];vv=vv[np.isfinite(vv)];lo,hi=np.quantile(vv,[.025,.975]) if len(vv)>=max(20,.8*B) else (np.nan,np.nan)
                res.append(dict(block_m=block_m,blocks=G,n_years=len(years),method=a,baseline=b,metric=met,delta=obs[k],ci_low=lo,ci_high=hi,simultaneous_low=obs[k]-crit,simultaneous_high=obs[k]+crit,valid_draws=len(vv),simultaneous_valid_draws=n,practical_margin_0_01_contained=bool(np.isfinite(lo) and lo>-.01 and hi<.01),interpretation='exploratory_conditional_on_fixed_OOF_not_refit_or_design_based'))
            audit.append(dict(block_m=block_m,blocks=G,min_year_blocks=min(nblocks),metric=met,complete_draws=n,status='ok' if ok else 'insufficient_complete_draws'))
    save(out/'Paired_multiscale_effects.csv',res);save(out/'Bootstrap_QC.csv',audit)
    js(out/'Bootstrap_scope.json',{'reps':B,'block_scales_m':c['bootstrap_blocks'],'all_years_same_block_draw':True,'equal_year_weights':True,'simultaneous':'approximate centered maximum absolute deviation across fixed contrast family within one metric and scale; exploratory post-result checks','not_equivalence_test':True,'not_model_refit_uncertainty':True})


def context_metrics(u,contexts,out):
    d=u.merge(contexts,on=KEY+['label'],validate='many_to_one');base=contexts.copy();rows=[];cuts=[]
    for yr,g in base.groupby('year'):
        # Thresholds are label-free, per-year median; proxies, not land-cover ground truth.
        for var in ('local_AWEI_nsh_SD_3x3','n_obs'):
            cutoff=float(g[var].median());cuts.append(dict(year=yr,variable=var,median=cutoff,n_finite=int(g[var].notna().sum())))
            q=d[d.year.eq(yr)&d[var].notna()].copy();q['stratum']=np.where(q[var]<=cutoff,'lower_or_equal_median','higher_than_median')
            for key,t in q.groupby(['model','stratum']):rows.append(dict(year=yr,variable=var,model=key[0],stratum=key[1],**bm.metric(t.label,t.score,t.prediction,t.probability if key[0] in ML else None)))
    save(out/'Proxy_stratum_accuracy.csv',rows);save(out/'Proxy_stratum_cutoffs.csv',cuts);save(out/'Point_context.csv',contexts)


def make_plots(annual,macro,strict,out,c,accuracy_dir):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);dpi=int(c['figure_dpi']);plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    def finish(fig,name):
        fig.tight_layout()
        place_legends(fig)
        fig.savefig(out/f'{name}.png',dpi=dpi,bbox_inches='tight');fig.savefig(out/f'{name}.pdf',bbox_inches='tight');fig.savefig(out/f'{name}.tiff',dpi=dpi,bbox_inches='tight',pil_kwargs={'compression':'tiff_lzw'});plt.close(fig)
    subset=['CatBoost','Logistic_spectral6','NDWI_opt','MNDWI_opt','AWEI_nsh_otsu','AWEI_nsh_opt','AWEI_sh_opt','AWEI_nsh_sceneOtsu','AWEI_sh_sceneOtsu'];fig,axs=plt.subplots(1,2,figsize=(13,5))
    for name in subset:
        a=annual[annual.model==name];axs[0].plot(a.year,a.F1_water,marker='o',label=name);axs[1].plot(a.year,a.ROC_AUC,marker='o',label=name)
    axs[0].set(xlabel='Year',ylabel='Water F1');axs[1].set(xlabel='Year',ylabel='ROC-AUC')
    handles,labels = axs[1].get_legend_handles_labels()
    add_shared_legend(fig,handles,labels,fontsize=8,ncol=5)
    finish(fig,'Fig_V14_annual_stability')
    for (mode,buffer),(u,a,m,sub) in strict.items():
        fig,axs=plt.subplots(1,2,figsize=(13,5));
        for name in subset:
            z=a[a.model==name];axs[0].plot(z.year,z.F1_water,marker='o',label=name);axs[1].plot(z.year,z.ROC_AUC,marker='o',label=name)
        axs[0].set(xlabel='Held-out year',ylabel='Water F1');axs[1].set(xlabel='Held-out year',ylabel='ROC-AUC')
        handles,labels = axs[1].get_legend_handles_labels()
        add_shared_legend(fig,handles,labels,fontsize=8,ncol=5)
        finish(fig,f'Fig_V14_{mode}_{buffer:g}m')
    p=Path(accuracy_dir)/'Paired_multiscale_effects.csv'
    if p.is_file():
        d=read(p);d=d[(d.metric=='F1_water')&(d.method=='CatBoost')];fig,ax=plt.subplots(figsize=(9,6));
        for k,(name,g) in enumerate(d.groupby('baseline')):
            g=g.sort_values('block_m');ax.plot(g.block_m,100*g.delta,marker='o',label=name);ax.fill_between(g.block_m.to_numpy(float),100*g.ci_low.to_numpy(float),100*g.ci_high.to_numpy(float),alpha=.08)
        ax.axhline(0,color='gray',ls='--');ax.set(xlabel='Bootstrap block size (m)',ylabel='CatBoost - baseline F1 (percentage points)')
        add_legend(ax,fontsize=8,ncol=2)
        finish(fig,'Fig_V14_multiscale_effects')

