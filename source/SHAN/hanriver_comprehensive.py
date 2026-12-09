"""Comprehensive accuracy extension for V11.3, restricted to 2016--2025.
Inspired by 10_Comprehensive_Accuracy (20261123 run), but N_09_25 is now
DEVELOPMENT data. OOF is the primary validation; full-fit map diagnostics are
not independent tests. No legacy predictions or metrics enter this run.
"""
from __future__ import annotations
from pathlib import Path
from contextlib import ExitStack
import hashlib
import json
import os
import numpy as np
import pandas as pd
import rasterio
from scipy.spatial import cKDTree
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve, f1_score
import hanriver_reports as rep
from hanriver_legend import add_legend
import hanriver_geo as geo

SOURCE_URL = 'https://drive.google.com/drive/folders/12_Td6C5-89NSnkk20MKHYLJhMg3LseAT'
SOURCE_RUN = 'https://drive.google.com/drive/folders/1n0V_gjKNCtgOWfkhu41kycSN4iV3kxcL'
INDEX = {'NDWI','MNDWI'}
DEFAULTS = {'enabled':True, 'make_plots':True, 'dpi':300, 'near_bank_m':15.0,
            'small_class_count':20, 'site_decimals':6, 'threshold_delta':0.05,
            'uncertainty_maps':True, 'uncertainty_window':256, 'export_points_gpkg':True,
            'spatial_cv_maps':True, 'plot_all_folds':False}


def csv(out, name, data):
    return rep._atomic_csv(pd.DataFrame(data), Path(out)/name)


def jwrite(out, name, obj):
    return rep._atomic_json(obj,Path(out)/name)


def site_keys(df, decimals):
    # Rounding to 6 decimal degrees identifies near-identical coordinates
    # (about 0.1 m); do not match arbitrary nearest points or all 30 m pixels.
    return df.lon.map(lambda x: f'{x:.{decimals}f}')+'|'+df.lat.map(lambda x: f'{x:.{decimals}f}')


def metric_rows(d, pred_col):
    y=d.label.to_numpy(int); pred=d[pred_col].to_numpy(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    r=rep._binary_metrics(y,pred.astype(float),pred,probabilistic=False)
    # Hard classification has no ROC/AP or probability metrics here.
    for key in ('ROC_AUC','Average_Precision','Brier','LogLoss','ECE_5bins'):
        r.pop(key,None)
    safe=lambda a,b: float(a/b) if b else np.nan
    r.update(PA_water_recall=safe(tp,tp+fn),UA_water_precision=safe(tp,tp+fp),
             PA_land_recall=safe(tn,tn+fp),UA_land_precision=safe(tn,tn+fn),
             F1_land=safe(2*tn,2*tn+fp+fn),Omission_water=safe(fn,tp+fn),
             Commission_water=safe(fp,tp+fp),Omission_land=safe(fp,tn+fp),
             Commission_land=safe(fn,tn+fn),n_correct=int(tn+tp),n_incorrect=int(fp+fn))
    return r


def confplot(cm,labels,title,stem,dpi):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(4.5,4.2))
    frac=np.divide(cm,cm.sum(1,keepdims=True),out=np.zeros_like(cm,dtype=float),where=cm.sum(1,keepdims=True)>0)
    ax.imshow(frac,vmin=0,vmax=1,cmap='Blues')
    for i,j in np.ndindex(cm.shape):
        ax.text(j,i,f'{cm[i,j]}\n{frac[i,j]:.1%}' if cm.sum(1)[i] else f'{cm[i,j]}\nNA',
                ha='center',va='center',fontsize=9,color='white' if frac[i,j]>.55 else 'black')
    ax.set(xticks=range(len(labels)),yticks=range(len(labels)),xticklabels=labels,yticklabels=labels,
           xlabel='Prediction',ylabel='Reference',title=title)
    ax.tick_params(axis='x',rotation=25)
    fig.tight_layout(); rep._save_figure(fig,stem,dpi)


def ranking(accuracy, out, cfg, raw=None):
    """OOF comparison only: identical sample IDs and identical eligible years."""
    d=accuracy['oof_common'].copy(); m=accuracy['metrics'].copy()
    if raw is not None:
        site=raw[['year','sample_id','lon','lat']].copy();site['site_key']=site_keys(site,cfg['site_decimals']);d=d.merge(site[['year','sample_id','site_key']],on=['year','sample_id'],validate='many_to_one')
    support=accuracy['support_audit'].copy(); methods=rep._ordered_models(m.model.unique())
    eligible=[]
    for year,g in m.groupby('year'):
        if set(g.model)==set(methods) and g.ROC_AUC.notna().all() and g.Average_Precision.notna().all():
            eligible.append(int(year))
    support['included_in_ranking']=support.year.isin(eligible)
    csv(out,'Model_Common_Sample_Audit.csv',support)
    csv(out,'Model_Metrics_Common_Points_By_Year.csv',m)
    used=d[d.year.isin(eligible)].copy(); csv(out,'Common_Points_Used_In_Ranking.csv',used)
    rows=[]
    for model in methods:
        a=m[(m.model==model)&m.year.isin(eligible)]; x=used[used.model==model]
        probabilistic=model not in INDEX
        metrics={} if x.empty else rep._binary_metrics(x.label,x.probability,x.prediction,
            score=x.probability if probabilistic else x.score,probabilistic=probabilistic)
        rows.append({'model':model,'n_years_compared':len(a),'years_compared':'|'.join(map(str,eligible)),
                     'n_common_points':int(a.n.sum()),'n_unique_sites':int(x.site_key.nunique()) if 'site_key' in x else np.nan,'ROC_AUC_macro_mean':a.ROC_AUC.mean(),
                     'ROC_AUC_between_year_SD':a.ROC_AUC.std(),'ROC_AUC_min':a.ROC_AUC.min(),
                     'ROC_AUC_max':a.ROC_AUC.max(),'AP_macro_mean':a.Average_Precision.mean(),
                     'AP_between_year_SD':a.Average_Precision.std(),'Brier_macro_mean':a.Brier.mean(),
                     'OA_macro_mean':a.OA.mean(),'F1_water_macro_mean':a.F1_water.mean(),
                     'ROC_AUC_pooled_descriptive':metrics.get('ROC_AUC',np.nan),
                     'AP_pooled_descriptive':metrics.get('Average_Precision',np.nan),
                     'Brier_pooled_descriptive':metrics.get('Brier',np.nan)})
    rank=pd.DataFrame(rows)
    for col,asc in [('ROC_AUC_macro_mean',False),('AP_macro_mean',False),('Brier_macro_mean',True)]:
        rank['rank_'+col]=rank[col].rank(ascending=asc,method='min')
    rank=rank.sort_values('rank_ROC_AUC_macro_mean');csv(out,'Model_Summary_Ranking.csv',rank)
    for key,name in [('ROC_AUC','ROC_AUC'),('Average_Precision','AP'),('F1_water','F1_water'),('Brier','Brier')]:
        p=m.pivot(index='model',columns='year',values=key).reindex(methods)
        csv(out,f'{name}_Matrix_Model_By_Year.csv',p.reset_index())
        if cfg['make_plots']:
            import matplotlib.pyplot as plt
            fig,ax=plt.subplots(figsize=(max(6,0.66*len(p.columns)+2),4))
            im=ax.imshow(p.values,aspect='auto',cmap='viridis_r' if key=='Brier' else 'viridis',vmin=0,vmax=1)
            for i,j in np.ndindex(p.shape):
                val=p.iloc[i,j]; ax.text(j,i,'NA' if pd.isna(val) else f'{val:.3f}',ha='center',va='center',fontsize=7,color='white' if pd.isna(val) or val<.55 else 'black')
            ax.set(xticks=range(len(p.columns)),xticklabels=p.columns,yticks=range(len(p.index)),yticklabels=p.index,title=f'{name}: spatial OOF, common sample')
            fig.colorbar(im,ax=ax);fig.tight_layout();rep._save_figure(fig,Path(out)/f'{name}_matrix_model_by_year',cfg['dpi'])
    best=m[m.year.isin(eligible)].copy();best['observed_rank']=best.groupby('year').ROC_AUC.rank(ascending=False,method='min')
    csv(out,'Best_Observed_Model_By_Year.csv',best[best.observed_rank==1])
    if cfg['make_plots'] and eligible:
        import matplotlib.pyplot as plt
        fig,axs=plt.subplots(1,2,figsize=(9,4),sharey=True)
        for ax,col,title in [(axs[0],'ROC_AUC_macro_mean','Mean annual ROC AUC'),(axs[1],'AP_macro_mean','Mean annual AP')]:
            ax.barh(rank.model,rank[col],color=[rep.COLORS.get(x,'gray') for x in rank.model]);ax.set(xlim=(0,1),xlabel=title);ax.grid(axis='x',alpha=.2)
        axs[0].invert_yaxis();fig.suptitle('Equal-year OOF model ranking (descriptive)');fig.tight_layout();rep._save_figure(fig,Path(out)/'Model_ranking_macro_ROC_AP',cfg['dpi'])
        fig,axs=plt.subplots(1,2,figsize=(9,4))
        for model,g in used.groupby('model'):
            score=g.score if model in INDEX else g.probability
            fpr,tpr,_=roc_curve(g.label,score);pre,rec,_=precision_recall_curve(g.label,score)
            axs[0].plot(fpr,tpr,label=model,color=rep.COLORS.get(model));axs[1].plot(rec,pre,label=model,color=rep.COLORS.get(model))
        axs[0].plot([0,1],[0,1],'--',color='gray');axs[0].set(xlabel='FPR',ylabel='TPR');axs[1].set(xlabel='Recall',ylabel='Precision')
        for ax in axs:
            ax.set(xlim=(0,1),ylim=(0,1.02));ax.grid(alpha=.2)
            add_legend(ax, fontsize=7, preferred='lower right' if ax is axs[0] else 'lower left',
                       dock_title='ROC curves' if ax is axs[0] else 'Precision–recall curves')
        fig.suptitle('Pooled OOF across years — descriptive only');fig.tight_layout();rep._save_figure(fig,Path(out)/'ROC_PR_models_pooled_descriptive',cfg['dpi'])
        fig,axs=plt.subplots(1,2,figsize=(9,4))
        for year,g in used[used.model=='SpatialStack'].groupby('year'):
            fpr,tpr,_=roc_curve(g.label,g.probability);pre,rec,_=precision_recall_curve(g.label,g.probability)
            axs[0].plot(fpr,tpr,label=str(year));axs[1].plot(rec,pre,label=str(year))
        axs[0].plot([0,1],[0,1],'--',color='gray');axs[0].set(xlabel='FPR',ylabel='TPR');axs[1].set(xlabel='Recall',ylabel='Precision')
        for ax in axs:
            ax.set(xlim=(0,1),ylim=(0,1.02));ax.grid(alpha=.2)
            add_legend(ax,fontsize=7,ncol=2,preferred='lower right' if ax is axs[0] else 'lower left',
                       dock_title='ROC curves' if ax is axs[0] else 'Precision–recall curves')
        fig.suptitle('SpatialStack — annual spatial OOF');fig.tight_layout();rep._save_figure(fig,Path(out)/'ROC_PR_SpatialStack_by_year',cfg['dpi'])
    return rank


def sample_raster(path, points, band=1):
    """Return NaN and explicit validity for outside/NoData (never class zero)."""
    with rasterio.open(path) as src:
        if src.crs.to_epsg()!=32649: raise ValueError(f'Expected EPSG:32649: {path}')
        rr,cc=rasterio.transform.rowcol(src.transform,points.x_m.to_numpy(),points.y_m.to_numpy())
        rr,cc=np.asarray(rr),np.asarray(cc)
        inside=(rr>=0)&(cc>=0)&(rr<src.height)&(cc<src.width)
        vals=np.full(len(points),np.nan)
        if inside.any():
            v=np.ma.vstack(list(src.sample(zip(points.x_m[inside],points.y_m[inside]),indexes=band,masked=True))).astype(float).filled(np.nan).ravel()
            v[~np.isfinite(v) | (v==-9999)]=np.nan
            if src.nodata is not None: v[v==src.nodata]=np.nan
            vals[inside]=v
    return vals,inside,rr,cc


def full_map_points(validated, all_records, inference_by_year, out, cfg):
    import geopandas as gpd
    import shapely
    points=[]; probs=[]; audits=[]; acc=[]
    out=Path(out); years=validated['years']
    for rec in all_records:
        year=int(rec['year']);model=rec['model']; inf=inference_by_year[year]
        a=validated['raw_points'].query('year == @year').copy().reset_index(drop=True)
        train=validated['frames'][year]; a['model']=model
        a['site_key']=site_keys(a,cfg['site_decimals'])
        a['in_training_id']=a.sample_id.isin(train.sample_id)
        a['nearest_training_distance_m']=cKDTree(train[['x_m','y_m']].to_numpy()).query(a[['x_m','y_m']].to_numpy())[0]
        a['label_role']='development_reference_not_independent'
        a['raw_threshold_prediction'],inside,rr,cc=sample_raster(rec['raw_mask'],a)
        a['row'],a['col']=rr,cc
        train_pixels=set(zip(train.raster_row,train.raster_col))
        a['in_training_pixel']=[(r,c) in train_pixels for r,c in zip(rr,cc)]
        a['conflicting_reference_pixel']=False
        # Report contradictory reference labels within same annual valid pixel.
        if inside.any():
            a.loc[inside,'conflicting_reference_pixel']=a.loc[inside].groupby(['row','col']).label.transform('nunique').gt(1).to_numpy()
        a['final_raster_prediction'],_,_,_=sample_raster(rec['analysis_mask'],a)
        a['probability'],_,_,_=sample_raster(rec['probability'],a)
        valid=a.final_raster_prediction.isin([0,1])
        a['status']=np.where(~inside,'outside_raster',np.where(valid,'evaluated','nodata_or_masked'))
        a['threshold']=rec['threshold']
        if (valid & (~a.raw_threshold_prediction.isin([0,1]) | ~a.probability.between(0,1))).any():
            raise ValueError(f'{year}/{model}: final mask support exceeds threshold/probability support')
        a['threshold_readback_disagreement']=valid & (a.raw_threshold_prediction != a.probability.ge(rec['threshold']).astype(int))
        if a.threshold_readback_disagreement.any():raise ValueError(f'{year}/{model}: probability/threshold mask inconsistent')
        a['final_vector_prediction']=np.nan; a['distance_to_mapped_bank_m']=np.nan
        point_geoms=shapely.points(a.x_m.to_numpy(),a.y_m.to_numpy())
        vector_path=rec.get('water_gpkg')
        if vector_path and Path(vector_path).is_file():
            vec=gpd.read_file(vector_path).to_crs(validated['config']['expected_crs'])
            union=shapely.union_all(vec.geometry.to_numpy()); a.loc[valid,'final_vector_prediction']=shapely.covers(union,point_geoms[valid.to_numpy()]).astype(int)
            audits.append({'year':year,'model':model,'product':'final_vector','path':vector_path,'status':'read','features':len(vec)})
        shore=rec.get('shoreline_gpkg')
        if shore and Path(shore).is_file():
            vec=gpd.read_file(shore).to_crs(validated['config']['expected_crs']); union=shapely.union_all(vec.geometry.to_numpy())
            if not union.is_empty:a.loc[valid,'distance_to_mapped_bank_m']=shapely.distance(point_geoms[valid.to_numpy()],union)
        a['near_bank']=a.distance_to_mapped_bank_m.le(cfg['near_bank_m']) & valid
        a['raster_vector_disagreement']=valid & a.final_vector_prediction.notna() & a.final_vector_prediction.ne(a.final_raster_prediction)
        a['topology_changed']=valid & a.raw_threshold_prediction.ne(a.final_raster_prediction)
        a['correct']=np.where(valid,a.label.eq(a.final_raster_prediction),np.nan)
        a['error_type']=np.select([~valid,a.label.eq(0)&a.final_raster_prediction.eq(0),a.label.eq(1)&a.final_raster_prediction.eq(1),a.label.eq(0)&a.final_raster_prediction.eq(1),a.label.eq(1)&a.final_raster_prediction.eq(0)],['not_evaluated','TN','TP','FP','FN'],default='unknown')
        # The three map scopes share the observed points; only vector availability may differ.
        scopes={'probability_threshold_before_topology':'raw_threshold_prediction','final_raster':'final_raster_prediction','final_vector':'final_vector_prediction'}
        for scope,col in scopes.items():
            g=a[valid & a[col].isin([0,1])]
            info={'year':year,'model':model,'scope':scope,'evaluation':'full_fit_development_descriptive','n_source':len(a),'n_evaluated':len(g),'n_fit_id':int(g.in_training_id.sum()),'n_fit_pixel':int(g.in_training_pixel.sum()),'n_near_bank':int(g.near_bank.sum()),'n_raster_vector_disagreements':int(a.raster_vector_disagreement.sum()),'threshold':rec['threshold'] if scope=='probability_threshold_before_topology' else np.nan}
            if len(g):
                info.update(metric_rows(g,col));cm=confusion_matrix(g.label,g[col].astype(int),labels=[0,1])
                pd.DataFrame(cm,index=['D','N'],columns=['D','N']).to_csv(out/f'confusion_{scope}_{model}_{year}.csv',index_label='reference')
                if cfg['make_plots']:confplot(cm,['Land','Water'],f'{year} {scope}\nDevelopment points (descriptive)',out/f'confusion_{scope}_{model}_{year}',cfg['dpi'])
            else:info['status']='no_valid_points_or_product'
            acc.append(info)
        for product,path in [('threshold',rec['raw_mask']),('final_raster',rec['analysis_mask']),('probability',rec['probability'])]:
            audits.append({'year':year,'model':model,'product':product,'path':path,'status':'read'})
        # Only one point-level probability long table per year; all methods use full valid support.
        if model==validated['config']['gis_models'][0]:
            for method,p in inf['models'].items():
                score,_,_,_=sample_raster(p['probability'],a)
                probs.append(a[['year','sample_id','label','site_key','status','in_training_id','in_training_pixel']].assign(method=method,score=score,probability=score,score_type='calibrated_probability',source=p['probability']))
                audits.append({'year':year,'model':method,'product':'full_probability','path':p['probability'],'status':'read'})
            # NDWI is computed from median reflectance, MNDWI from GEE band 7.
            src=inf['source_raster'];g,_,_,_=sample_raster(src,a,2);n,_,_,_=sample_raster(src,a,4);m,_,_,_=sample_raster(src,a,7)
            den=g+n;ndwi=np.divide(g-n,den,out=np.full_like(g,np.nan),where=np.isfinite(den)&(np.abs(den)>1e-6))
            for method,score in [('NDWI',ndwi),('MNDWI',m)]:
                probs.append(a[['year','sample_id','label','site_key','status','in_training_id','in_training_pixel']].assign(method=method,score=score,probability=np.nan,score_type='raw_index_not_probability',source=src))
        points.append(a)
    d=pd.concat(points,ignore_index=True);p=pd.concat(probs,ignore_index=True);a=pd.DataFrame(acc)
    csv(out,'points_validation.csv',d);csv(out,'probability_at_points_long.csv',p);csv(out,'accuracy_final_and_threshold_by_year.csv',a);csv(out,'input_product_audit.csv',audits)
    csv(out,'Points_Not_Evaluated_Final_Map.csv',d[d.status!='evaluated']);csv(out,'Points_Not_Used_SpatialStack_ROC.csv',p[(p.method=='SpatialStack')&((p.status!='evaluated')|~np.isfinite(p.score))])
    csv(out,'training_overlap_audit.csv',d[['year','model','sample_id','label','site_key','in_training_id','in_training_pixel','nearest_training_distance_m','conflicting_reference_pixel','label_role']])
    csv(out,'Point_Status_By_Year_And_Reference_Class.csv',d.groupby(['year','model','label','status']).size().reset_index(name='n_points'))
    summary=[]
    for (year,model),g in d.groupby(['year','model']):
        v=g[g.status=='evaluated'];summary.append({'year':year,'model':model,'n_csv_records':len(g),'n_unique_sites':g.site_key.nunique(),'n_final_map_evaluated':len(v),'n_not_evaluated':len(g)-len(v),'n_reference_land_valid':int(v.label.eq(0).sum()),'n_reference_water_valid':int(v.label.eq(1).sum()),'n_probability_valid':int(v.probability.between(0,1).sum()),'n_valid_map_missing_probability':int((~v.probability.between(0,1)).sum()),'n_fit_id':int(v.in_training_id.sum()),'n_fit_pixel':int(v.in_training_pixel.sum()),'n_conflicting_reference_pixel_points':int(v.conflicting_reference_pixel.sum()),'n_topology_changed':int(v.topology_changed.sum()),'n_near_bank':int(v.near_bank.sum())})
    csv(out,'Point_Validity_Summary_By_Year.csv',summary)
    overall=[]
    for (model,scope),g in a.groupby(['model','scope']):
        overall.append({'model':model,'scope':scope,'n_years':int(g.OA.notna().sum()) if 'OA' in g else 0,'n_evaluated':int(g.n_evaluated.sum()),'OA_macro_mean':g.OA.mean() if 'OA' in g else np.nan,'F1_water_macro_mean':g.F1_water.mean() if 'F1_water' in g else np.nan,'evaluation':'full_fit_development_descriptive'})
    csv(out,'overall_final_descriptive.csv',overall)
    if cfg['export_points_gpkg']:
        g=gpd.GeoDataFrame(d,geometry=gpd.points_from_xy(d.x_m,d.y_m),crs=validated['config']['expected_crs'])
        path=out/'points_validation.gpkg';path.unlink(missing_ok=True);g.to_file(path,layer='development_points',driver='GPKG',engine='pyogrio')
    if cfg['make_plots']:
        import matplotlib.pyplot as plt
        for model,g in a.groupby('model'):
            fig,ax=plt.subplots(figsize=(8,4))
            for scope,q in g.groupby('scope'):
                if 'OA' in q:ax.plot(q.year,q.OA,'o-',label=scope)
            ax.set(ylim=(0,1.02),ylabel='Overall accuracy',xlabel='Year',xticks=years,title=f'{model}: full-fit map diagnostics (not independent)');ax.tick_params(axis='x',rotation=45);ax.grid(alpha=.2)
            add_legend(ax,fontsize=7)
            fig.tight_layout();rep._save_figure(fig,out/f'accuracy_scopes_by_year_{model}',cfg['dpi'])
    # Compare probability/indices on common support, descriptive full-fit only.
    metrics=[]
    for year,g in p.groupby('year'):
        methods=set(g.method);v=g[(g.status=='evaluated')&np.isfinite(g.score)];counts=v.groupby('sample_id').method.nunique();ids=set(counts[counts==len(methods)].index)
        for scope,t in [('computed',v),('paired_common_sample',v[v.sample_id.isin(ids)])]:
            for method in sorted(methods):
                h=t[t.method==method];row={'year':year,'method':method,'scope':scope,'n_probability_or_score':len(h),'evaluation':'full_fit_development_descriptive','status':'no_valid_points'}
                if len(h):
                    prob=method not in INDEX;pred=(h.score>= (0.5 if prob else 0)).astype(int)
                    r=rep._binary_metrics(h.label,h.probability,pred,score=h.score,probabilistic=prob)
                    row.update({k:r[k] for k in ['ROC_AUC','Average_Precision','Brier','LogLoss','ECE_5bins','Water_prevalence','n_land','n_water','status']});row['small_sample_flag']=min(r['n_land'],r['n_water'])<cfg['small_class_count']
                    if prob and scope=='computed':csv(out,f'calibration_bins_{method}_{year}.csv',rep._calibration_rows(h.label,h.probability))
                metrics.append(row)
    csv(out,'probability_ROC_PR_Brier_by_year.csv',metrics)
    return d


def paired_changes(points, oof, raw, pairs, out, cfg):
    """Same location in both years, no nearby-pixel substitution; two scopes."""
    labels=['Stable land','Water gain','Water loss','Stable water']; rows=[]; details=[]
    ref=raw[['year','sample_id','lon','lat']].copy();ref['site_key']=site_keys(ref,cfg['site_decimals'])
    o=oof[oof.model=='SpatialStack'].merge(ref[['year','sample_id','site_key']],on=['year','sample_id'],validate='one_to_one')
    sources=[('spatial_OOF_development','SpatialStack',o,'prediction')]
    if points is not None:
        for model,g in points.groupby('model'):sources.append(('full_fit_development_descriptive',model,g[g.status=='evaluated'],'final_raster_prediction'))
    for scope,model,data,col in sources:
        for a,b in pairs:
            x=data[data.year==a].copy();y=data[data.year==b].copy()
            # Ambiguous repeated coordinates are omitted rather than selecting a label.
            x=x[~x.duplicated('site_key',keep=False)];y=y[~y.duplicated('site_key',keep=False)]
            h=x[['site_key','sample_id','label',col]].merge(y[['site_key','sample_id','label',col]],on='site_key',suffixes=('_a','_b'),validate='one_to_one')
            h=h[h[col+'_a'].isin([0,1])&h[col+'_b'].isin([0,1])].copy()
            r={'from_year':a,'to_year':b,'model':model,'scope':scope,'n':len(h),'status':'no_common_valid_sites','n_reference_gain':0,'n_reference_loss':0,'has_reference_change':False}
            if len(h):
                truth=(2*h.label_a+h.label_b).astype(int);pred=(2*h[col+'_a']+h[col+'_b']).astype(int)
                cm=confusion_matrix(truth,pred,labels=[0,1,2,3]);r.update(status='computed_point_sample',OA=float((truth==pred).mean()),n_reference_gain=int((truth==1).sum()),n_reference_loss=int((truth==2).sum()),has_reference_change=bool(truth.isin([1,2]).any()))
                for i,k in enumerate(['stable_land','gain','loss','stable_water']):r['F1_'+k]=float(f1_score(truth==i,pred==i,zero_division=0)) if (truth==i).any() else np.nan
                h['reference_transition']=truth;h['predicted_transition']=pred;h['from_year']=a;h['to_year']=b;h['scope']=scope;h['model']=model;details.append(h)
                stem=Path(out)/f'change_confusion_{scope}_{model}_{a}_{b}';pd.DataFrame(cm,index=labels,columns=labels).to_csv(stem.with_suffix('.csv'),index_label='reference')
                if cfg['make_plots']:confplot(cm,labels,f'{a}–{b}: {scope}\nPaired sites',stem,cfg['dpi'])
            rows.append(r)
    csv(out,'change_accuracy_at_paired_sites.csv',rows);csv(out,'change_point_details.csv',pd.concat(details,ignore_index=True) if details else pd.DataFrame(columns=['from_year','to_year','model','scope','site_key','reference_transition','predicted_transition']))


def uncertainty(inference_by_year,out,cfg):
    """Windowed model spread and threshold sensitivity, not confidence intervals."""
    rows=[];out=Path(out);out.mkdir(parents=True,exist_ok=True)
    delta=float(cfg['threshold_delta'])
    if not 0<delta<=.5:raise ValueError('threshold_delta must be in (0,0.5]')
    for year,inf in inference_by_year.items():
        names=[x for x in ['LightGBM','CatBoost','HistGB'] if x in inf['models']]
        if len(names)<2 or 'SpatialStack' not in inf['models']:continue
        with ExitStack() as stack:
            sources=[stack.enter_context(rasterio.open(inf['models'][m]['probability'])) for m in names]
            src=stack.enter_context(rasterio.open(inf['models']['SpatialStack']['probability']))
            grid=(src.crs,src.transform,src.width,src.height)
            if any((s.crs,s.transform,s.width,s.height)!=grid for s in sources):raise ValueError('Uncertainty grids differ')
            th=float(inf['models']['SpatialStack']['threshold']);lo=max(0,th-delta);hi=min(1,th+delta)
            stems={'spread':(f'Probability_SD_{year}.tif','float32',-9999),'disagreement':(f'Model_Disagreement_{year}.tif','uint8',255),'sensitivity':(f'Threshold_Sensitive_{year}.tif','uint8',255)}
            writers={k:stack.enter_context(rasterio.open(out/v[0],'w',**geo._output_profile(src,v[1],v[2]))) for k,v in stems.items()}
            n=dis=sens=low=mid=high=0;sd_sum=0.;area=abs(src.transform.a*src.transform.e-src.transform.b*src.transform.d)
            for w in geo._windows(src.width,src.height,int(cfg['uncertainty_window'])):
                pr=src.read(1,window=w,masked=True).astype(float).filled(np.nan)
                vals=np.stack([s.read(1,window=w,masked=True).astype(float).filled(np.nan) for s in sources]);valid=np.isfinite(pr)&(pr>=0)&(pr<=1)&np.all(np.isfinite(vals)&(vals>=0)&(vals<=1),axis=0)
                spread=np.full(pr.shape,-9999,dtype=np.float32); disagreement=np.full(pr.shape,255,dtype=np.uint8); sensitive=disagreement.copy()
                vv=vals[:,valid]; pv=pr[valid];s=vv.std(axis=0); votes=np.stack([v>=inf['models'][m]['threshold'] for v,m in zip(vv,names)])
                dd=votes.any(axis=0)&~votes.all(axis=0);ss=(pv>=lo)&(pv<hi)
                spread[valid]=s;disagreement[valid]=dd;sensitive[valid]=ss
                for k,v in [('spread',spread),('disagreement',disagreement),('sensitivity',sensitive)]:writers[k].write(v,1,window=w)
                n+=len(pv);dis+=int(dd.sum());sens+=int(ss.sum());sd_sum+=float(s.sum());low+=int((pv>=lo).sum());mid+=int((pv>=th).sum());high+=int((pv>=hi).sum())
        # Read back masks and value ranges after close.
        for key,(name,_,nodata) in stems.items():
            with rasterio.open(out/name) as ds:
                count=0
                for w in geo._windows(ds.width,ds.height,int(cfg['uncertainty_window'])):
                    v=ds.read(1,window=w,masked=True).compressed();count+=len(v)
                    if not np.isfinite(v).all() or (v<0).any() or (v>1).any():raise RuntimeError(f'Uncertainty readback failed {name}')
                if count!=n:raise RuntimeError(f'Uncertainty count mismatch {name}')
        rows.append({'year':year,'n_common_valid':n,'mean_model_probability_SD':sd_sum/n if n else np.nan,'fraction_model_disagreement':dis/n if n else np.nan,'fraction_threshold_sensitive':sens/n if n else np.nan,'threshold':th,'threshold_low':lo,'threshold_high':hi,'water_area_low_threshold_km2':low*area/1e6,'water_area_nominal_threshold_km2':mid*area/1e6,'water_area_high_threshold_km2':high*area/1e6,'scope':'raw water before river topology; observed support; sensitivity NOT CI'})
    csv(out,'Uncertainty_and_threshold_sensitivity_by_year.csv',rows)


def build(validated, accuracy, all_records, inference_by_year, run_dir, config=None, oof_repeated=None, fold_metrics=None):
    cfg={**DEFAULTS,**(config or {})}
    if not cfg['enabled']:return None
    out=Path(run_dir)/'10_Comprehensive_Accuracy';out.mkdir(parents=True,exist_ok=True)
    model_out=out/'Model_Comparison';model_out.mkdir(exist_ok=True)
    print('10_Comprehensive_Accuracy: OOF ranking, point QA, map diagnostics and paired changes...',flush=True)
    ranking(accuracy,model_out,cfg,validated['raw_points'])
    # Copy the key primary OOF tables with explicit scope, not old-run scores.
    for key,name in [('metrics','OOF_accuracy_by_year.csv'),('macro_metrics','OOF_accuracy_macro_equal_years.csv'),('pooled_metrics','OOF_pooled_descriptive.csv'),('conditional_ci','OOF_conditional_spatial_cluster_CI.csv'),('calibration','OOF_calibration_bins.csv')]:csv(out,name,accuracy[key])
    p=None
    if all_records:p=full_map_points(validated,all_records,inference_by_year,out,cfg)
    years=validated['years'];pc=validated['config']['planform'];pairs=set(zip(years[:-1],years[1:])) if pc.get('include_consecutive',True) else set()
    pairs.update(tuple(x) for x in pc['pairs'] if all(y in years for y in x));paired_changes(p,accuracy['oof_unique'],validated['raw_points'],sorted(pairs),out,cfg)
    if cfg['uncertainty_maps'] and inference_by_year:uncertainty(inference_by_year,out/'Uncertainty',cfg)
    manifest={'version':'V11.3','source_reference_folder':SOURCE_URL,'source_reference_run':SOURCE_RUN,'years':years,'label_mapping':{'D':0,'N':1},'primary_evidence':'nested buffered spatial OOF on held-out development points; not independent survey','full_map_diagnostics':'original manual labels including training IDs and training pixels; descriptive only','map_target':'raw water vs connected river distinct; original D/N semantics may not match connected river','probabilities':'full observed support before topology, no zero filling','index_scores':'NDWI/MNDWI raw scores; no Brier/logloss/ECE for these methods','paired_sites':f'coordinates rounded to {cfg["site_decimals"]} decimals; ambiguous repeated coordinates excluded; absent reference change not validated','uncertainty':'model spread and threshold sensitivity are diagnostics, not statistical CI or area-adjusted accuracy','independence_confirmed':False,'area_adjusted_accuracy':False,'config':cfg}
    jwrite(out,'validation_manifest.json',manifest)
    (out/'HUONG_DAN_KET_QUA.txt').write_text('V11.3 — 2016–2025\nPRIMARY: OOF_* and Model_Comparison. Same points and same eligible years. SD between years is not CI.\nMAP DIAGNOSTICS: accuracy_final_and_threshold_by_year.csv and points_validation.csv use original development labels; never independent accuracy. Final water may mean connected river, distinct from physical water. Missing points stay missing.\nCHANGE: paired same coordinates only. If no reference gains/losses, ability to detect change is untested.\nUNCERTAINTY: disagreement, probability SD, threshold sensitivity are descriptive; no area-adjusted or calibrated landscape probability claims.\n',encoding='utf-8')
    files=[]
    for path in sorted(out.rglob('*')):
        if path.is_file() and path.name!='ALL_RESULTS_FILE_INDEX.csv':files.append({'file':str(path.relative_to(out)),'bytes':path.stat().st_size})
    csv(out,'ALL_RESULTS_FILE_INDEX.csv',files)
    maps=None
    if cfg['spatial_cv_maps'] and oof_repeated is not None and fold_metrics is not None:
        maps=spatial_cv_maps(oof_repeated,fold_metrics,validated,run_dir,cfg)
    return {'directory':str(out),'files':len(files),'years':years,'independence_confirmed':False,'spatial_cv_maps':maps}

def spatial_cv_maps(oof, fold_metrics, validated, run_dir, cfg):
    """Use actual saved outer-test assignments, not a new random partition.

    Rebuild roles with the identical rectangular-block distance function and
    check every count against fitted-fold metrics before exporting.
    """
    import hanriver_ml as ml
    import shapely
    import geopandas as gpd
    out=Path(run_dir)/'11_Spatial_CV_Maps';out.mkdir(parents=True,exist_ok=True)
    truth=oof[oof.model=='SpatialStack'].copy(); folds=fold_metrics[fold_metrics.model=='SpatialStack']
    if truth.empty:raise ValueError('No SpatialStack outer fold assignments.')
    roles=[];blocks=[];qc=[];block_geoms=[]
    for year,g in truth.groupby('year',sort=True):
        c={**validated['config']['ml'],**validated['config'].get('year_overrides',{}).get(str(year),validated['config'].get('year_overrides',{}).get(year,{}))}
        block=float(c['block_m']);buffer=float(c['buffer_m'])
        train=validated['frames'][int(year)].sort_values('sample_id').reset_index(drop=True)
        xy=train[['x_m','y_m']].to_numpy(float)
        for repeat,h in g.groupby('repeat',sort=True):
            shift=c['origin_shifts'][int(repeat)-1]
            group,ij=ml._block_ids(xy,block,shift)
            assignment=h.set_index('sample_id').reindex(train.sample_id)
            if assignment.fold.isna().any() or len(h)!=len(train) or not np.array_equal(assignment.group.astype(str).to_numpy(),group.astype(str)):
                raise AssertionError(f'OOF fold and block IDs disagree: {year}/{repeat}')
            fold_ids=assignment.fold.to_numpy(int)
            for name in np.unique(group):
                take=group==name;f=np.unique(fold_ids[take]);assert len(f)==1
                row,col=ij[take][0];lo=(np.array([row,col])+np.asarray(shift))*block
                blocks.append({'year':int(year),'repeat':int(repeat),'block_id':str(name),'test_fold':int(f[0]),'n_samples':int(take.sum()),'block_m':block,'shift_x':shift[0],'shift_y':shift[1]})
                block_geoms.append(shapely.box(lo[0],lo[1],lo[0]+block,lo[1]+block))
            if cfg['make_plots']:
                import matplotlib.pyplot as plt
                from matplotlib.patches import Rectangle
                from matplotlib.colors import BoundaryNorm
                fig,ax=plt.subplots(figsize=(6.1,6.8)); palette=plt.get_cmap('tab10')
                for name in np.unique(group):
                    take=group==name;f=int(fold_ids[take][0]);lo=(ij[take][0]+np.asarray(shift))*block
                    ax.add_patch(Rectangle(lo,block,block,facecolor=palette((f-1)%10),alpha=.18,edgecolor='gray',lw=.65));ax.text(*(lo+block/2),str(f),ha='center',va='center',fontsize=8)
                for f in np.unique(fold_ids):
                    take=fold_ids==f;ax.scatter(xy[take,0],xy[take,1],s=9,color=palette((int(f)-1)%10),label=f'Fold {f}',alpha=.75)
                ax.set_aspect('equal');ax.ticklabel_format(style='plain',useOffset=False);ax.tick_params(axis='x',rotation=35);ax.set(xlabel='Easting (m)',ylabel='Northing (m)',title=f'{year} — actual outer test blocks, origin {repeat}')
                add_legend(ax)
                fig.tight_layout();rep._save_figure(fig,out/f'Actual_Spatial_Blocks_{year}_R{repeat}',cfg['dpi'])
            for fold in np.unique(fold_ids):
                test=fold_ids==fold;distance=ml._distance_to_blocks(xy,ij[test],block,shift)
                kept=~test & (distance>=buffer);excluded=~test&~kept
                row=folds[(folds.year==year)&(folds.repeat==repeat)&(folds.fold==fold)]
                if len(row)!=1 or int(row.iloc[0].n_train)!=int(kept.sum()) or int(row.iloc[0].n_test)!=int(test.sum()):raise AssertionError(f'Actual fold counts do not agree: {year}/{repeat}/{fold}')
                if set(group[kept])&set(group[test]):raise AssertionError('Train and test share block')
                qc.append({'year':int(year),'repeat':int(repeat),'fold':int(fold),'block_m':block,'buffer_m':buffer,'shift_x':shift[0],'shift_y':shift[1],'n_train':int(kept.sum()),'n_test':int(test.sum()),'n_excluded':int(excluded.sum()),'min_train_to_test_block_m':float(distance[kept].min()) if kept.any() else np.nan,'n_test_blocks':int(len(np.unique(group[test]))),'counts_match_saved_fold':True})
                r=train[['sample_id','year','label','x_m','y_m']].copy();r['repeat']=int(repeat);r['fold']=int(fold);r['block_id']=group;r['distance_to_test_block_m']=distance;r['role']=np.select([test,kept],['cv_test','train_kept'],default='buffer_excluded');roles.append(r)
                if cfg['make_plots'] and (cfg['plot_all_folds'] or (int(repeat)==1 and int(fold)==1)):
                    import matplotlib.pyplot as plt
                    fig,ax=plt.subplots(figsize=(6.1,6.8));rects=[]
                    for ij0 in np.unique(ij[test],axis=0):
                        lo=(ij0+np.asarray(shift))*block;rects.append(shapely.box(lo[0],lo[1],lo[0]+block,lo[1]+block))
                    union=shapely.union_all(rects);gpd.GeoSeries([union.buffer(buffer)],crs='EPSG:32649').plot(ax=ax,color='#e3c48a',alpha=.30,edgecolor='#a56400');gpd.GeoSeries([union],crs='EPSG:32649').plot(ax=ax,color='#90c4e8',alpha=.45,edgecolor='#0072B2')
                    for take,name,color,marker in [(kept,'Train retained','#009E73','.'),(excluded,'Buffer excluded','#D55E00','x'),(test,'Held-out test','#0072B2','o')]:ax.scatter(xy[take,0],xy[take,1],s=14,marker=marker,color=color,label=f'{name} (n={take.sum()})',alpha=.8)
                    ax.set_aspect('equal');ax.ticklabel_format(style='plain',useOffset=False);ax.tick_params(axis='x',rotation=35);ax.set(xlabel='Easting (m)',ylabel='Northing (m)',title=f'{year} — origin {repeat}, fold {fold}\n{block:.0f} m blocks; {buffer:.0f} m buffer')
                    add_legend(ax)
                    fig.tight_layout();rep._save_figure(fig,out/f'Selected_Fold_{year}_R{repeat}_F{fold}',cfg['dpi'])
    r=pd.concat(roles,ignore_index=True);b=pd.DataFrame(blocks);q=pd.DataFrame(qc)
    csv(out,'All_Fold_Sample_Roles.csv',r);csv(out,'Block_Assignment.csv',b);csv(out,'Spatial_CV_Map_QC.csv',q)
    if cfg['export_points_gpkg']:
        for name,frame,geom in [('Blocks',b,block_geoms),('Fold_Sample_Roles',r,gpd.points_from_xy(r.x_m,r.y_m))]:
            path=out/f'{name}.gpkg';path.unlink(missing_ok=True);gpd.GeoDataFrame(frame,geometry=geom,crs='EPSG:32649').to_file(path,layer=name,driver='GPKG',engine='pyogrio')
    jwrite(out,'Spatial_Map_Provenance.json',{'source_inspiration':'https://drive.google.com/drive/folders/13GfTRmaxHSh68CpXrjtmeFN0JSUsdP5K','assignment_source':'saved repeated outer OOF from this run','distance_definition':'distance to held-out rectangular block footprints (same ML implementation)','actual_fold_counts_checked':True,'years':validated['years'],'no_external_reference_sites_claimed':True})
    return {'directory':str(out),'n_outer_folds':len(q),'all_counts_match':True}
