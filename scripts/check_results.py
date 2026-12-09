#!/usr/bin/env python3
"""Recalculate selected headline statistics from archived OOF records and masks.

This is a new verification script, not the original manuscript postprocessor.
No model is fitted and no original output is modified.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import distance_transform_edt
from sklearn.metrics import roc_auc_score, f1_score

MODELS=['CatBoost','Logistic_spectral6','SpatialStack','AWEI_nsh_otsu','MNDWI_opt']
DISTANCES=[0,150,300,600,900,1200]

def read_mask(path):
    with rasterio.open(path) as s:
        a=s.read(1); key=(s.crs,s.transform,s.shape)
        if not set(np.unique(a)).issubset({0,1,255}): raise ValueError(f'Unexpected mask values: {path}')
    return a,key

def pair(d,scope,model,grid):
    a,ka=read_mask(d/'endpoint_masks'/scope/f'RiverMask_{model}_2016.tif')
    b,kb=read_mask(d/'endpoint_masks'/scope/f'RiverMask_{model}_2025.tif')
    if ka!=grid or kb!=grid:raise ValueError('Mask grid mismatch')
    valid=(a!=255)&(b!=255)
    return valid,valid&(a==0)&(b==1),valid&(a==1)&(b==0)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    d=a.data.resolve();out=a.output.resolve()
    if out==d or d in out.parents:p.error('Write checks outside original data directory')
    out.mkdir(parents=True,exist_ok=True)
    sh=d/'run_outputs/SHAN';u=d/'run_outputs/Unified'
    oof=pd.read_csv(sh/'02_Accuracy/OOF_unique_common_support.csv',dtype={'sample_id':str})
    if oof.duplicated(['year','sample_id','model']).any():raise ValueError('Duplicate OOF keys')
    n=oof[['year','sample_id']].drop_duplicates().shape[0]
    if n!=4160 or oof.model.nunique()!=26 or len(oof)!=4160*26:raise ValueError('Unexpected common support')
    rows=[]
    for (year,model),g in oof.groupby(['year','model']):
        if g[['label','score','prediction']].isna().any().any():raise ValueError('Missing OOF data')
        rows.append({'year':year,'model':model,'n':len(g),'ROC_AUC':roc_auc_score(g.label,g.score),'F1_water':f1_score(g.label,g.prediction)})
    yearly=pd.DataFrame(rows);macro=yearly.groupby('model',as_index=False)[['ROC_AUC','F1_water']].mean()
    old=pd.read_csv(sh/'02_Accuracy/Accuracy_macro_equal_years.csv')
    m=macro.merge(old[['model','ROC_AUC','F1_water']],on='model',suffixes=('_computed','_archived'),validate='one_to_one')
    for k in ['ROC_AUC','F1_water']:
        if not np.allclose(m[k+'_computed'],m[k+'_archived'],rtol=0,atol=1e-12):raise ValueError(f'Metric mismatch: {k}')
    yearly.to_csv(out/'annual_metrics_recomputed.csv',index=False);m.to_csv(out/'macro_metrics_comparison.csv',index=False)
    crossed={}
    for regime,nexpected in [('LOYO_space_buffer_300',4160),('LOYO_space_buffer_600',4160),('forward_space_buffer_300',2309),('forward_space_buffer_600',2309)]:
        t=pd.read_csv(sh/'09_Temporal_Transfer/Crossed'/regime/'OOF_unique.csv',dtype={'sample_id':str})
        count=len(t[['year','sample_id']].drop_duplicates());methods=t.model.nunique()
        if count!=nexpected or methods!=22 or len(t)!=count*methods or t.duplicated(['year','sample_id','model']).any():raise ValueError('Crossed support mismatch')
        crossed[regime]={'point_years':count,'methods':methods}
    x=pd.read_csv(sh/'05_Planform/Mapped_Water_Change_PairwiseSupport.csv')
    x=x[(x.year_a==2016)&(x.year_b==2025)&~x.model.str.endswith('_areaOtsu')]
    if len(x)!=22:raise ValueError('Unexpected distinct mapping rules')
    local_loss=int((x.net_water_change_m2<0).sum())
    mask,grid=read_mask(d/'results/SHAN/Study_area_native_grid.tif');inside=mask==1
    crs,tr,shape=grid
    if crs.to_epsg()!=32649 or tr.b or tr.d or not np.isclose(tr.a,30) or not np.isclose(tr.e,-30):raise ValueError('Unexpected native grid')
    ha=abs(tr.a*tr.e)/10000
    v,g,l=pair(d,'Unified','CatBoost',grid);sv,sg,sl=pair(d,'SHAN','CatBoost',grid)
    if not np.array_equal(sv,v&inside):raise ValueError('Local common support does not match wider intersection')
    def stats(g,l,domain):
        gain=int((g&domain).sum());loss=int((l&domain).sum());return {'gain_ha':round(gain*ha,2),'loss_ha':round(loss*ha,2),'net_ha':round((gain-loss)*ha,2)}
    local=stats(sg,sl,sv);wid_in=stats(g,l,v&inside);wid_out=stats(g,l,v&~inside);wide=stats(g,l,v)
    decomp={'restricted':local,'wider_inside':wid_in,'wider_outside':wid_out,'wider':wide,'extent_effect_ha':wid_out['net_ha'],'component_effect_ha':round(wid_in['net_ha']-local['net_ha'],2),'total_difference_ha':round(wide['net_ha']-local['net_ha'],2),'inside_observed_cells':int(sv.sum())}
    if (local['net_ha'],wide['net_ha'],decomp['extent_effect_ha'],decomp['component_effect_ha'])!=(-22.77,3.42,25.47,0.72):raise ValueError(f'Headline decomposition mismatch: {decomp}')
    distance=distance_transform_edt(~inside,sampling=(abs(tr.e),abs(tr.a)))
    result=[]
    for model in MODELS:
        vm,gm,lm=pair(d,'Unified',model,grid)
        if not np.array_equal(vm,v):raise ValueError('Unmatched model support')
        for dist in DISTANCES:
            dom=vm&(distance<=dist+1e-9);result.append({'model':model,'distance_m':dist,'observed_area_ha':round(int(dom.sum())*ha,2),**stats(gm,lm,dom)})
    df=pd.DataFrame(result);df.to_csv(out/'reporting_distance_recomputed.csv',index=False)
    c=df[df.model=='CatBoost'].set_index('distance_m');assert c.at[300,'net_ha']<0<c.at[600,'net_ha']
    best_auc=float(macro.ROC_AUC.max());best_f1=float(macro.F1_water.max())
    summary={'point_years':n,'annual_rules':26,'local_loss_rules':local_loss,'distinct_mapping_rules':22,'max_mean_annual_auc':best_auc,'max_mean_annual_f1':best_f1,'crossed_support':crossed,'decomposition':decomp,'CatBoost_net_300m_ha':float(c.at[300,'net_ha']),'CatBoost_net_600m_ha':float(c.at[600,'net_ha']),'scope':'Verification from archived predictions and masks, not retraining or independent field validation.'}
    if (round(best_auc,4),round(best_f1,4),local_loss)!=(0.9451,0.8773,21):raise ValueError(f'Headline metric mismatch: {summary}')
    table=pd.read_csv(d/'manuscript_tables/Table_S10.csv')
    n_checked=0
    for _,row in table.iterrows():
        a=df[df.distance_m==int(row.iloc[0])].set_index('model');c=a.loc['CatBoost']
        expected=[float(str(x).replace('\u2212','-').replace(',','')) for x in row.iloc[1:]]
        actual=[c.observed_area_ha,c.gain_ha,c.loss_ha]+[a.at[m,'net_ha'] for m in MODELS]
        if not np.allclose(actual,expected,rtol=0,atol=1e-8):raise ValueError('Table S10 mismatch')
        n_checked+=len(expected)
    summary['table_S10_numeric_values_matching']=n_checked
    (out/'headline_checks.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
