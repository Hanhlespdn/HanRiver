"""Independently recalculate manuscript indicators from frozen research artifacts.

This is an archived-output replay, not a new model fit or field validation.
"""
from pathlib import Path
from itertools import combinations
import argparse, json
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix, accuracy_score, f1_score, matthews_corrcoef

YEARS = [y for y in range(1995, 2026) if y not in (2002, 2003, 2012)]
INTERVALS = [(1995, 2000), (2000, 2005), (2005, 2010), (2010, 2015), (2015, 2020), (2020, 2025), (1995, 2025)]
LABELS = ['always_nonwater', 'always_water', 'single_loss', 'single_gain', 'dry_excursion', 'wet_excursion', 'recurrent']


def load_masks(root):
    arrays = []
    for year in YEARS:
        with rasterio.open(root / '02_Annual_Rasters' / f'WaterMask_Ensemble_{year}.tif') as src:
            if not arrays:
                transform, crs, shape = src.transform, src.crs, src.shape
            assert (src.transform, src.crs, src.shape, src.nodata) == (transform, crs, shape, 255)
            a = src.read(1)
            assert np.isin(a, [0, 1, 255]).all()
            arrays.append(a)
    assert crs.to_epsg() == 32648 and transform.a == 30 and transform.e == -30
    arrays = np.stack(arrays)
    w, v = arrays == 1, arrays != 255
    with rasterio.open(root / 'Common_Valid_Support.tif') as src:
        assert (src.transform, src.crs, src.shape) == (transform, crs, shape)
        s = src.read(1)
    f = v.all(axis=0)
    assert np.array_equal(f, s == 1)
    assert not (v.any(axis=0) & (s == 255)).any()
    return w, v, f, s != 255, transform, crs


def trajectory(w, support):
    t = (w[1:] != w[:-1]).sum(axis=0)
    s = w[0]
    masks = [(t == 0) & ~s, (t == 0) & s, (t == 1) & s, (t == 1) & ~s, (t == 2) & s, (t == 2) & ~s, t >= 3]
    counts = [int((m & support).sum()) for m in masks]
    assert sum(counts) == support.sum()
    return dict(zip(LABELS, [n * .09 for n in counts]))


def balance(a, b, q, grid):
    gain = q & ~a & b
    loss = q & a & ~b
    ng, nl, npers = map(int, (gain.sum(), loss.sum(), (q & a & b).sum()))
    turnover = ng + nl
    total = 1 - abs(ng - nl) / turnover if turnover else np.nan
    within = 2 * np.minimum(np.bincount(grid[gain], minlength=grid.max()+1), np.bincount(grid[loss], minlength=grid.max()+1)).sum() / turnover if turnover else np.nan
    assert (q & a).sum() == npers + nl and (q & b).sum() == npers + ng
    return dict(support_ha=q.sum()*.09, start_ha=(npers+nl)*.09, end_ha=(npers+ng)*.09, persistent_ha=npers*.09, gain_ha=ng*.09, loss_ha=nl*.09, net_ha=(ng-nl)*.09, turnover_ha=turnover*.09, jaccard=npers/(npers+turnover) if npers+turnover else np.nan, compensation=total, within_510m=within, between_510m=total-within)


def verify(data, output):
    root = data / 'archived_outputs'
    output.mkdir(parents=True, exist_ok=True)
    w, v, fixed, domain, tr, crs = load_masks(root)
    idx = {y: i for i, y in enumerate(YEARS)}
    rr, cc = np.indices(fixed.shape)
    grid = (rr//17)*((fixed.shape[1]+16)//17)+cc//17
    areas = [domain.sum()*.09, fixed.sum()*.09]
    np.testing.assert_allclose(areas, [11553.03, 6291.72], atol=1e-6)
    annual = pd.DataFrame({'year': YEARS, 'annual_ha': w.sum(axis=(1,2))*.09, 'fixed_ha': (w & fixed).sum(axis=(1,2))*.09, 'valid_ha': v.sum(axis=(1,2))*.09})
    annual.to_csv(output/'annual.csv', index=False)
    ref = pd.read_csv(root/'09_V10_Method_and_Practice/V10_B_Fixed_Support_Annual_Series.csv')
    np.testing.assert_allclose(annual.annual_ha, ref.Annual_Observed_Area_ha, atol=1e-6)
    np.testing.assert_allclose(annual.fixed_ha, ref.Fixed_Support_Area_ha, atol=1e-6)
    rows = []
    for a,b in combinations(YEARS,2):
        i,j = idx[a],idx[b]
        for name,q in [('fixed',fixed),('pairwise',v[i]&v[j])]:
            rows.append(dict(start_year=a,end_year=b,lag=b-a,support=name,**balance(w[i],w[j],q,grid)))
    pairs = pd.DataFrame(rows); assert len(pairs)==756
    pairs.to_csv(output/'all_pairwise_balances.csv',index=False)
    lag = pairs.groupby(['support','lag']).jaccard.agg(n='count',median='median',q25=lambda x:x.quantile(.25),q75=lambda x:x.quantile(.75)).reset_index()
    lag.to_csv(output/'lag_overlap.csv',index=False)
    t = trajectory(w,fixed)
    pd.DataFrame([t]).to_csv(output/'trajectory.csv',index=False)
    np.testing.assert_allclose(list(t.values()),[4120.47,668.70,354.51,53.46,72.81,387.54,634.23],atol=1e-6)
    # Check 60 paired scenarios, using identical configurations at both endpoints.
    manifest = pd.read_csv(root/'09_V10_Method_and_Practice/V10_C_Scenario_Manifest.csv')
    ids = manifest.Scenario_ID.to_numpy(); assert len(ids)==60 and len(set(ids))==60
    primary = manifest.index[(manifest.Method=='SpatialStack') & np.isclose(manifest.Threshold,.5) & (manifest.Connectivity==4) & (manifest.MMU==4)][0]
    fixed_scenarios=[]; endpoints={}
    needed=set(sum(([a,b] for a,b in INTERVALS),[]))
    for year in YEARS:
        with np.load(root/'_computational_cache'/f'V10_Scenario_Masks_{year}.npz',allow_pickle=False) as z:
            assert tuple(z['shape'])==fixed.shape and np.array_equal(z['scenario_ids'],ids)
            masks=np.unpackbits(z['packed'],axis=1,count=fixed.size).reshape(60,*fixed.shape).astype(bool)
        assert np.array_equal(masks[primary],w[idx[year]])
        fixed_scenarios.append(masks[:,fixed])
        if year in needed:endpoints[year]=masks
    scenario_series=np.stack(fixed_scenarios,axis=1); scenario_rows=[]; sensitivity=[]
    for n,sid in enumerate(ids):
        series=scenario_series[n]; z=series.astype(np.float32); intersection=z@z.T; counts=z.sum(axis=1); union=counts[:,None]+counts[None,:]-intersection; jac=np.divide(intersection,union,out=np.full_like(intersection,np.nan),where=union>0)
        ti,tj=np.triu_indices(len(YEARS),1); lags=np.array(YEARS)[tj]-np.array(YEARS)[ti]
        for k in [1,2,5,10,15,20,30]:sensitivity.append({'scenario_id':sid,'lag':k,'median_jaccard':float(np.nanmedian(jac[ti[lags==k],tj[lags==k]]))})
        for a,b in INTERVALS:
            q=v[idx[a]]&v[idx[b]]; x,y=endpoints[a][n],endpoints[b][n];g=int((q&~x&y).sum());loss=int((q&x&~y).sum())
            scenario_rows.append({'From_Year':a,'To_Year':b,'Scenario_ID':sid,'Net_ha':(g-loss)*.09,'Turnover_ha':(g+loss)*.09,'Gain_ha':g*.09,'Loss_ha':loss*.09})
    scenarios=pd.DataFrame(scenario_rows);scenarios.to_csv(output/'scenario_endpoint_balances.csv',index=False)
    src=pd.read_csv(root/'09_V10_Method_and_Practice/V10_C_Coupled_Scenario_Endpoint_Changes.csv')
    merged=scenarios.merge(src,on=['From_Year','To_Year','Scenario_ID'],validate='one_to_one',suffixes=('_computed','_archive'));assert len(merged)==420
    for col in ['Net_ha','Turnover_ha','Gain_ha','Loss_ha']:np.testing.assert_allclose(merged[col+'_computed'],merged[col+'_archive'],atol=1e-6)
    pd.DataFrame(sensitivity).to_csv(output/'scenario_overlap.csv',index=False)
    # Recompute threshold-to-connectivity attribution from aligned candidate probabilities.
    probability={}
    for year in (1995,2004,2005,2025):
        with rasterio.open(root/'02_Annual_Rasters'/f'Probability_Ensemble_AllValid_{year}.tif') as ds:
            assert (ds.transform,ds.crs,ds.shape)==(tr,crs,fixed.shape); p=ds.read(1)
        assert np.array_equal(np.isfinite(p),v[idx[year]]); probability[year]=p>=.5
    con=[]
    for a,b in [(1995,2025),(2004,2005)]:
        i,j=idx[a],idx[b]
        for name,q in [('fixed',fixed),('pairwise',v[i]&v[j])]:
            loss=q&w[i]&~w[j]; r=balance(probability[a],probability[b],q,grid); c=balance(w[i],w[j],q,grid)
            con.append(dict(start_year=a,end_year=b,support=name,threshold_net_ha=r['net_ha'],connected_net_ha=c['net_ha'],connected_loss_ha=loss.sum()*.09,loss_below_threshold_ha=(loss&~probability[b]).sum()*.09,loss_still_candidate_ha=(loss&probability[b]).sum()*.09))
    conn=pd.DataFrame(con);conn.to_csv(output/'connectivity_decomposition.csv',index=False)
    # Compute scores, not just copy printed table values.
    metrics=[]; oof=pd.read_csv(root/'01_ML/Q1_V10_Method_Comparison_Unique_OOF.csv')
    for method,g in oof.groupby('Model'):
        assert len(g)==1874 and g.Sample_Index.is_unique
        y,p=g.y_true,g.Probability
        metrics.append(dict(Model=method,ROC_AUC=roc_auc_score(y,p),Average_Precision=average_precision_score(y,p),Brier=brier_score_loss(y,p),Accuracy=accuracy_score(y,p>=.5),F1=f1_score(y,p>=.5),MCC=matthews_corrcoef(y,p>=.5)))
    metrics=pd.DataFrame(metrics);metrics.to_csv(output/'oof_metrics.csv',index=False)
    archive=pd.read_csv(root/'09_V10_Method_and_Practice/V10_A_Pooled_Method_Comparison.csv');mm=metrics.merge(archive,on='Model',validate='one_to_one',suffixes=('_computed','_archive'));assert len(mm)==8
    for col in ['ROC_AUC','Average_Precision','Brier','Accuracy','F1','MCC']:np.testing.assert_allclose(mm[col+'_computed'],mm[col+'_archive'],atol=1e-10)
    hdir=root/'10_Comprehensive_Accuracy/run_20261123_141422_235616_UTC';points=pd.read_csv(hdir/'points_validation.csv').sort_values('row_id'); reference=pd.read_csv(data/'inputs/N_09_25.csv')
    assert len(points)==len(reference)==7686 and np.array_equal(points.year,reference.Year) and np.array_equal(points.ref_label,reference.PopupInfo)
    np.testing.assert_allclose(points[['x','y']],reference[['X','Y']])
    project=Transformer.from_crs('EPSG:4326',crs,always_xy=True);x,y=project.transform(points.x.to_numpy(),points.y.to_numpy());r,c=rasterio.transform.rowcol(tr,x,y);r=np.asarray(r);c=np.asarray(c);pred=np.full(len(points),255,dtype=int)
    for year in points.year.unique():
        i=idx[int(year)];sel=(points.year.to_numpy()==year)&(r>=0)&(r<fixed.shape[0])&(c>=0)&(c<fixed.shape[1]);indices=np.flatnonzero(sel);valid=v[i,r[indices],c[indices]];indices=indices[valid];pred[indices]=w[i,r[indices],c[indices]].astype(int)
    valid=pred!=255;assert np.array_equal(valid,points.final_valid.to_numpy(dtype=bool));assert np.array_equal(pred[valid],points.final_pred.to_numpy()[valid])
    matrix=confusion_matrix(points.ref_water.to_numpy()[valid],pred[valid],labels=[0,1]);np.testing.assert_array_equal(matrix,[[3879,416],[191,3154]])
    historical=[]; pp=pd.read_csv(hdir/'probability_at_points_long.csv'); pp=pp[pp.used.astype(str).str.lower().isin(['true','1'])]
    for (method,year),g in pp.groupby(['method','year']):
        y,p=g.ref_water,g.probability;historical.append(dict(method=method,year=int(year),n=len(g),ROC_AUC=roc_auc_score(y,p),Average_Precision=average_precision_score(y,p),Brier=brier_score_loss(y,p)))
    h=pd.DataFrame(historical);assert len(h)==112;h.to_csv(output/'historical_probability_scores.csv',index=False)
    hh=h.merge(pd.read_csv(hdir/'probability_ROC_PR_Brier_by_year.csv').query("status == 'paired_common_sample'"),on=['method','year'],validate='one_to_one',suffixes=('_computed','_archive'));assert len(hh)==112
    for col in ['ROC_AUC','Average_Precision','Brier']:np.testing.assert_allclose(hh[col+'_computed'],hh[col+'_archive'],atol=1e-10)
    def get(a,b,s):return pairs[(pairs.start_year==a)&(pairs.end_year==b)&(pairs.support==s)].iloc[0]
    endpoint=get(1995,2025,'pairwise'); f=get(1995,2025,'fixed'); recent=get(2020,2025,'fixed'); range30=scenarios[(scenarios.From_Year==1995)&(scenarios.To_Year==2025)].Net_ha
    report={'status':'PASS','observed_years':len(YEARS),'pairwise_comparisons':378,'fixed_support_ha':areas[1],'endpoint_net_ha':endpoint.net_ha,'fixed_endpoint_net_ha':f.net_ha,'scenario_count':60,'scenario_endpoint_net_min_ha':range30.min(),'scenario_endpoint_net_max_ha':range30.max(),'all_scenarios_negative':bool((range30<0).all()),'endpoint_persistence_with_intervening_change_pct':100*(f.persistent_ha-t['always_water'])/f.persistent_ha,'one_year_median_jaccard':float(lag[(lag.support=='fixed')&(lag.lag==1)]['median'].iloc[0]),'thirty_year_jaccard':f.jaccard,'recent_compensation_pct':recent.compensation*100,'recent_within_510m_pct':recent.within_510m*100,'historical_valid_records':int(valid.sum()),'historical_OA_pct':float(100*np.trace(matrix)/matrix.sum()),'historical_confusion_matrix':matrix.tolist(),'historical_probability_scores_recomputed':len(h),'full_model_refit':False,'independent_transition_validation':False}
    (output/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();verify(args.data,args.output)
