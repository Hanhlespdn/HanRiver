from pathlib import Path
import os
import numpy as np,pandas as pd,rasterio as rio
root=Path(os.environ['HANRIVER_FLAT_ARCHIVE']);out=Path(os.environ['HANRIVER_ADDITIONAL_OUTPUT']);out.mkdir(parents=True,exist_ok=True);fs=sorted(root.glob('WaterMask*'));Y=np.array([int(f.name.split('_')[-1][:4]) for f in fs]);A=np.stack([rio.open(f).read(1) for f in fs]);F=(A!=255).all(axis=0);W=(A==1)[:,F];Fsize=F.size;zfiles=sorted(root.glob('V10_Scenario_Masks_*.npz'));assert len(zfiles)==len(Y)==28
M=pd.read_csv(root/'V10_C_Scenario_Manifest.csv');ids=M.Scenario_ID.to_numpy();arr=[]
for y,zf in zip(Y,zfiles):
 assert str(y) in zf.name
 with np.load(zf) as z:
  assert tuple(z['shape'])==F.shape and np.array_equal(z['scenario_ids'],ids)
  x=np.unpackbits(z['packed'],axis=1,count=Fsize).reshape((60,*F.shape)).astype(bool)
  assert np.array_equal(x[13],A[np.where(Y==y)[0][0]]==1)
  arr.append(x[:,F])
B=np.stack(arr,axis=1);rows=[];trr=[]
for i,sc in enumerate(B):
 t=np.sum(sc[1:]!=sc[:-1],axis=0);s=sc[0];e=sc[-1];a=[(t==0)&~s,(t==0)&s,(t==1)&s,(t==1)&~s,(t==2)&s,(t==2)&~s,t>=3];vals=[m.sum()*.09 for m in a];g=(~s&e).sum();l=(s&~e).sum();p=(s&e).sum();inter=(s&e&(t>0)).sum();trr.append({'scenario_id':ids[i],**dict(zip(['always_nonwater','always_water','single_loss','single_gain','dry_excursion','wet_excursion','recurrent'],vals)),'endpoint_wet_intermittent_ha':inter*.09,'endpoint_wet_intermittent_pct':100*inter/p,'net_ha':(g-l)*.09,'endpoint_jaccard':p/(p+g+l)})
 d=sc.astype('float32'); intersections=d@d.T; ar=d.sum(axis=1);jac=intersections/(ar[:,None]+ar[None,:]-intersections);ix,jx=np.triu_indices(len(Y),1);lag=Y[jx]-Y[ix];
 for lagv in [1,2,5,10,15,20,30]:rows.append({'scenario_id':ids[i],'lag':lagv,'median_jaccard':float(np.median(jac[ix[lag==lagv],jx[lag==lagv]]))})
trr=pd.DataFrame(trr);r=pd.DataFrame(rows);trr.to_csv(out/'trajectory_scenario_sensitivity.csv',index=False);r.to_csv(out/'lag_scenario_sensitivity.csv',index=False);print(trr.drop(columns='scenario_id').agg(['min','max']).to_string());print(r.groupby('lag').median_jaccard.agg(['min','max']).to_string()); print('all one > all 30?',r[r.lag==1].median_jaccard.min()>r[r.lag==30].median_jaccard.max())
