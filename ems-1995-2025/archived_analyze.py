from pathlib import Path
import os
import numpy as np, pandas as pd, rasterio as rio
from rasterio.features import shapes
from scipy.stats import theilslopes, rankdata
from shapely.geometry import shape, LineString, Point
from shapely.ops import unary_union
import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
import json, warnings
warnings.filterwarnings('ignore',message='File .* has GPKG')
root=Path(os.environ['HANRIVER_FLAT_ARCHIVE']); out=Path(os.environ['HANRIVER_ADDITIONAL_OUTPUT']); out.mkdir(parents=True,exist_ok=True);
files=sorted(root.glob('WaterMask*')); years=np.array([int(f.name.split('_')[-1][:4]) for f in files]); assert len(years)==28
with rio.open(files[0]) as d: tr=d.transform; crs=d.crs; bounds=d.bounds; profile=d.profile
A=[]
for f in files:
 with rio.open(f) as d:
  assert d.transform==tr and d.crs==crs and d.nodata==255
  a=d.read(1); assert set(np.unique(a))=={0,1,255}; A.append(a)
A=np.stack(A); W=A==1; V=A!=255; F=V.all(axis=0)
with rio.open(next(root.glob('Common_Valid*'))) as d: assert np.array_equal(F,d.read(1)==1)
ha=lambda a: float(np.count_nonzero(a)*.09)
yy=tr.f+tr.e*(np.arange(F.shape[0])+.5); xx=tr.c+tr.a*(np.arange(F.shape[1])+.5); X,Y=np.meshgrid(xx,yy)
start=W[0]; end=W[-1]; G=~start&end; L=start&~end
trans=np.sum(W[1:]!=W[:-1],axis=0); adj=np.sum((W[1:]!=W[:-1]) & (np.diff(years)==1)[:,None,None],axis=0)
# Exhaustive, disjoint classification of the observed sequence on F.
classes=[('Always non-water',trans==0 & ~start)] # replaced below
classes=[('Always non-water',(trans==0)&~start),('Always water',(trans==0)&start),('Single observed loss',(trans==1)&start),('Single observed gain',(trans==1)&~start),('One dry excursion',(trans==2)&start),('One wet excursion',(trans==2)&~start),('Recurrent (3+ transitions)',trans>=3)]
C=np.full(F.shape,255,dtype=np.uint8)
for k,(name,m) in enumerate(classes): C[F&m]=k
assert (C[F]!=255).all() and sum(ha(F&m) for _,m in classes)==ha(F) or np.isclose(sum(ha(F&m) for _,m in classes),ha(F))
traj=pd.DataFrame([{'class':n,'area_ha':ha(F&m),'fixed_support_pct':100*ha(F&m)/ha(F)} for n,m in classes]);traj.to_csv(out/'trajectory.csv',index=False)
# Archive trajectory taxonomy audit, precedence: persistent -> final three endpoint changes -> recurrent adjacent -> remainder.
arch=[(trans==0)&~start,(trans==0)&start,L&(~W[-3:]).all(axis=0),G&W[-3:].all(axis=0)]
a_used=np.logical_or.reduce(arch);arch.append((adj>=2)&~a_used);arch.append(~np.logical_or.reduce(arch));arch_area=[ha(F&m) for m in arch]
arch_old=pd.read_csv(root/'V10_B_Trajectory_Areas.csv').Area_ha.to_numpy();print('Archive trajectory recomputed',arch_area,'archive',arch_old,'match',np.allclose(arch_area,arch_old))
# Verify archived annual series.
fixed=np.array([ha(F&w) for w in W]); annual=np.array([ha(w) for w in W]); df=pd.read_csv(root/'V10_B_Fixed_Support_Annual_Series.csv');assert np.allclose(fixed,df.Fixed_Support_Area_ha) and np.allclose(annual,df.Annual_Observed_Area_ha)
pd.DataFrame({'year':years,'annual_ha':annual,'fixed_ha':fixed,'valid_ha':[ha(v) for v in V]}).to_csv(out/'annual.csv',index=False)
# Overlap, turnover and net area for all pairs, both footprints.
pairs=[]; jmat=np.eye(len(years)); jp=np.eye(len(years)); grid=(np.indices(F.shape)[0]//17)*1000+np.indices(F.shape)[1]//17
# geographic partitions defined on round 5 km UTM northings, not selected by losses.
zones=np.digitize(Y,[1770000,1775000,1780000]); zone_labels=['South (<1770 km)','1770-1775 km','1775-1780 km','North (>=1780 km)']
def metrics(q,a,b):
 g=~a&b&q;l=a&~b&q;h=a&b&q; gg=ha(g);ll=ha(l);hh=ha(h);t=gg+ll; j=hh/(hh+t) if hh+t else np.nan
 return gg,ll,hh,t,j,1-abs(gg-ll)/t if t else np.nan
def localcomp(q,a,b,groups):
 g=~a&b&q;l=a&~b&q; t=g.sum()+l.sum();
 if not t:return np.nan
 ng=np.bincount(groups[g].astype(int),minlength=int(groups.max()+1));nl=np.bincount(groups[l].astype(int),minlength=int(groups.max()+1));return 2*np.minimum(ng,nl).sum()/t
for i in range(len(years)):
 for j in range(i+1,len(years)):
  for mode,q in [('fixed',F),('pairwise',V[i]&V[j])]:
   g,l,h,t,jac,comp=metrics(q,W[i],W[j]); row={'from':int(years[i]),'to':int(years[j]),'lag':int(years[j]-years[i]),'support':mode,'valid_ha':ha(q),'start_ha':h+l,'end_ha':h+g,'gain_ha':g,'loss_ha':l,'persistent_ha':h,'turnover_ha':t,'net_ha':g-l,'jaccard':jac,'compensation':comp,'within_grid_comp':localcomp(q,W[i],W[j],grid),'within_zone_comp':localcomp(q,W[i],W[j],zones)}
   row['between_grid_comp']=comp-row['within_grid_comp'];row['between_zone_comp']=comp-row['within_zone_comp'];pairs.append(row)
   (jmat if mode=='fixed' else jp)[i,j]=(jmat if mode=='fixed' else jp)[j,i]=jac
pairs=pd.DataFrame(pairs);pairs.to_csv(out/'pairwise_overlap.csv',index=False)
lag=pairs.groupby(['support','lag']).jaccard.agg(n='count',median='median',q25=lambda x:x.quantile(.25),q75=lambda x:x.quantile(.75),min='min',max='max').reset_index();lag.to_csv(out/'lag_overlap.csv',index=False)
sel={(1995,2000),(2000,2005),(2005,2010),(2010,2015),(2015,2020),(2020,2025),(1995,2025)}
comp=pairs[pairs.apply(lambda r:(r['from'],r['to']) in sel,axis=1)].copy();comp.to_csv(out/'compensation.csv',index=False)
zone_rows=[]
for a,b in sorted(sel):
 i,j=np.where(years==a)[0][0],np.where(years==b)[0][0];
 for z,label in enumerate(zone_labels):
  q=F&(zones==z);g,l,h,t,jac,c=metrics(q,W[i],W[j]);zone_rows.append({'from':a,'to':b,'zone':label,'valid_ha':ha(q),'start_ha':h+l,'end_ha':h+g,'gain_ha':g,'loss_ha':l,'net_ha':g-l,'turnover_ha':t,'jaccard':jac,'compensation':c,'always_water_ha':ha(q&W.all(axis=0))})
zone=pd.DataFrame(zone_rows);zone.to_csv(out/'northing_zones.csv',index=False)
# Raw vs connected endpoint classes; exactly aligned on shared valid support.
con=[];R={}
for f in root.glob('Probability_Ensemble_AllValid*'):
 y=int(f.name.split('_')[-1][:4]); i=np.where(years==y)[0][0]
 with rio.open(f) as d:
  assert d.transform==tr and d.crs==crs; a=d.read(1); assert np.array_equal(np.isfinite(a),V[i]);R[y]=a>=.50;assert not (W[i]&~R[y]).any()
for a,b in [(1995,2025),(2004,2005)]:
 i,j=np.where(years==a)[0][0],np.where(years==b)[0][0]; q=V[i]&V[j]; ra,rb=R[a],R[b]; wa,wb=W[i],W[j];
 for mode,qq in [('pairwise',q),('fixed',F)]:
  cl=wa&~wb&qq;cg=~wa&wb&qq; g,l,h,t,jac,c=metrics(qq,ra,rb);gg,ll,hh,tt,jj,cc=metrics(qq,wa,wb);con.append({'from':a,'to':b,'support':mode,'raw_start_ha':ha(ra&qq),'raw_end_ha':ha(rb&qq),'raw_gain_ha':g,'raw_loss_ha':l,'raw_net_ha':g-l,'connected_net_ha':gg-ll,'connected_loss_ha':ll,'loss_threshold_nonwater_ha':ha(cl&~rb),'loss_still_candidate_ha':ha(cl&rb),'connected_gain_ha':gg,'gain_threshold_nonwater_at_start_ha':ha(cg&~ra),'gain_candidate_at_start_ha':ha(cg&ra),'excluded_start_ha':ha(ra&~wa&qq),'excluded_end_ha':ha(rb&~wb&qq)})
con=pd.DataFrame(con);con.to_csv(out/'connectivity.csv',index=False)
# Width along the fixed, independently archived 4.94-km main-channel reference.
ref=gpd.read_file(next(root.glob('*Reference_Centerline*'))).geometry.iloc[0];assert ref.geom_type=='LineString'
# sample transects at exact line-polygon intersections; width of water segment containing the station.
# 150 m primary, 300 m subsample and orientation sensitivity with 120 m tangent baseline.
def poly(mask):
 return unary_union([shape(g) for g,v in shapes(mask.astype('uint8'),mask=mask,transform=tr) if v==1])
def segments(geom):
 if geom.geom_type=='LineString':return [geom]
 if hasattr(geom,'geoms'):return [s for g in geom.geoms for s in segments(g)]
 return []
stations=np.arange(150,ref.length-149,150); widths=[]
for i,y in enumerate(years):
 wp=poly(W[i]);vp=poly(V[i]);
 for h in [60,120]:
  for s in stations:
   pt=ref.interpolate(s); x,yc=pt.x,pt.y; p=ref.interpolate(max(0,s-h));r=ref.interpolate(min(ref.length,s+h)); dx=r.x-p.x;dy=r.y-p.y;n=np.hypot(dx,dy);nx=-dy/n;ny=dx/n; line=LineString([(x-1000*nx,yc-1000*ny),(x+1000*nx,yc+1000*ny)])
   # require both edges of the same central segment and 15m of observed nonwater beyond each edge.
   cand=[seg for seg in segments(wp.intersection(line)) if seg.distance(pt)<1e-6];w=np.nan;reason='reference station not within water'
   if len(cand)==1:
    seg=cand[0]; a,b=sorted([line.project(Point(seg.coords[0])),line.project(Point(seg.coords[-1]))]);
    if a>15 and b<1985:
     outside=[line.interpolate(a-15),line.interpolate(b+15)]
     if all(vp.covers(k) and not wp.covers(k) for k in outside):w=seg.length;reason='valid'
     else: reason='margin lacks observed non-water'
    else:reason='transect truncated'
   elif len(cand)>1:reason='ambiguous central segment'
   widths.append({'year':int(y),'station_m':int(s),'tangent_half_length_m':h,'width_m':w,'status':reason,'x':x,'y':yc})
wd=pd.DataFrame(widths);wd.to_csv(out/'widths.csv',index=False)
ww=wd[wd.tangent_half_length_m==60].pivot(index='station_m',columns='year',values='width_m'); common=ww.dropna(); endpoints=ww[[1995,2025]].dropna(); sens=wd[wd.tangent_half_length_m==120].pivot(index='station_m',columns='year',values='width_m')[[1995,2025]].dropna();
# candidate rank split no p-values: rank contrast on observed years.
def pettitt(s):
 r=rankdata(s);u=2*np.cumsum(r)-np.arange(1,len(r)+1)*(len(r)+1);i=np.argmax(abs(u[:-1]));return {'left':int(years[i]),'right':int(years[i+1]),'K':float(abs(u[i]))}
S={'support_ha':ha(F),'fixed_start':fixed[0],'fixed_end':fixed[-1],'fixed_net':fixed[-1]-fixed[0],'fixed_pct':100*(fixed[-1]-fixed[0])/fixed[0],'fixed_gain':ha(F&G),'fixed_loss':ha(F&L),'fixed_turnover':ha(F&(G|L)),'fixed_persistent':ha(F&start&end),'all_wet':ha(F&W.all(axis=0)),'endpoint_wet_intermittent':ha(F&start&end&~W.all(axis=0)),'endpoint_wet_intermittent_pct':100*ha(F&start&end&~W.all(axis=0))/ha(F&start&end),'ever_water':ha(F&W.any(axis=0)),'archive_match':bool(np.allclose(arch_area,arch_old)),'endpoint_final_loss_2':ha(F&L&(~W[-2:]).all(axis=0)),'endpoint_final_loss_3':ha(F&L&(~W[-3:]).all(axis=0)),'endpoint_final_gain_2':ha(F&G&W[-2:].all(axis=0)),'endpoint_final_gain_3':ha(F&G&W[-3:].all(axis=0)),'fixed_sen':theilslopes(fixed,years).slope,'fixed_pettitt':pettitt(fixed),'annual_pettitt':pettitt(annual),'width_n':len(ww),'width_complete':len(common),'width_endpoint_n':len(endpoints),'width_start_median':float(endpoints[1995].median()),'width_end_median':float(endpoints[2025].median()),'width_change_median':float((endpoints[2025]-endpoints[1995]).median()),'width_change_iqr':(endpoints[2025]-endpoints[1995]).quantile([.25,.75]).tolist(),'width_300_n':len(endpoints.loc[endpoints.index%300==0]),'width_300_change_median':float((endpoints[2025]-endpoints[1995]).loc[endpoints.index%300==0].median()),'width_120_n':len(sens),'width_120_change_median':float((sens[2025]-sens[1995]).median()),'width_complete_start_median':float(common[1995].median()),'width_complete_end_median':float(common[2025].median()),'width_complete_change_median':float((common[2025]-common[1995]).median()),'width_complete_sen_median':float(np.median([theilslopes(row.values,years).slope for _,row in common.iterrows()])) if len(common) else None}
(out/'summary.json').write_text(json.dumps(S,indent=2));print(json.dumps(S,indent=2));print(traj.to_string(index=False));print('lag',lag[lag.lag.isin([1,2,5,10,15,20,30])].to_string(index=False));print('comp',comp[['from','to','support','gain_ha','loss_ha','compensation','within_grid_comp','between_grid_comp','within_zone_comp','between_zone_comp']].to_string(index=False));print(zone[(zone['from']==1995)&(zone['to']==2025)].to_string(index=False));print(con.to_string(index=False));
# Publication figures.
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.labelsize':9,'axes.titlesize':10,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight','savefig.pad_inches':.12})
colors=['#e5e5e5','#176c9b','#bd382f','#e19a28','#72abc3','#a7c77b','#735097']; labels=[n for n,m in classes]; extent=[bounds.left/1000,bounds.right/1000,bounds.bottom/1000,bounds.top/1000];
# focus on domain, omit always-dry background beyond support; grid exact.
fig,(ax,bx)=plt.subplots(1,2,figsize=(8.1,5.3),gridspec_kw={'width_ratios':[1.0,1.05]},layout='constrained'); masked=np.ma.masked_where(C==255,C);ax.imshow(masked,cmap=ListedColormap(colors),norm=BoundaryNorm(np.arange(-.5,7.5),7),extent=extent,interpolation='nearest');ax.set(xlabel='Easting (km)',ylabel='Northing (km)',title='(a) Observed state histories');ax.set_aspect('equal'); ax.set_xlim(bounds.left/1000,bounds.right/1000);ax.set_ylim(bounds.bottom/1000,bounds.top/1000);ax.xaxis.set_major_locator(MultipleLocator(3));ax.yaxis.set_major_locator(MultipleLocator(4));ax.annotate('N',xy=(849.5,1783.4),xytext=(849.5,1782),ha='center',arrowprops=dict(arrowstyle='-|>',lw=1));ax.plot([840,842],[1767,1767],c='k',lw=2);ax.text(841,1767.2,'2 km',ha='center',fontsize=8)
# bar chart of all classes; dry displayed separately as text to improve readability of changes.
val=traj.area_ha.values; idx=np.arange(1,7);bx.barh(np.arange(len(idx)),val[idx],color=[colors[k] for k in idx]);bx.set_yticks(np.arange(len(idx)),[labels[k] for k in idx]);bx.invert_yaxis();bx.set(xlabel='Mapped area (ha)',title='(b) Areas on fixed support');bx.set_xlim(0,max(val[1:])*1.25);bx.grid(axis='x',alpha=.2);[bx.text(val[k]+12,j,f'{val[k]:,.2f}',va='center',fontsize=8) for j,k in enumerate(idx)];bx.text(.02,-.16,f'Always non-water: {val[0]:,.2f} ha (light gray in a)',transform=bx.transAxes,fontsize=8);fig.savefig(out/'Figure_14.png',dpi=600);fig.savefig(out/'Figure_14.tif',dpi=600,pil_kwargs={'compression':'tiff_lzw'});plt.close(fig)
fig,(ax,bx)=plt.subplots(1,2,figsize=(8.2,3.8),layout='constrained',gridspec_kw={'width_ratios':[1,1.12]});im=ax.imshow(jmat,vmin=.45,vmax=1,cmap='viridis',origin='lower'); ticks=np.arange(0,len(years),5); ax.set_xticks(ticks,years[ticks],rotation=45);ax.set_yticks(ticks,years[ticks]);ax.set(xlabel='Observed year',ylabel='Observed year',title='(a) Fixed-support Jaccard similarity');fig.colorbar(im,ax=ax,label='Jaccard overlap',shrink=.85)
for typ,col,style in [('fixed','#16688e','-'),('pairwise','#b86124','--')]:
 d=lag[lag.support==typ];bx.plot(d.lag,d['median'],style,c=col,label=typ.title(),lw=1.6);bx.fill_between(d.lag,d.q25,d.q75,color=col,alpha=.16);bx.scatter(d.lag,d['median'],c=col,s=np.maximum(8,d.n*1.1),alpha=.8);bx.set(xlabel='Elapsed years',ylabel='Jaccard overlap',title='(b) Lag-conditioned overlap');bx.legend(frameon=False);bx.set_ylim(0.4,1);bx.grid(alpha=.2)
fig.savefig(out/'Figure_15.png',dpi=600);fig.savefig(out/'Figure_15.tif',dpi=600,pil_kwargs={'compression':'tiff_lzw'});plt.close(fig)
fig,(ax,bx)=plt.subplots(2,1,figsize=(8.1,5.2),layout='constrained',gridspec_kw={'height_ratios':[1,1.18]}); f=comp[comp.support=='fixed'].copy();f=f[f['to']-f['from']==5]; lab=[f'{a}\u2013{b}' for a,b in zip(f['from'],f['to'])];i=np.arange(len(f));ax.bar(i,100*f.within_grid_comp,color='#267b9d',label='Within 510 m cells');ax.bar(i,100*f.between_grid_comp,bottom=100*f.within_grid_comp,color='#e29d43',label='Between cells');ax.bar(i,100*(1-f.compensation),bottom=100*f.compensation,color='#dedede',label='Uncompensated');ax.set_xticks(i,lab);ax.set(ylabel='Turnover fraction (%)',ylim=(0,100),title='(a) Compensation on full-series support');ax.legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=3,frameon=False)
# actual years including gaps blank, fixed transect sample heatmap
all_year=np.arange(1995,2026); image=ww.reindex(columns=all_year).values; cm=plt.colormaps['viridis'].copy();cm.set_bad('#e4e4e4');im=bx.imshow(image,aspect='auto',interpolation='nearest',extent=[1994.5,2025.5,stations[-1]/1000+.075,stations[0]/1000-.075],cmap=cm);bx.set(xlabel='Year',ylabel='Distance along reference (km)',title='(b) Contiguous wetted width at fixed main-channel transects');fig.colorbar(im,ax=bx,label='Wetted width (m)',shrink=.9);fig.savefig(out/'Figure_16.png',dpi=600);fig.savefig(out/'Figure_16.tif',dpi=600,pil_kwargs={'compression':'tiff_lzw'});plt.close(fig)
# Spatial zone chart and raster reference, supplementary to core results.
fig,(ax,bx)=plt.subplots(1,2,figsize=(7.8,4.6),layout='constrained',gridspec_kw={'width_ratios':[1,1.15]}); endclass=np.full(F.shape,np.nan);endclass[F]=0;endclass[F&start&end]=1;endclass[F&L]=2;endclass[F&G]=3;ax.imshow(np.ma.masked_invalid(endclass),cmap=ListedColormap(['#eeeeee','#7ab5d1','#c93f36','#e5a23a']),norm=BoundaryNorm(np.arange(-.5,4.5),4),extent=extent,interpolation='nearest');ax.plot(np.asarray(ref.coords)[:,0]/1000,np.asarray(ref.coords)[:,1]/1000,c='#333333',lw=1);[ax.axhline(y,c='k',ls='--',lw=.7) for y in [1770,1775,1780]];ax.set(xlabel='Easting (km)',ylabel='Northing (km)',title='(a) Fixed geographic bands');ax.set_aspect('equal');ax.set_xlim(bounds.left/1000,bounds.right/1000);ax.set_ylim(bounds.bottom/1000,bounds.top/1000);ax.xaxis.set_major_locator(MultipleLocator(3));ax.yaxis.set_major_locator(MultipleLocator(4));d=zone[(zone['from']==1995)&(zone['to']==2025)].iloc[::-1];y=np.arange(4);bx.barh(y,-d.loss_ha,color='#c93f36',label='Loss');bx.barh(y,d.gain_ha,color='#e5a23a',label='Gain');bx.axvline(0,c='k',lw=.6);bx.set_yticks(y,['>=1780','1775-1780','1770-1775','<1770']);bx.invert_yaxis();bx.set(xlabel='Gain and loss (ha)',ylabel='Northing band (km)',title='(b) 1995-2025 exchange');bx.legend(frameon=False);fig.savefig(out/'Figure_17.png',dpi=600);fig.savefig(out/'Figure_17.tif',dpi=600,pil_kwargs={'compression':'tiff_lzw'});plt.close(fig)
