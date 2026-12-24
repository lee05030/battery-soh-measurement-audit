"""Independent rescore. Run from workspace or release root with the returned archive."""
import zipfile,json,hashlib,io
from pathlib import Path
import numpy as np
import pandas as pd
out=Path('exp04_review'); out.mkdir(exist_ok=True)
arc=Path('exp04_COMPLETE.zip')
z=zipfile.ZipFile(arc)
sha=hashlib.sha256(arc.read_bytes()).hexdigest()
def file(k):return z.open('exp04/'+k)
def csv(k):return pd.read_csv(file(k+'.csv'))
mf=json.load(file('manifest.json'))
codebase=Path("MST_Exp04") if Path("MST_Exp04/run.py").is_file() else Path('replay/exp04')
assert mf['mode']=='full' and mf['raw']==json.loads((codebase/'raw_sha256.json').read_text())
for n,h in mf['code'].items():
 assert hashlib.sha256((codebase/n).read_bytes()).hexdigest()==h,n
metrics=['rmse_pp','mae_pp','bias_pp','picp_pct','mpiw_pp','winkler_pp','attempts','used','hits','yield_pct','cop_pct']
K=['dataset','method','variant','calibration','condition','cohort','stage','support']
F=K+['cell','seed','draw']
def check(calc,ref,keys,columns):
 a=calc.set_index(keys)[columns].sort_index()
 b=ref.set_index(keys)[columns].sort_index()
 assert a.index.is_unique and a.index.equals(b.index),(keys,len(a),len(b))
 print(len(a),'rows',((a-b).abs().max()).to_dict(),flush=True)
 np.testing.assert_allclose(a,b,atol=1e-8,rtol=1e-6,equal_nan=True)
D=[]; B=[]; n=0; fits=0
folders=[x[6:-len('predictions.csv.gz')] for x in z.namelist() if x.endswith('predictions.csv.gz')]
assert len(folders)==360
for j,f in enumerate(folders):
 splits=csv(f+'splits');fits+=len(splits)
 df=pd.read_csv(file(f+'predictions.csv.gz'),compression='gzip',float_precision='round_trip',usecols=['dataset','cell','seed','variant','method','condition','draw','calibration','valid','paired','record','soh','lower','upper','mid','jump','proto'])
 n+=len(df)
 ds,c,s,v,m=df.loc[0,['dataset','cell','seed','variant','method']]
 if j%50==0:print(j,f,flush=True)
 # Labels are stored by the trainer as float32, predictions as float64.
 # Restore the original float32 labels before inclusive comparisons.
 df['soh']=df['soh'].astype('float32').astype('float64')
 x=df[['soh','mid','lower','upper']].to_numpy().T
 y,p,lo,hi=x
 e=100*(p-y)
 ok=df.valid.to_numpy()==1
 assert np.isfinite(x[:,ok]).all() and np.all(hi[ok]>=lo[ok])
 hit=(lo<=y)&(y<=hi)
 w=(hi-lo)*100
 a=pd.DataFrame(dict(rmse_pp=e*e,mae_pp=np.abs(e),bias_pp=e,picp_pct=100.*hit,mpiw_pp=w,winkler_pp=w+4000*(np.maximum(lo-y,0)+np.maximum(y-hi,0)),hits=hit.astype(int)))
 block=pd.MultiIndex.from_frame(df[['calibration','condition','draw']])
 ids,labels=pd.factorize(block)
 assert len(labels)==100
 A=a.to_numpy()
 proto=df.proto.to_numpy().astype(bool)
 cohorts={'eligible':np.ones(len(df),bool)}
 if ds=='calce':cohorts.update(protocol=proto,jump=df.jump.to_numpy().astype(bool))
 for co,mask in cohorts.items():
  for stage,t in [('all',mask),('lt80',mask&(y<.8))]:
   den=np.bincount(ids[t],minlength=100)
   if not den.any(): continue
   assert den.min()>0
   for supp,avail in [('own',ok),('paired',df.paired.to_numpy()==1)]:
    u=t&avail
    assert (ok[u]).all()
    used=np.bincount(ids[u],minlength=100)
    val=np.array([np.bincount(ids[u],weights=col,minlength=100) for col in A[u].T]).T
    val[:,:6]/=np.where(used>0,used,np.nan)[:,None]
    val[:,0]=np.sqrt(val[:,0])
    tab=pd.DataFrame(val,columns=a.columns)
    tab[['calibration','condition','draw']]=labels.to_frame(index=False).to_numpy()
    D.append(tab.assign(attempts=den,used=used,yield_pct=100*used/den,cop_pct=100*val[:,6]/den,cohort=co,stage=stage,support=supp,dataset=ds,method=m,cell=c,seed=s,variant=v))
for k in z.namelist():
 if k.endswith('/features.csv.gz'):
  b=pd.read_csv(z.open(k),compression='gzip')
  b=b[b.method=='pava']
  clean=b[(b.role=='test')&(b.condition=='clean')]
  tr=b[(b.role=='train')&(b.shared_clean==1)]
  ca=b[(b.role=='cal')&(b.shared_clean==1)]
  B.append(dict(dataset=k.split('/')[2],cell=k.split('/')[3],attempts=len(clean),jump=clean.jump.sum(),common=clean.shared_clean.sum(),mixed=ca.paired.sum(),fallback=tr.fallback.sum(),training_pairs=len(tr)))
b=pd.DataFrame(B)
b.to_csv(out/'support.csv',index=False)
print(b.groupby('dataset').sum(numeric_only=True))
d=pd.concat(D,ignore_index=True)
d['draw']=d.draw.astype(int)
check(d,csv('draws'),F,metrics)
cs=d.groupby(K+['cell','seed'])[metrics].mean()
cell=cs.groupby(level=K+['cell']).mean()
check(cell.reset_index(),csv('cells'),K+['cell'],metrics)
a=cs.groupby(level=K+['seed']).mean().groupby(level=K).agg(['mean','std'])
a.columns=['_'.join(x) for x in a.columns]
a['min_cell_picp_pct']=cell.groupby(level=K).picp_pct.min()
check(a.reset_index(),csv('summary'),K,list(a.columns))
assert fits==2232 and n==6314400
pr=cell.reset_index().query("dataset=='calce' and variant=='augmented' and calibration=='quality' and cohort=='protocol' and stage=='lt80' and condition in ['noise_5mV','noise_10mV']")
pr.to_csv(out/'late_cells.csv',index=False)
print('pool',pr.query("support=='own'").groupby(['method','condition']).hits.sum()/121)
report=dict(sha256=sha,records=n,folds=len(folders),fits=fits,draw_rows=len(d),groups=len(a),manifest=mf)
(out/'audit.json').write_text(json.dumps(report,indent=2))
print('Verified',sha,n,fits)
