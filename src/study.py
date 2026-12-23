"""LOCO experiments. Surface extraction failures and the intersection of matched records."""
import hashlib,io,json,zipfile
import numpy as np
import pandas as pd
from scipy.io import loadmat
import torch
from src.sensor import MAT,CELLS,MIX,VOLTAGE,LOCK,build,cases
from src.engine import fit,infer,intervals
KEY=["dataset","variant","method","calibration","condition","stride","cohort"]
M=["attempts","used","yield_pct","rmse_pp","mae_pp","bias_pp","picp_pct","mpiw_pp","winkler_pp","ic_mae","reversal_pct"]

def plan(smoke):
    for ds in ("calce","oxford"):
        cells=CELLS[ds][:3] if smoke else CELLS[ds]
        for seed in ([42] if smoke else [42,43,44]):
            for variant in (["frozen","retrained","augmented"] if ds=="calce" else ["frozen"]):
                for cell in cells:
                    yield ds,cells,seed,variant,cell

def jobname(job):
    ds,_,s,v,c=job
    return f"{ds}_{v}_{s}_{c}"

def score(p):
    p=p.copy()
    ok=p.valid==1
    diff=100*(p.mid-p.soh)
    width=100*(p.upper-p.lower)
    miss=100*np.maximum(0,np.maximum(p.soh-p.upper,p.lower-p.soh))
    p['rmse_pp']=diff.pow(2).where(ok)
    p['mae_pp']=diff.abs().where(ok)
    p['bias_pp']=diff.where(ok)
    p['picp_pct']=(100*(miss==0)).where(ok)
    p['mpiw_pp']=width.where(ok)
    p['winkler_pp']=(width+40*miss).where(ok)
    frames=[]
    for cohort,group in [('eligible',p),('paired',p[p.paired==1])]:
        g=group.groupby([k for k in KEY if k!='cohort']+['cell','seed','draw'])
        s=g[M[3:]].mean()
        s['rmse_pp']=np.sqrt(s.rmse_pp)
        s['attempts']=g.size()
        s['used']=g.valid.sum()
        s['yield_pct']=100*s.used/s.attempts
        frames.append(s.reset_index().assign(cohort=cohort))
    return pd.concat(frames,ignore_index=True)

def read(folder):
    d=pd.read_csv(folder/'features.csv.gz')
    d['soh']=d.soh.astype('float32')
    return d,np.load(folder/'X.npy',mmap_mode='r')

def get_training(data,cells,method,aug):
    samples=[];ys=[]
    for c in cells:
        d,x=data[c]
        base=d[(d.method==method)&(d.stride==1)&(d.role=='test')&(d.condition=='clean')&(d.valid==1)]
        if len(base)==0:raise ValueError(c+' no training records')
        ys.append(base.soh.to_numpy())
        ids=[base.idx.to_numpy()]
        if aug:
            for level in MIX[1:]:
                h=d[(d.role=='train')&(d.condition==level)].set_index('record').loc[base.record]
                ids.append(np.where(h.valid,h.idx,ids[0]))
        samples.append(x[np.stack(ids)])
    return np.concatenate(samples,axis=1),np.concatenate(ys)

def run_fold(data,job,device,epochs,folder):
    ds,cells,seed,variant,c=job
    trainpool=[n for n in cells if n!=c]
    method='sort' if variant=='frozen' else 'iso'
    d,x=data[c]
    t=d[d.role=='test'].copy()
    # Match all reconstruction methods on each cell, record and realization, including thinning where available.
    t['paired']=t.groupby(['record','condition','draw']).valid.transform('min')
    if variant!='frozen':t=t[(t.method=='iso')&(t.stride==1)&t.condition.isin(VOLTAGE)].copy()
    valid=t.valid==1
    testx=x[t.loc[valid,'idx'].to_numpy()]
    curves=[];splits=[];preds=[];oof=[]
    for k,held in enumerate(trainpool):
        train=[n for n in trainpool if n!=held]
        s=seed+cells.index(c)*1000+k
        xb,yb=get_training(data,train,method,variant=='augmented')
        net,mu,sd,trace=fit(xb,yb,device,epochs,s)
        f,xa=data[held]
        mask=(f.role=='test')&(f.condition=='clean')
        if variant!='frozen':mask=mask|(f.role=='cal')
        a=f[mask&(f.method==method)&(f.stride==1)&(f.valid==1)].copy()
        a[['lo','mid','hi']]=infer(net,xa[a.idx.to_numpy()],mu,sd,device)
        oof.append(a)
        preds.append(infer(net,testx,mu,sd,device))
        splits.append(dict(test=c,train='|'.join(train),cal=held,n_train=len(yb),n_cal=len(a),seed=s))
        curves.append(pd.DataFrame(dict(epoch=np.arange(1,epochs+1),loss=trace,cal=held)))
        torch.save(dict(weights=net.state_dict(),mu=torch.tensor(mu),sd=torch.tensor(sd)),folder/(held+'.pt'))
    cal=pd.concat(oof,ignore_index=True)
    cal.to_csv(folder/'oof.csv',index=False)
    pd.DataFrame(splits).to_csv(folder/'splits.csv',index=False)
    pd.concat(curves).to_csv(folder/'loss.csv',index=False)
    t[['lo','mid','hi']]=np.nan
    t.loc[valid,['lo','mid','hi']]=np.mean(preds,axis=0)
    log=[];res=[]
    for m,g in t.groupby("method"):
        for kind in (['normalized'] if variant=='frozen' else ['QR','normalized','mixed','quality']):
            res.append(intervals(g,cal,kind,log,m))
    p=pd.concat(res,ignore_index=True).assign(dataset=ds,seed=seed,variant=variant)
    pd.DataFrame(log).to_csv(folder/'margins.csv',index=False)
    p.to_csv(folder/'predictions.csv.gz',index=False,compression={"method":"gzip","compresslevel":2})
    score(p).to_csv(folder/'metrics.csv',index=False)

def summarize(out,folders):
    d=pd.concat([pd.read_csv(f/'metrics.csv') for f in folders],ignore_index=True)
    d.to_csv(out/'draws.csv',index=False)
    cells=d.groupby(KEY+['cell','seed'])[M].mean().reset_index()
    cells.to_csv(out/'cells.csv',index=False)
    g=cells.groupby(KEY+['seed'])
    seeds=g[M].mean()
    seeds['n_cells']=g.size()
    seeds['scored_cells']=g.rmse_pp.count()
    seeds['worst_cell_picp']=g.picp_pct.min()
    seeds['attempts_total']=g.attempts.sum()
    seeds['used_total']=g.used.sum()
    seeds.to_csv(out/'seeds.csv')
    a=seeds.groupby(level=KEY).agg(['mean','std'])
    a.columns=['_'.join(v) for v in a.columns]
    a.to_csv(out/'summary.csv')
    pair=d[d.cohort=='paired'].set_index(['dataset','cell','seed','condition','draw'])
    results=[]
    for name,left,right in [('iso_vs_sort',('iso',1),('sort',1)),('iso_vs_sg',('iso',1),('sg',1)),
                            ('local_vs_full',('local_iso',1),('iso',1)),('thin_vs_native_iso',('iso',15),('iso',1)),
                            ('thin_iso_vs_sg',('iso',15),('sg',15)),('thin_iso_vs_sort',('iso',15),('sort',15))]:
        def part(v):
            return pair[(pair.variant=='frozen')&(pair.method==v[0])&(pair.stride==v[1])][M]
        a,b=part(left).align(part(right),join='inner',axis=0)
        if not (a.used==b.used).all():raise ValueError(name)
        results.append((a[M[3:]]-b[M[3:]]).assign(n=a.used,contrast=name).reset_index())
    pd.concat(results,ignore_index=True).to_csv(out/'paired_deltas.csv',index=False)

def run(a,out,valid,seal,save):
    smoke=a.mode=='smoke'
    jobs=list(plan(smoke))
    folders=[]
    for ds in ['calce','oxford']:
        cells=CELLS[ds][:3] if smoke else CELLS[ds]
        data={};mat=None
        for c in cells:
            f=out/'input'/c
            f.mkdir(parents=True,exist_ok=True)
            if not valid(f,'cache.json'):
                if ds=='oxford' and mat is None:mat=loadmat(a.data/MAT,simplify_cells=True)
                print('Prepare',c,flush=True)
                build(a.data,f,c,mat,smoke)
                seal(f,'cache.json')
            data[c]=read(f)
        for job in jobs:
            if job[0]!=ds:continue
            folder=out/'folds'/jobname(job)
            folder.mkdir(parents=True,exist_ok=True)
            folders.append(folder)
            if valid(folder):
                print('Verified',folder.name,flush=True)
                continue
            print(f'[{len(folders)}/{len(jobs)}]',folder.name,flush=True)
            run_fold(data,job,a.device,1 if smoke else 250 if ds=='calce' else 200,folder)
            seal(folder)
            save(out/'status.json',dict(mode=a.mode,finished=len(folders),total=len(jobs),complete=False))
        del data,mat
    if not all(valid(f) for f in folders):raise ValueError('incomplete run')
    summarize(out,folders)
    save(out/'status.json',dict(mode=a.mode,finished=len(folders),total=len(jobs),complete=True))

def verify_archive(path):
    from src.verify import check
    check(path)
