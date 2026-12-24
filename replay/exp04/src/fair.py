"""Controlled reconstruction, augmentation and calibration comparison."""
import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat
from scipy.signal import savgol_filter
from src.sensor import cohort, white, MAT, CELLS, VOLTAGE, MIX, quality, transform
from src.engine import fit, infer, intervals

CELLS['thin']=CELLS['oxford']
KINDS=['QR','normalized','mixed','quality']
KEY=['dataset','method','variant','calibration','condition','cohort','stage','support']
METRICS=['yield_pct','cop_pct','rmse_pp','mae_pp','bias_pp','picp_pct','mpiw_pp','winkler_pp']

def methods(ds):
    return ['pava','sg21','sg301' if ds=='oxford' else 'sg11']

def plan(smoke):
    for ds in ['calce','oxford','thin']:
        cells=CELLS[ds][:3] if smoke else CELLS[ds]
        for seed in ([42] if smoke else [42,43,44]):
            for c in cells:
                for arm in ['clean','augmented']:
                    for m in methods(ds):
                        yield ds,cells,seed,arm,c,m

def jobname(job):
    ds,_,s,arm,c,m=job
    return f'{ds}_{s}_{c}_{arm}_{m}'

def build(data,folder,c,mat,smoke,ds):
    ref=cohort(data,c,mat,smoke)
    # Align Oxford with exp02/03. CALCE retains eligible records for nested QC contrasts.
    if ds!='calce':
        ref=[u for u in ref if u[0]['jump']]
    pd.DataFrame([r for r,*_ in ref]).to_csv(folder/'records.csv',index=False)
    mix=np.random.default_rng([805,int(c[4:])]).permutation(np.resize(MIX,len(ref)))
    h=15 if ds=='thin' else 1
    rows=[];arrays=[]
    for j,(r,v,q,t,target) in enumerate(ref):
        i=r['record']
        def emit(role,k,draw,stream):
            dv,bias=VOLTAGE[k]
            z=(v+(dv*white(c,i,stream,len(v))+bias)/1000.)[::h]
            proxy=quality(z)
            group=[]
            for m in methods(ds):
                if m=='pava':
                    x=transform(z,q[::h],'iso')
                else:
                    w=int(m[2:])
                    x=None if len(z)<w else transform(savgol_filter(z,w,3),q[::h],'sort')
                ok=x is not None and np.isfinite(x).all()
                group.append(dict(cell=c,record=i,soh=r['soh'],jump=r['jump'],proto=r['proto'],role=role,
                        condition=k,draw=draw,method=m,valid=int(ok),idx=len(arrays) if ok else -1,
                        band=int(np.digitize(proxy,[1.5,3.5])) if np.isfinite(proxy) else -1))
                if ok:arrays.append(x)
            joint=min(a['valid'] for a in group)
            rows.extend(dict(a,paired=joint) for a in group)
        for k in VOLTAGE:
            for draw in range((2 if smoke else 5) if k.startswith('noise_') else 1):
                emit('test',k,draw,42+draw)
        for k in MIX[1:]:emit('train',k,0,803)
        emit('cal',mix[j],0,804)
    d=pd.DataFrame(rows)
    clean=d[(d.role=='test')&(d.condition=='clean')&(d.paired==1)&(d.jump==1)]
    d['shared_clean']=d.record.isin(clean.record).astype(int)
    d['fallback']=((d.role=='train')&(d.shared_clean==1)&(d.paired==0)).astype(int)
    if not np.isfinite(d.soh).all() or not len(clean):raise ValueError(c)
    d.to_csv(folder/'features.csv.gz',index=False,compression='gzip')
    np.save(folder/'X.npy',np.stack(arrays).astype('float32'))

def read(f):
    d=pd.read_csv(f/'features.csv.gz')
    d['soh']=d.soh.astype('float32')
    return d,np.load(f/'X.npy',mmap_mode='r')

def get_training(data,train,m,augmented):
    xx=[]; yy=[]
    for c in train:
        f,x=data[c]
        f=f[(f.method==m)&(f.shared_clean==1)]
        base=f[(f.role=='test')&(f.condition=='clean')].sort_values('record')
        ids=[base.idx.to_numpy()]
        if augmented:
            for k in MIX[1:]:
                a=f[(f.role=='train')&(f.condition==k)].set_index('record').loc[base.record]
                ids.append(np.where(a.paired==1,a.idx,ids[0]))
        if np.min(ids)<0:raise ValueError('invalid training index')
        xx.append(x[np.stack(ids)]);yy.append(base.soh.to_numpy())
    return np.concatenate(xx,axis=1),np.concatenate(yy)

def run_fold(data,job,device,epochs,folder):
    ds,cells,seed,arm,c,m=job
    pool=[n for n in cells if n!=c]
    d,x=data[c]
    t=d[(d.role=='test')&(d.method==m)].copy()
    ok=t.valid==1
    xt=x[t.loc[ok,'idx'].to_numpy()]
    curves=[];splits=[];preds=[];oof=[]
    for k,held in enumerate(pool):
        train=[n for n in pool if n!=held]
        s=seed+cells.index(c)*1000+k
        xb,yb=get_training(data,train,m,arm=='augmented')
        net,mu,sd,trace=fit(xb,yb,device,epochs,s)
        f,xa=data[held]
        mask=((f.role=='test')&(f.condition=='clean'))|(f.role=='cal')
        a=f[mask&(f.method==m)&(f.shared_clean==1)&(f.paired==1)].copy()
        a[['lo','mid','hi']]=infer(net,xa[a.idx.to_numpy()],mu,sd,device)
        oof.append(a)
        preds.append(infer(net,xt,mu,sd,device))
        splits.append(dict(test=c,train='|'.join(train),cal=held,n_train=len(yb),n_cal=len(a),seed=s))
        curves.append(pd.DataFrame(dict(epoch=np.arange(1,epochs+1),loss=trace,cal=held)))
        torch.save(dict(weights=net.state_dict(),mu=torch.tensor(mu),sd=torch.tensor(sd)),folder/(held+'.pt'))
    cal=pd.concat(oof,ignore_index=True)
    cal.to_csv(folder/'oof.csv',index=False)
    pd.DataFrame(splits).to_csv(folder/'splits.csv',index=False)
    pd.concat(curves).to_csv(folder/'loss.csv',index=False)
    t[['lo','mid','hi']]=np.nan
    t.loc[ok,['lo','mid','hi']]=np.mean(preds,axis=0).astype(float)
    log=[]
    p=pd.concat([intervals(t,cal,kind,log,m) for kind in KINDS],ignore_index=True)
    p=p.assign(dataset=ds,variant=arm,seed=seed)
    pd.DataFrame(log).to_csv(folder/'margins.csv',index=False)
    p.to_csv(folder/'predictions.csv.gz',index=False,compression={'method':'gzip','compresslevel':2})
    score(p).to_csv(folder/'metrics.csv',index=False)

def score(p):
    p=p.copy()
    ok=p.valid==1
    err=100*(p.mid-p.soh)
    width=100*(p.upper-p.lower)
    miss=100*np.maximum(0,np.maximum(p.soh-p.upper,p.lower-p.soh))
    p['rmse_pp']=err**2
    p['mae_pp']=err.abs()
    p['bias_pp']=err
    p['picp_pct']=(100*(miss==0)).where(ok)
    p['mpiw_pp']=width
    p['winkler_pp']=width+40*miss
    p['hits']=(ok&(miss==0)).astype(int)
    frames=[]
    cohorts={'eligible':p}
    if p.dataset.iloc[0]=='calce':
        cohorts.update(protocol=p[p.proto==1],jump=p[p.jump==1])
    for co,a in cohorts.items():
        for age,b in [('all',a),('lt80',a[a.soh<.80])]:
            if not len(b):continue
            keys=['dataset','method','variant','calibration','condition','cell','seed','draw']
            for label in ['own','paired']:
                h=b.copy()
                if label=='paired':
                    h.loc[h.paired==0,METRICS[2:]]=np.nan
                    h['hits']=h.hits*h.paired
                g=h.groupby(keys)
                v=g[METRICS[2:]].mean()
                v['rmse_pp']=np.sqrt(v.rmse_pp)
                v['attempts']=g.size()
                v['used']=g.rmse_pp.count()
                v['hits']=g.hits.sum()
                v['yield_pct']=100*v.used/v.attempts
                v['cop_pct']=100*v.hits/v.attempts
                frames.append(v.reset_index().assign(cohort=co,stage=age,support=label))
    return pd.concat(frames,ignore_index=True)

def summarize(out,folders):
    d=pd.concat([pd.read_csv(f/'metrics.csv') for f in folders],ignore_index=True)
    d.to_csv(out/'draws.csv',index=False)
    stats=METRICS+['attempts','used','hits']
    per=d.groupby(KEY+['cell','seed'])[stats].mean()
    per.to_csv(out/'cells_seeds.csv')
    cells=per.groupby(level=KEY+['cell']).mean()
    cells.to_csv(out/'cells.csv')
    byseed=per.groupby(level=KEY+['seed']).mean()
    byseed.to_csv(out/'seeds.csv')
    a=byseed.groupby(level=KEY).agg(['mean','std'])
    a.columns=['_'.join(v) for v in a.columns]
    g=cells.groupby(level=KEY)
    a['min_cell_picp_pct']=g.picp_pct.min()
    a['n_cells']=g.size()
    a['scored_cells']=g.rmse_pp.count()
    a['used_total']=g.used.sum()
    a['attempts_total']=g.attempts.sum()
    a.to_csv(out/'summary.csv')
    frame=cells.reset_index()
    effects=[]
    for ds,b in frame.groupby('dataset'):
        for axis,left,right in ([('method',m,'pava') for m in methods(ds)[1:]]+[('variant','augmented','clean')]):
            idx=[k for k in KEY+['cell'] if k!=axis]
            def select(value):return b[b[axis]==value].set_index(idx)[METRICS+['used']]
            l,r=select(left),select(right)
            if not l.index.equals(r.index):raise ValueError('pair keys')
            mask=l.index.get_level_values('support')=='paired'
            if not (l.used[mask]==r.used[mask]).all():raise ValueError('unequal support')
            effects.append((l-r).reset_index().assign(contrast=left+' minus '+right,**{axis:'contrast'}))
    delta=pd.concat(effects,ignore_index=True)
    delta.to_csv(out/'deltas_cells.csv',index=False)
    g=delta.groupby(KEY+['contrast'])
    summary=g[METRICS].mean()
    summary['cells']=g.rmse_pp.count()
    summary['lower_rmse_left']=g.rmse_pp.apply(lambda x:(x<0).sum())
    summary.to_csv(out/'deltas.csv')
