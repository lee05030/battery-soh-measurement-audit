"""Read-only archive validation; weights are never loaded."""
import io,zipfile,json,hashlib
import pandas as pd
import numpy as np
from src.sensor import cases,VOLTAGE,LOCK
from src.study import plan,jobname,score,KEY,M

def check(path):
    def require(value,what):
        if not value:raise ValueError(what)
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        require(len(set(names))==len(names) and z.testzip() is None,'zip integrity')
        roots={n.split('/')[0] for n in names}
        require(len(roots)==1,'root')
        root=roots.pop()+'/'
        def raw(s):return z.read(root+s)
        def obj(s):return json.loads(raw(s))
        def csv(s):return pd.read_csv(io.BytesIO(raw(s)),compression='gzip' if s.endswith('.gz') else None)
        def hashes(f,m):
            for name,h in obj(f+m).items():
                if name.endswith(('.pt','.npy')):continue
                require(hashlib.sha256(raw(f+name)).hexdigest()==h,f+name)
        status=obj('status.json');meta=obj('manifest.json')
        smoke=meta['mode']=='smoke'
        jobs=list(plan(smoke))
        require(status['complete'] and status['mode']==meta['mode'] and status['total']==status['finished']==len(jobs),'run state')
        with zipfile.ZipFile(io.BytesIO(raw('source.zip'))) as src:
            for n,h in meta['code'].items():require(hashlib.sha256(src.read(n)).hexdigest()==h,n)
        targets={}
        for c in sorted({j[-1] for j in jobs}):
            f='input/'+c+'/'
            hashes(f,'cache.json')
            t=csv(f+'records.csv')
            require(t.record.is_unique and t.cell.eq(c).all(),f)
            if not smoke:
                data=t.record.to_numpy('<i8').tobytes()+t.soh.to_numpy('<f4').tobytes()
                require(hashlib.sha256(data).hexdigest()==LOCK[c]['sha'],c+' labels')
            targets[c]=t.set_index('record').soh
        n=0; all_scores=[]
        for job in jobs:
            ds,cells,seed,v,c=job
            f='folds/'+jobname(job)+'/'
            hashes(f,'done.json')
            s=csv(f+'splits.csv')
            require(s.cal.is_unique and set(s.cal)==set(cells)-{c},f+'calibration')
            for a in s.itertuples():
                require(a.test==c and set(a.train.split('|'))==set(cells)-{c,a.cal},f+'train')
            a=csv(f+'oof.csv')
            require(set(a.cell)==set(s.cal) and len(a)==s.n_cal.sum(),f+'OOF')
            p=csv(f+'predictions.csv.gz')
            require(p.cell.eq(c).all() and p.seed.eq(seed).all() and p.variant.eq(v).all() and p.dataset.eq(ds).all(),f+'identity')
            keys=['condition','draw','stride','method','calibration']
            combos=set()
            for k,d,h,ms in cases(ds=='oxford',2 if smoke else 5):
                if v=='frozen':combos.update((k,d,h,m,'normalized') for m in ms)
                elif k in VOLTAGE and h==1:combos.update((k,d,h,'iso',cal) for cal in ('QR','normalized','mixed','quality'))
            counts=p.groupby(keys).size()
            require(set(counts.index)==combos and counts.eq(len(targets[c])).all(),f+'conditions')
            require(not p.duplicated(keys+['record']).any() and np.allclose(p.soh,p.record.map(targets[c]),atol=1e-7,rtol=0),f+'record')
            ok=p.valid==1
            require(np.isfinite(p.loc[ok,['mid','lower','upper']]).all().all() and (p.loc[ok,'lower']<=p.loc[ok,'upper']).all() and p.loc[~ok,'mid'].isna().all(),f+'interval')
            if v=='frozen':
                require(p.paired.eq(p.groupby(['record','condition','draw']).valid.transform('min')).all(),f+'pairing')
            # Recompute metrics from the CSV on its original target and median precision.
            p['soh']=p.soh.astype('float32')
            all_scores.append(score(p))
            n+=len(p)
        keys=KEY+['cell','seed','draw']
        a=pd.concat(all_scores).set_index(keys)[M].sort_index()
        b=csv('draws.csv').set_index(keys)[M].sort_index()
        require(a.index.equals(b.index) and np.allclose(a,b,atol=.0002,rtol=0,equal_nan=True),'score replay')
        for name in ['summary','seeds','cells','paired_deltas']:require(len(csv(name+'.csv'))>0,name)
        print('Verified',meta['mode'],len(jobs),'tasks',n,'rows',len(a),'metric groups',flush=True)
