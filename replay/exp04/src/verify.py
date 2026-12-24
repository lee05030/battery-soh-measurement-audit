"""Verify manifest, per-fold hashes, paired validity, held-out splits and aggregate checks."""
import io,json,zipfile,hashlib
import pandas as pd
import numpy as np
from src.fair import plan,jobname,KINDS,KEY,CELLS,VOLTAGE,methods

def check(path):
    with zipfile.ZipFile(path) as z:
        def require(ok,message):
            if not ok:raise ValueError(message)
        require(z.testzip() is None,'corrupt zip')
        root=z.namelist()[0].split('/')[0]+'/'
        def obj(n):return json.loads(z.read(root+n+'.json'))
        def frame(n):return pd.read_csv(z.open(root+n+'.csv'))
        def hashes(name):
            for k,h in obj(name).items():
                if k.endswith(('.pt','.npy')):continue
                data=z.read(root+name.rsplit('/',1)[0]+'/'+k)
                require(hashlib.sha256(data).hexdigest()==h,k)
        manifest=obj('manifest')
        smoke=manifest['mode']=='smoke'
        require(root==('smoke_' if smoke else '')+'exp04/','mode mismatch')
        with zipfile.ZipFile(io.BytesIO(z.read(root+'source.zip'))) as code:
            for k,h in manifest['code'].items():
                require(hashlib.sha256(code.read(k)).hexdigest()==h,k)
        jobs=list(plan(smoke))
        require(obj('status')==dict(mode=manifest['mode'],finished=len(jobs),total=len(jobs),complete=True),'status')
        feats={};counts={}
        for ds in ['calce','oxford','thin']:
            rec=[]
            for c in (CELLS[ds][:3] if smoke else CELLS[ds]):
                f='input/'+ds+'/'+c+'/'
                hashes(f+'cache')
                rec.append(frame(f+'records'))
                b=pd.read_csv(z.open(root+f+'features.csv.gz'),compression='gzip')
                require(len(b)==len(rec[-1])*3*(18 if smoke else 30),f+' size')
                g=b.groupby(['role','condition','record','draw'])
                require(g.method.nunique().eq(3).all() and g.valid.transform('min').eq(b.paired).all(),f+' intersection')
                counts[ds,c]=b.loc[b.shared_clean==1,'record'].nunique()
                feats[ds,c]=b
            r=pd.concat(rec)
            if not smoke:
                expected=(2474,2401,2403) if ds=='calce' else (517,517,517)
                require((len(r),r.jump.sum(),r.proto.sum())==expected,ds+' cohorts')
                if ds=='calce':
                    require(len(r[(r.proto==1)&(r.soh<.8)])==121,'late-life protocol denominator')
        n=0
        for ds,cells,seed,arm,c,m in jobs:
            f='folds/'+jobname((ds,cells,seed,arm,c,m))+'/'
            hashes(f+'done')
            s=frame(f+'splits')
            oof=frame(f+'oof')
            require(np.isfinite(oof[['lo','mid','hi']]).all().all(),f+' OOF values')
            require(set(oof.cell)==set(cells)-{c},f+' OOF membership')
            require(set(s.cal)==set(cells)-{c} and len(s)==len(cells)-1 and s.test.eq(c).all(),f+' split')
            for row in s.itertuples():
                b=feats[ds,row.cal]
                exp=b[(b.method==m)&(b.shared_clean==1)&(b.paired==1)&((b.role=='cal')|((b.role=='test')&(b.condition=='clean')))]
                observed=oof[oof.cell==row.cal]
                require(len(exp)==row.n_cal==len(observed) and
                        exp[['role','condition','record']].reset_index(drop=True).equals(observed[['role','condition','record']].reset_index(drop=True)),f+' OOF support')
                tr=set(row.train.split('|'))
                require(tr==set(cells)-{row.cal,c} and row.n_train==sum(counts[ds,x] for x in tr),f+' train')
            loss=frame(f+'loss')
            require(np.isfinite(loss.loss).all() and len(loss)==len(s)*(1 if smoke else 250 if ds=='calce' else 200),f+' losses')
            p=pd.read_csv(z.open(root+f+'predictions.csv.gz'),compression='gzip')
            n+=len(p)
            b=feats[ds,c]
            t=b[(b.role=='test')&(b.method==m)]
            require(len(p)==len(t)*4 and set(p.calibration)==set(KINDS) and p.method.eq(m).all() and p.seed.eq(seed).all() and p.cell.eq(c).all() and p.variant.eq(arm).all() and p.dataset.eq(ds).all(),f+' identity')
            keys=['record','condition','draw']
            require(not p.duplicated(keys+['calibration']).any(),f+' duplicate')
            q=p.merge(t[keys+['paired','valid','soh']],on=keys,validate='many_to_one')
            require(len(q)==len(p) and q.paired_x.eq(q.paired_y).all() and q.valid_x.eq(q.valid_y).all() and np.allclose(q.soh_x,q.soh_y),f+' pairing')
            a=p[p.valid==1]
            require(np.isfinite(a[['mid','lower','upper']]).all().all() and (a.upper>=a.lower).all(),f+' intervals')
        s=frame('summary')
        require(not s.duplicated(KEY).any() and s.yield_pct_mean.between(0,100.000001).all(),'summary')
        cells=frame('cells')
        j=s.merge(cells.groupby(KEY).picp_pct.min().rename('min_checked').reset_index(),on=KEY,validate='one_to_one')
        require(len(j)==len(s) and np.allclose(j.min_cell_picp_pct,j.min_checked,equal_nan=True),'min PICP')
        require(len(frame('deltas'))>0,'no paired contrasts')
        print('Verified',manifest['mode'],len(jobs),'folds',n,'predictions',len(s),'groups')
