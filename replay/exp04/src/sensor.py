"""Measurement perturbations in acquisition order, applied before window extraction."""
import hashlib, io, json, re, zipfile
from pathlib import Path
from xml.etree import ElementTree
import numpy as np
import pandas as pd
from scipy.io import loadmat
from src.data import MAT, CELLS, VOLTAGE, raw_oxford, _parse_calce_date_key
from src.measure import keep, transform, quality, METHODS, MIX

ROOT = Path(__file__).resolve().parents[1]
LOCK=json.loads((ROOT/"cohort.json").read_text())
LEVELS=[-2,-1,-.5,.5,1,2]
ADC={f"adc_{i}mV":i for i in (1,2,5)}
GAIN={f"gain_{v:+g}pct":v for v in LEVELS}
OFFSET={f"offset_{v:+g}mA":v for v in (-10,-5,5,10)}
CONDITIONS=list(VOLTAGE)+list(ADC)+list(GAIN)+list(OFFSET)
METHODS_ALL=(*METHODS,"local_iso")
THIN=("sort","sg","iso","local_iso")
def source_calce(path):
    # Fixed format verified against the four raw file digests in run.py.
    pat=re.compile(b''.join(rb'<c r="'+bytes([k])+rb'\d+"[^>]*><v>([^<]+)</v></c>' for k in range(66,76)))
    with zipfile.ZipFile(path) as z:
        names=sorted([n for n in z.namelist() if n.endswith(".xlsx") and not Path(n).name.startswith("~$")],key=_parse_calce_date_key)
        for n in names:
            with zipfile.ZipFile(io.BytesIO(z.read(n))) as f:
                strings=[''.join(x.itertext()) for x in ElementTree.fromstring(f.read('xl/sharedStrings.xml'))]
                x=f.read('xl/worksheets/sheet2.xml').split(b'<sheetData>')[1].split(b'</row>',1)
                header=[strings[int(i)] for i in re.findall(rb'<v>(\d+)</v>',x[0])]
                if header[1]!='Test_Time(s)' or header[5:10]!=['Cycle_Index','Current(A)','Voltage(V)','Charge_Capacity(Ah)','Discharge_Capacity(Ah)']:
                    raise ValueError((n,header))
                rows=pat.findall(x[1])
                if len(rows)!=x[1].count(b'</row>'):raise ValueError(n+' schema mismatch')
                a=np.asarray(rows,float)
            for number in np.unique(a[:,4]):
                d=a[a[:,4]==number]
                cc=d[d[:,5]>.40]
                inds=np.flatnonzero(d[:,5]<-.1)
                v,q,t=cc[:,6],cc[:,7],cc[:,0]
                y=np.nan
                if len(inds)>=10 and len(v)>=15 and np.ptp(v)>=.30 and inds[0]>0 and np.diff(d[:,8]).min()>=-1e-5:
                    y=(d[inds,8].max()-d[inds[0]-1,8])/1.1
                pre=d[:inds[0],5] if len(inds) else np.array([])
                pos=pre[pre>.01]
                yield n,str(int(number)),y,v,q,t,float(pos[-1]) if len(pos) else np.nan

def source_oxford(cell):
    for source,cycle,y,v,q,reason in raw_oxford(cell):
        if reason:
            yield source,cycle,np.nan,v,q,np.array([])
        else:
            t=np.asarray(cell[cycle]['C1ch']['t'],float)
            yield source,cycle,y,v,q,(t-t[0])*86400.

def cohort(data,c,mat,smoke):
    it=source_oxford(mat[c]) if c.startswith('Cell') else source_calce(data/(c+'.zip'))
    records=[];times={}
    for i,(file,cy,y,v,q,t,*term) in enumerate(it):
        if not .40<np.float32(y)<=np.float32(1.08) or not np.isfinite([v,q,t]).all(): continue
        if len(t)!=len(v) or np.any(np.diff(t)<0): raise ValueError((c,i,"clock order"))
        records.append((dict(cell=c,record=i,proto=int(not term or term[0]<=.10),source=file,cycle=cy,soh=float(np.float32(y))),v,q))
        times[i]=t-t[0]
        if smoke and len(records)==24:break
    kept=keep(records,(3.7,4.0),include_jump=True)
    selected=[]
    for row,v,q in records:
        i=row['record']
        if i not in kept:continue
        t=times[i]
        m=(v>=3.7)&(v<=4.0)
        inside=m[:-1]&m[1:]
        row.update(jump=int(row['status_3.7']=='kept'),points=len(v),window_n=int(m.sum()),dt_s=float(np.median(np.diff(t))),
                   dv_mV=1000*np.median(np.diff(v)[inside]) if inside.any() else np.nan,
                   duration_s=float(t[-1]),proxy_mV=quality(v))
        selected.append((row,v,q,t,kept[i]))
    ids=np.asarray([r['record'] for r,*_ in selected if r['jump']],'<i8')
    targets=np.asarray([r['soh'] for r,*_ in selected if r['jump']],'<f4')
    digest=hashlib.sha256(ids.tobytes()+targets.tobytes()).hexdigest()
    if len(ids)<19 or (not smoke and digest!=LOCK[c]['sha']):raise ValueError((c,'cohort mismatch',len(ids),digest))
    return selected

def white(c,i,stream,n):
    # Match the earlier Oxford realizations. CALCE has its own cell IDs.
    return np.random.default_rng([stream,int(c[4:]),i]).normal(size=n)

