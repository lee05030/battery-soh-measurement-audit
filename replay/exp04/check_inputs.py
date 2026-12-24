"""Read all five source files without training or depositing intermediate data."""
import argparse
from pathlib import Path
from run import digest, EXPECTED
from src.sensor import cohort, loadmat, MAT, CELLS

def main(data):
    for name, check in EXPECTED.items():
        if digest(data/name)!=check:raise ValueError(name)
    for ds in ['calce','oxford']:
        mat=loadmat(data/MAT,simplify_cells=True) if ds=='oxford' else None
        counts=[0]*4
        for c in CELLS[ds]:
            rows=[r for r,*_ in cohort(data,c,mat,False)]
            values=[len(rows),sum(r['proto'] for r in rows),sum(r['jump'] for r in rows),sum(r['proto'] and r['soh']<.8 for r in rows)]
            print(c,values,flush=True)
            counts=[a+b for a,b in zip(counts,values)]
        print(ds,'eligible, protocol, jump, protocol<80',counts)
        if (ds=='calce' and counts!=[2474,2403,2401,121]) or (ds=='oxford' and counts[2]!=517):
            raise ValueError((ds,counts))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    main(p.parse_args().data)
