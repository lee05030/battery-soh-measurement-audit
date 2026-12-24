from src.fair import CELLS, MAT, plan, jobname, loadmat, build, read, run_fold, summarize
def run(a,out,valid,seal,save):
    smoke=a.mode=='smoke'
    jobs=list(plan(smoke))
    folders=[]
    for ds in ['calce','oxford','thin']:
        cells=CELLS[ds][:3] if smoke else CELLS[ds]
        data={};mat=None
        for c in cells:
            f=out/'input'/ds/c
            f.mkdir(parents=True,exist_ok=True)
            if not valid(f,'cache.json'):
                if ds!='calce' and mat is None:mat=loadmat(a.data/MAT,simplify_cells=True)
                print('Prepare',c,flush=True)
                build(a.data,f,c,mat,smoke,ds)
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
