"""Pruned allocation compared with paired ten-point allocation on the same data."""
from pathlib import Path
import hashlib
from adaptive_study import cases,read,load,grid,slab,lock,emit
from focused_study import outside
from pruned import pruned

out=Path('results/v3/pruned')
def main():
    files=['pruned_study.py','EXP02-Bitrate/pruned.py','EXP02-Bitrate/allocation.py',
           'adaptive_study.py','focused_study.py','build/stock.dll']
    n=2
    params=read(Path('results/v2/freeze-B.json'))['assignments']
    lock(out,'design.json',dict(threads=n,targets=[.25,.75,2.],params=params,
         hashes={k:hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in files}))
    for i,(batch,r) in enumerate(cases()):
        volume=load(r)
        cfg=params[r['family'] if batch=='cross' else 'final']['parent']
        for task,scope,cut in [('adaptive','slabs',slab),('focused','disjoint',outside)]:
            x=cut(volume)
            for j,t in enumerate([.25,.75,2.]):
                tail=Path(scope,r['family'],r['field'],str(t)+'.json')
                dst=out/tail
                if dst.exists():continue
                ref=read(out.parent/task/tail)['methods']['grid']
                methods={}
                for func in ([grid,pruned] if (i+j)%2 else [pruned,grid]):
                    rec,b=func(x,t,cfg,n)
                    rec['sha']=hashlib.sha256(b).hexdigest()
                    assert rec['sha']==ref['sha'] and rec['allocated']==ref['allocated']
                    assert rec['psnr']==ref['psnr'] and rec['bytes']==ref['bytes']
                    methods[func.__name__]=rec
                emit(dst,dict(row=r,scope=scope,batch=batch,target=t,threads=n,
                              shape=x.shape,config=cfg,methods=methods))
                print(dst,methods['pruned']['block_decodes'],flush=True)
        del volume
if __name__=='__main__':main()
