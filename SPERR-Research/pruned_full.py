"""Complete-field follow-up for the ten-point allocation, one case per internal family."""
from pathlib import Path
import hashlib
from adaptive_study import cases,grid,read,lock,load,emit
from pruned import pruned

def main():
    out=Path('results/v3/pruned')
    n=4
    params=read(Path('results/v2/freeze-B.json'))['assignments']
    files=['pruned_full.py','EXP02-Bitrate/pruned.py','adaptive_study.py',
           'EXP02-Bitrate/allocation.py','build/stock.dll']
    lock(out,'full.json',dict(threads=n,targets=[.75],params=params,
            hashes={k:hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in files}))
    seen=set()
    for batch,r in cases():
        family=r['family']
        if batch!='cross' or family in seen:continue
        seen.add(family)
        tail=Path('full',family,r['field'],'0.75.json')
        dst=out/tail
        if dst.exists():continue
        x=load(r)
        cfg=params[family]['parent']
        control=read(out.parent/'adaptive'/tail)['methods']['grid']
        methods={}
        for func in ([grid,pruned] if len(seen)%2 else [pruned,grid]):
            v,b=func(x,.75,cfg,n)
            v['sha']=hashlib.sha256(b).hexdigest()
            assert all(control[k]==v[k] for k in ('sha','allocated','bytes','psnr','rmse'))
            methods[func.__name__]=v
        emit(dst,dict(row=r,scope='full',batch=batch,target=.75,threads=n,shape=x.shape,
                      config=cfg,methods=methods))
        print(dst,methods['pruned']['block_decodes'],methods['grid']['wall']/methods['pruned']['wall'],flush=True)
        del x

if __name__=='__main__':main()
