"""Compare the original V2, memoized V2 and optional extra search."""
import argparse,hashlib
from pathlib import Path
import numpy as np
from campaign_v2 import cases,read
from run import load,emit,decode,stock,stats
from adaptive_study import slab
from probe_search import original,search
from validate import lock

out=Path("results/v3/probes")
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--full',action='store_true')
    args=p.parse_args()
    scope='full' if args.full else 'slabs'
    threads=4 if args.full else 2
    targets=[70.] if args.full else [55.,70.,85.]
    params=read(Path('results/v2/freeze-A.json'))['assignments']
    files=['probe_study.py','probe_search.py','adaptive_study.py','build_probes.py','EXP01-PSNR/probe_cache.h',
           'research_v2.py','build/v2/research.dll','build/probes/codec.dll','build/stock.dll']
    lock(out,scope+'.json',dict(hashes={k:hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in files},
                                threads=threads,targets=targets,params=params))
    seen=set()
    for i,(batch,r) in enumerate(cases()):
        if args.full and (batch!='cross' or r['family'] in seen):continue
        seen.add(r['family'])
        cfg=params[r['family'] if batch=='cross' else 'final']
        x=None
        for j,t in enumerate(targets):
            dst=out/scope/r['family']/r['field']/(str(t)+'.json')
            if dst.exists():continue
            if x is None:
                field=load(r)
                x=field if args.full else slab(field)
                del field
            span=float(x.max())-float(x.min())
            methods={
                'v2':lambda:original.quality_v2(x,t,cfg['group'],cfg['parent'],threads),
                'cached':lambda:search(x,t,cfg,threads),
                'polish':lambda:search(x,t,cfg,threads,polish=True)}
            data={}
            keys=list(methods)
            start=(i+j)%3
            for k in keys[start:]+keys[:start]:
                z,b=methods[k]()
                assert len(z['probes'])<=11
                if z['ok']:
                    y,_=decode(stock,b,x,threads)
                    m=stats(x,y,span)
                    assert t<=z['psnr']==m['psnr']<=t+.1 and len(b)==z['bytes']
                    z['sha']=hashlib.sha256(b).hexdigest()
                    del y
                data[k]=z
            base=data['v2']
            assert data['cached'].get('sha')==base.get('sha')
            assert data['cached']['probes']==base['probes']
            if base['ok']:
                assert data['polish']['bytes']<=base['bytes']
                if args.full:
                    original_record=read(Path('results/v2/cross',r['family'],r['field'],'A',str(t)+'.json'))
                    assert base['sha']==original_record['stream_sha256']
            emit(dst,dict(row=r,scope=scope,batch=batch,target=t,threads=threads,
                          shape=x.shape,config=cfg,methods=data))
            print(dst,base['ok'],round(base['wall']/data['cached']['wall'],3),flush=True)

if __name__=='__main__':main()
