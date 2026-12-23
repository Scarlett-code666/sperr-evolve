"""Paired validation against both the uniform grid and V2, with actual decodes."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from campaign_v2 import cases,read
from run import load,emit,encode,stock,stats,decode,now
from allocation import allocate
from allocation_v2 import rate_v2
from adaptive import adaptive
from validate import lock

out=Path('results/v3/adaptive')

def grid(x,t,cfg,threads):
    start=now()
    cap=math.floor(x.size*t/8)
    b,detail=allocate(x,cap,cfg,lambda q:encode(stock,x,1,q,threads)[0],
                     lambda b:decode(stock,b,x,threads)[0])
    end=now()
    y,_=decode(stock,b,x,threads)
    m=stats(x,y,float(x.max())-float(x.min()))
    return dict(**m,bytes=len(b),allocated=detail['allocated'],internal_decodes=detail['internal_decodes'],
                wall=now()-start,encode=end-start),b

def slab(x):
    # Keep the entire contiguous X axis to retain both single and multi-block geometries.
    a,b,c=x.shape
    z,y=min(24,a),min(96,b)
    return np.ascontiguousarray(x[(a-z)//2:(a-z)//2+z,(b-y)//2:(b-y)//2+y,:])

def evaluate(x,t,cfg,threads,rotate):
    methods={
        'grid':lambda:grid(x,t,cfg,threads),
        'direct':lambda:adaptive(x,t,cfg,threads,align=False),
        'align':lambda:adaptive(x,t,cfg,threads),
        'v2':lambda:rate_v2(x,t,cfg,threads)[:2]}
    keys=list(methods)
    data={}
    for k in keys[rotate:]+keys[:rotate]:
        row,b=methods[k]()
        assert len(b)==row['bytes'] and .999*math.floor(x.size*t/8)<=len(b)<=math.floor(x.size*t/8)
        row['sha']=hashlib.sha256(b).hexdigest()
        data[k]=row
    assert data['direct']['allocated']==data['align']['allocated']
    assert data['align']['rmse']<=data['direct']['rmse']
    if len(data['grid']['allocated'])==1:
        assert data['grid']['sha']==data['direct']['sha'] and data['direct']['internal_decodes']==0
    return data

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--full',action='store_true')
    p.add_argument('--threads',type=int,default=2)
    args=p.parse_args()
    scope='full' if args.full else 'slabs'
    targets=[.75] if args.full else [.25,.75,2.]
    params=read(Path('results/v2/freeze-B.json'))['assignments']
    seen=set()
    files=['adaptive_study.py','EXP02-Bitrate/adaptive.py','EXP02-Bitrate/allocation.py',
           'EXP02-Bitrate/allocation_v2.py','build/stock.dll','build/v2/research.dll']
    lock(out,scope+'.json',dict(hashes={k:hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in files},
                                threads=args.threads,targets=targets,params=params))
    for i,(batch,r) in enumerate(cases()):
        if args.full and (batch!='cross' or r['family'] in seen):continue
        seen.add(r['family'])
        cfg=params[r['family'] if batch=='cross' else 'final']['parent']
        x=None
        for j,t in enumerate(targets):
            dst=out/scope/r['family']/r['field']/(str(t)+'.json')
            if dst.exists():continue
            if x is None:
                field=load(r)
                x=field if args.full else slab(field)
                del field
            if not np.ptp(x):raise ValueError(r['field'])
            metrics=evaluate(x,t,cfg,args.threads,(i+j)%4)
            emit(dst,dict(row=r,batch=batch,target=t,threads=args.threads,scope=scope,
                          shape=x.shape,config=cfg,methods=metrics))
            print(dst,metrics['direct']['internal_decodes'],round(metrics['align']['psnr']-metrics['v2']['psnr'],4),flush=True)
if __name__=='__main__':main()
