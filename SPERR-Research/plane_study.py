"""Interleaved CPU and GPU trials with a single calibrated stock stream per case."""
from pathlib import Path
import argparse
import hashlib
import statistics as st
import numpy as np
import subprocess
import planes
from planes import api,QUANT,MORTON,REFINE
from run import emit,power_scheme
from campaign_v2 import cases
from validate import lock

out=Path('results/v3/planes')
hybrid=176|QUANT|MORTON|REFINE

def trial(x,m,q,k,n):
    if k=='stock':
        b,t=api.encode(api.stock,x,m,q,n)
        return b,dict(encode=t)
    if k=='wave':
        api.setup(dict(mask=608))
        b,t=api.encode(api.cand,x,m,q,n)
        p=api.profile()
        return b,dict(encode=t,device=p['gpu_forward'])
    return planes.encode(x,m,q,k,n)

def measure(x,mode,target,n,options,reps):
    power=power_scheme()
    ref,b=api.calibrate(x,mode,target,threads=n)
    if b is None:raise ValueError('stock calibration failed')
    q=ref['request']
    y,_=api.decode(api.stock,b,x,n)
    timings={k:[] for k in options}
    order=list(options)
    for i in range(reps+1):
        for key in order:
            stream,row=trial(x,mode,q,options[key],n)
            if stream!=b:raise ValueError((key,mode,target,x.shape,'stream mismatch'))
            if not i:
                check,_=api.decode(api.stock,stream,x,n)
                if not api.same(check,y):raise ValueError('reconstruction mismatch')
                del check
            else:timings[key].append(row)
            del stream
        order=order[1:]+order[:1]
        if power_scheme()!=power:raise RuntimeError('power scheme changed')
    assert all(z['calls']['morton']>0 for z in timings['hybrid'])
    med={k:st.median(z['encode'] for z in vv) for k,vv in timings.items()}
    return dict(request=q,bytes=len(b),psnr=ref['psnr'],rmse=ref['rmse'],power=power,
                payload_sha256=hashlib.sha256(b).hexdigest(),
                reconstruction_sha256=hashlib.sha256(memoryview(y)).hexdigest(),
                median=med,samples=timings)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--full',action='store_true')
    p.add_argument('--isolated',action='store_true')
    args=p.parse_args()
    scope='full' if args.full else 'tiles'
    if args.isolated:scope+='-isolated'
    n=4 if args.full else 1
    reps=3 if args.full else 5
    options={'stock':'stock','cpu':176,'hybrid':hybrid}
    if not args.full:options.update(wave='wave',quant=176|QUANT,morton=176|QUANT|MORTON)
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True).strip()
    files=['plane_study.py','planes.py','build_planes.py','EXP03-Speed/planes.h','EXP03-Speed/planes.cu',
           'build/stock.dll','build/planes/codec.dll','build/planes/kernels.dll']
    if not args.full:files.extend(['build/candidate.dll','build/wave.dll'])
    lock(out,scope+'.json',dict(hashes={k:hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in files},
                              threads=n,options=options,gpu=gpu,reps=reps))
    seen=set()
    for batch,r in cases():
        if r['family'] in seen or (args.full and batch!='cross'):continue
        seen.add(r['family'])
        x=None
        for mode,t in [(1,.75),(2,70.)]:
            dst=out/scope/r['family']/(str(mode)+'.json')
            if dst.exists():continue
            if x is None:
                volume=api.load(r)
                if args.full:x=volume
                else:
                    slices=tuple(slice((a-min(a,k))//2,(a-min(a,k))//2+min(a,k))
                                 for a,k in zip(volume.shape,(80,192,192)))
                    x=np.ascontiguousarray(volume[slices])
                del volume
            result=measure(x,mode,t,n,options,reps)
            emit(dst,dict(row=r,batch=batch,shape=x.shape,mode=mode,target=t,scope=scope,
                          raw=x.nbytes,threads=n,**result))
            m=result['median']
            print(dst,round(m['stock']/m['hybrid'],3),round(m['cpu']/m['hybrid'],3),flush=True)
if __name__=='__main__':main()
