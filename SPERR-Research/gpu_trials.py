"""One benchmark process. Interleave encoders and include all CPU/GPU transfers."""
import argparse,hashlib,statistics as st,subprocess
from pathlib import Path
import numpy as np
from run import emit,power_scheme,load
from campaign_v2 import cases,read
from validate import lock
from plane_study import api,trial,hybrid
import resident

out=Path('results/v3/gpu')
def digest(a):return hashlib.sha256(memoryview(a)).hexdigest()

def bench(x,mode,q,n,reps):
    methods={
        'stock':lambda:trial(x,mode,q,'stock',n),
        'cpu':lambda:trial(x,mode,q,176,n),
        'planes':lambda:trial(x,mode,q,hybrid,n),
        'resident':lambda:resident.encode(x,mode,q,n)}
    order=list(methods)
    samples={k:[] for k in order}
    scheme=power_scheme()
    ref=None
    for rep in range(reps+1):
        for name in order:
            b,record=methods[name]()
            if ref is None:
                ref=b
                y,_=api.decode(api.stock,b,x,n)
                h=digest(y)
                metrics=api.stats(x,y,float(x.max())-float(x.min()))
                del y
            if b!=ref:raise ValueError((name,mode,q,'stream mismatch'))
            if not rep:
                y,_=api.decode(api.stock,b,x,n)
                if digest(y)!=h:raise ValueError('reconstruction mismatch')
                del y
            else:samples[name].append(record)
            del b
        order=order[1:]+order[:1]
        if power_scheme()!=scheme:raise RuntimeError('power scheme changed during comparison')
    for key in ['planes','resident']:
        for s in samples[key]:
            assert s['calls']['morton'] and s['calls']['quant']
    return dict(request=q,bytes=len(ref),**metrics,power=scheme,threads=n,raw=x.nbytes,
                median={k:st.median(v['encode'] for v in ss) for k,ss in samples.items()},
                samples=samples,payload_sha256=digest(ref),reconstruction_sha256=h)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--full',action='store_true')
    args=p.parse_args()
    scope='full' if args.full else 'tiles'
    n=4 if args.full else 1
    reps=3 if args.full else 5
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True).strip()
    files=['gpu_trials.py','plane_study.py','planes.py','resident.py','build_planes.py','build_resident.py',
           'EXP03-Speed/planes.h','EXP03-Speed/planes.cu','EXP03-Speed/wave.cu',
           'build/stock.dll','build/planes/codec.dll','build/planes/kernels.dll','build/planes/resident.dll']
    lock(out,scope+'.json',dict(hashes={k:digest(Path(k).read_bytes()) for k in files},
                              threads=n,gpu=gpu,reps=reps))
    seen=set()
    for batch,r in cases():
        f=r['family']
        if f in seen or (args.full and batch!='cross'):continue
        seen.add(f)
        x=None
        for m,t in [(1,.75),(2,70.)]:
            dst=out/scope/f/(str(m)+'.json')
            if dst.exists():continue
            if x is None:
                field=load(r)
                if args.full:x=field
                else:
                    cut=tuple(slice((a-min(a,k))//2,(a-min(a,k))//2+min(a,k))
                              for a,k in zip(field.shape,(80,192,192)))
                    x=np.ascontiguousarray(field[cut])
                del field
            if args.full:
                track='A' if m==2 else 'B'
                base=read(Path('results/v2/cross',f,r['field'],track,str(t)+'.json'))['stock']
                q=base['probes'][-1]['request']
            else:
                base=read(Path('results/v3/planes/tiles',f,str(m)+'.json'))
                q=base['request']
            result=bench(x,m,q,n,reps)
            assert (result['bytes'],result['psnr'])==(base['bytes'],base['psnr'])
            if not args.full:
                for k in ['payload_sha256','reconstruction_sha256']:assert base[k]==result[k]
            if m==2:assert t<=result['psnr']<=t+.1
            else:assert .999*int(x.size*t/8)<=result['bytes']<=int(x.size*t/8)
            emit(dst,dict(row=r,batch=batch,shape=x.shape,mode=m,target=t,scope=scope,**result))
            med=result['median']
            print(dst,*[round(med['stock']/med[k],3) for k in ('cpu','planes','resident')],flush=True)
if __name__=='__main__':main()
