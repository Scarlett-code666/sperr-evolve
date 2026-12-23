"""Second sampling policy, using paired grid controls on disjoint locations."""
from pathlib import Path
import hashlib
import numpy as np
from campaign_v2 import cases,read
from run import load,emit
from adaptive_study import grid,slab
from adaptive import adaptive
from focused import focused
from validate import lock

root=Path('results/v3/focused')
def outside(x):
    z,y,w=x.shape
    # No element overlaps the central slab. Preserve X and select an
    # adjacent interval in Y, or in Z for very narrow arrays.
    length=min(96,(y-min(y,96))//2)
    if length>=24:
        return np.ascontiguousarray(x[:min(24,z),:length,:])
    depth=min(24,(z-min(z,24))//2)
    if depth<2:raise ValueError('no disjoint slice')
    return np.ascontiguousarray(x[:depth,:min(y,96),:])

def main():
    params=read(Path('results/v2/freeze-B.json'))['assignments']
    files=['focused_study.py','adaptive_study.py','EXP02-Bitrate/adaptive.py','EXP02-Bitrate/focused.py',
           'EXP02-Bitrate/allocation.py','build/stock.dll']
    targets=[.25,.75,2.]
    n=2
    lock(root,'design.json',dict(hashes={k:hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in files},
                                  threads=n,targets=targets,params=params))
    for i,(batch,r) in enumerate(cases()):
        cfg=params[r['family'] if batch=='cross' else 'final']['parent']
        x=None
        for j,t in enumerate(targets):
            dst=root/'disjoint'/r['family']/r['field']/(str(t)+'.json')
            if dst.exists():continue
            if x is None:
                volume=load(r)
                x=outside(volume)
                del volume
            if not np.ptp(x):raise ValueError(r['field'])
            methods={'grid':lambda:grid(x,t,cfg,n),
                     'direct':lambda:adaptive(x,t,cfg,n,align=False),
                     'focused':lambda:focused(x,t,cfg,n)}
            keys=list(methods)
            offset=(i+j)%3
            data={}
            for key in keys[offset:]+keys[:offset]:
                v,b=methods[key]()
                assert len(b)==v['bytes']==int(x.size*t/8)
                v['sha']=hashlib.sha256(b).hexdigest()
                data[key]=v
            if len(data['grid']['allocated'])==1:
                assert len({m['sha'] for m in data.values()})==1
            emit(dst,dict(row=r,scope='disjoint',batch=batch,target=t,shape=x.shape,threads=n,config=cfg,methods=data))
            print(dst,data['focused']['internal_decodes'],round(data['focused']['psnr']-data['grid']['psnr'],4),flush=True)
if __name__=='__main__':main()
