"""Connect stock-layout SPERR to the fused GPU workspace."""
from pathlib import Path
import ctypes as C
import numpy as np
from planes import api,lib,QUANT,MORTON,REFINE,stages

device=C.CDLL(str(Path('build/planes/resident.dll').resolve()))
device.set_mode.argtypes=[C.c_int]
device.set_mode.restype=None

def encode(x,mode,q,threads=1,*,refine=True):
    if mode not in (1,2) or min(x.shape)<2:raise ValueError('3D Rate or PSNR required')
    mask=176|512|QUANT|MORTON|(REFINE if refine else 0)
    device.set_mode(mode)
    lib.configure(mask,64,4,32,0.,0.,0.,0.,device.wave)
    lib.set_planes(device.planes)
    stream,t=api.encode(lib,x,mode,q,threads)
    profile=(C.c_double*18)()
    err=lib.profile(profile)
    if err:raise RuntimeError(f'CUDA error {err}')
    times=(C.c_double*8)()
    lib.get_planes(times)
    kernels=dict(zip(stages,times[:4]),wave=profile[13])
    return stream,dict(encode=t,device=sum(kernels.values()),kernels=kernels,
                       calls=dict(zip(stages,map(int,times[4:]))),cpu_stages=dict(zip(api.names,profile)))

def test():
    rng=np.random.default_rng(889)
    checked=0
    calls={s:0 for s in stages}
    for dtype in (np.float32,np.float64):
        for dims in [(33,29,17),(16,16,16),(8,97,129),(19,27,513),(64,64,64),(4,180,361)]:
            x=rng.standard_normal(dims).astype(dtype)
            for mode,q in [(1,.25),(1,2.),(2,55.),(2,85.)]:
                threads=2 if dims[-1]>400 else 1
                expected,_=api.encode(api.stock,x,mode,q,threads)
                y,_=api.decode(api.stock,expected,x,threads)
                for refine in (False,True):
                    b,info=encode(x,mode,q,threads,refine=refine)
                    for s in calls:calls[s]+=info['calls'][s]
                    assert b==expected and api.same(y,api.decode(api.stock,b,x,threads)[0]),(dims,mode,q)
                    checked+=1
    assert all(calls.values())
    print(checked,'identical streams and reconstructions',calls)

if __name__=='__main__':test()
