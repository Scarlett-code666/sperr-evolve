"""GPU accelerated SPERR, with timing and strict original-stream comparisons."""
import ctypes as C
from pathlib import Path
import numpy as np
from benchmark import codec as api

QUANT, MORTON, REFINE = 16384, 32768, 65536
lib=api.library('planes/codec')
lib.configure.argtypes=api.cand.configure.argtypes
lib.configure.restype=None
lib.profile.argtypes=api.cand.profile.argtypes
lib.set_planes.argtypes=[C.c_void_p]
lib.set_planes.restype=None
lib.get_planes.argtypes=[C.POINTER(C.c_double)]
lib.get_planes.restype=None
kernels=C.CDLL(str(Path('build/planes/kernels.dll').resolve()))
stages=['max','quant','morton','refine']

def encode(x,mode,q,mask=QUANT|MORTON|REFINE,threads=1):
    lib.configure(mask,64,4,32,0.,0.,0.,0.,None)
    lib.set_planes(kernels.planes)
    stream,t=api.encode(lib,x,mode,q,threads)
    profile=(C.c_double*18)()
    err=lib.profile(profile)
    if err:raise RuntimeError(f'CUDA error {err}')
    times=(C.c_double*8)()
    lib.get_planes(times)
    return stream,dict(encode=t,device=sum(times[:4]),kernels=dict(zip(stages,times[:4])),
                       calls=dict(zip(stages,map(int,times[4:]))),cpu_stages=dict(zip(api.names,profile)))

def test():
    rng=np.random.default_rng(882)
    counts={s:0 for s in stages}
    tested=0
    for dtype in (np.float32,np.float64):
        for dims in [(33,29,17),(16,16,16),(8,97,129),(19,27,513),(64,64,64)]:
            x=rng.standard_normal(dims).astype(dtype)
            for mode,q in [(1,.75),(1,2.),(2,55.),(2,85.)]:
                threads=2 if dims[-1]>400 else 1
                expected,_=api.encode(api.stock,x,mode,q,threads)
                y,_=api.decode(api.stock,expected,x,threads)
                for mask in (QUANT,QUANT|MORTON,QUANT|MORTON|REFINE,QUANT|MORTON|REFINE|176):
                    b,info=encode(x,mode,q,mask,threads)
                    if b!=expected:raise ValueError((dtype,dims,mode,q,mask,info,len(b),len(expected)))
                    assert api.same(y,api.decode(api.stock,b,x,threads)[0])
                    for s in counts:counts[s]+=info['calls'][s]
                    assert info['calls']['quant'] and (not mask&MORTON or info['calls']['morton'])
                    tested+=1
    assert all(counts.values())
    print(tested,'byte-identical, native decode identical',counts)

if __name__=='__main__':test()
