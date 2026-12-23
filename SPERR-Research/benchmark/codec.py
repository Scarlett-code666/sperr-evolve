"""Native calls timed between C API boundaries. Keep validation out of timers."""
import ctypes as C, math, os, shutil, time, hashlib, csv
from pathlib import Path
import numpy as np
P,Z,I,D=C.c_void_p,C.c_size_t,C.c_int,C.c_double
now=time.perf_counter
directory=os.add_dll_directory(os.path.dirname(shutil.which('g++')))
def library(name):
    lib=C.CDLL(str(Path('build',name+'.dll').resolve()))
    lib.sperr_comp_3d.argtypes=[P,I,Z,Z,Z,Z,Z,Z,I,D,Z,C.POINTER(P),C.POINTER(Z)]
    lib.sperr_decomp_3d.argtypes=[P,Z,I,Z,*([C.POINTER(Z)]*3),C.POINTER(P)]
    lib.rd_free.argtypes=[P]
    lib.rd_free.restype=None
    return lib
stock,cand=library('stock'),library('candidate')
cand.configure.argtypes=[I,I,I,I,D,D,D,D,P]
cand.configure.restype=None
cand.profile.argtypes=[C.POINTER(D)]
wave=None
names='condition dwt q_search quant sort refine speck_encode speck_decode dequant idwt gather append index gpu_forward gpu_inverse decode_refine reserved1 reserved2'.split()
def setup(cfg,target=0):
    global wave
    if cfg.get('mask',0)&512 and wave is None:
        wave=C.CDLL(str(Path('build/wave.dll').resolve()))
    cand.configure(cfg.get('mask',0),cfg.get('tile',64),cfg.get('width',8),cfg.get('group',32),
                   cfg.get('a',0.),cfg.get('b',0.),target,cfg.get('shrink',0.),wave.wave if wave else None)
def profile():
    times=(D*18)()
    code=cand.profile(times)
    if code: raise RuntimeError(f'CUDA failed ({code})')
    return dict(zip(names,times))
def encode(lib,x,mode,q,threads=1):
    ptr,n=P(),Z()
    start=now()
    status=lib.sperr_comp_3d(x.ctypes.data,x.dtype==np.float32,*x.shape[::-1],256,256,256,
                             mode,q,threads,C.byref(ptr),C.byref(n))
    elapsed=now()-start
    try:
        if status or not ptr or not n.value: raise ValueError('encode failed')
        return C.string_at(ptr,n.value),elapsed
    finally: lib.rd_free(ptr)
def decode(lib,buf,x,threads=1):
    ptr=P()
    dims=Z(),Z(),Z()
    start=now()
    status=lib.sperr_decomp_3d(buf,len(buf),x.dtype==np.float32,threads,*map(C.byref,dims),C.byref(ptr))
    elapsed=now()-start
    try:
        if status or not ptr or tuple(d.value for d in dims)!=x.shape[::-1]: raise ValueError('decode failed')
        y=np.ctypeslib.as_array(C.cast(ptr,C.POINTER(C.c_float if x.itemsize==4 else D)),shape=x.shape).copy()
        return y,elapsed
    finally: lib.rd_free(ptr)
def same(x,y):
    return np.array_equal(x.view(np.uint8),y.view(np.uint8))
def stats(x,y,span):
    sq=mx=0.
    a,b=x.ravel(),y.ravel()
    for i in range(0,x.size,1<<20):
        diff=np.subtract(a[i:i+2**20],b[i:i+2**20],dtype=np.float64)
        sq+=np.sum(diff*diff).item()
        mx=max(mx,np.abs(diff).max().item())
    if not math.isfinite(sq): raise ValueError('invalid SSE')
    rmse=math.sqrt(sq/x.size)
    return dict(rmse=rmse,nrmse=rmse/span,max_error=mx,psnr=20*math.log10(span/rmse) if rmse else None)
def load(row):
    paths=list(Path('..').glob('SDRBENCH-*/*/'+row['field'])) if not row.get('path') else [Path(row['path'])]
    if len(paths)!=1: raise ValueError(row['field'])
    with paths[0].open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=row['sha256'].lower(): raise ValueError('SHA mismatch')
    x=np.fromfile(paths[0],dtype={'f32':'<f4','f64':'<f8'}[row['dtype']]).reshape(tuple(int(row[i]) for i in 'zyx'))
    if not np.isfinite(x).all(): raise ValueError('nonfinite input')
    return x
def manifest(file='datasets/manifest.csv'):
    with open(file,encoding='utf-8-sig') as f: return list(csv.DictReader(f))

def rate_request(q,cap,size,n,step):
    # Individual SPECK budgets round up to whole bytes. A one-byte global
    # correction can stay on the same plateau across many equal-sized blocks.
    # Preserve the first five probes and allow 1/100 of the matching tolerance
    # as headroom when the usual correction is still over budget.
    guard=max(1,cap//100000) if step>=4 and size>cap else 0
    return q+8*(cap-size-guard)/n

def calibrate(x,mode,target,cfg=None,threads=1):
    span=float(x.max())-float(x.min())
    if not span: raise ValueError('constant field must use correctness suite')
    cap=math.floor(target*x.size/8) if mode==1 else None
    lo,hi=(1.e-6,32.) if mode==1 else (1.,150.)
    q=target
    history=[]
    start=now()
    for step in range(12):
        setup(cfg or {},span*10**(-q/20))
        buf,enc=encode(stock if cfg is None else cand,x,mode,q,threads)
        profile()
        y,dec=decode(stock,buf,x,threads)
        m=stats(x,y,span)
        del y
        row=dict(request=q,bytes=len(buf),enc=enc,dec=dec,**m)
        history.append(row)
        psnr=m['psnr'] if m['psnr'] is not None else math.inf
        if (mode==1 and .999*cap<=len(buf)<=cap) or (mode==2 and target<=psnr<=target+.1):
            return dict(ok=True,**row,probes=history,search_wall=now()-start,stages=profile()),buf
        if (len(buf)<cap if mode==1 else psnr<target): lo=q
        else: hi=q
        guess=rate_request(q,cap,len(buf),x.size,step) if mode==1 else q+(target+.05-psnr)
        q=guess if lo<guess<hi else (lo+hi)/2
    return dict(ok=False,reason='unmatched',probes=history,search_wall=now()-start),None
