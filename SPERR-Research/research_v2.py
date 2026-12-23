"""Encoder experiments in a separate DLL. The decoder is always frozen stock."""
import ctypes as C
import math
import struct
from itertools import product
from importlib import import_module
import numpy as np
import benchmark.codec as codec
from benchmark.codec import encode,decode,stats,stock,now
alloc=import_module('EXP02-Bitrate.allocation')

v2=codec.library('v2/research')
v2.configure.argtypes=codec.cand.configure.argtypes
v2.configure.restype=None

def trial(x,mode,q,config,threads):
    if config is None:return encode(stock,x,mode,q,threads)[0]
    v2.configure(config['mask'],64,config.get('width',8),32,config.get('a',0.),config.get('b',0.),
                 config.get('target',0.),0.,None)
    return encode(v2,x,mode,q,threads)[0]

def match(x,target,config,threads=1,*,limit=12,observe=None,initial=None):
    """Safeguarded secant in requested dB. Same rule for all three encoders."""
    start=now()
    span=float(x.max())-float(x.min())
    if not span:raise ValueError('constant input')
    lo,hi=1.,150.
    q=target if initial is None else initial
    history=[]
    for _ in range(limit):
        cfg=None if config is None else dict(config,target=span*10**(-q/20))
        b=trial(x,2,q,cfg,threads)
        y,_=decode(stock,b,x,threads)
        metrics=stats(x,y,span)
        if observe is not None:observe(b,y,q,metrics)
        del y
        d=metrics['psnr']
        history.append(dict(request=q,bytes=len(b),psnr=d))
        if d is not None and target<=d<=target+.1:
            return dict(ok=True,**metrics,bytes=len(b),probes=history,wall=now()-start),b
        if d is not None and d<target:lo=q
        else:hi=q
        slope=1.
        if len(history)>1 and d is not None and history[-2]['psnr'] is not None:
            diff=q-history[-2]['request']
            if diff:slope=max(.18,min(3.,(d-history[-2]['psnr'])/diff))
        guess=q+(target+.05-d)/slope if d is not None else hi
        q=guess if lo<guess<hi else (lo+hi)/2
    return dict(ok=False,probes=history,wall=now()-start),None

class Blocks:
    """Block payloads are independently decodable in upstream XYZ order."""
    def __init__(self,x):
        self.x=x
        self.areas=list(product(*(alloc.axes(n) for n in x.shape)))
        self.n=len(self.areas)
        self.offset=14 if self.n==1 else 20
        self.header=self.offset+4*self.n
        self.prefix=None
    def split(self,buf):
        if self.prefix is None:self.prefix=buf[:self.offset]
        if buf[:self.offset]!=self.prefix:raise ValueError('different geometry')
        pos=self.header
        payload=[]
        for size in struct.unpack_from('<'+'I'*self.n,buf,self.offset):
            payload.append(memoryview(buf)[pos:pos+size])
            pos+=size
        if pos!=len(buf):raise ValueError('invalid payload')
        return payload
    def join(self,chunks,progressive=False):
        head=bytearray(self.prefix)
        if progressive:head[1]|=128
        return bytes(head)+struct.pack('<'+'I'*self.n,*map(len,chunks))+b''.join(chunks)
    def errors(self,y):
        out=[]
        for area in self.areas:
            residual=np.subtract(self.x[area],y[area],dtype='f8')
            out.append(float(np.einsum('ijk,ijk->',residual,residual)))
            del residual
        return out

def multiple_choice(errors,lengths,bound):
    """Bounded Pareto DP for the multiple-choice knapsack. Check actual SSE."""
    states=[(0.,0,())]
    for ds,rs in zip(zip(*errors),zip(*lengths)):
        nxt={}
        for d,r,p in states:
            for i,(di,ri) in enumerate(zip(ds,rs)):
                error=d+di
                if error>bound:continue
                bucket=int(2048*error/bound)
                entry=(r+ri,error,p+(i,))
                if bucket not in nxt or entry<nxt[bucket]:nxt[bucket]=entry
        states=[]
        last=math.inf
        for k in sorted(nxt):
            r,d,p=nxt[k]
            if r<last:
                states.append((d,r,p))
                last=r
    return states[-1] if states else None

def quality_v2(x,target,cfg,parent,threads=4):
    start=now()
    blocks=Blocks(x)
    span=float(x.max())-float(x.min())
    chunks,errors,lengths,probes=[],[],[],[]
    def collect(buf,y,q,m):
        payload=blocks.split(buf)
        chunks.append(payload)
        errors.append(blocks.errors(y))
        lengths.append(list(map(len,payload)))
        probes.append(dict(request=q,bytes=len(buf),psnr=m['psnr'],arm=arm))
    arm='group'
    group,_=match(x,target,cfg,threads,limit=7,observe=collect)
    center=probes[-1]['request']
    arm='parent'
    match(x,target,parent,threads,limit=min(4,11-len(probes)),observe=collect,initial=center)
    if blocks.n>1:
        arm='bracket'
        for shift in (-1.8,1.8,-.75,.75,-3.,3.):
            if len(probes)>=11:break
            q=center+shift
            if 1.<q<150. and all(abs(q-p['request'])>.25 for p in probes):
                match(x,target,cfg,threads,limit=1,observe=collect,initial=q)
    options=[(p['bytes'],(i,)*blocks.n) for i,p in enumerate(probes)
             if p['psnr'] is not None and target<=p['psnr']<=target+.1]
    # Aim for the centre of the same matching band as the control.
    if blocks.n>1:
        result=multiple_choice(errors,lengths,x.size*span**2*10**(-(target+.05)/10))
        if result and result[0]>0 and 10*math.log10(x.size*span**2/result[0])<=target+.1:
            options.append((result[1]+blocks.header,result[2]))
    info=dict(probes=probes,group_bytes=group.get('bytes'),wall=now()-start)
    if not options:return dict(ok=False,**info),None
    size,which=min(options)
    b=blocks.join([chunks[j][i] for i,j in enumerate(which)])
    y,_=decode(stock,b,x,threads)
    m=stats(x,y,span)
    if len(b)!=size or not target<=m['psnr']<=target+.1:raise ValueError('invalid block choice')
    info.update(wall=now()-start,choice=which,bytes=len(b),mixed=len(set(which))>1)
    return dict(ok=True,**info,**m),b
