"""Adaptive SPERR prefix allocation. Each sample uses the stock decoder."""
import math
import numpy as np
from research_v2 import Blocks,alloc,trial,stock,decode,stats,now

def adaptive(x,t,parent,threads=1,*,align=True):
    start=now()
    cap=math.floor(x.size*t/8)
    blocks=Blocks(x)
    budget=cap-blocks.header
    q=min(32.,8*cap*parent['over']/x.size)
    src=blocks.split(trial(x,1,q,None,threads))
    hi=list(map(len,src))
    lo=[min(64,n) for n in hi]
    if not sum(lo)<=budget<=sum(hi):
        raise ValueError("unattainable budget")
    curves=[{} for _ in src]
    history=[]
    calls=0
    def stream(sizes,source=src):
        if any(not a<=r<=len(buf) for a,r,buf in zip(lo,sizes,source,strict=True)):
            raise ValueError('illegal prefix')
        return blocks.join([buf[:r] for buf,r in zip(source,sizes)],True)
    def errors(b):
        nonlocal calls
        y,_=decode(stock,b,x,threads)
        calls+=1
        return blocks.errors(y)
    def sample(sizes):
        if all(r in curve for r,curve in zip(sizes,curves)):
            return [curve[r] for r,curve in zip(sizes,curves)]
        costs=errors(stream(sizes))
        for curve,r,d in zip(curves,sizes,costs):
            if not math.isfinite(d):raise ValueError('non-finite SSE')
            curve[r]=d
        return costs
    def assign():
        return alloc.assign([alloc.hull(c) for c in curves],hi,budget)

    if len(src)==1:
        # No alternative length and no need to construct a curve.
        sizes=[budget]
    else:
        # Start with both endpoints and a feasible proportional allocation.
        ratio=(budget-sum(lo))/max(1,sum(hi)-sum(lo))
        center=[a+math.floor((b-a)*ratio) for a,b in zip(lo,hi)]
        rest=budget-sum(center)
        for i,h in enumerate(hi):
            take=min(rest,h-center[i])
            center[i]+=take
            rest-=take
        sample(lo)
        sample(hi)
        sample(center)
        sizes=assign()
        # Bisect the widest adjacent, unresolved interval at the allocated
        # rate. Each block gets a different abscissa in a single decode.
        for iteration in range(4):
            probes=[]
            for r,c in zip(sizes,curves):
                intervals=[(b-a,a,b) for a,b in zip(sorted(c),sorted(c)[1:]) if a<=r<=b]
                width,a,b=max(intervals,default=(0,r,r))
                probes.append((a+b)//2 if width>1 else r)
            if all(p in c for p,c in zip(probes,curves)):break
            sample(probes)
            updated=assign()
            movement=sum(abs(a-b) for a,b in zip(sizes,updated))/(2*budget)
            history.append(dict(probes=probes,movement=movement))
            sizes=updated
            if iteration>=1 and movement<.003:break
        # The proportional competitor was already decoded. Guard against
        # poor local slopes without a stock calibration or extra grid.
        if sum(sample(center))<sum(sample(sizes)):sizes=center
    core=stream(sizes)
    sampling=calls
    by_phase=[0]*len(src)
    if align:
        best=sample(sizes)
        chunks=[s[:r] for s,r in zip(src,sizes)]
        for j in (1,2,3):
            shifted=blocks.split(trial(x,1,q,dict(mask=4096,a=j/4),threads))
            # Shorter blocks can keep their previous payload independently.
            usable=[buf if len(buf)>=r else fallback for buf,r,fallback in zip(shifted,sizes,src)]
            costs=errors(stream(sizes,usable))
            for i,d in enumerate(costs):
                if d<best[i]:
                    best[i]=d
                    by_phase[i]=j
                    chunks[i]=usable[i][:sizes[i]]
        core=blocks.join(chunks,True)
    if len(core)!=cap:raise ValueError('budget mismatch')
    enc=now()-start
    y,_=decode(stock,core,x,threads)
    m=stats(x,y,float(x.max())-float(x.min()))
    return dict(**m,bytes=len(core),cap=cap,allocated=sizes,phases=by_phase,
                header=blocks.header,sampling=sampling,internal_decodes=calls,
                history=history,encode=enc,wall=now()-start),core
