"""Allocate first around the byte constraint, then refine uncertain slopes."""
import math
import numpy as np
from research_v2 import Blocks,alloc,trial,stock,decode,stats,now
from adaptive import adaptive

def focused(x,t,parent,threads=1):
    start=now()
    blocks=Blocks(x)
    if blocks.n==1:
        return adaptive(x,t,parent,threads,align=False)
    cap=math.floor(x.size*t/8)
    source=trial(x,1,min(32.,8*cap*parent['over']/x.size),None,threads)
    _,hi,header,pack=alloc.parts(x,source)
    lo=[min(64,n) for n in hi]
    budget=cap-header
    if not sum(lo)<=budget<=sum(hi):raise ValueError('unattainable budget')
    ratio=(budget-sum(lo))/max(1,sum(hi)-sum(lo))
    center=[a+math.floor((b-a)*ratio) for a,b in zip(lo,hi)]
    rest=budget-sum(center)
    for i,b in enumerate(hi):
        add=min(rest,b-center[i])
        center[i]+=add
        rest-=add

    curves=[{} for _ in hi]
    calls=0
    best=(math.inf,None)
    def sample(sizes):
        nonlocal calls,best
        if not all(r in c for r,c in zip(sizes,curves)):
            y,_=decode(stock,pack(sizes),x,threads)
            calls+=1
            for r,c,e in zip(sizes,curves,blocks.errors(y)):
                if not math.isfinite(e):raise ValueError('invalid SSE')
                c[r]=e
        if sum(sizes)==budget:
            sse=sum(c[r] for c,r in zip(curves,sizes))
            if sse<best[0]:best=sse,sizes

    # Wide probes alone can make the allocation look stable while the two
    # adjacent slopes at the actual constraint remain poorly resolved.
    sample(center)
    for sign in (-1,1):
        sample([r+sign*max(1,round(.5*min(r-a,b-r))) if a<r<b else r
                for a,b,r in zip(lo,hi,center)])
    sample(lo)
    sample(hi)
    trace=[]
    for iteration in range(3):
        sizes=alloc.assign([alloc.hull(c) for c in curves],hi,budget)
        sample(sizes)
        trace.append(sizes)
        if iteration==2 or calls>=7:break
        if len(trace)>1 and sum(abs(a-b) for a,b in zip(trace[-1],trace[-2]))<.006*budget:break
        # At a vertex resolve both sides of the marginal rate locally.
        # An endpoint receives a sample on its only feasible side.
        probe=[]
        for c,r in zip(curves,sizes):
            near=sorted(c)
            idx=near.index(r)
            left=r-near[max(0,idx-1)]
            right=near[min(idx+1,len(near)-1)]-r
            step=right if right>left else -left
            probe.append(r+round(step/2))
        sample(probe)
    sizes=best[1]
    b=pack(sizes)
    if len(b)!=cap:raise ValueError('budget')
    enc=now()-start
    y,_=decode(stock,b,x,threads)
    stats_out=stats(x,y,float(x.max())-float(x.min()))
    return dict(**stats_out,bytes=len(b),cap=cap,allocated=sizes,header=header,
                internal_decodes=calls,sampling=calls,history=trace,encode=enc,wall=now()-start),b
