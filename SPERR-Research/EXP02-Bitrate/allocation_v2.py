"""Progressive rate control with per-block bitplane alignment and measured guards."""
import math
import numpy as np
from research_v2 import Blocks,alloc,trial,stats,stock,decode,now
from benchmark.codec import calibrate

PHASES=(0.,.25,.5,.75)

def rate_v2(x,t,parent,threads=4):
    """Try four first-plane scales, retaining an ordinary SPERR header per block.

    Each phase shifts the boundaries of the successive approximation quantizer
    by a fraction of an octave. The best phase need not be shared by blocks.
    Verify every allocation using the unmodified decoder. Encoding cost includes
    independently computing the stock and parent streams used as safeguards.
    """
    if parent['kind']!='measured':raise ValueError('expected measured allocator')
    start=now()
    cap=math.floor(x.size*t/8)
    span=float(x.max())-float(x.min())
    ref,baseline=calibrate(x,1,t,threads=threads)
    blocks=Blocks(x)
    q=min(32.,8*cap*parent['over']/x.size)
    sources=[blocks.split(trial(x,1,q,None,threads))]
    lens=list(map(len,sources[0]))
    floor=[min(64,n) for n in lens]
    budget=cap-blocks.header
    if sum(floor)>budget or sum(lens)<budget:
        raise ValueError('no legal allocation')
    curves=[{} for _ in lens]
    cache={}
    evaluations=0

    def stream(phase,sizes):
        if any(r<min(64,len(buf)) or r>len(buf) for r,buf in zip(sizes,sources[phase],strict=True)):
            raise ValueError('illegal prefix')
        return blocks.join([buf[:r] for buf,r in zip(sources[phase],sizes)],True)

    def measure(phase,sizes):
        nonlocal evaluations
        if not all((phase,i,r) in cache for i,r in enumerate(sizes)):
            y,_=decode(stock,stream(phase,sizes),x,threads)
            evaluations+=1
            for i,(r,d) in enumerate(zip(sizes,blocks.errors(y))):
                if not math.isfinite(d):raise ValueError('invalid reconstruction')
                cache[phase,i,r]=d
                curves[i][r]=min(d,curves[i].get(r,math.inf))
        return [cache[phase,i,r] for i,r in enumerate(sizes)]

    def allocate():
        return alloc.assign([alloc.hull(c) for c in curves],lens,budget)

    # Reproduce the parent, including its sampling grid. Retain the same
    # reduction order as the original SSE when building the control curves.
    # With one block there is a single feasible size. No curve is needed.
    for f in (np.linspace(0,1,parent['steps']) if len(lens)>1 else ()):
        sizes=[min(n,max(64,round(f*n))) for n in lens]
        y,_=decode(stock,stream(0,sizes),x,threads)
        evaluations+=1
        for i,(area,r) in enumerate(zip(blocks.areas,sizes)):
            e=np.subtract(x[area],y[area],dtype=float)
            cache[0,i,r]=curves[i][r]=float(np.sum(e*e))
            del e
        del y
    initial=allocate() if len(lens)>1 else [budget]
    original=stream(0,initial)
    y,_=decode(stock,original,x,threads)
    evaluations+=1
    prior=dict(ok=True,bytes=len(original),**stats(x,y,span),wall=now()-start-ref['search_wall'])
    for i,(r,d) in enumerate(zip(initial,blocks.errors(y))):
        cache[0,i,r]=curves[i][r]=d
    del y
    for phase in PHASES[1:]:
        sources.append(blocks.split(trial(x,1,q,dict(mask=4096,a=phase),threads)))
    def envelope(sizes):
        costs=[measure(0,sizes)]
        for j in range(1,len(sources)):
            if all(n<=len(buf) for n,buf in zip(sizes,sources[j])):
                costs.append(measure(j,sizes))
            else:costs.append([math.inf]*len(lens))
        which=np.argmin(costs,axis=0).tolist()
        b=blocks.join([sources[j][i][:sizes[i]] for i,j in enumerate(which)],True)
        return b,which

    candidates=[]
    def check(name,sizes):
        nonlocal evaluations
        b,phases=envelope(sizes)
        y,_=decode(stock,b,x,threads)
        evaluations+=1
        m=stats(x,y,span)
        candidates.append((name,b,sizes,phases,m))
    check('aligned',initial)
    # Evaluate local marginal slopes on the phase envelope, including the
    # uniform allocation. Endpoints are genuine SPECK bytes, never padding.
    if len(lens)>1:
        for f in (.85,1.15):
            envelope([min(n,max(lo,round(r*f))) for n,lo,r in zip(lens,floor,initial)])
        if baseline is not None:
            _,uniform,_,_=alloc.parts(x,baseline)
            if all(lo<=n<=hi for n,lo,hi in zip(uniform,floor,lens)):
                check('uniform',uniform)
        refined=allocate()
        if refined!=initial:check('refined',refined)
    candidates.append(('parent',original,initial,[0]*len(lens),prior))
    if baseline is not None:
        _,uniform,_,_=alloc.parts(x,baseline)
        candidates.append(('stock',baseline,uniform,[0]*len(lens),ref))
    name,b,sizes,phases,metrics=min(candidates,key=lambda rec:rec[-1]['rmse'])
    if not .999*cap<=len(b)<=cap or sum(sizes)+blocks.header!=len(b):raise ValueError('budget')
    result=dict(ok=True,bytes=len(b),utilization=len(b)/cap,header=blocks.header,allocated=sizes,
                phases=phases,method=name,wall=now()-start,internal_decodes=evaluations+len(ref['probes']),
                alternatives={key:m['psnr'] for key,_,_,_,m in candidates},
                **{k:metrics[k] for k in ('psnr','rmse','nrmse','max_error')})
    return result,b,ref,prior
