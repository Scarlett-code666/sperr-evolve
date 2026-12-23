"""Adaptive suffix pruning of the original ten-point grid, without changing its objective."""
from concurrent.futures import ThreadPoolExecutor
import math,struct
import numpy as np
from research_v2 import Blocks,alloc,trial,stock,decode,stats,now

def prunable(curves,grid,next_index,budget):
    # The last purchased hull segment sets the marginal price. Appending
    # samples strictly to the right can only raise slopes on the suffix
    # they replace. Thus this price is a lower bound for subsequent rounds.
    hulls=[alloc.hull(c) for c in curves]
    if sum(c[-1][0] for c in hulls)<budget:return set()
    sizes=alloc.assign(hulls,[c[-1][0] for c in hulls],budget)
    price=min(((v-w)/(b-a) for r,c in zip(sizes,hulls)
               for (a,v),(b,w) in zip(c,c[1:]) if a<r),default=0.)
    if not price>0:return set()
    done=set()
    for i,c in enumerate(hulls):
        # Even zero SSE at the first untested length must strictly lose.
        # Keep near ties, since the baseline breaks equal slopes by index.
        cost=min(d+price*r for r,d in c)
        if price*grid[i][next_index]>cost*(1+1.e-10):done.add(i)
    return done

def pruned(x,t,parent,threads=1):
    start=now()
    blocks=Blocks(x)
    cap=math.floor(x.size*t/8)
    budget=cap-blocks.header
    src=blocks.split(trial(x,1,min(32.,8*cap*parent['over']/x.size),None,threads))
    hi=list(map(len,src))
    if not sum(min(n,64) for n in hi)<=budget<=sum(hi):raise ValueError('unattainable budget')
    grid=[[min(n,max(64,round(f*n))) for f in np.linspace(0,1,parent['steps'])] for n in hi]
    curves=[{} for _ in hi]
    rounds=0
    def measure(job):
        i,r=job
        a=x[blocks.areas[i]]
        # Retain the original dtype and 3D flags. The local volume has
        # just one block, in progressive mode, with its real dimensions.
        head=struct.pack('<BBIIII',blocks.prefix[0],(blocks.prefix[1]|128)&~16,*a.shape[::-1],r)
        y,_=decode(stock,head+bytes(src[i][:r]),a,1)
        diff=np.subtract(a,y,dtype=float)
        err=float(np.sum(diff*diff))
        if not math.isfinite(err):raise ValueError('invalid SSE')
        return i,r,err
    if blocks.n==1:sizes=[budget]
    else:
        done=set()
        with ThreadPoolExecutor(max_workers=min(threads,blocks.n)) as pool:
            for j in range(parent['steps']):
                todo=[(i,g[j]) for i,g in enumerate(grid) if i not in done and g[j] not in curves[i]]
                if not todo:continue
                for i,r,d in pool.map(measure,todo):curves[i][r]=d
                rounds+=1
                if j+1<parent['steps']:done.update(prunable(curves,grid,j+1,budget))
        sizes=alloc.assign([alloc.hull(c) for c in curves],hi,budget)
    b=blocks.join([s[:n] for s,n in zip(src,sizes)],True)
    if len(b)!=cap:raise ValueError('budget')
    enc=now()-start
    y,_=decode(stock,b,x,threads)
    m=stats(x,y,float(x.max())-float(x.min()))
    return dict(**m,bytes=len(b),allocated=sizes,header=blocks.header,
                rounds=rounds,block_decodes=sum(map(len,curves)),encode=enc,wall=now()-start),b
