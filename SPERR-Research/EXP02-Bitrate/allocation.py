"""Optimize valid byte prefixes of a SPERR Rate stream, including all headers."""
import struct, itertools, heapq, math
import numpy as np

def axes(n):
    size=min(n,256)
    count=max(1,n//size+int(n%size>size//2))
    return [slice(i*size,n if i+1==count else (i+1)*size) for i in range(count)]

def parts(x,buf):
    areas=list(itertools.product(*(axes(n) for n in x.shape)))
    n=len(areas)
    offset=14 if n==1 else 20
    lens=struct.unpack_from('<'+'I'*n,buf,offset)
    start=offset+4*n
    if start+sum(lens)!=len(buf): raise ValueError('container mismatch')
    def pack(sizes):
        header=bytearray(buf[:offset])
        header[1]|=128
        chunks=[]
        pos=start
        for want,have in zip(sizes,lens,strict=True):
            if not min(have,64)<=want<=have: raise ValueError('invalid truncation')
            header.extend(struct.pack('<I',want))
            chunks.append(buf[pos:pos+want])
            pos+=have
        return bytes(header)+b''.join(chunks)
    return areas,list(lens),start,pack

def hull(points):
    out=[]
    for r,d in sorted(points.items()):
        if out and d>=out[-1][1]: continue
        while len(out)>1:
            a,b=out[-2:]
            if (a[1]-b[1])*(r-b[0])>(b[1]-d)*(b[0]-a[0]): break
            out.pop()
        out.append((r,d))
    return out

def assign(curves,lens,budget):
    # Greedy marginal gains on convex envelopes, with a last partial prefix.
    sizes=[c[0][0] for c in curves]
    remaining=budget-sum(sizes)
    if remaining<0: raise ValueError('minimum legal rates exceed budget')
    queue=[]
    def push(i,j):
        if j<len(curves[i]):
            a,b=curves[i][j-1:j+1]
            heapq.heappush(queue,((b[1]-a[1])/(b[0]-a[0]),i,j))
    for i in range(len(curves)): push(i,1)
    while queue and remaining:
        _,i,j=heapq.heappop(queue)
        take=min(remaining,curves[i][j][0]-sizes[i])
        sizes[i]+=take
        remaining-=take
        push(i,j+1)
    # Plateau: spend only existing SPECK payload, never add padding.
    for i,size in enumerate(sizes):
        take=min(remaining,lens[i]-size)
        sizes[i]+=take
        remaining-=take
    return sizes

def allocate(x,cap,cfg,encode,decode):
    over,steps,kind=cfg['over'],cfg['steps'],cfg['kind']
    buf=encode(min(32.,8*cap*over/x.size))
    areas,lens,header,pack=parts(x,buf)
    budget=cap-header
    if budget<sum(min(s,64) for s in lens): raise ValueError('budget below header floor')
    curves=[{} for _ in lens]
    weights=[]
    if kind!='measured':
        for area in areas:
            a=x[area][::3,::3,::3].astype(float)
            # Haar high-pass energy and fraction of active pairs, all axes.
            var=a.var()
            detail=[np.diff(a,axis=i) for i in range(3) if a.shape[i]>1]
            high=np.mean([np.mean(d*d) for d in detail]) if detail else 0.
            active=np.mean([np.mean(np.abs(d)>math.sqrt(var)*.1) for d in detail]) if detail else 0.
            weights.append(max(1.e-30,(var+high)*(1.+active)))
    for fraction in np.linspace(0,1,steps):
        sizes=[min(s,max(64,round(s*fraction))) for s in lens]
        if kind!='model': y=decode(pack(sizes))
        for i,(area,r) in enumerate(zip(areas,sizes)):
            if r in curves[i]: continue
            n=x[area].size
            if kind=='model':
                d=n*weights[i]**cfg['power']*2**(-16*r/n)
            else:
                delta=np.subtract(x[area],y[area],dtype=float)
                d=float(np.sum(delta*delta))
                if kind=='blend':
                    d*=max(weights[i],1.e-30)**cfg['power']
            if not math.isfinite(d): raise ValueError('invalid RD sample')
            curves[i][r]=d
        if kind!='model': del y
    sizes=assign([hull(c) for c in curves],lens,budget)
    return pack(sizes),dict(header=header,allocated=sizes,source=lens,
        curves=[list(c.items()) for c in curves],internal_decodes=0 if kind=='model' else steps)
