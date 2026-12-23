"""Deterministic tests of stream compatibility, allocation and experiment safety."""
from search import *
from allocation import axes, hull, assign, parts

def tests(gpu=True):
    assert len(grid())==300
    # Repeat the legacy whole-byte plateau and verify a bounded rate retreat.
    n=141120000
    cap=int(n*.75/8)
    q=.75
    for step in range(5):
        size=13230770 if step==0 else cap+2
        prior=q
        q=rate_request(q,cap,size,n,step)
        assert 0<q<prior
        if step<4:assert q==prior+8*(cap-size)/n
        else:assert .999*cap < q*n/8+770 < cap
    assert rate_request(.25,100,95,3200,8)==.25+40/3200
    assert len(axes(384))==1 and len(axes(385))==2
    assert hull({1:5,2:4,3:2,4:3})==[(1,5),(3,2)]
    assert assign([[(1,9),(9,1)],[(1,7),(3,1)]],[9,3],5)==[2,3]
    rng=np.random.default_rng(805)
    count=0
    for dtype in [np.float32,np.float64]:
        for shape in [(16,16,16),(17,21,455),(35,61,71),(64,65,64)]:
            z,y,x=np.indices(shape)
            for volume in (np.full(shape,3.),np.sin(x*.013)+np.cos(y*.1)+z*.003,
                           x>shape[2]//2,np.where((x+z*3+y*7)%131==0,2.,0.),rng.normal(size=shape)):
                data=np.ascontiguousarray(volume,dtype=dtype)
                for mode,q in [(1,.75),(2,70.)]:
                    orig,_=encode(stock,data,mode,q)
                    ref,_=decode(stock,orig,data)
                    assert np.isfinite(ref).all()
                    if not np.ptp(data): assert same(ref,data)
                    for mask in ([0,64,496,512,992] if gpu else [0,64,496]):
                        setup(dict(mask=mask,width=24,tile=16))
                        got,_=encode(cand,data,mode,q,2 if mask<512 else 1)
                        back,_=decode(cand,got,data)
                        p=profile()
                        assert got==orig and same(ref,back),(shape,dtype,mode,mask)
                        if mask&512 and np.ptp(data): assert p['gpu_forward']>0 and p['gpu_inverse']>0
                        count+=1
                    if mode==2 and np.ptp(data):
                        for cfg in A.values():
                            setup(cfg,float(np.ptp(data))*10**(-q/20))
                            buf,_=encode(cand,data,mode,q)
                            out,_=decode(stock,buf,data)
                            assert np.isfinite(out).all()
        data=rng.normal(size=(17,19,512)).astype(dtype)
        for name in ('B1','B23','B5'):
            r=quality(data,1,.75,None,None,name,B[name])
            assert r['ok'] and r['bytes']==int(data.size*.75/8)
    print('exact comparisons:',count,'passed, including constants, ramps, steps, impulses and noise')
if __name__=='__main__': tests('--cpu' not in sys.argv)
