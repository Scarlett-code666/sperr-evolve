"""Regression tests for adaptive sampling, dominance and transform lifetime."""
import json
from pathlib import Path
import numpy as np
from adaptive_study import grid
from probe_search import original,search
from pruned import prunable
from rate_entry import run_variant
from allocation import hull,assign
from benchmark.codec import stats,stock,decode

def compare(curves,budget):
    lengths=[sorted(c) for c in curves]
    limits=[max(c) for c in curves]
    old=assign([hull(c) for c in curves],limits,budget)
    measured=[{} for c in curves]
    done=set()
    for j in range(10):
        for i,c in enumerate(curves):
            if i not in done:
                r=lengths[i][j]
                measured[i][r]=c[r]
        if j<9:done.update(prunable(measured,lengths,j+1,budget))
    new=assign([hull(c) for c in measured],limits,budget)
    assert old==new,(old,new,curves)
    return sum(10-len(c) for c in measured)

def main():
    rng=np.random.default_rng(805)
    skipped=0
    for j in range(5000):
        k=int(rng.integers(2,13))
        # Include plateaus, exact ties, spikes and nonmonotone errors.
        ds=rng.integers(0,100 if j%3 else 4,size=(k,10))
        if j%2:ds=-np.sort(-ds,axis=1)
        rr=np.cumsum(rng.integers(1,16,size=(k,10)),axis=1)
        curves=[dict(zip(map(int,r),map(float,d))) for r,d in zip(rr,ds)]
        budget=int(rng.integers(sum(rr[:,0]),sum(rr[:,-1])+1))
        skipped+=compare(curves,budget)
    assert skipped>0
    print('5000 slope tests passed, skipped',skipped,'points')
    cfg=json.loads(Path('datasets/v2-defaults.json').read_text())
    a=cfg['A']
    b=cfg['B']['parent']
    count=0
    for shape in ((27,34,45),(23,51,513),(33,37,777)):
        for dtype in (np.float32,np.float64):
            for sparse in (False,True):
                x=rng.normal(size=shape).astype(dtype)
                if sparse:x[:,:,:shape[-1]//2]=0
                y,z=original.quality_v2(x,70,a['group'],a['parent'],2)
                v,stream=search(x,70,a,2)
                assert y['ok'] and stream==z and y['probes']==v['probes']
                p,stream=search(x,70,a,2,polish=True)
                assert p['ok'] and len(p['probes'])<=11 and len(stream)<=len(z)
                assert 70<=stats(x,decode(stock,stream,x,2)[0],float(x.max())-float(x.min()))['psnr']<=70.1
                for t in (.25,2.):
                    new,out=run_variant(x,t,b,2,'pruned')
                    old,baseline=grid(x,t,dict(b,over=new['source_over']),2)
                    assert len(out)==int(x.size*t/8)
                    assert out==baseline and old['allocated']==new['allocated']
                    assert new['block_decodes']<=10*len(new['allocated'])
                    for variant in ('adaptive','focused','aligned'):
                        result,buf=run_variant(x,t,b,2,variant)
                        assert len(buf)==int(x.size*t/8)
                        assert np.isfinite(decode(stock,buf,x,2)[0]).all()
                    count+=1
    print(count,'paired adaptive cases passed, cache and original decoding verified')

if __name__=='__main__':main()
