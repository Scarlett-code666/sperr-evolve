"""Rank on real contiguous subvolumes. Test family excluded from each fit."""
from run import manifest,load,emit,Path,json
from research_v2 import match
import math,statistics as st,numpy as np
from concurrent.futures import ProcessPoolExecutor

root=Path('results/v2/screen')
pool={f'G{i}':dict(mask=2049,a=a,b=b) for i,(a,b) in enumerate([
    (.045,1.5),(.075,2.),(.115,2.),(.16,2.),(.20,3.),(.24,1.),(.35,1.),(.11,4.)])}
pool.update({f'D{i}':dict(mask=15,a=a,b=b) for i,(a,b) in enumerate([
    (.122,1.16),(.20,.55),(.25,1.1),(.33,.5),(.42,.3)])})
pool['plain']=dict(mask=1)
pool.update({f'F{i}':dict(mask=8193,a=a,b=b,width=w) for i,(a,b,w) in enumerate([
    (.045,1.5,50),(.045,1.5,85),(.060,1.2,80),(.04,2.,100),(.03,2.4,90),(.08,1.,65)])})

def samples(row):
    out=root/(row['field']+'.json')
    x=load(row)
    results={}
    for frac,t in ((.29,55.),(.50,70.),(.71,85.)):
        shape=(48,96,96)
        patch=np.ascontiguousarray(x[tuple(slice(int((n-k)*frac),int((n-k)*frac)+k) for n,k in zip(x.shape,shape))])
        if not np.ptp(patch):continue
        for key,cfg in pool.items():
            rec,_=match(patch,t,cfg)
            results.setdefault(key,[]).append(rec)
    emit(out,results)
    print(row['field'],flush=True)

def select():
    rows=manifest()
    data={r['field']:json.loads((root/(r['field']+'.json')).read_text()) for r in rows}
    families=sorted({r['family'] for r in rows})
    ranking={}
    for key,cfg in pool.items():
        gains={}
        for f in families:
            fields=[]
            for row in rows:
                if row['family']!=f:continue
                raw=data[row['field']]
                if not raw:continue
                pairs=[math.log(a['bytes']/b['bytes']) if b['ok'] else -.25
                       for a,b in zip(raw['D0'],raw[key],strict=True) if a['ok']]
                if pairs:fields.append(st.mean(pairs))
            gains[f]=st.mean(fields)
        ranking[key]=gains
    selected={}
    for omit in [*families,'final']:
        def score(k):
            vals=[v for f,v in ranking[k].items() if f!=omit]
            return .5*min(vals)+.5*st.mean(vals)
        keys=sorted(pool,key=score,reverse=True)
        selected[omit]=dict(id=keys[0],config=pool[keys[0]],scores={k:score(k) for k in keys})
    emit(root/'ranking.json',dict(pool=pool,selected=selected,gains=ranking))
    print({k:r['id'] for k,r in selected.items()})

if __name__=='__main__':
    with ProcessPoolExecutor(4) as p:list(p.map(samples,manifest()))
    select()
