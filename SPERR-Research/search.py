"""Predeclared staged search. Each fold ranks using only three families."""
from run import *
import itertools
def grid():
    a,b,c=[],[],[]
    for i in range(100):
        stage=1+(i>=20)+(i>=60)+(i>=85)
        # Single mechanism sweeps, context sensitivity, joint ablations, low-cost variants.
        masks={1:[2,4,8,1025+8],2:[8,12,9,1033],3:[15,1039,11,13,7],4:[3,6,10]}[stage]
        m=masks[i%len(masks)]
        a.append(dict(mask=m,a=round(.06+.009*(i%37)+.0001*i,5) if m&10 else 0.,
                      b=round(.2+.012*i,4) if m&12 else 0.))
        kind={1:['model','measured'],2:['measured'],3:['blend'],4:['model','blend']}[stage][i%2 if stage in (1,4) else 0]
        b.append(dict(kind=kind,steps=(3+i%3 if stage==4 else 5+i%6),
                      over=round(1.25+.038*(i%41)+.0001*i,5),power=(0 if kind=='measured' else .04+.006*i)))
    for gpu in (False,True):
        for stripe in ([0] if gpu else [0,16]):
            for w in ([4,12,16,24,32] if stripe else [8]):
                for tile in (0,16,32,64,128,256):
                    for opts in (0,32,128,256,160,288,384,416):
                        for g in ([32,64,128] if gpu else [32]):
                            mask=opts|stripe|(64 if tile else 0)|(512 if gpu else 0)
                            if mask: c.append(dict(mask=mask,width=w,tile=tile or 64,group=g))
    rng=np.random.default_rng(805)
    rng.shuffle(c)
    pool=[]
    for wanted,gpu,limit in [(20,False,2),(30,False,3),(10,True,3),(15,True,5),(10,False,5),(10,False,3),(5,True,2)]:
        choices=[d for d in c if bool(d['mask']&512)==gpu and d['mask'].bit_count()<=limit and d not in pool]
        pool+=choices[:wanted]
    for k,items in zip('ABC',(a,b,pool)):
        if len(set(json.dumps(d,sort_keys=True) for d in items))!=100: raise ValueError(k)
    return {f'{k}{i+1:03}':d for k,items in zip('ABC',(a,b,pool)) for i,d in enumerate(items)}
def screen(row,x,pool,out):
    # Keep every x position, select fixed evenly spaced planes over the whole domain.
    ix=np.linspace(0,len(x)-1,12,dtype=int)
    iy=np.linspace(0,x.shape[1]-1,12,dtype=int)
    x=np.ascontiguousarray(x[ix[:,None],iy,:])
    dst=out/row['family']/(row['field']+'.json')
    records=json.loads(dst.read_text()) if dst.exists() else {}
    for mode,target in [(2,70.),(1,.75)]:
        ref,stream=calibrate(x,mode,target)
        records[str(mode)]=ref
        if not ref['ok']:
            emit(dst,records)
            continue
        baseline=timing(x,mode,ref,stream,None,1,7)
        records['stock'+str(mode)]=baseline
        for i,(name,cfg) in enumerate(pool.items()):
            if name[0]==('B' if mode==2 else 'A'): continue
            key=name+'-'+str(mode)
            if key in records: continue
            try:
                if name.startswith('C'):
                    r=timing(x,mode,ref,stream,cfg,1,7)
                    r.pop('trials')
                    r['score']=sum(math.log(r[k]['median']/baseline[k]['median']) for k in ('enc','dec'))/2
                else:
                    r=quality(x,mode,target,ref,stream,name,cfg)
                    if r['ok']:
                        r['score']=math.log(ref['bytes']/r['bytes']) if mode==2 else r['psnr']-ref['psnr']
                    r.pop('curves',None)
                    r.pop('stages',None)
                records[key]=r
            except (RuntimeError,ValueError,TypeError) as exc:
                records[key]=dict(ok=False,reason=str(exc))
            if i%25==0: emit(dst,records)
        emit(dst,records)
        print(row['field'],mode,len(records),flush=True)
def select(out,rows,pool):
    fam=sorted(set(r['family'] for r in rows))
    if len(fam)!=4: raise ValueError('four families required')
    logs={r['field']:json.loads((out/r['family']/(r['field']+'.json')).read_text()) for r in rows}
    result={}
    for skip in fam+['final']:
        result[skip]={}
        for path in 'ABC':
            ranked=[]
            for name,cfg in pool.items():
                if not name.startswith(path): continue
                scores=[]
                for f in fam:
                    if f==skip: continue
                    fields=[]
                    for row in rows:
                        if row['family']!=f: continue
                        raw=logs[row['field']]
                        vals=[]
                        for m in {'A':[2],'B':[1],'C':[1,2]}[path]:
                            if not raw[str(m)]['ok']: continue
                            v=raw.get(name+'-'+str(m),{})
                            vals.append(v['score'] if v.get('ok') else -1e3)
                        if vals: fields.append(statistics.mean(vals))
                    if not fields: raise ValueError('no usable anchor in '+f)
                    scores.append(statistics.mean(fields))
                ranked.append((statistics.mean(scores),name))
            ranked.sort(reverse=True)
            result[skip][path]=[dict(id=n,score=v,config=pool[n]) for v,n in ranked]
    return result
def main():
    out=Path('results/screen')
    pool=grid()
    rows=manifest()
    version=dict(pool=pool,manifest=rows,build=json.loads(Path('build/provenance.json').read_text()))
    lock=out/'design.json'
    if lock.exists() and json.loads(lock.read_text())!=version: raise ValueError('design changed')
    emit(lock,version)
    for row in rows:
        screen(row,load(row),pool,out)
    ranking=select(out,rows,pool)
    emit(out/'ranking.json',ranking)
    freeze={f:{path:rank[0] for path,rank in results.items()} for f,results in ranking.items()}
    emit(out/'frozen.json',freeze)
if __name__=='__main__': main()
