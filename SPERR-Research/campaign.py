"""Resume the frozen matrix serially, so timing jobs don't compete. Never overwrite probes."""
import sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from validate import *
from report import records,table,aggregate
import report

def status(step,refresh=True):
    emit(Path('results/status.json'),dict(step=step,updated=time.strftime('%Y-%m-%d %H:%M:%S'),pid=os.getpid()))
    if refresh:report.generate()
    print(step,flush=True)
def cohort(external,baseline):
    rows=manifest('datasets/external.csv' if external else 'datasets/manifest.csv')
    # Round-robin by family, no fitting. Preserve the fixed order within each family.
    if not external: rows=sorted(rows,key=lambda r:rows.index(r)%3)
    root=Path('results')/('external' if external else 'cross')
    lock(root,'build.json',baseline)
    lock(root,'assignment.json',{r['family']:select_configs('final' if external else r['family']) for r in rows})
    return [(r,root,select_configs('final' if external else r['family'])) for r in rows]
def quality_cases(case,points):
    row,out,cfg=case
    x=None
    for mode,t in points:
        if Path('results/STOP').exists(): break
        key='A' if mode==2 else 'B'
        folder=out/row['family']/row['field']/('P' if mode==2 else 'R')/str(t)
        if (folder/(key+'.json')).exists():continue
        anchor=folder/'anchor.json'
        if mode==1 and anchor.exists():
            old=report.read(anchor)
            if not old['ok'] and old.get('reason')=='unmatched' and 'rate_guard' not in old:
                # Only replace unmatched legacy rate baselines without descendants.
                if set(folder.glob('*.json'))!={anchor}: raise ValueError(folder)
                saved=Path('results/pre-guard')/anchor.relative_to('results')
                saved.parent.mkdir(parents=True,exist_ok=True)
                if saved.exists():raise ValueError(saved)
                anchor.rename(saved)
        if x is None:x=load(row)
        measure(row,x,mode,t,{key:cfg[key]['config']},out,1,7)
    return row['field']

def run_all(workers=1):
    design=json.loads(Path('results/screen/design.json').read_text())
    prov=design['build']
    if manifest()!=design['manifest'] or json.loads(Path('build/provenance.json').read_text())!=prov: raise ValueError('build changed')
    for f,h in prov['hashes'].items():
        if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h: raise ValueError(f)
    local=cohort(False,prov)
    outside=cohort(True,prov)
    primary=[(2,70.),(1,.75)]
    extra=[(2,p) for p in (55.,65.,75.,85.)]+[(1,b) for b in (.25,.5,1.,2.)]
    # Independent fields may share the machine for quality only. Join the
    # workers before measuring any throughput, including the scaling sweep.
    status(f'quality / {workers} worker(s)')
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs=[pool.submit(quality_cases,c,primary+extra) for c in local+outside]
        for job in as_completed(jobs):
            status('quality / '+job.result(),False)
    if Path('results/STOP').exists():
        status('stopped after quality checks')
        return
    lock(Path('results'),'timing-scheme.json',power_scheme())
    status('single-thread profiling')
    from profile_cpu import run_profiles
    run_profiles()
    pilot=local[0][0]
    lock(Path('results/pilot'),'build.json',prov)
    x=load(pilot)
    for mode,t in primary+extra:
        if Path('results/STOP').exists():
            status('stopped after profiling')
            return
        ablate=A if mode==2 else B
        if (mode,t) in primary:
            trial=dict(ablate,stock=None,**{k:S[k] for k in ('Profile','CPU','GPU','Hybrid')})
        else:
            trial={k:ablate[k] for k in (['A4','A5'] if mode==2 else ['B23'])}
        measure(pilot,x,mode,t,trial,Path('results/pilot'),1,7)
    del x
    counts=sorted({n for n in (2,4,8,physical()) if n<=physical()})
    for stage,cases,points,counts in [
        ('throughput',local+outside,primary+extra,[1]),
        ('scaling',local+outside,primary,counts)]:
        for row,out,cfg in cases:
            if Path('results/STOP').exists():
                status('stopped at case boundary')
                return
            status(stage+' / '+row['family']+' / '+row['field'])
            x=None
            trial={'stock':None,'Ccpu':cfg['Ccpu']['config']}
            if not stage.startswith('scaling'):
                trial['Cgpu']=cfg['Cgpu']['config']
            for mode,t in points:
                for n in sorted(set(counts)):
                    if Path('results/STOP').exists():
                        status('stopped at point boundary')
                        return
                    folder=out/row['family']/row['field']/('P' if mode==2 else 'R')/str(t)
                    required=[f'{key}-t{n}.json' for key in trial]
                    if not all((folder/f).exists() for f in required):
                        if x is None:x=load(row)
                        measure(row,x,mode,t,trial,out,n,7)
                        status(f'{stage} / {row["field"]} / {mode} / {t} / {n} checked',False)
            del x
    status('matrix finished, checking joint eligibility')
    from joint import gated
    gated()
    status('stopped' if Path('results/STOP').exists() else 'matrix finished, inspect results')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--quality-workers',type=int,default=1)
    try: run_all(parser.parse_args().quality_workers)
    except Exception as exc:
        emit(Path('results/status.json'),dict(step='failed',reason=repr(exc)))
        raise
