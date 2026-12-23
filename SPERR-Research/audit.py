"""Read-only audit. Use --complete to fail until every required case is present."""
from report import *
from validate import select_configs
from search import grid,select
from matrix import plan,coverage
from collections import Counter
import xml.etree.ElementTree as ET

def check_delivery(design,ledger):
    from joint import JOINT_THREADS
    from matrix import PRIMARY
    from unmatched import evaluated
    import re
    assert evaluated(ledger)
    for name in ('EXP01','EXP02','EXP03','ablation','joint','screen'):
        p=Path('reports',name+'.md')
        body=p.read_text(encoding='utf8')
        for link in re.findall(r'\]\(([^)]+)\)',body):
            assert (p.parent/link).is_file(),(p,link)
    def csv_data(name):
        with Path('reports',name+'.csv').open(encoding='utf-8-sig',newline='') as f:
            return list(csv.DictReader(f))
    candidates=csv_data('candidates')
    assert {c['id'] for c in candidates}==set(design['pool'])
    for track in 'ABC':
        subset=[c for c in candidates if c['id'][0]==track]
        assert [sum(c['stage']==str(stage) for c in subset) for stage in range(1,5)]==[20,40,25,15]
        assert all(int(c['tested'])==(24 if track=='C' else 12) for c in subset)
    assert csv_data('coverage')==[{k:str(v) for k,v in r.items()} for r in ledger]
    assert len(csv_data('scaling'))==sum(r['state']=='matched' and '-t' in r['variant'] and not r['variant'].endswith('-t1') for r in ledger)
    assert len(csv_data('bd-rate'))>=15
    root=Path('results/joint')
    assert read(root/'build.json')==design['build']
    first={}
    for row in manifest():first.setdefault(row['family'],row)
    joint=csv_data('joint')
    assert len(joint)==len(first)*6
    for family,row in first.items():
        for mode,t in PRIMARY.items():
            key='A' if mode==2 else 'B'
            r=read(root/family/(key+'.json'))
            independent=read(Path('results/cross',family,row['field'],'P' if mode==2 else 'R',str(t),key+'.json'))
            assert r['field']==row['field'] and r['sha256']==row['sha256'] and r['choice']==select_configs(family)
            assert r['byte_exact'] and r['value_exact'] and r['scheme']==read(Path('results/timing-scheme.json'))
            assert r['target']==t and r['threads']==JOINT_THREADS and len(r['samples'])==27
            assert r['psnr']==independent['psnr'] and r['size']==independent['bytes']
            for backend in ('alone','Ccpu','Cgpu'):
                samples=[v for v in r['samples'] if v['backend']==backend]
                assert [s['iteration'] for s in samples]==list(range(-2,7))
                part=read(root/family/'groups'/f'{key}-{backend}.json')
                assert part['samples']==samples and part['stream_hash']==r['stream_hash']
                out,=[v for v in joint if (v['family'],v['plan'],v['backend'])==(family,key,backend)]
                for m in ('enc','dec'):
                    q1,mid,q3=np.percentile([r['raw']/1e6/s[m+'_s'] for s in samples[2:]],[25,50,75])
                    assert float(out[m+'_MBps'])==mid and float(out[m+'_iqr'])==q3-q1
    print('Reports, links, candidate stages, coverage, scaling, 216 joint trials and summaries verified.')

def audit():
    screen=Path('results/screen')
    design=read(screen/'design.json')
    assert design['pool']==grid()
    for f,h in design['build']['hashes'].items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
    for f in [*Path('upstream').rglob('*')]:
        if not f.is_file():continue
        source=Path('../学习资料/experiment/src/SPERR-0.8.5')/f.relative_to('upstream')
        if source.exists(): assert f.read_bytes()==source.read_bytes(),f
    selected=select(screen,manifest(),grid())
    assert selected==read(screen/'ranking.json')
    assert select_configs('final')==read(Path('datasets/frozen-defaults.json'))
    alltests=[]
    for r in manifest():
        d=read(screen/r['family']/(r['field']+'.json'))
        assert len(d)==404
        for k,v in d.items():
            if '-' in k:
                alltests.append(v)
                if k.startswith('C'):assert v.get('byte_exact') and v.get('value_exact')
    print(len(alltests),'screening cases,',sum(not x['ok'] for x in alltests),'failed/unmatched')
    print('recomputed four training-only rankings and final ranking')
    for f in Path('reports').glob('*.svg'):ET.parse(f)
    assert abs(bd([(t,t) for t in range(1,6)],[(t,t*.9) for t in range(1,6)])+10)<1e-8
    scheme=Path('results/timing-scheme.json')
    for batch in ('external','cross','pilot','cpu-isolated'):
        n=0
        for f in Path('results',batch).glob('*/*/*/*/*.json'):
            r=read(f)
            if not r['ok']:continue
            n+=1
            if 'trials' in r:
                if scheme.exists():assert r['scheme']==read(scheme),f
                assert r['value_exact'] and r['byte_exact']
                assert len(r['trials'])==9 and r['reps']==7
                if r['config'] and r['config']['mask']&512:
                    assert all(t['stages']['gpu_forward']>0 and t['stages']['gpu_inverse']>0 for t in r['trials'])
            elif r['mode']==1:
                cap=math.floor(r['target']*r['n']/8)
                assert .999*cap<=r['bytes']<=cap
                if 'allocated' in r:
                    assert sum(r['allocated'])+r['header']==r['bytes']
                    assert all(a<=b for a,b in zip(r['allocated'],r['source'],strict=True))
            else:assert r['target']<=r['psnr']<=r['target']+.1 and len(r['probes'])<=12
        print(batch,n,'successful records including anchors')
    rows=list(records())
    ledger=list(coverage(rows))
    for batch in ('external','cross'):
        assignment=read(Path('results',batch,'assignment.json'))
        assert read(Path('results',batch,'build.json'))==design['build']
        for row,choice,mode,t,folder,variants in plan(batch):
            assert assignment[row['family']]==choice
            for name in variants:
                path=folder/(name+'.json')
                if not path.exists():continue
                d=read(path)
                assert all(d[k]==row[k] for k in ('family','field','sha256')),path
                assert d['mode']==mode and d['target']==t and d['n']==math.prod(int(row[k]) for k in 'xyz'),path
                assert d['raw']==d['n']*(4 if row['dtype']=='f32' else 8),path
                if name!='anchor':
                    variant,_,nt=name.partition('-t')
                    assert d['name']==variant and d['threads']==int(nt or 1),path
                    assert d['config']==choice.get(variant,{}).get('config'),path
                if 'probes' in d:
                    assert 1<=len(d['probes'])<=12,path
                    if d['ok']:
                        assert all(d[k]==d['probes'][-1][k] for k in ('request','bytes','psnr','rmse')),path
                if not d['ok']:continue
                if 'trials' in d:
                    assert [x['rep'] for x in d['trials']]==list(range(-2,7)),path
                    for metric in ('enc','dec'):
                        q1,median,q3=np.percentile([d['raw']/1e6/x[metric] for x in d['trials'][2:]],[25,50,75])
                        assert d[metric]==dict(median=median,iqr=q3-q1),path
                elif name=='B':
                    from allocation import assign,hull
                    curves=[hull(dict(c)) for c in d['curves']]
                    assert assign(curves,d['source'],math.floor(t*d['n']/8)-d['header'])==d['allocated'],path
        cases=[r for r in ledger if r['batch']==batch]
        for name in sorted({r['variant'] for r in cases}):
            group=[r for r in cases if r['variant']==name]
            print(batch,name,len(group),dict(Counter(r['state'] for r in group)))
    if '--accounted' in sys.argv:
        from unmatched import evaluated,diagnosed
        print('Diagnosed exclusions, not matched:',sorted(diagnosed()))
        if not evaluated(ledger):raise SystemExit('Independent validation unfinished')
    if '--delivery' in sys.argv:check_delivery(design,ledger)
    if '--complete' in sys.argv:
        incomplete=[r for r in ledger if r['state']!='matched']
        if incomplete:raise SystemExit(f'{len(incomplete)} incomplete cases. First: {incomplete[0]}')
if __name__=='__main__':audit()
