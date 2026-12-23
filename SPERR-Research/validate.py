"""Never optimize on validation. All unmeasured points remain explicit in the ledger."""
from run import *
def lock(out,name,data):
    path=out/name
    if path.exists():
        if json.loads(path.read_text())!=data: raise ValueError(f'Changed input: {path}')
    else: emit(path,data)
def physical():
    length=C.c_ulong()
    f=C.windll.kernel32.GetLogicalProcessorInformationEx
    f(0,None,C.byref(length))
    buf=C.create_string_buffer(length.value)
    if not f(0,buf,C.byref(length)): raise OSError('Cannot count physical cores')
    i=n=0
    while i<length.value:
        n+=1
        i+=int.from_bytes(buf.raw[i+4:i+8],'little')
    return n
def select_configs(key):
    folder=Path('results/screen')
    chosen=json.loads((folder/'frozen.json').read_text())[key]
    ranking=json.loads((folder/'ranking.json').read_text())[key]
    for gpu in [False,True]:
        chosen['Cgpu' if gpu else 'Ccpu']=next(c for c in ranking['C'] if bool(c['config']['mask']&512)==gpu)
    return chosen
def validate(external=False,allpoints=False,scaling=False,only=None):
    rows=manifest('datasets/external.csv' if external else 'datasets/manifest.csv')
    out=Path('results')/('external' if external else 'cross')
    design=json.loads(Path('results/screen/design.json').read_text())
    prov=json.loads(Path('build/provenance.json').read_text())
    if prov!=design['build'] or manifest()!=design['manifest']: raise ValueError('re-screen changed system')
    for p,h in prov['hashes'].items():
        if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h: raise ValueError(p)
    lock(out,'build.json',prov)
    lock(out,'assignment.json',{r['family']:select_configs('final' if external else r['family']) for r in rows})
    if only: rows=[r for r in rows if r['field'] in only]
    points=[(2,70.),(1,.75)]
    if allpoints: points+=[(2,p) for p in [55.,65.,75.,85.]]+[(1,b) for b in [.25,.5,1.,2.]]
    for row in rows:
        selected=select_configs('final' if external else row['family'])
        x=load(row)
        for mode,target in points:
            variants={k:selected[k]['config'] for k in ('A','B')}
            variants.update(stock=None,Ccpu=selected['Ccpu']['config'],Cgpu=selected['Cgpu']['config'])
            measure(row,x,mode,target,variants,out,1,7)
            if scaling:
                for threads in sorted({2,4,8,physical()}):
                    if threads<=physical():
                        measure(row,x,mode,target,{'stock':None,'Ccpu':variants['Ccpu']},out,threads,7)
        del x
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--external',action='store_true')
    p.add_argument('--allpoints',action='store_true')
    p.add_argument('--scaling',action='store_true')
    p.add_argument('--fields',nargs='+')
    opts=p.parse_args()
    validate(opts.external,opts.allpoints,opts.scaling,opts.fields)
