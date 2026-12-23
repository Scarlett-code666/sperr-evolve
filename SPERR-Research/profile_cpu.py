"""Measure each CPU ablation in a fresh process to isolate high water marks."""
from run import *

def one(row,mode,t,name):
    x=load(row)
    variant={name:None if name=='stock' else S[name]}
    measure(row,x,mode,t,variant,Path('results/cpu-isolated'),1,7)

def run_profiles():
    from multiprocessing import get_context
    ctx=get_context('spawn')
    root=Path('results/cpu-isolated')
    from validate import lock
    prov=json.loads(Path('build/provenance.json').read_text())
    lock(root,'build.json',prov)
    for path,h in prov['hashes'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=h: raise ValueError(path)
    row=manifest()[0]
    for mode,t in [(2,70.),(1,.75)]:
        folder=Path(row['family'],row['field'],'P' if mode==2 else 'R',str(t))
        anchor=json.loads((Path('results/cross')/folder/'anchor.json').read_text())
        if not anchor['ok']:raise ValueError('missing matched baseline')
        lock(root/folder,'anchor.json',anchor)
        for name in ('stock','Profile','C1','C2','C3','C4','C5','CPU'):
            if Path('results/STOP').exists():return
            out=root/folder/(name+'-t1.json')
            if not out.exists():
                job=ctx.Process(target=one,args=(row,mode,t,name))
                job.start()
                job.join()
                if job.exitcode:raise RuntimeError(name)
            data=json.loads(out.read_text())
            if not data['ok'] or not data['byte_exact'] or not data['value_exact']:
                raise ValueError(out)
    import report
    report.generate()

if __name__=='__main__':run_profiles()
