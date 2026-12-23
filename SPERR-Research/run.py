"""Offline calibration, original decoder checks and paired CPU/CUDA trials."""
from benchmark.codec import *
import argparse, json, sys, platform, statistics, subprocess
import uuid
sys.path.insert(0,'EXP02-Bitrate')
from allocation import allocate

A=dict(A1=dict(mask=1025),A2=dict(mask=2,a=.22),A3=dict(mask=4,b=.75),
       A4=dict(mask=8,a=.32,b=.6),A5=dict(mask=15,a=.13,b=.45))
B=dict(B1=dict(kind='model',steps=9,over=2,power=.5),
       B23=dict(kind='measured',steps=7,over=2,power=0.),
       B4=dict(shrink=.15),B5=dict(kind='blend',steps=5,over=2,power=.1))
S=dict(Profile=dict(mask=0),C1=dict(mask=16,width=16),C2=dict(mask=32),
       C3=dict(mask=64),C4=dict(mask=128),C5=dict(mask=256),
       CPU=dict(mask=496,width=16),GPU=dict(mask=512),Hybrid=dict(mask=992))
configs={**A,**B,**S}
def peak():
    class Counters(C.Structure):
        _fields_=[('cb',C.c_uint32),('faults',C.c_uint32),('peak',Z),('misc',Z*8)]
    buf=Counters()
    buf.cb=C.sizeof(buf)
    return buf.peak if C.windll.psapi.GetProcessMemoryInfo(P(-1),C.byref(buf),buf.cb) else None

def quality(x,mode,target,base,stream,name,cfg):
    if mode==2: return calibrate(x,mode,target,cfg)[0]
    cap=math.floor(x.size*target/8)
    span=float(x.max())-float(x.min())
    start=now()
    if 'shrink' in cfg:
        setup(cfg)
        y,d=decode(cand,stream,x)
        return dict(ok=True,decoder_only=True,bytes=len(stream),dec=d,**stats(x,y,span))
    b,detail=allocate(x,cap,cfg,lambda q:encode(stock,x,1,q)[0],lambda b:decode(stock,b,x)[0])
    enc=now()-start
    y,d=decode(stock,b,x)
    return dict(ok=.999*cap<=len(b)<=cap,bytes=len(b),enc=enc,dec=d,
                utilization=len(b)/cap,**stats(x,y,span),**detail)

def power_scheme():
    ptr=P()
    if C.windll.powrprof.PowerGetActiveScheme(None,C.byref(ptr)):raise OSError('cannot read power scheme')
    try:return str(uuid.UUID(bytes_le=C.string_at(ptr,16)))
    finally:C.windll.kernel32.LocalFree(ptr)

def timing(x,mode,ref,stream,cfg,threads,reps):
    scheme=power_scheme()
    started=time.strftime('%Y-%m-%d %H:%M:%S')
    orig,_=decode(stock,stream,x)
    samples=[]
    for it in range(-2,reps):
        setup(cfg or {})
        lib=stock if cfg is None else cand
        b,e=encode(lib,x,mode,ref['request'],threads)
        if b!=stream: raise ValueError('stream differs')
        out,d=decode(lib,b,x,threads)
        stages=profile()
        if not same(orig,out): raise ValueError('reconstruction differs')
        del out
        samples.append(dict(rep=it,enc=e,dec=d,stages=stages))
    def summary(values):
        q1,m,q3=np.percentile(values,[25,50,75])
        return dict(median=float(m),iqr=float(q3-q1))
    if scheme!=power_scheme(): raise RuntimeError('power scheme changed during timing')
    return dict(ok=True,byte_exact=True,value_exact=True,reps=reps,scheme=scheme,started=started,
                enc=summary([x.nbytes/1.e6/r['enc'] for r in samples[2:]]),
                dec=summary([x.nbytes/1.e6/r['dec'] for r in samples[2:]]),
                peak_process_bytes=peak(),trials=samples)

def emit(path,d):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,ensure_ascii=False,allow_nan=False),encoding='utf8')
    tmp.replace(path)

def measure(row,x,mode,target,variants,out,threads,reps):
    # Calibration is single-threaded to keep one quality anchor across thread counts.
    directory=out/row['family']/row['field']/('P' if mode==2 else 'R')
    directory=directory/str(float(target))
    meta=dict(family=row['family'],field=row['field'],mode=mode,target=target,
              raw=x.nbytes,n=x.size,sha256=row['sha256'])
    path=directory/'anchor.json'
    if path.exists():
        ref=json.loads(path.read_text())
        if ref['sha256']!=row['sha256']: raise ValueError('input changed')
        if not ref['ok']: return
        stream=encode(stock,x,mode,ref['request'])[0]
        if hashlib.sha256(stream).hexdigest()!=ref['stream_hash']: raise ValueError('anchor changed')
    else:
        ref,stream=calibrate(x,mode,target)
        if mode==1: ref['rate_guard']='after-five'
        if stream: ref['stream_hash']=hashlib.sha256(stream).hexdigest()
        emit(path,{**meta,**ref})
        print(path,ref['ok'],flush=True)
        if not ref['ok']: return
    for name,cfg in variants.items():
        if (mode==2 and name.startswith('B')) or (mode==1 and name.startswith('A')): continue
        speed=name=='stock' or name in S or name.startswith('C')
        dst=directory/(f'{name}-t{threads}.json' if speed else name+'.json')
        if dst.exists():
            prev=json.loads(dst.read_text())
            if prev['config']!=cfg or (speed and prev.get('reps',reps)!=reps): raise ValueError('changed experiment config')
            continue
        try:
            if speed: result=timing(x,mode,ref,stream,cfg,threads,reps)
            else: result=quality(x,mode,target,ref,stream,name,cfg)
        except (ValueError,RuntimeError,OSError) as e:
            result=dict(ok=False,reason=str(e))
        emit(dst,{**meta,'name':name,'config':cfg,'threads':threads,**result})
        print(dst,result['ok'],result.get('reason',''),flush=True)
def run(args):
    selected=args.cases.split(',')
    variants={n:(None if n=='stock' else configs[n]) for n in selected if n!='anchor'}
    rows=manifest(args.manifest)
    if args.fields!='all':
        fields=args.fields.split(',')
        rows=[next(r for r in rows if r['field']==f) for f in fields]
    out=Path('results')/args.out
    prov=json.loads(Path('build/provenance.json').read_text())
    for p,h in prov['hashes'].items():
        if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h: raise ValueError('rebuild required: '+p)
    if (out/'build.json').exists() and json.loads((out/'build.json').read_text())!=prov:
        raise ValueError('Use new results directory for different build')
    emit(out/'build.json',prov)
    for row in rows:
        x=load(row)
        for mode,targets in [(2,args.psnr),(1,args.bpp)]:
            for t in filter(None,targets.split(',')):
                for threads in map(int,args.threads.split(',')):
                    measure(row,x,mode,float(t),variants,out,threads,args.reps)
        del x
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default='pilot')
    parser.add_argument('--manifest',default='datasets/manifest.csv')
    parser.add_argument('--fields',default='Uf48.bin.f32')
    parser.add_argument('--cases',default='A4,B23,stock,Profile,CPU,GPU')
    parser.add_argument('--threads',default='1')
    parser.add_argument('--reps',type=int,default=7)
    parser.add_argument('--psnr',default='70')
    parser.add_argument('--bpp',default='0.75')
    run(parser.parse_args())
