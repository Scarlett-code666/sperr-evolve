"""Standalone experiment front end. Read a little-endian raw volume, save a standard SPERR stream."""
from run import *
def cli(track):
    key=track[0]
    options={'A':A,'B':B,'C':S}[key]
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--xyz',type=int,nargs=3,required=True)
    p.add_argument('--dtype',choices=['f32','f64'],required=True)
    new={'A':['v2','cached','polish'],'B':['v2','adaptive','aligned','focused'],'C':['planes','resident']}[key]
    p.add_argument('--variant',choices=[v for v in options if v!='B4']+['frozen']+new,
                   default='frozen')
    p.add_argument('--mode',choices=['psnr','bpp'] if key=='C' else ['psnr' if key=='A' else 'bpp'],
                   default='bpp' if key=='B' else 'psnr')
    p.add_argument('--target',type=float,required=True)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--backend',choices=['cpu','gpu'],default='gpu')
    a=p.parse_args()
    if min(a.xyz)<2 or not 1<=a.threads<=os.cpu_count(): p.error('invalid xyz or thread count')
    if a.output.exists(): p.error('output already exists')
    if a.variant=='frozen':
        name=key+a.backend if key=='C' else key
        cfg=json.loads(Path('datasets/frozen-defaults.json').read_text())[name]['config']
    elif a.variant in new:
        if key=='C' and a.backend!='gpu':p.error('selected variant requires GPU')
        cfg=json.loads(Path('datasets/v2-defaults.json').read_text()).get(key,{})
    else:cfg=options[a.variant]
    dt={'f32':'<f4','f64':'<f8'}[a.dtype]
    if a.source.stat().st_size!=math.prod(a.xyz)*np.dtype(dt).itemsize:p.error('file length mismatch')
    x=np.fromfile(a.source,dtype=dt).reshape(a.xyz[::-1])
    span=float(x.max())-float(x.min())
    mode=1 if a.mode=='bpp' else 2
    if not (0<a.target<=(32 if mode==1 else 150)) or not math.isfinite(span):p.error('invalid target or data')
    extra={}
    if not span:
        stream,_=encode(stock,x,mode,a.target)
    elif a.variant in ('cached','polish'):
        from probe_search import search
        info,stream=search(x,a.target,cfg,a.threads,polish=a.variant=='polish')
        if not info['ok']:p.error('no matched stream')
        extra=dict(probes=len(info['probes']),cache_hits=info['hits'],search_seconds=info['wall'])
    elif a.variant in ('adaptive','aligned','focused'):
        from adaptive import adaptive
        from focused import focused
        try:
            if a.variant=='focused':
                info,stream=focused(x,a.target,cfg['parent'],a.threads)
            else:
                info,stream=adaptive(x,a.target,cfg['parent'],a.threads,align=a.variant=='aligned')
        except ValueError as exc:p.error(str(exc))
        extra=dict(internal_decodes=info['internal_decodes'],sampling=info['sampling'],
                   search_seconds=info['wall'])
    elif a.variant=='v2':
        if key=='A':
            from research_v2 import quality_v2
            info,stream=quality_v2(x,a.target,cfg['group'],cfg['parent'],a.threads)
        else:
            from allocation_v2 import rate_v2
            info,stream,_,_=rate_v2(x,a.target,cfg['parent'],a.threads)
        if not info['ok'] or stream is None:p.error('no valid matched stream')
    elif key=='B':
        cap=math.floor(x.size*a.target/8)
        stream,_=allocate(x,cap,cfg,lambda q:encode(stock,x,1,q,a.threads)[0],lambda b:decode(stock,b,x,a.threads)[0])
        if not .999*cap<=len(stream)<=cap:p.error('budget not matched')
    else:
        anchor,stream=calibrate(x,mode,a.target,cfg if key=='A' else None,a.threads)
        if not anchor['ok']:p.error('actual target unmatched after 12 probes')
        if key=='C':
            if a.variant in new:
                import planes
                if a.variant=='resident':
                    import resident
                    candidate,extra=resident.encode(x,mode,anchor['request'],a.threads)
                else:
                    candidate,extra=planes.encode(x,mode,anchor['request'],176|planes.QUANT|planes.MORTON|planes.REFINE,a.threads)
                check,_=decode(stock,stream,x,a.threads)
            else:
                setup(cfg)
                candidate,_=encode(cand,x,mode,anchor['request'],a.threads)
                check,_=decode(cand,candidate,x,a.threads)
                profile()
            if candidate!=stream: p.error('changed bytes')
            stream=candidate
    y,_=decode(stock,stream,x,a.threads)
    if not np.isfinite(y).all():p.error('invalid reconstruction')
    if span and key=='C' and not same(y,check):p.error('changed output')
    if not span and not np.array_equal(x,y):p.error('constant failure')
    with a.output.open('xb') as f:f.write(stream)
    print(json.dumps(dict(bytes=len(stream),variant=a.variant,config=cfg,**extra,
                          **(stats(x,y,span) if span else dict(constant=True)))))
