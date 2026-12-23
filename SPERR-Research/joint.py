"""Explore combined modes only after every independent validation is checked."""
from report import *
from matrix import coverage, PRIMARY
from validate import select_configs, lock
from unmatched import evaluated,verify

# The independent campaign already measures single-thread and scaling.
# Keep the same C6 thread count for every timed combination and its control.
JOINT_THREADS=4

def eligible(rows):
    ledger=list(coverage(rows))
    return evaluated(ledger)

def compare(row,mode,t,choice,x):
    plan='A' if mode==2 else 'B'
    scheme=power_scheme()
    if scheme!=read(Path('results/timing-scheme.json')): raise ValueError('power scheme changed')
    path=Path('results/cross',row['family'],row['field'],'P' if mode==2 else 'R',str(t))
    out=Path('results/joint',row['family'],plan+'.json')
    ref=read(path/(plan+'.json'))
    base=read(path/'anchor.json')
    identity=dict(family=row['family'],field=row['field'],sha256=row['sha256'],
                  target=t,plan=plan,choice=choice,raw=x.nbytes,scheme=scheme,threads=JOINT_THREADS)
    if out.exists():
        saved=read(out)
        if any(saved[k]!=v for k,v in identity.items()): raise ValueError(out)
        return saved
    span=float(x.max())-float(x.min())
    def trial(backend,threads=JOINT_THREADS):
        speed={} if backend=='alone' else choice[backend]['config']
        cfg={**choice[plan]['config'],**speed}
        cfg['mask']=speed.get('mask',0)|choice[plan]['config'].get('mask',0)
        setup(cfg,span*10**(-ref.get('request',0)/20))
        lib=stock if backend=='alone' else cand
        if mode==2:
            stream,enc=encode(cand,x,2,ref['request'],threads)
        else:
            budget=math.floor(x.size*t/8)
            start=now()
            stream,_=allocate(x,budget,cfg,lambda q:encode(lib,x,1,q,threads)[0],lambda b:decode(lib,b,x,threads)[0])
            enc=now()-start
        y,dec=decode(lib,stream,x,threads)
        profile()
        return stream,y,enc,dec

    # Checkpoint complete groups only. Each group keeps two warmups and seven
    # consecutive trials, even after the host process has been interrupted.
    original,recon,_,_=trial('alone',1)
    if len(original)!=ref['bytes'] or stats(x,recon,span)['rmse']!=ref['rmse']:
        raise ValueError('independent result changed')
    stream_hash=hashlib.sha256(original).hexdigest()
    if scheme!=power_scheme():raise ValueError('power scheme changed')
    samples=[]
    for backend in ['alone','Ccpu','Cgpu']:
        part=out.parent/'groups'/f'{plan}-{backend}.json'
        if part.exists():
            group=read(part)
            if group['identity']!=identity or group['stream_hash']!=stream_hash:raise ValueError(part)
            if [(s['backend'],s['iteration']) for s in group['samples']]!=[(backend,i) for i in range(-2,7)]:raise ValueError(part)
            samples.extend(group['samples'])
            continue
        print('joint group',row['family'],plan,backend,flush=True)
        for i in range(-2,7):
            stream,y,enc,dec=trial(backend)
            if stream!=original or not same(recon,y): raise ValueError('combined result changed')
            samples.append(dict(backend=backend,iteration=i,enc_s=enc,dec_s=dec))
            del stream,y
        if scheme!=power_scheme():raise ValueError('power scheme changed')
        emit(part,dict(identity=identity,stream_hash=stream_hash,samples=samples[-9:]))
    result=dict(**identity,samples=samples,byte_exact=True,value_exact=True,
                stream_hash=stream_hash,size=len(original),psnr=ref['psnr'],
                saving=1-len(original)/base['bytes'],delta=ref['psnr']-base['psnr'])
    if scheme!=power_scheme():raise ValueError('power scheme changed')
    emit(out,result)
    return result

def summarize(cases):
    rows=[]
    for d in cases:
        for backend in ('alone','Ccpu','Cgpu'):
            r=dict(family=d['family'],field=d['field'],plan=d['plan'],backend=backend,threads=d['threads'],
                   bytes=d['size'],psnr=d['psnr'],saving=d['saving'],delta=d['delta'])
            for m in ('enc','dec'):
                q1,v,q3=np.percentile([d['raw']/1.e6/t[m+'_s'] for t in d['samples']
                                       if t['backend']==backend and t['iteration']>=0],[25,50,75])
                r[m+'_MBps']=v
                r[m+'_iqr']=q3-q1
                r[m+'_speedup']=v/alone[m+'_MBps'] if backend!='alone' else 1.
            if backend=='alone':alone=r
            rows.append(r)
    table('joint.csv',rows)
    summary=[]
    for plan in 'AB':
        for backend in ('Ccpu','Cgpu'):
            v=[r for r in rows if r['plan']==plan and r['backend']==backend]
            if not v:continue
            gain=(f"{1-st.geometric_mean(1-r['saving'] for r in v):.2%}" if plan=='A'
                  else f"{st.mean(r['delta'] for r in v):+.3f} dB")
            summary.append(f"| {plan}+{backend} | {len(v)} | {gain} | "+
                           ' | '.join(f"{st.geometric_mean(r[m+'_speedup'] for r in v):.3f}×" for m in ('enc','dec'))+' |')
    save('joint.md','\n'.join(['# 跨路径组合消融','',
        '在独立矩阵完成逐点验证并单列校准失败后，按清单顺序每个内部家族取首个完整场，测试 70 dB 与 0.75 BPP。对照和组合统一使用 4 条主机线程，每种方案预热两次，正式测七次。A 复用校准后的请求值，B 包含全部内部搜索。压缩收益对比原版，速度倍数对比同线程单独使用 A 或 B，逐次验证与单线程参考码流和重建结果完全一致。仅用于探索，四个场不能代替完整验证集。详见[逐场中位数与四分位距](joint.csv)。','',
        '| 组合 | 场数 | 字节节省或 PSNR 增量 | 编码 | 解码 |','|---|---|---|---|---|',*summary]))

def gated():
    if any(r['state']=='pending' for r in coverage(list(records()))):
        print('Independent checks pending. Joint trials withheld.')
        return
    verify()
    if not eligible(list(records())):
        print('Independent checks incomplete. Joint trials withheld.')
        return
    subprocess.run([sys.executable,'audit.py','--accounted'],check=True)
    lock(Path('results/joint'),'build.json',read(Path('build/provenance.json')))
    first={}
    for row in manifest():first.setdefault(row['family'],row)
    cases=[]
    for family,row in first.items():
        x=load(row)
        for mode,t in PRIMARY.items():
            if Path('results/STOP').exists():return
            print('joint',family,t,flush=True)
            cases.append(compare(row,mode,t,select_configs(family),x))
            summarize(cases)
        del x

if __name__=='__main__':gated()
