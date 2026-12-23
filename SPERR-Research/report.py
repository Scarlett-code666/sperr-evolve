"""Paired estimates, family-balanced inference, audit tables and vector charts."""
from run import *
from collections import defaultdict
from html import escape
from notes import detail
from matrix import coverage
import statistics as st
dest=Path('reports')
def read(f): return json.loads(f.read_text(encoding='utf8'))
def save(file,s): (dest/file).write_text(s+'\n',encoding='utf8')
def table(file,rows):
    if not rows:return
    with (dest/file).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def bd(ref,test):
    # Linear interpolation of log(rate) on the measured PSNR overlap only.
    if min(len(ref),len(test))<4:return None
    a,b=sorted(ref),sorted(test)
    for line in (a,b):
        if any(x[0]>=y[0] or x[1]>=y[1] for x,y in zip(line,line[1:])): return None
    l=max(a[0][0],b[0][0]);h=min(a[-1][0],b[-1][0])
    if h<=l:return None
    grid=sorted({l,h}|{p for p,_ in a+b if l<p<h})
    def val(line):
        p,r=zip(*line)
        return np.interp(grid,p,np.log(r))
    return 100*math.expm1(float(np.trapezoid(val(b)-val(a),grid))/(h-l))
def records():
    for batch in ['pilot','external','cross','cpu-isolated']:
        for p in sorted(Path('results',batch).glob('*/*/*/*/anchor.json')):
            a=read(p)
            for f in sorted(p.parent.glob('*.json')):
                d=read(f)
                r={k:a[k] for k in ['family','field','mode','target','n','raw']}
                r.update(batch=batch,variant=f.stem,ok=d['ok'],reason=d.get('reason',''),
                         calibration_wall_s=d.get('search_wall'),probes=len(d.get('probes',[])))
                if not d['ok']:
                    yield r
                    continue
                if 'trials' in d:
                    base=p.parent/f"stock-t{d['threads']}.json"
                    if not base.exists():continue
                    stock=read(base)
                    if not stock['ok']:continue
                    r.update(peak_process_bytes=d['peak_process_bytes'],threads=d['threads'],
                             byte_exact=d['byte_exact'],value_exact=d['value_exact'])
                    for m in ('enc','dec'):
                        v=d[m]['median']
                        r[m+'_MBps']=v
                        r[m+'_IQR']=d[m]['iqr']
                        r[m+'_speedup']=v/stock[m]['median']
                    for key in names[:-2]:
                        r[key+'_ms']=1000*st.median(t['stages'][key] for t in d['trials'][2:])
                    if d['config'] is not None:
                        for op,keys in [('enc',['condition','dwt','q_search','quant','speck_encode']),
                                        ('dec',['speck_decode','dequant','idwt'])]:
                            core=[sum(t['stages'][k] for k in keys) for t in d['trials'][2:]]
                            q1,mid,q3=np.percentile(core,[25,50,75])
                            r[op+'_core_ms']=mid*1000
                            r[op+'_core_iqr_ms']=(q3-q1)*1000
                            for k in keys:
                                r[k+'_core_share']=st.median(t['stages'][k]/s for t,s in zip(d['trials'][2:],core) if s)
                        if not d['config'].get('mask',0)&64:r['index_ms']=0.
                    for key,tot in [('sort','speck_encode'),('refine','speck_encode'),('index','speck_encode'),
                                    ('gpu_forward','dwt'),('gpu_inverse','idwt')]:
                        if r[tot+'_ms']:r[key+'_share']=r[key+'_ms']/r[tot+'_ms']
                else:
                    r.update(bytes=d['bytes'],cr=a['raw']/d['bytes'],bpp=8*d['bytes']/a['n'],
                             psnr=d['psnr'],rmse=d['rmse'],nrmse=d['nrmse'],max_error=d['max_error'],
                             bytes_ratio=d['bytes']/a['bytes'],rmse_ratio=d['rmse']/a['rmse'] if a['rmse'] else None,
                             enc_s=d.get('enc'),dec_s=d['dec'],delta_psnr=d['psnr']-a['psnr'] if d['psnr'] is not None and a['psnr'] is not None else None)
                    if a['mode']==1:r['utilization']=d['bytes']/math.floor(a['n']*a['target']/8)
                yield r
def aggregate(rows,fields=None):
    summary=[]
    states=defaultdict(list)
    for point in coverage(rows):
        states[point['batch'],point['variant']].append(point['state'])
    for batch in ['cross','external','pilot']:
        for variant in sorted({r['variant'] for r in rows if r['batch']==batch}):
            if variant=='anchor':continue
            group=[r for r in rows if (r['batch'],r['variant'])==(batch,variant)]
            for metric in ['bytes_ratio','delta_psnr','rmse_ratio','enc_speedup','dec_speedup']:
                if metric=='bytes_ratio' and variant.startswith('B'):continue
                if metric in ('delta_psnr','rmse_ratio') and variant.startswith('A'):continue
                acc=defaultdict(lambda:defaultdict(list))
                for r in group:
                    if r.get(metric)!=None:acc[r['family']][r['field']].append(r[metric])
                if not acc:continue
                avg=st.mean if metric=='delta_psnr' else st.geometric_mean
                byfam={k:avg([avg(x) for x in fields.values()]) for k,fields in acc.items()}
                def gain(v):
                    return 1-v if metric.endswith('ratio') else v if metric=='delta_psnr' else v-1
                gains=list(map(gain,byfam.values()))
                points=[gain(v) for family in acc.values() for values in family.values() for v in values]
                if fields is not None:
                    for fam,items in acc.items():
                        for field,values in items.items():
                            fields.append(dict(batch=batch,family=fam,field=field,variant=variant,
                                metric=metric,matched=len(values),estimate=avg(values),
                                win_rate=st.mean(int(gain(v)>0) for v in values),worst_gain=min(map(gain,values))))
                sweep=2 if 'speedup' in metric and not variant.endswith('-t1') else 10 if 'speedup' in metric else 5
                expected={'cross':12,'external':3,'pilot':1}[batch]*sweep
                count=sum(len(points) for f in acc.values() for points in f.values())
                val=avg(byfam.values())
                reached={'bytes_ratio':val<=.95,'delta_psnr':val>=.5,'enc_speedup':val>=1.2,'dec_speedup':val>=1.2}.get(metric)
                win=sum(x>0 for x in gains)
                state=states[batch,variant]
                if state:expected=len(state)
                elif batch=='pilot':expected=len(group)
                failures=sum(s in ('failed','anchor_failed') for s in state) if state else sum(not r['ok'] for r in group)
                summary.append(dict(batch=batch,variant=variant,metric=metric,estimate=val,matched=count,
                    expected=expected,families=len(gains),positive=win,worst_gain=min(gains),
                    point_win_rate=st.mean(int(v>0) for v in points),worst_point_gain=min(points),
                    failures=failures,failure_rate=failures/(failures+count),pending=expected-count-failures,
                    unmatched_or_missing=expected-count,
                    passed=bool(batch!='pilot' and count==expected and reached and win>=.75*len(gains)
                        and ('speedup' not in metric or variant.endswith('-t1'))),**byfam))
    return summary
def plot(filename,title,series,xlab,ylab,bars=False):
    colors=['#29435b','#008277','#d47935','#7a56ad','#397eb5','#ba474d','#627f30']
    pts=[p for v in series.values() for p in v]
    if not pts:return
    xs,ys=zip(*pts)
    lx,hx=min(xs),max(xs)
    ly,hy=min(ys),max(ys)
    if bars: lx-=.5;hx+=.5;ly=min(0,ly);hy=max(0,hy)
    if lx==hx:hx+=1
    hy+=max((hy-ly)*.09,.01)
    X=lambda x:88+(x-lx)/(hx-lx)*720
    Y=lambda y:345-(y-ly)/(hy-ly)*254
    s=['<svg xmlns="http://www.w3.org/2000/svg" width="880" height="415" font-family="Segoe UI, sans-serif" font-size="13" fill="#20374b"><rect width="880" height="415" fill="#f8fafb"/>']
    def label(x,y,t,anchor='middle',size=13):
        s.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{escape(str(t))}</text>')
    label(30,32,title,'start',21);label(30,79,ylab,'start')
    for y in np.linspace(ly,hy,6):
        s.append(f'<path d="M88 {Y(y)}H808" stroke="#dce6ec"/>')
        label(78,Y(y)+4,f'{y:.2f}','end')
    if bars and ly<0:
        s.append(f'<path d="M88 {Y(0)}H808" stroke="#668298"/>')
    if xlab=='CPU threads':
        for x in sorted(set(xs)):label(X(x),369,x)
    elif not bars:
        for x in np.linspace(lx,hx,6): label(X(x),369,f'{x:.3f}')
    for j,(k,v) in enumerate(series.items()):
        c=colors[j%len(colors)]
        if not bars:
            s.append(f'<circle cx="{230+j*120}" cy="61" r="5" fill="{c}"/>')
            label(240+j*120,66,k,'start')
            points=' '.join(f'{X(x)},{Y(y)}' for x,y in sorted(v))
            s.append(f'<polyline points="{points}" stroke="{c}" fill="none" stroke-width="2.4"/>')
        for x,y in v:
            if bars:
                s.append(f'<rect x="{X(x)-22}" y="{min(Y(y),Y(0))}" width="44" height="{abs(Y(0)-Y(y))}" fill="{c}"/>')
                label(X(x),369,k)
                label(X(x),min(Y(y),Y(0))-6,f'{y:.4f}' if 0<abs(y)<.005 else f'{y:.2f}')
            else:s.append(f'<circle cx="{X(x)}" cy="{Y(y)}" r="4" fill="{c}"/>')
    label(440,399,xlab)
    save(filename,''.join(s)+'</svg>')
def breakdown(rows,scaling):
    """Keep timings stratified by mode. Average within each field, then by family."""
    bymode=defaultdict(list)
    efficiency={(r['batch'],r['field'],r['mode'],r['target'],r['variant']):r for r in scaling}
    for r in rows:
        if r['batch'] not in ('cross','external') or 'enc_MBps' not in r:continue
        k=r['batch'],r['variant'],r['mode']
        bymode[k].append({**r,**efficiency.get((r['batch'],r['field'],r['mode'],r['target'],r['variant']),{})})
    results=[]
    for (batch,name,mode),cases in sorted(bymode.items()):
        for metric in ('enc_MBps','dec_MBps','enc_speedup','dec_speedup','enc_vs_one','dec_vs_one','enc_efficiency','dec_efficiency'):
            values=defaultdict(lambda:defaultdict(list))
            for r in cases:
                if metric in r:values[r['family']][r['field']].append(r[metric])
            if not values:continue
            avg=st.geometric_mean
            fam={k:avg(avg(p) for p in f.values()) for k,f in values.items()}
            results.append(dict(batch=batch,variant=name,mode='PSNR' if mode==2 else 'BPP',
                                metric=metric,estimate=avg(fam.values()),matched=sum(len(p) for f in values.values() for p in f.values()),**fam))
    table('throughput-by-mode.csv',results)
    for batch in ('cross','external'):
        for op in ('enc','dec'):
            series=defaultdict(list)
            for r in results:
                if (r['batch'],r['metric'])!=(batch,op+'_vs_one'):continue
                variant,nt=r['variant'].split('-t')
                key=variant+' '+r['mode']
                if not series[key]:series[key].append((1,1))
                series[key].append((int(nt),r['estimate']))
            if series:
                plot(f'scaling-{batch}-{op}.svg',f'{batch}  /  {op}  /  scaling by thread count',
                     series,'CPU threads','Speedup vs 1 thread')
    return results

def generate():
    rows=list(records())
    table('measurements.csv',rows)
    fields=[]
    agg=aggregate(rows,fields)
    table('fields.csv',fields)
    table('coverage.csv',list(coverage(rows)))
    table('summary.csv',agg)
    scaling=[]
    single={(r['batch'],r['field'],r['mode'],r['target'],r['variant']):r for r in rows
            if r.get('threads')==1}
    for r in rows:
        if r.get('threads',1)<=1:continue
        one=single.get((r['batch'],r['field'],r['mode'],r['target'],r['variant'].split('-')[0]+'-t1'))
        if one:
            out={k:r[k] for k in ('batch','family','field','mode','target','variant','threads')}
            for m in ('enc','dec'):
                out[m+'_vs_one']=r[m+'_MBps']/one[m+'_MBps']
                out[m+'_efficiency']=out[m+'_vs_one']/r['threads']
            scaling.append(out)
    table('scaling.csv',scaling)
    modes=breakdown(rows,scaling)
    old=[]
    for p in sorted(Path('results/pre-guard').glob('*/*/*/*/*/anchor.json')):
        d=read(p)
        current=Path('results')/p.relative_to('results/pre-guard')
        new=read(current) if current.exists() else {}
        old.append(dict(field=d['field'],target=d['target'],budget=math.floor(d['n']*d['target']/8),
                        prior_bytes=d['probes'][-1]['bytes'],prior_probes=len(d['probes']),
                        prior_wall_s=d['search_wall'],new_bytes=new.get('bytes'),
                        new_probes=len(new.get('probes',[])),new_wall_s=new.get('search_wall')))
    table('rate-retry.csv',old)
    rates=[]
    for batch,field in sorted({(r['batch'],r['field']) for r in rows}):
        lines=defaultdict(list)
        for r in rows:
            if (r['batch'],r['field'],r['mode'])==(batch,field,2) and r.get('psnr')!=None:
                lines[r['variant']].append((r['psnr'],r['bpp']))
        for v in list(lines):
            if v!='anchor':rates.append(dict(batch=batch,field=field,variant=v,bd_rate_pct=bd(lines['anchor'],lines[v])))
        if batch!='pilot' and lines.get('A'):
            plot(f'rd-{batch}-{field}.svg',field+'  /  '+batch,lines,'Complete stream (bits/value)','PSNR (dB)')
    table('bd-rate.csv',rates)
    pilot=[r for r in rows if r['batch']=='pilot' and r['ok']]
    lines=defaultdict(list)
    for r in pilot:
        if r['mode']==2 and r['variant'] in ('anchor','A4','A5'):
            lines[r['variant']].append((r['bpp'],r['psnr']))
    plot('rd.svg','Hurricane U  /  measured rate-distortion',lines,'Complete stream (bits/value)','PSNR (dB)')
    for mode in (1,2):
        for metric in ('enc','dec'):
            v=[r for r in pilot if r['mode']==mode and r.get('threads')==1 and r['target'] in (70,.75)]
            plot(f'speed{mode}-{metric}.svg',f'Hurricane U  /  {metric}  /  '+('0.75 bpp' if mode==1 else '70 dB'),
                {r['variant'][:-3]:[(i,r[metric+'_MBps'])] for i,r in enumerate(v)},'One CPU thread, median of seven','MB/s',True)
    v=[r for r in pilot if r['target']==70 and r['variant'].startswith('A')]
    plot('ablation.svg','Hurricane U  /  encoder ablations at 70 dB',{r['variant']:[(i,100*(1-r['bytes_ratio']))] for i,r in enumerate(v)},'Candidate','Bytes saved (%)',True)
    v=[r for r in pilot if r['target']==.75 and r['variant'].startswith('B')]
    plot('allocation.svg','Hurricane U  /  allocation at 0.75 bpp',{r['variant']:[(i,r['delta_psnr'])] for i,r in enumerate(v)},'B4 changes only the decoder','PSNR gain (dB)',True)
    for mode in (1,2):
        v=[r for r in rows if r['batch']=='cpu-isolated' and r['mode']==mode and 'enc_speedup' in r]
        for m in ('enc','dec'):
            plot(f'cpu-{mode}-{m}.svg',f'Hurricane U  /  {m}  /  '+('0.75 bpp' if mode==1 else '70 dB'),
                {r['variant'][:-3]:[(i,r[m+'_speedup'])] for i,r in enumerate(v)},'One thread, two warmups and seven measurements','Speedup vs stock',True)
    detail(rows,agg,rates,modes)
if __name__=='__main__':
    generate()
