"""V2 paired results, exclusions and reproducibility checks, with no fitting."""
from collections import defaultdict,Counter
from html import escape
from pathlib import Path
import math,statistics as st,hashlib,sys
from report import table,save,bd
from campaign_v2 import read,cases,root
from validate import select_configs
from screen_v2 import pool

batches={'cross':'内部完整场','replay':'旧外测回归','new':'新外测片段'}
targets={'A':[55.,65.,70.,75.,85.],'B':[.25,.5,.75,1.,2.]}
def paired(r):
    return r['paired']

def flatten(record):
    stock,a,b=[record[k] for k in ('stock','v1','v2')]
    track=record['track']
    row=record['row']
    size=math.prod(int(row[k]) for k in 'xyz')
    t=record['target']
    cap=math.floor(t*size/8) if track=='B' else None
    r=dict(batch=record['batch'],family=row['family'],field=row['field'],track=track,target=t,
           paired=all(z['ok'] for z in (stock,a,b)),cap=cap,threads=record['threads'])
    for name in ('stock','v1','v2','old_stock','old_v1'):
        if name not in record:continue
        v=record[name]
        for k in ('ok','bytes','psnr','rmse','max_error','nrmse','wall'):
            if k in v:r[name+'_'+k]=v[k]
        if 'search_wall' in v:r[name+'_wall']=v['search_wall']
        if 'probes' in v:
            r[name+'_calls']=len(v['probes'])
            assert 1<=len(v['probes'])<=12
        if not v['ok']:continue
        assert math.isfinite(v['psnr']) and v['bytes']>0
        r[name+'_bpp']=8.*v['bytes']/size
        r[name+'_cr']=size*(4 if row['dtype']=='f32' else 8)/v['bytes']
        if track=='B':
            assert .999*cap<=v['bytes']<=cap
            r[name+'_util']=v['bytes']/cap
        else:assert t<=v['psnr']<=t+.1
    if b['ok']:
        assert len(bytes.fromhex(record['stream_sha256']))==32
        if track=='A':
            assert len(b['probes'])<=11
            r['mixed']=b['mixed']
            r['group_bytes']=b.get('group_bytes')
            assert all(0<=i<len(b['probes']) for i in b['choice'])
        else:
            assert sum(b['allocated'])+b['header']==b['bytes']
            assert len(b['phases'])==len(b['allocated']) and set(b['phases'])<={0,1,2,3}
            assert b['psnr']==max(b['alternatives'].values())
            assert b['psnr']==b['alternatives'][b['method']]
            assert b['alternatives']['parent']==a['psnr']
            for name,z in [('old_stock',stock),('old_v1',a)]:
                previous=record.get(name,{})
                if previous.get('ok') and z['ok']:
                    assert previous['bytes']==z['bytes'] and math.isclose(previous['psnr'],z['psnr'],abs_tol=1e-10)
            assert b['rmse']<=a['rmse'] and (not stock['ok'] or b['rmse']<=stock['rmse'])
            r.update(method=b['method'],internal_decodes=b['internal_decodes'],
                     aligned_gain=b['alternatives']['aligned']-a['psnr'])
    if r['paired']:
        r.update(old_ratio=a['bytes']/stock['bytes'],new_ratio=b['bytes']/stock['bytes'],
                 incremental_ratio=b['bytes']/a['bytes'],old_db=a['psnr']-stock['psnr'],
                 new_db=b['psnr']-stock['psnr'],incremental_db=b['psnr']-a['psnr'],
                 rmse_ratio=b['rmse']/a['rmse'],cost_ratio=b['wall']/a['wall'])
        r['gain']=1-r['incremental_ratio'] if track=='A' else r['incremental_db']
    return r

def collect():
    records=[]
    missing=[]
    ranking=read(root/'screen/ranking.json')
    assert ranking['pool']==pool
    selected=ranking['selected']
    for fold,choice in selected.items():
        def score(k):
            vals=[v for f,v in ranking['gains'][k].items() if f!=fold]
            return .5*min(vals)+.5*st.mean(vals)
        assert choice['id']==max(pool,key=score) and choice['config']==pool[choice['id']]
        assert all(abs(score(k)-v)<1e-12 for k,v in choice['scores'].items())
    for track in targets:
        lock=read(root/f'freeze-{track}.json')
        for file,h in lock['hashes'].items():
            if file.startswith('build/') and '--portable' in sys.argv:continue
            raw=Path(file).read_bytes()
            hashes={hashlib.sha256(raw).hexdigest()}
            if '--portable' in sys.argv:
                lf=raw.replace(b'\r\n',b'\n')
                hashes.update(hashlib.sha256(s).hexdigest() for s in (lf,lf.replace(b'\n',b'\r\n')))
                # The original PowerShell exports ended with a single CRLF
                # after an LF-only body. Git normalizes that last line too.
                if lf.endswith(b'\n'):
                    hashes.add(hashlib.sha256(lf[:-1]+b'\r\n').hexdigest())
            assert h in hashes,file
        assert lock['cases']==[list(c) for c in cases()]
        for batch,row in cases():
            key=row['family'] if batch=='cross' else 'final'
            cfg=lock['assignments'][key]
            assert cfg['parent']==select_configs(key)[track]['config']
            if key=='final':assert cfg==read(Path('datasets/v2-defaults.json'))[track]
            if track=='A':assert cfg['group']==selected[key]['config']
            for t in targets[track]:
                path=root/batch/row['family']/row['field']/track/(str(t)+'.json')
                if not path.exists():
                    missing.append(path)
                    continue
                record=read(path)
                assert record['row']==row and record['track']==track and record['batch']==batch
                assert record['target']==t and record['threads']==lock['threads']
                records.append(flatten(record))
    return records,missing

def summarise(rows):
    s=[]
    for batch in batches:
        for track in targets:
            group=[r for r in rows if r['batch']==batch and r['track']==track and paired(r)]
            for detail in ('field','family','all'):
                for key in sorted(set(r.get(detail,'all') for r in group)):
                    rr=[r for r in group if r.get(detail,'all')==key]
                    def balanced(col):
                        fields=defaultdict(lambda:defaultdict(list))
                        for r in rr:fields[r['family']][r['field']].append(r[col])
                        f=st.mean if col.endswith('_db') else st.geometric_mean
                        return f(f(f(v) for v in fam.values()) for fam in fields.values())
                    quality=track=='A'
                    def gain(k):return 1-balanced(k+'_ratio') if quality else balanced(k+'_db')
                    pos=sum(r['gain']>1e-12 for r in rr)
                    loss=sum(r['gain']< -1e-12 for r in rr)
                    worst=min(rr,key=lambda r:r['gain'])
                    a=dict(batch=batch,track=track,level=detail,key=key,matched=len(rr),
                        vs_stock_v1=gain('old'),vs_stock_v2=gain('new'),vs_v1=gain('incremental'),
                        rmse_reduction=1-balanced('rmse_ratio'),psnr_difference=balanced('incremental_db'),
                        wall_ratio=balanced('cost_ratio'),win=pos,tie=len(rr)-pos-loss,loss=loss,
                        worst=worst['gain'],worst_field=worst['field'],worst_target=worst['target'])
                    if quality:
                        grouped=defaultdict(list)
                        for r in rr:grouped[r['family'],r['field']].append(r)
                        ratios=defaultdict(list)
                        for (family,field),pts in grouped.items():
                            value=bd([(r['v1_psnr'],r['v1_bpp']) for r in pts],
                                     [(r['v2_psnr'],r['v2_bpp']) for r in pts])
                            if value is not None:ratios[family].append(1+value/100)
                        a['bd_fields']=sum(map(len,ratios.values()))
                        a['bd_pct']=100*(st.geometric_mean(st.geometric_mean(v) for v in ratios.values())-1) if ratios else None
                    s.append(a)
    return s

def family_plot(summary):
    """Use independent signed scales for rate savings and PSNR increments."""
    groups={(s['batch'],s['key'],s['track']):s['vs_v1'] for s in summary if s['level']=='family'}
    keys=[(b,k) for b in batches for k in sorted({k for batch,k,t in groups if batch==b})]
    h=146+len(keys)*36
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {h}" width="1000" height="{h}">',
         '<title>Family-balanced improvements over V1</title>',
         '<rect width="100%" height="100%" fill="#fafbfd"/>',
         '<g font-family="Segoe UI, Arial, sans-serif" font-size="15" fill="#162f47">']
    def label(x,y,msg,style=''):
        out.append(f'<text x="{x}" y="{y}" {style}>{escape(msg)}</text>')
    label(22,33,'V2 vs V1  /  Results by family','font-size="21" font-weight="bold"')
    label(22,69,'Split')
    label(128,69,'Family')
    for idx,(b,f) in enumerate(keys):
        y=98+idx*36
        if not idx or keys[idx-1][0]!=b:
            out.append(f'<path d="M20 {y-19}H980" stroke="#bdcedc"/>')
            label(22,y+5,dict(cross='Internal',replay='Replay',new='New')[b],'font-weight="bold"')
        label(128,y+5,f)
    for t,x,title,color in [('A',320,'EXP01   /   Bytes saved (%)','#007d73'),('B',666,'EXP02   /   PSNR gain (dB)','#2863a6')]:
        label(x,69,title,'font-weight="bold"')
        values=[v for (b,f,k),v in groups.items() if k==t]
        lo,hi=min([0]+values),max([0]+values)
        scale=205/(hi-lo or 1)
        zero=x-scale*lo
        out.append(f'<path d="M{zero:.2f} 80V{h-43}" stroke="#8699aa"/>')
        for idx,k in enumerate(keys):
            y=98+idx*36
            val=groups.get((*k,t))
            if val is None:
                label(x+228,y+5,'—')
                continue
            left=zero+min(val,0)*scale
            fill=color if val>=0 else '#b43f2a'
            out.append(f'<rect x="{left:.2f}" y="{y-7}" width="{abs(val)*scale:.2f}" height="14" rx="2" fill="{fill}"/>')
            label(x+228,y+5,f'{val:+.2%}' if t=='A' else f'{val:+.4f}',f'fill="{fill}"')
    label(22,h-14,'Each column has its own scale. Positive values favor V2. Missing values are shown as a dash.','font-size="13"')
    save('v2-families.svg','\n'.join(out+['</g></svg>']))

def markdown(rows,summary,missing):
    def fmt(a,t):return f"{a:+.2%}" if t=='A' else f"{a:+.4f}"
    report=['# EXP01 / EXP02 第二轮泛化验证','',
       f"本轮已写入 {len(rows)} / {len(rows)+len(missing)} 个用例，三方匹配 {sum(paired(r) for r in rows)} 个。仅对同一场、同一目标且原版、V1、V2 全部匹配的点计算收益。先汇总场内各点，再对同家族各场和各家族等权汇总。字节比取几何平均，PSNR 增量取算术平均。",'',
       'V1 是第一轮各留出折选出的配置。V2 以输入数据本身决定码流，压缩代码不读取文件名。原版与 V1 重新测量，旧记录保留在逐点表的 old_stock、old_v1 列。A 的百分数表示节省字节，B 的数值表示增加的 dB。相对 V1 的增益独立计算，不能由两个百分数直接相减。','',
       '| 测试集 | 路径 | 配对 / 计划 | V1 相对原版 | V2 相对原版 | V2 相对 V1 | 正收益家族 | 胜 / 平 / 负 | 最差点 | 搜索耗时比 |',
       '|---|---|---|---|---|---|---|---|---|---|']
    for r in summary:
        if r['level']!='all':continue
        batch=r['batch']; t=r['track']
        fam=[d for d in summary if d['batch']==batch and d['track']==t and d['level']=='family']
        num=sum(d['vs_v1']>1e-12 for d in fam)
        total=sum(5 for b,_ in cases() if b==batch)
        report.append(f"| {batches[batch]} | {t} | {r['matched']}/{total} | {fmt(r['vs_stock_v1'],t)} | {fmt(r['vs_stock_v2'],t)} | **{fmt(r['vs_v1'],t)}** | {num}/{len(fam)} | {r['win']}/{r['tie']}/{r['loss']} | {fmt(r['worst'],t)} | {r['wall_ratio']:.2f}× |")
    report+=['','## 分家族增量','','![各家族相对 V1 的增量](v2-families.svg)','',
       'A 的 BD-Rate 为负表示相同质量下码率降低。只对共同质量区间内至少四个配对点、实测码率随质量严格递增的场积分，按场和家族等权汇总比值。括号为可积分场数。','',
       '| 测试集 | 家族 | A 额外省字节 | A 实测质量差 | A BD-Rate | B 额外提升 | B 的 RMSE 降低 |',
       '|---|---|---|---|---|---|---|']
    for b in batches:
        for f in sorted({a['key'] for a in summary if a['batch']==b and a['level']=='family'})+['all']:
            pair={a['track']:a for a in summary if a['batch']==b and a['level']!='field' and a['key']==f}
            if not pair:continue
            a,c=pair.get('A'),pair.get('B')
            rates=f"{a['bd_pct']:+.2f}% ({a['bd_fields']})" if a and a['bd_fields'] else '—'
            qa=f"{a['vs_v1']:+.2%} | {a['psnr_difference']:+.4f} dB" if a else '— | —'
            qb=f"{c['vs_v1']:+.4f} dB | {c['rmse_reduction']:+.2%}" if c else '— | —'
            report.append(f"| {batches[b]} | {f if f!='all' else '**等权**'} | {qa} | {rates} | {qb} |")
    report+=['','## 收益是否依赖某一个家族','',
       '从已经测得的家族均值中依次去掉一个家族，再计算剩余家族的平均增量。范围越宽，整体收益越依赖具体样本。这个敏感度范围只描述本批数据。','',
       '| 测试集 | 路径 | 去掉一个家族后的范围 | 最差点 | 实测增量 |','|---|---|---|---|---|']
    for b in batches:
        for t in targets:
            fam=[a['vs_v1'] for a in summary if (a['level'],a['batch'],a['track'])==('family',b,t)]
            if len(fam)<2:continue
            def reduce(vals):return 1-st.geometric_mean(1-v for v in vals) if t=='A' else st.mean(vals)
            estimates=[reduce(fam[:i]+fam[i+1:]) for i in range(len(fam))]
            r=min((a for a in rows if (a['batch'],a['track'])==(b,t) and paired(a)),key=lambda v:v['gain'])
            report.append(f"| {batches[b]} | {t} | {fmt(min(estimates),t)} 至 {fmt(max(estimates),t)} | {r['field']} @ {r['target']} | {fmt(r['gain'],t)} |")
    report+=['','## 分目标增量','',
        '每档单独对已配对的场和家族等权汇总。A 的列标题为 dB，B 的列标题为每个数值的比特数。','']
    for t,points in targets.items():
        report+=['| '+t+' | '+' | '.join(f'{p:g}' for p in points)+' |','|---|'+'---|'*len(points)]
        for b in batches:
            vals=[]
            for p in points:
                sample=[r for r in rows if (r['track'],r['batch'],r['target'])==(t,b,p) and paired(r)]
                vals.append(fmt(summarise(sample)[-1]['vs_v1'],t) if sample else '—')
            report.append('| '+batches[b]+' | '+' | '.join(vals)+' |')
        report.append('')
    report+=['## 消融与回退','']
    for batch in batches:
        a=[r for r in rows if paired(r) and r['batch']==batch and r['track']=='A']
        b=[r for r in rows if paired(r) and r['batch']==batch and r['track']=='B']
        if not a or not b:continue
        g=[r for r in a if r.get('group_bytes')]
        mixed=sum(r['mixed'] for r in a)
        counts=Counter(r['method'] for r in b)
        gain=st.mean(r['aligned_gain'] for r in b)
        report.append(f"- {batches[batch]}中，A 有 {mixed}/{len(a)} 个点混用了不同探针的块，单独邻域量化匹配 {len(g)}/{len(a)} 个点。B 只调整量化边界时逐点平均增加 {gain:+.4f} dB。最终选用原分配加边界调整 {counts['aligned']} 次、再分配 {counts['refined']} 次、均匀分配加边界调整 {counts['uniform']} 次、原版或 V1 回退 {counts['stock']+counts['parent']} 次。")
    report+=['','## 独立验证与代价','',
       '内部使用原 12 个完整场。A 用各场三个连续子体积的 55、70、85 dB 点筛选 20 个配置，每折仅用另外三个家族的平均收益和最差家族收益等权选型，之后全场验证五档。B 固定四个对数步长偏移，不再拟合参数。两条路径均使用原版 SPERR 0.8.5 解码、默认 256³ 分块。','',
       '旧外测为 S3D、EXAFEL、Basilisk 切片，仅作回归。新外测用四家族冻结配置。CESM T 取第 11 至 14 层，QMCPACK 取原始文件第一个 69×69×288 子体，NWChem 是将一维序列前 8388608 个数按 64×256×512 排列的压力测试。新片段不代表完整数据集，尤其不能从 NWChem 推断自然三维场的收益。','',
       'A 在 2×2×2 邻域比较整数和相邻位宽边界，按显著性稀疏度计价。使用全场真实重建误差进行有界割线校准，最多 11 个编码探针和一次最终拼接解码。三个版本均遵守 12 次上限和 [目标, 目标 + 0.1] dB。逐场 BD-Rate 在 V1 和 V2 的公共质量区间积分。','',
       'B 对同一块平移末位平面的量化边界，偏移为 0、1/4、1/2、3/4 个倍频程。对初始分配及其邻域重算下凸包，再与均匀分配、原版和 V1 按实际 RMSE 比较。保留误差较小的合法码流，未增加填充或额外解码信息。回退利用原始输入和内部解码，属于编码器计算成本。','',
       '耗时比为各自搜索墙钟时间之比，包含编码和内部解码，不含文件读取。A 用 4 条线程，B 用 3 条线程，每条路径的对照与候选线程数一致。多场并行会产生资源竞争，时间只用来估计开销。A 的 V1 开销含外部质量校准。B 的 V2 包含原版校准和 V1 分配，V1 计原始分配和验证。单块可用长度唯一，V1 与 V2 都跳过无用的曲线扫描。','',
       '[逐点数据](v2-points.csv) · [逐场及家族汇总](v2-summary.csv) · [筛选排名](../results/v2/screen/ranking.json) · [冻结配置](../datasets/v2-defaults.json)']
    failed=[r for r in rows if not paired(r)]
    if failed:
        report+=['','## 未匹配点','']
        for r in failed:
            reason=', '.join(k for k in ('stock','v1','v2') if not r[k+'_ok'])
            report.append(f"- {r['field']} · {r['track']} · {r['target']} · {reason}")
    save('generalization.md','\n'.join(report))

def main():
    rows,missing=collect()
    summary=summarise(rows)
    table('v2-points.csv',rows)
    table('v2-summary.csv',summary)
    family_plot(summary)
    markdown(rows,summary,missing)
    for r in summary:
        if r['level']=='all':print(r['track'],r['batch'],r['matched'],r['vs_v1'],r['loss'])
    print('recorded',len(rows),'missing',len(missing),'unmatched',sum(not paired(r) for r in rows))
    if '--complete' in sys.argv:assert len(rows)==180 and not missing
if __name__=='__main__':main()
