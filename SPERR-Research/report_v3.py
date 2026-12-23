"""Check recorded per-case evidence, then export reproducible comparisons."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import statistics as st

ROOT=Path('results/v3')
REPORT=Path('reports')
GROUPS={('adaptive','slabs'):54,('adaptive','full'):4,('focused','disjoint'):54,
        ('pruned','slabs'):54,('pruned','disjoint'):54,('pruned','full'):4,
        ('probes','slabs'):54,('probes','full'):4,('planes','tiles'):20,
        ('gpu','tiles'):20,('gpu','full'):8}
def read(p):return json.loads(p.read_bytes())

def verify_files(lock,portable):
    for name,expected in lock['hashes'].items():
        if portable and name.startswith('build/'):continue
        raw=Path(name).read_bytes()
        options=[raw]
        if portable:
            lf=raw.replace(b'\r\n',b'\n')
            options.extend((lf,lf.replace(b'\n',b'\r\n')))
        assert any(hashlib.sha256(buf).hexdigest()==expected for buf in options),name

def export(name,rows):
    if not rows:return
    with (REPORT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)

def check_stream(h):
    assert len(bytes.fromhex(h))==32

def collect(portable,complete):
    quality,rate,device=[],[],[]
    plan=read(Path('results/v2/freeze-A.json'))['cases']
    for (task,scope),count in GROUPS.items():
        folder=ROOT/task
        lock=folder/('design.json' if task in ('focused','pruned') and scope!='full' else scope+'.json')
        if not lock.exists() and not complete:continue
        design=read(lock)
        verify_files(design,portable)
        gpu=task in ('planes','gpu')
        expected={}
        families=set()
        for b,r in plan:
            family=r['family']
            if scope=='full' and b!='cross':continue
            if (gpu or scope=='full') and family in families:continue
            families.add(family)
            for t in ([1,2] if gpu else design['targets']):
                directory=folder/scope/family
                if not gpu:directory/=r['field']
                expected[directory/(str(t)+'.json')]=(b,r,t)
        assert len(expected)==count
        found=set((folder/scope).rglob('*.json'))
        assert found<=expected.keys(),found-expected.keys()
        if complete:assert found==expected.keys(),expected.keys()-found
        for path in sorted(found):
            b,r,t=expected[path]
            v=read(path)
            assert (v['batch'],v['row'],v['scope'],v['threads'])==(b,r,scope,design['threads'])
            dims=list(map(int,(r['z'],r['y'],r['x'])))
            shape=v['shape']
            if scope=='full':assert dims==shape
            if scope=='slabs':assert shape==[min(24,dims[0]),min(96,dims[1]),dims[2]]
            if scope=='disjoint':
                assert shape[0]<=(dims[0]-min(24,dims[0]))//2 or shape[1]<=(dims[1]-min(96,dims[1]))//2
            if scope=='tiles':assert shape==[min(a,n) for a,n in zip(dims,(80,192,192))]
            row=dict(task=task,scope=scope,batch=b,family=r['family'],field=r['field'],target=v['target'],
                     threads=v['threads'],shape_zyx='x'.join(map(str,shape)))
            cap=math.floor(math.prod(shape)*v['target']/8)
            if gpu:
                assert v['mode']==t and v['target']==(.75 if t==1 else 70)
                if t==1:assert .999*cap<=v['bytes']<=cap
                else:assert 70<=v['psnr']<=70.1
                for k in ('payload_sha256','reconstruction_sha256'):check_stream(v[k])
                if task=='gpu':
                    if scope=='tiles':
                        base=read(ROOT/'planes'/scope/r['family']/path.name)
                        for k in ('request','bytes','psnr','payload_sha256','reconstruction_sha256'):
                            assert v[k]==base[k],(path,k)
                    else:
                        key='B' if t==1 else 'A'
                        base=read(Path('results/v2/cross')/r['family']/r['field']/key/(str(v['target'])+'.json'))['stock']
                        assert v['request']==base['probes'][-1]['request']
                        assert v['bytes']==base['bytes'] and v['psnr']==base['psnr']
                    assert set(v['samples'])=={'stock','cpu','planes','resident'}
                row.update(mode=t,bytes=v['bytes'],psnr=v['psnr'],power=v['power'],gpu=design['gpu'])
                med=v['median']
                for k,ss in v['samples'].items():
                    assert len(ss)==design['reps'] and st.median(s['encode'] for s in ss)==med[k]>0
                    row[k+'_s']=med[k]
                    row[k+'_GBs']=v['raw']/med[k]/1e9
                    row[k+'_vs_stock']=med['stock']/med[k]
                    row[k+'_vs_cpu']=med['cpu']/med[k]
                    if 'device' in ss[0]:row[k+'_device_ms']=1000*st.median(s['device'] for s in ss)
                    if k in ('planes','resident','hybrid'):
                        for s in ss:assert s['calls']['morton'] and s['calls']['quant']
                        row[k+'_refinements']=sum(s['calls']['refine'] for s in ss)
                        for stage in ('max','quant','morton','refine'):
                            row[k+'_'+stage+'_ms']=1000*st.median(s['kernels'][stage] for s in ss)
                device.append(row)
                continue
            assert v['target']==t
            cfg=design['params'][r['family'] if b=='cross' else 'final']
            a=v['methods']
            if task=='probes':
                assert cfg==v['config']
                base,cached,polish=[a[k] for k in ('v2','cached','polish')]
                assert base['probes']==cached['probes'] and base.get('sha')==cached.get('sha')
                for k,z in a.items():
                    assert 1<=len(z['probes'])<=11
                    if z['ok']:
                        assert t<=z['psnr']<=t+.1
                        check_stream(z['sha'])
                        row[k+'_psnr']=z['psnr']
                        row[k+'_bytes']=z['bytes']
                    row[k+'_s']=z['wall']
                    row[k+'_calls']=len(z['probes'])
                row['paired']=all(z['ok'] for z in a.values())
                if row['paired']:
                    assert polish['bytes']<=base['bytes']
                    if scope=='full':
                        recorded=read(Path('results/v2/cross')/r['family']/r['field']/'A'/(str(t)+'.json'))
                        assert recorded['stream_sha256']==cached['sha']
                    row.update(cached_speed=base['wall']/cached['wall'],polish_speed=base['wall']/polish['wall'],
                               hits=cached['hits'],saved=base['bytes']-polish['bytes'])
                quality.append(row)
                continue
            assert cfg['parent']==v['config']
            row.update(blocks=len(a['grid']['allocated']),cap=cap)
            if task=='pruned':
                ref='focused' if scope=='disjoint' else 'adaptive'
                control=read(ROOT/ref/path.relative_to(folder))['methods']['grid']
                for k in ('sha','allocated','bytes','psnr','rmse'):
                    assert control[k]==a['grid'][k]==a['pruned'][k],(path,k)
                row['block_decodes']=a['pruned']['block_decodes']
                assert 0<=row['block_decodes']<=row['blocks']*10
                if row['blocks']==1:assert row['block_decodes']==0
            for k,z in a.items():
                check_stream(z['sha'])
                assert .999*cap<=z['bytes']<=cap and math.isfinite(z['psnr'])
                if k!='grid':assert z['header']+sum(z['allocated'])==z['bytes']
                assert len(z['allocated'])==row['blocks']
                if row['blocks']==1 and k in ('direct','focused'):
                    assert z['internal_decodes']==0 and z['sha']==a['grid']['sha']
                assert math.isclose(z['psnr'],-20*math.log10(z['nrmse']))
                row.update({k+'_s':z['wall'],k+'_calls':z.get('internal_decodes'),k+'_psnr':z['psnr']})
            if task=='adaptive':assert a['align']['rmse']<=a['direct']['rmse']
            rate.append(row)
    return quality,rate,device

def report(quality,rate,device):
    gm=st.geometric_mean
    page=['# SPERR 自适应采样、校准复用与 GPU 编码','',
          f'已核对 {len(quality)+len(rate)+len(device)} / {sum(GROUPS.values())} 个对照用例。基础泛化结果和本轮的速度实验分别见[原版、V1、V2 三方比较](generalization.md)与下表。这里的速度比大于 1 表示候选更快。','',
          '## EXP02 自适应率失真采样','',
          '每个点重新编码并用原版解码器测量。grid 取 V1 的十个等距样点，direct 在当前预算分配附近二分并根据分配变化提前停止，align 额外比较四种量化相位。focused 先测预算两侧，再细分局部斜率。单块只有一个可用长度，直接截取有效前缀。完整字节数含头部，所有方法须达到 99.9% 至 100% 的预算利用率。','',
          '| 数据 | 块数 | 候选 / 对照 | 配对数 | 内部解码均次 | 搜索速度比 | PSNR 均差 | 最差点 | 降质点 |',
          '|---|---|---|---|---|---|---|---|---|']
    groups=[('slabs','中心片段'),('disjoint','不重叠片段'),('full','完整场')]
    for scope,label in groups:
        variants=[('direct','grid')]+([('focused','grid')] if scope=='disjoint' else [('align','v2')])
        for multi in (False,True):
            rows=[z for z in rate if z['task']!='pruned' and z['scope']==scope and (z['blocks']>1)==multi]
            if not rows:continue
            for k,c in variants:
                delta=[z[k+'_psnr']-z[c+'_psnr'] for z in rows]
                speed=gm(z[c+'_s']/z[k+'_s'] for z in rows)
                calls=st.mean(z[k+'_calls'] for z in rows)
                page.append(f"| {label} | {'多块' if multi else '单块'} | {k} / {c} | {len(rows)} | {calls:.2f} | {speed:.3f}× | {st.mean(delta):+.4f} dB | {min(delta):+.4f} dB | {sum(d< -1e-10 for d in delta)} |")
    page+=['','单块 direct 和 grid 逐字节相同。多块减少采样可能错过局部收益，align 也省略 V2 的完整再分配与回退，无法保证每个点保持 V2 质量。两批片段来自同一批场，空间位置不同。第二批检验中心片段暴露出的提前停止问题，两个策略在同一批不重叠片段上重测。','',
           '### 按块跳过不可能改变分配的样点','',
           'pruned 沿用 grid 的十个长度。已采样凸包覆盖预算后，取最后买入的区间单位字节收益 λ。只向右追加长度时，新凸包在原有区间上只能抬高或保持边际收益。如果下一长度 r 即使误差为零，其 λr 仍严格大于本块已有的最小 SSE + λ × 长度，则该块后续长度不再参与分配。保留接近相等的情形。逐块使用原版解码器，并行度不超过对照线程数。','',
           '下面按实际解码的块数计数，前表的内部解码次数按整场计数。每点重跑 grid，检查分配数组、码流 SHA-256、PSNR 与 RMSE，同时核对早先保存的对照记录。','',
           '| 数据 | 块数 | 同码流点数 | 实际 / 原定块解码 | 搜索速度比 | 最慢点速度比 |',
           '|---|---|---|---|---|---|']
    for scope,label in groups:
        for multi in (False,True):
            rows=[z for z in rate if z['task']=='pruned' and z['scope']==scope and (z['blocks']>1)==multi]
            if not rows:continue
            ratios=[r['grid_s']/r['pruned_s'] for r in rows]
            page.append(f"| {label} | {'多块' if multi else '单块'} | {len(rows)} | {sum(z['block_decodes'] for z in rows)} / {10*sum(z['blocks'] for z in rows)} | {gm(ratios):.3f}× | {min(ratios):.3f}× |")
    page+=['','pruned 的速度同时受跳过的样点、逐块并行和减少整场临时内存读写影响，不能把全部加速归因于跳过样点。完整场仅取每家族第一个场的 0.75 BPP。恒定块可能使初始源前缀不足，命令行遇到这种情况会增大源编码预算，再按相同的最终预算验证。','',
           '## EXP01 校准探针复用','',
           'cached 复用相同输入块的小波系数和条件头，跳过随后会被全局步长覆盖的局部估计。每次压缩结束释放缓存，额外常驻系数最多每个元素 8 字节。polish 在多块上尝试更精细的帕累托搜索，在单块上用剩余次数尝试邻域惩罚。最多 11 次编码和一次最终拼接解码。','',
           '| 数据 | 成功 / 总数 | 缓存与 V2 同码流 | 缓存速度比 | polish 速度比 | polish 减小点数 | 合计省字节 |',
           '|---|---|---|---|---|---|---|']
    for scope,label in groups:
        raw=[r for r in quality if r['scope']==scope]
        rows=[r for r in raw if r['paired']]
        if rows:
            page.append(f"| {label} | {len(rows)}/{len(raw)} | {len(rows)} | {gm(r['cached_speed'] for r in rows):.3f}× | {gm(r['polish_speed'] for r in rows):.3f}× | {sum(r['saved']>0 for r in rows)} | {sum(r['saved'] for r in rows)} |")
    for r in quality:
        if not r['paired']:page+=['',f"未匹配的用例为 {r['field']} 的 {r['scope']}，目标 {r['target']:g} dB。未纳入速度或节省统计。"]
    page+=['','## GPU 量化和 SPECK','']
    for gpu in sorted({r['gpu'] for r in device}):
        page.extend([f"测试设备与驱动为 {gpu}。",''])
    page+=[
           '受 cuSZp 的 GPU 融合思路启发。planes 在 GPU 计算系数极值、量化、符号位压缩、Morton 显著性表及稠密细化位。resident 将小波系数留在显存供量化和 SPECK 使用。固定预算模式还省去小波结果回传。PSNR 模式仍把变换结果传回主机供原版步长估计。CPU 负责有序集合遍历、稀疏细化和最终组流。两条路径均要求完整码流与原版逐字节相同，并核对原版解码。','',
           '| 范围 | 目标 | 点数 | 原版 GB/s | CPU 优化 GB/s | planes GB/s | resident GB/s | resident / 原版 | resident / CPU 优化 | 最差相对原版 |',
           '|---|---|---|---|---|---|---|---|---|---|']
    for scope,label in [('tiles','子体积'),('full','完整场')]:
        for mode,target in [(1,'0.75 BPP'),(2,'70 dB')]:
            rows=[r for r in device if (r['task'],r['scope'],r['mode'])==('gpu',scope,mode)]
            if rows:
                speeds=' | '.join(f"{gm(r[k+'_GBs'] for r in rows):.3f}" for k in ('stock','cpu','planes','resident'))
                page.append(f"| {label} | {target} | {len(rows)} | {speeds} | {gm(r['resident_vs_stock'] for r in rows):.3f}× | {gm(r['resident_vs_cpu'] for r in rows):.3f}× | {min(r['resident_vs_stock'] for r in rows):.3f}× |")
    page+=['','GPU 正式测速用独立进程，原版、CPU 优化版和两种 GPU 版本轮换顺序。同一用例共享原版校准请求。每版预热一次，子体积单线程重复 5 次，完整场 4 线程重复 3 次。表中为每点编码中位数对应吞吐率的几何平均，GB 按十亿字节。计时含主机计算、传输和 GPU 工作，不含文件读写、目标校准和验证解码。逐点表的 device_ms 是 CUDA 事件累计内核时间，多线程下会重叠，不能视为端到端时间。task 为 planes 的并发预实验单列保留，不计入此表。','',
           '### 各家族 resident 相对原版编码速度','',
           '| 家族 | 子体积 0.75 BPP | 子体积 70 dB | 完整场 0.75 BPP | 完整场 70 dB |',
           '|---|---|---|---|---|']
    scores={(r['family'],r['scope'],r['mode']):r['resident_vs_stock'] for r in device if r['task']=='gpu'}
    for family in sorted({key[0] for key in scores}):
        cells=[]
        for scope in ('tiles','full'):
            for mode in (1,2):
                speed=scores.get((family,scope,mode))
                cells.append('—' if speed is None else f'{speed:.3f}×')
        page.append('| '+family+' | '+' | '.join(cells)+' |')
    page+=['','整场和子体积的线程数、分块和输入规模均有区别。小切片和薄层场可能减速，不能把完整场的速度比直接套用到外部场。GPU 结果只覆盖编码，解码仍使用原版。电源方案 GUID 存于逐点表，不能据此推断厂商独立功率限制。','',
           '## 数据与计算口径','',
           '内部及外部的 18 个输入各取中心 24×96×X 片段，较小轴按实际长度截取，另取不相交片段复测采样。每片段测 0.25、0.75、2 BPP 或 55、70、85 dB。GPU 每家族取清单首场的中心子体积，最大 80×192×192。完整场复核选内部每家族的首场，固定 0.75 BPP 或 70 dB。切片只代表所测区域。','',
           '采样和探针测试按用例交错执行，中心与不重叠片段用 2 线程，完整场用 4 线程。搜索墙钟时间包括内部解码、末次重建和误差测量。多项实验并发，单次耗时只作开销估计。这里的增量逐点取算术平均，速度比逐点取几何平均，与主实验按家族等权的泛化指标分开。','',
           '[EXP02 逐点记录](adaptive-points.csv) · [EXP01 逐点记录](probe-points.csv) · [GPU 逐点记录](gpu-points.csv) · [原始测量与配置](../results/v3)']
    return '\n'.join(page)+'\n'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--portable',action='store_true')
    p.add_argument('--complete',action='store_true')
    args=p.parse_args()
    if not __debug__:raise ValueError('run without -O')
    quality,rate,device=collect(args.portable,args.complete)
    export('probe-points.csv',quality)
    export('adaptive-points.csv',rate)
    export('gpu-points.csv',device)
    (REPORT/'optimization.md').write_text(report(quality,rate,device),encoding='utf8')
    print('Verified',len(quality),len(rate),len(device))

if __name__=='__main__':main()
