from pathlib import Path
import json,statistics as st
def detail(rows,agg,rates,modes):
    dst=Path('reports')
    def write(name,sections):
        (dst/name).write_text('\n\n'.join(sections)+'\n',encoding='utf8')
    def grid(header,records):
        return '\n'.join(['| '+' | '.join(header)+' |','|'+'---|'*len(header)]+['| '+' | '.join(str(x) for x in row)+' |' for row in records])
    def pct(x):return f'{100*x:.2f}%'
    def pilot_results():
        cases=[r for r in rows if r['batch']=='pilot' and r['ok']]
        byname={(r['variant'],r['target']):r for r in cases}
        if not all((v,t) in byname for t,vs in [(70.,('anchor','A1','A2','A3','A4','A5')),(.75,('B1','B23','B4','B5'))] for v in vs):return ''
        def saved(name):return pct(1-byname[name,70.]['bytes_ratio'])
        def db(name):return f"{byname[name,.75]['delta_psnr']:+.3f}"
        return (f"### Hurricane U 完整场消融\n\n70 dB 的校准原版为 {byname['anchor',70.]['bytes']:,} 字节。"
            f"单独使用 A1、A2、A3、A4 分别节省 {saved('A1')}、{saved('A2')}、{saved('A3')}、{saved('A4')}，"
            f"A5 联合节省 {saved('A5')}。A1 单项收益较大，不能把联合收益全部归给率失真择整。\n\n"
            f"0.75 BPP 下，B1、B23、B5 的 PSNR 增量分别为 {db('B1')}、{db('B23')}、{db('B5')} dB。"
            f"B23 用 7 轮实解码估计曲线，B1 省去探测解码，B5 以 5 轮实解码结合复杂度权重。"
            f"单独改变解码器的 B4 为 {db('B4')} dB。各配置的探测次数和参数也有差异，不能由此分离每个参数的因果贡献。")
    def stage_profile():
        values={(r['variant'],r['target']):r for r in rows if r['batch']=='cpu-isolated' and 'enc_core_ms' in r}
        data=[]
        for target in (70.,.75):
            control=values.get(('Profile-t1',target))
            if not control:continue
            for name in ('Profile-t1','C3-t1','CPU-t1'):
                r=values.get((name,target))
                if not r:continue
                data.append([target,name,*[pct(r[k+'_core_share']) for k in ('condition','dwt','q_search','quant','speck_encode')],
                             pct(r['sort_share']),pct(r['refine_share']),f"{r['enc_MBps']/control['enc_MBps']:.3f}×"])
        if not data:return ''
        return ('### 哪个阶段占用时间最多\n\n前五项分别以核心编码时间为分母。排序和细化是整数编码的子阶段，按 SPECK 编码时间计算占比。末列只与开启相同插桩的空策略比较，正式加速比仍以未改动的原版为分母。\n\n'+
            grid(['目标','配置','预处理','变换','步长','量化','整数编码','排序 / SPECK','细化 / SPECK','编码相对 Profile'],data))
    def family_table():
        data=[]
        for batch in ('cross','external'):
            bykey={(r['variant'],r['metric']):r for r in agg if r['batch']==batch}
            for family in sorted({r['family'] for r in rows if r['batch']==batch}):
                row=[batch,family]
                for key in [('A','bytes_ratio'),('B','delta_psnr'),('Ccpu-t1','enc_speedup'),
                            ('Ccpu-t1','dec_speedup'),('Cgpu-t1','enc_speedup'),('Cgpu-t1','dec_speedup')]:
                    v=bykey.get(key,{}).get(family)
                    row.append('—' if v is None else pct(1-v) if key[0]=='A' else f'{v:+.4f}' if key[0]=='B' else f'{v:.3f}×')
                data.append(row)
        return grid(['组','家族','节省字节','PSNR Δ dB','CPU 编码','CPU 解码','CUDA 编码','CUDA 解码'],data)
    def mode_table():
        data=[]
        for batch,variant,mode in sorted(set((r['batch'],r['variant'],r['mode']) for r in modes),
                key=lambda x:(x[0],x[2],int(x[1].split('-t')[1]),x[1])):
            g=[r for r in modes if (r['batch'],r['variant'],r['mode'])==(batch,variant,mode)]
            v={r['metric']:r['estimate'] for r in g}
            data.append([batch,mode,variant,g[0]['matched'],f"{v['enc_MBps']:.1f} / {v['dec_MBps']:.1f}",
                         f"{v['enc_speedup']:.3f} / {v['dec_speedup']:.3f}",
                         f"{v['enc_vs_one']:.3f} / {v['dec_vs_one']:.3f}" if 'enc_vs_one' in v else '—'])
        links=[f'![{b} {op}](scaling-{b}-{op}.svg)' for b in ('cross','external') for op in ('enc','dec')
               if any(r['batch']==b and r['metric']==op+'_vs_one' for r in modes)]
        return '\n\n'.join(['### 按运行模式与线程数比较',
            '每格按编码 / 解码排列。多线程只测 70 dB、0.75 BPP，扩展倍数按相同点的单线程值计算。详细家族数据见[分模式统计](throughput-by-mode.csv)。',
            grid(['组','模式','方案','点数','吞吐率 MB/s','相对同线程原版','相对自身单线程'],data),*links])
    def exclusions():
        from unmatched import exceptions,read_json
        data=[]
        for row,_,base,folder,_ in exceptions():
            a=read_json(folder/'A.json') if (folder/'A.json').exists() else None
            current=base['probes'][-1]
            data.append([row['family'],row['field'],base['target'],len(base['probes']),f"{current['psnr']:.5f}",
                         current['bytes'],f"{a['probes'][-1]['psnr']:.5f}" if a else '待诊断'])
        if not data:return ''
        return '### 未匹配点\n\n原版达到校准次数上限后停止。诊断仅重放最后一次请求，独立跑候选校准，相关结果不进入配对收益。\n\n'+grid(
            ['家族','场','目标 dB','原版次数','原版末次 dB','原版字节','候选末次 dB'],data)
    def quality(path):
        mode=2 if path=='A' else 1
        selected=[r for r in rows if r['variant'].startswith(path) and r['mode']==mode]
        result=[]
        for r in selected:
            meta=[r['batch'],r['field'],r['variant'],r['target']]
            if not r['ok']:
                result.append(meta+['未匹配']+['—']*5)
                continue
            gain=pct(1-r['bytes_ratio']) if mode==2 else f"{r['delta_psnr']:+.3f} dB"
            result.append(meta+[r['bytes'],f"{r['psnr']:.4f}",f"{r['rmse']:.6g}",gain,
                f"{r['enc_s']:.4f}" if r.get('enc_s') else '仅解码',f"{r['dec_s']:.4f}"])
        return grid(['组','场','方案','目标','完整字节','实测 dB','RMSE','收益','编码 s','解码 s'],result)
    def overview(keys):
        lines=[]
        for a in agg:
            if a['metric'] not in keys or a['batch']=='pilot':continue
            val=a['estimate']
            if a['metric'].endswith('ratio'):val=pct(1-val)
            else:val=f'{val:.3f}'
            if a['variant'].startswith('stock'):continue
            lines.append([a['batch'],a['variant'],a['metric'],val,
                         f"{a['matched']}/{a['expected']}",f"{a['positive']}/{a['families']}",
                         pct(a['point_win_rate']),f"{a['worst_point_gain']:+.3f}" if a['metric']=='delta_psnr' else pct(a['worst_point_gain']),
                         pct(a['failure_rate']),
                         '通过' if a['passed'] else '待测完' if a['pending'] else '不完整' if a['failures'] else
                         '辅助指标' if a['metric']=='rmse_ratio' or ('-t' in a['variant'] and not a['variant'].endswith('-t1')) else '未达到'])
        return grid(['组','方案','指标','节省率、增量或倍数','已配对','正收益家族','逐点胜率','最差点收益','失败率','门槛'],lines)
    note='pilot 为 Hurricane U 开发试验，cross 为按家族留出的完整场，external 为冻结后测试的三个外部切片。先汇总场内各点，再对同家族各场和各家族等权汇总。比值用几何平均，dB 增量用算术平均。胜率以成功配对为分母，失败率包含基线失败，分母排除待测项。覆盖不足时仅汇总已配对结果。详见[逐点指标](measurements.csv)、[逐场统计](fields.csv)和[完整测试清单](coverage.csv)。'
    def calibration(mode):
        data=[]
        for batch in ('cross','external'):
            for variant in (['anchor','A'] if mode==2 else ['anchor']):
                cases=[r for r in rows if r['batch']==batch and r['mode']==mode and r['variant']==variant and r.get('calibration_wall_s')]
                if cases:
                    data.append([batch,variant,len(cases),sum(r['probes'] for r in cases),
                                 f"{sum(r['calibration_wall_s'] for r in cases):.2f}"])
        return '### 外层校准开销\n\n各调用墙钟时间求和，含编码、原版解码与误差测量。部分质量用例按场并发，且跨电源模式，累计秒数不代表整批用时。单列的诊断不计入。\n\n'+grid(['组','方案','用例','尝试次数','累计秒'],data)
    def budget():
        ans=[]
        for batch in ['cross','external']:
            for variant in ['anchor','B']:
                v=[r for r in rows if r['batch']==batch and r['variant']==variant and r['mode']==1 and r['ok']]
                if v:
                    ans.append([batch,variant,len(v),f"{min(r['utilization'] for r in v):.6%}",f"{max(r['utilization'] for r in v):.6%}",
                                f"{max(r['nrmse'] for r in v):.6g}",f"{max(r['max_error'] for r in v):.6g}"])
        return grid(['组','方案','点数','最低利用率','最高利用率','最大 NRMSE','最大绝对误差'],ans)
    write('EXP01.md',['# EXP01 · 固定实际 PSNR 的量化优化',note,exclusions(),
      '原版和候选对称校准至 [目标, 目标 + 0.1] dB。收益为 1 − 候选完整字节 / 原版完整字节。编码列计一次实际编码，外层校准总时间另存。用实测 PSNR 与对数码率在共同区间内线性插值计算 BD-Rate，至少四点且单调才给值。',
      'A4 比较就近整数、相邻整数及零，代价为加权平方误差与预计符号、有效位宽及邻域显著性开销之和。A5 还包含全场步长、子带权重及死区。各折采用各自训练排名第一的配置，不能把整组节省归给 A4。阶段门槛为 5%，挑战门槛为 10%。',
      overview(['bytes_ratio']),calibration(2),'![实测率失真曲线](rd.svg)',grid(['组','场','方案','BD-Rate'],[[r['batch'],f"[{r['field']}](rd-{r['batch']}-{r['field']}.svg)" if r['batch']!='pilot' else r['field'],r['variant'],f"{r['bd_rate_pct']:.3f}%" if r['bd_rate_pct'] is not None else '无有效积分区间'] for r in rates]),quality('A')])
    write('EXP02.md',['# EXP02 · 固定完整码流预算的误差优化',note,
      'B1 估计块复杂度，B23 使用真实解码失真和凸包斜率，B5 混合两类信息。B4 单独改变原有截断流的重建值。所有分配方案先扣头部，利用率在 99.9% 到 100% 之间。收益为候选 PSNR 减原版 PSNR。编码耗时含内部探测解码，曲线构造可能明显增加成本。贪心分配最后一段使用可解码前缀，不保证离散全局最优。',
      '每个预算为 ⌊N × BPP / 8⌋，包含全部头部。原版逐块将预算向上取整到字节，连续五次校准仍超限时，下一次校正额外扣除预算的十万分之一，至少 1 字节。历史超限结果单列在[复测记录](rate-retry.csv)。阶段门槛为 0.5 dB，挑战门槛为 1 dB。单块无法跨块重分配，前缀来源码率仍可能影响误差。',
      overview(['delta_psnr','rmse_ratio']),budget(),calibration(1),'![分配消融](allocation.svg)',quality('B')])
    timings=[]
    isolated=[]
    for r in rows:
        if 'enc_speedup' not in r:continue
        if r['batch']=='cpu-isolated':
            isolated.append([r['target'],r['variant'],f"{r['enc_speedup']:.3f}×",f"{r['dec_speedup']:.3f}×",
                             f"{r.get('enc_core_ms',0):.2f} / {r.get('dec_core_ms',0):.2f}" if 'enc_core_ms' in r else '无插桩',
                             f"{r['index_ms']:.3f}",f"{r['peak_process_bytes']/2**20:.1f}"])
        timings.append([r['batch'],r['field'],r['variant'],r['target'],
            *[f"{r[m+'_MBps']:.1f} ± {r[m+'_IQR']:.1f}" for m in ['enc','dec']],
            f"{r['enc_speedup']:.3f}×",f"{r['dec_speedup']:.3f}×",
            f"{r['gpu_forward_ms']:.2f} / {r['gpu_inverse_ms']:.2f}"])
    isol='## 独立进程消融 · Hurricane U\n\n每个配置独立启动，峰值包含 Python、原始场、参考解码和校验副本。C3 每层每组存一个字节的最大有效位，完整块的额外有效载荷为各层 ⌊N / 64ᵏ⌋ 之和。未对齐边缘直接扫描。索引构建计入 SPECK 耗时。'
    if isolated:
        isol+='\n\n'+grid(['目标','配置','编码','解码','编 / 解核心 ms','建索引 ms','进程峰值 MiB'],isolated)
        for i in [2,1]:
            isol+=f'\n\n![编码](cpu-{i}-enc.svg)\n![解码](cpu-{i}-dec.svg)'
    else:isol+='\n\n尚待测试。'
    write('EXP03.md',['# EXP03 · CPU 与 CUDA 混合编解码',note,
      '两次预热后取七次中位数，± 后的数值是四分位距。吞吐率为原始 MB / C API 秒，包含主机与设备间的数据传输。CUDA 事件只计设备变换。核心阶段使用累加线程时间，存在嵌套，不能直接相加。峰值为进程历史工作集上限，不能当作方案独占内存。Profile 是开启插桩的空策略。切换超能模式前的 230 条计时已归档。正式计时使用 Windows 高性能电源方案，记录每组开始、结束时的电源方案标识。初筛保持原排名，质量校准耗时跨功耗模式，仅作成本记录。[环境记录](../results/timing-environment.json)。',
      'CPU 单线程门槛为编码或解码达到 1.20×，挑战目标为 1.50×。Cgpu 使用一条主机线程和 CUDA，单列分析。核心编码取预处理、变换、步长搜索、量化和整数编码之和，解码取整数解码、反量化和逆变换之和。阶段占比见 measurements.csv 的 core_share 列。表中倍数对比同线程原版，[扩展性](scaling.csv)另列相对各自单线程的倍数及并行效率。CPU 对比使用相同分块和编译选项。',
      overview(['enc_speedup','dec_speedup']),isol,'![PSNR 编码](speed2-enc.svg)\n![PSNR 解码](speed2-dec.svg)\n![BPP 编码](speed1-enc.svg)\n![BPP 解码](speed1-dec.svg)' if any(r['batch']=='pilot' and 'enc_speedup' in r for r in rows) else '',
      stage_profile(),mode_table(),grid(['组','场','方案','目标','编码 MB/s','解码 MB/s','编码倍数','解码倍数','GPU 正 / 逆 ms'],timings)])
    design=Path('results/screen')
    sweep=[]
    if (design/'frozen.json').exists():
        for f,d in json.loads((design/'frozen.json').read_text()).items():
            from validate import select_configs
            choice=select_configs(f)
            sweep.append([f,*[choice[k]['id'] for k in ['A','B','Ccpu','Cgpu']]])
    failures=[(r['field'],r['variant'],r['target'],r['reason']) for r in rows if not r['ok']]
    write('ablation.md',['# 独立消融与验证进度',note,family_table(),exclusions(),
      '筛选阶段对 12 个场沿 Y、Z 各等距取 12 个位置，保留 X 轴。分块不变。每条路径有 100 个候选，A 在 70 dB、B 在 0.75 bpp、C 在两种模式下筛选。缩小后的场仅用于排序；完整场才计入交叉验证。各折从相同候选集合中独立排名，验证场未参与本折选型。CPU 与 GPU 各自另取最高排名配置。',
      grid(['留出家族','A','B','CPU','CUDA'],sweep),pilot_results(),'![量化消融](ablation.svg)\n![分配消融](allocation.svg)',
      '逐一比较见 [EXP01](EXP01.md)、[EXP02](EXP02.md) 和 [EXP03](EXP03.md)。筛选配置、原理与复杂度见 [300 个候选](candidates.csv)。A4 与 A5 在 Hurricane U 上的增益仅代表单场消融。B4 改变解码器，单独列示。C3 建索引的成本与完整吞吐率均纳入比较。',
      '[四阶段初筛](screen.md)列出各阶段的候选数、匹配情况和最优配置。Hybrid 只组合 EXP03 内的 CPU 与 GPU 优化。跨方向组合仅在独立验证和异常诊断完成后测量。',
      '[联合消融结果](joint.md)' if (dst/'joint.md').exists() else '联合消融待独立验证完成后运行。',
      '## 失败和未匹配',grid(['场','配置','目标','原因'],failures) if failures else '当前已记录的验证用例中未出现失败。未运行项见汇总覆盖数。'])
