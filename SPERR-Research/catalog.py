"""Describe, count and audit each predeclared hypothesis using the recorded screen."""
from report import *
from search import grid
def catalog():
    root=Path('results/screen')
    rank=read(root/'ranking.json')['final']
    logs=[read(f) for f in root.glob('*/*.json')]
    names={1:'全场误差步长',2:'稀疏度死区',4:'子带层级',8:'率失真择整',16:'Z 列批处理',
           32:'舍入转换',64:'分层最大值',128:'细化位打包',256:'块缓冲复用',512:'CUDA 变换',1024:'残差逆变换'}
    rows=[]
    for k,c in grid().items():
        idx=int(k[1:])
        group=k[0]
        if group=='B':
            mech={'model':'方差、Haar 差分与活跃比例预测失真','measured':'实解码凸包斜率','blend':'凸包加复杂度先验'}[c['kind']]
            complexity='O(N + K M log M)' if c['kind']=='model' else 'O(K N + K M log M)'
            hypothesis='同预算优先保留边际收益大的码流前缀'
        else:
            mech=' + '.join(text for bit,text in names.items() if bit&c['mask'])
            complexity='O(N) 附加遍历，固定小波层数' if group=='A' else 'O(N) 上界的附加索引或处理，SPECK 遍历另计'
            hypothesis='以失真预算压低显著系数的编码成本' if group=='A' else '减少重复访问或并行执行等价计算'
        tests=[v for d in logs for name,v in d.items() if name.startswith(k+'-')]
        rows.append(dict(id=k,stage=1+int(idx>20)+int(idx>60)+int(idx>85),mechanism=mech,
                         hypothesis=hypothesis,complexity=complexity,config=json.dumps(c),
                         ok=sum(r['ok'] for r in tests),tested=len(tests),
                         rank=next(i+1 for i,r in enumerate(rank[group]) if r['id']==k)))
    table('candidates.csv',rows)
    study=[]
    for track in 'ABC':
        for stage in range(1,5):
            subset=[r for r in rows if r['id'][0]==track and r['stage']==stage]
            best=min(subset,key=lambda r:r['rank'])
            score=rank[track][best['rank']-1]['score']
            value=(f'{-math.expm1(-score):.2%}' if track=='A' else
                   f'{score:+.4f} dB' if track=='B' else f'{math.exp(score):.3f}×')
            study.append(f"| {track} | {stage} | {len(subset)} | {sum(r['ok'] for r in subset)} / {sum(r['tested'] for r in subset)} | {best['id']} | {best['mechanism']} | {value} |")
    save('screen.md','\n'.join(['# 四阶段初筛','',
         '每条路径预先生成 100 个参数和机制组合。四阶段依次探索机制、细化参数、组合与消融、降低开销。表内各阶段独立取最优，使用四个开发家族选出的最终排名，仅用于说明筛选过程。各留出折的训练排名见[原始记录](../results/screen/ranking.json)。','',
         '每个候选测 12 个缩采样场，C 另测第二种模式。A 的收益为同质量字节节省率，B 为同预算 PSNR 增量，C 为编码和解码速度比的几何均值。失败的候选按原筛选规则计入惩罚。初筛早于电源切换，正式测速使用冻结配置。','',
         '| 路径 | 阶段 | 配置数 | 成功 / 尝试 | 最高排名配置 | 机制 | 初筛收益 |','|---|---|---|---|---|---|---|',*study,'',
         '每场保留全 X 轴并在 Y、Z 各选 12 个位置，保持默认目标分块。小场的分块数和邻接关系会改变，尤其是单块无法检验跨块分配。正式结论以完整场验证为准。','',
         '候选明细见 [candidates.csv](candidates.csv)。复杂度中 N 表示样本数，M 表示分块数，K 表示曲线采样点数。']))
if __name__=='__main__':catalog()
