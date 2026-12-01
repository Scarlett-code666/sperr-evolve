# SPERR 第二轮演化实验

沿用上一轮已校验 SHA-256 的四个 SDRBench 原始场。开发和留出集各从每个场抽取一个 `176 × 128 × 72` 的三维裁片，两个裁片在 x 轴上互不重叠。完整场保持原始尺寸和精度。数据来源、类型及完整字段哈希见[上一轮数据清单](../pwe_search/branches/datasets.json)。

本轮测了 100 个候选，每个候选对应 Git 提交，提交保存配置 JSON 和逐用例 CSV。每条搜索线先覆盖多种策略，再根据开发集结果缩小搜索范围。候选数含实际分块可能相同的不同目标块尺寸，不含基线与复核对照。选择优胜配置后冻结 JSON，再运行留出和完整场对照。每次压缩均使用提交 `9a16ab0ea3af8f4d534634a51d51d65acb9fcb37` 的原版 SPERR 解码器复核。

| 模式 | 开发与留出目标 | 完整场目标 | 评估指标 |
|---|---|---|---|
| PWE | 值域相对误差 0.01、0.001、0.0001 | 0.001 | 每点绝对误差达标后的完整码流字节数 |
| PSNR | 55、70、85 dB | 70 dB | 解码后的全场 PSNR 达标后的完整码流字节数 |
| BPP | 名义码率 0.25、0.75、2 BPP | 0.75 BPP | 完整码流不超过同一用例的基线字节数时的 PSNR |

所有码流大小均计入容器和分块头。BPP 试验用基线的完整输出来固定实际字节预算，并根据码流大小校准候选的输入码率。每例最多八次编码试探，探测次数与编码耗时记录在 CSV。PSNR 用原场值域和重建均方根误差计算。跨用例的 PSNR 变化取 dB 差值的算术平均，码流节省用完整字节数之和计算。计时为本机单线程 C API 调用时长，完整场每个配置记录一次，供判断代价量级。

## 搜索内容

- [分块策略](https://github.com/Scarlett-code666/sperr-evolve/tree/evolve/chunk-geometry/evaluations/evolve_next/geometry) 测了 22 个设置。先比较立方、长方体和按轴向梯度选择形状，再以开发集领先的狭长块为中心测试邻近尺寸。
- [系数量化](https://github.com/Scarlett-code666/sperr-evolve/tree/evolve/conditioning/evaluations/evolve_next/quant) 测了 20 个设置，覆盖固定裁剪、偏向零的舍入、多轴高频区裁剪和按块稀疏度调整阈值。胜出的第六种策略用 256 左右的等距系数样本估计 `|c| < q` 的比例 `s`，把裁剪阈值设为 `[0.5 + (a - 0.5)s]q`。
- [组合](https://github.com/Scarlett-code666/sperr-evolve/tree/evolve/combined/evaluations/evolve_next/combined) 测了 22 个分块与量化组合。冻结最佳配置后，还验证了同形状去掉量化修改和在 64³ 块上单独采用量化修改的对照。
- [PSNR 和 BPP](https://github.com/Scarlett-code666/sperr-evolve/tree/evolve/psnr-bpp/evaluations/evolve_next/modes) 分别测了 19 和 17 个设置。PSNR 搜索块大小、量化步长倍数，以及从块局部值域过渡到全场值域的幅度。BPP 搜索块大小，并试验用邻点差分或块值域重新分配各块的比特预算。

## 结果

100 个候选在各自的 12 个开发用例上全部通过对应约束。冻结的五个优胜配置在留出集与四个完整场上也全部通过。包含新代码的系数量化与 PSNR/BPP 构建各通过 74 项单元测试。

| 方向 | 选中设置 | 对照 | 留出集 | 完整场 |
|---|---|---|---|---|
| PWE 分块 | 128 × 96 × 32 | 64³ | 码流增大 0.12% | 节省 45.89% |
| PWE 系数量化 | 32³，按块裁剪，a = 0.71 | 32³，固定 0.605q | 节省 0.30% | 节省 1.20% |
| PWE 组合 | 128 × 96 × 32，按块裁剪，a = 0.75 | 64³，原量化 | 节省 3.54% | 节省 51.04% |
| PSNR | 128 × 96 × 32，全场值域 | 32³，每块的局部值域 | 达标码流节省 73.64% | 达标码流节省 91.22% |
| BPP | 128³，均匀比特分配 | 32³，均匀比特分配 | 平均 PSNR 提高 11.43 dB | 平均 PSNR 提高 14.39 dB |

### PWE 组合消融

| 设置 | 四个完整场合计字节 | 相对 64³ 基线节省 |
|---|---:|---:|
| 64³，原量化 | 9,277,228 | — |
| 64³，按块裁剪 a = 0.75 | 8,570,416 | 7.62% |
| 128 × 96 × 32，原量化 | 5,019,866 | 45.89% |
| 128 × 96 × 32，按块裁剪 a = 0.75 | 4,541,762 | 51.04% |

组合相对相同形状的纯分块方案再省 9.52%。组合后的分场大小依次为 Miranda 934,098 B、NYX 74,171 B、SCALE-LETKF 2,503,694 B、Hurricane 1,029,799 B。SCALE-LETKF 贡献了大部分总节省，NYX 相对 64³ 基线增大 0.26%。组合的本机单次合计编码时间为 10.79 s，同次验证的 64³ 基线为 9.15 s。

### PSNR 和 BPP

PSNR 的完整场目标是 70 dB。基线四场合计 81,341,196 B，平均达到 92.21 dB。相同新形状采用原局部值域时合计 28,591,307 B。加上全场值域后降至 7,140,354 B，平均达到 83.28 dB，最低为 77.30 dB。码流降幅包含压缩质量更接近目标所带来的节省。

BPP 的四个完整场合计字节数为 31,999,349 B，基线为 31,999,376 B。四个场各自都处于基线字节预算内，PSNR 增量从 2.89 到 28.47 dB。

## 复现

按[上一轮说明](../pwe_search/branches/README.md#reproduction)构建原版解码器并准备数据。切到对应分支，以 Release 构建待测 SPERR。在该分支根目录执行：

```sh
python3 evaluations/evolve_next/bench.py path/to/candidate/libSPERR.dylib \
  path/to/stock/libSPERR.dylib path/to/sperr-data full \
  evaluations/evolve_next/combined/pwe/validation-selected.json /tmp/sperr-combined
```

配置目录分别为 `geometry`、`quant`、`combined` 和 `modes`。用同目录下 `validation-reference.json` 复跑基线。对于 BPP，先测同一划分的基线，再给候选命令追加 `--budget path/to/bpp-reference.csv`。将 `full` 换成 `dev` 或 `holdout` 可复跑裁片。历史候选 JSON 是单个对象，命令读取候选对象数组。
