# SPERR 逐点误差模式的 CPU 优化实验

基线为 NCAR/SPERR 的提交 `9a16ab0ea3af8f4d534634a51d51d65acb9fcb37`。目标是在相同逐点绝对误差上限下缩小完整码流。实验借用 AlphaEvolve 的候选生成、执行评测和根据反馈修改代码的流程。Codex 提出规则，本地 C API 评估并筛选。运行压缩器只需 C++ 库。

## 修改与筛选

1. 原版用固定步长 `q = 1.5t`，解码器通过 `q / 1.5` 得到超差点的修正尺度。实验分开处理用户的误差上限与码流隐含的修正尺度，继续使用原有解码器。修正码 1 表示幅度为修正尺度的 1.1 倍，候选优先在留有误差余量时使用这个码。
2. 开发数据是 wmag、二维 vorticity 和 Lena，每个文件抽取 4 个区域，测试 3 档容差。第一轮搜索 5 个固定步长倍数。第二轮取 128 个等距小波系数样本，比较系数幅值低于内部容差的比例。尝试 20%、40%、60% 三种阈值和两种低稀疏度分支步长。开发集按各用例的压缩字节数之和排序。固定策略最佳为 1.8 倍，自适应策略最佳为 `a20`，比例达到 20% 时取 1.95 倍，否则取 1.65 倍。全部候选都经过原版解码器逐点检查。
3. 选定规则后，在完整 AEROD 场用非二进制幂容差检查时，原版和初版候选都出现 float32 输出舍入越界。最终版先为 float32 的输出舍入预留误差预算，然后用相同的规则选步长。三个阈值和两个分支倍数沿用开发集筛选结果。随后重跑全部候选和最终评测。AEROD 和 density 都没有参与规则选择，AEROD 参与过这项正确性修正。另用未参与修改的奇数尺寸、常数数据和三维 vorticity 检查最终版。

## 结果

Apple arm64，Apple Clang 17，Release，单线程。完整 2D 切片使用带 10 字节头的 C API 码流，3D 使用 32³ 分块和完整容器。每个压缩文件都由独立构建的原版库解码为输入精度。默认每个用例的绝对容差为数据值域乘以 0.01、0.001、0.0001 后向下取整到二进制幂。常数数据直接使用相应的绝对容差。原始 CSV 列出实际传入的 tolerance。

| 数据 | 配置数 | 原版总字节 | 优化总字节 | 节省 |
|---|---:|---:|---:|---:|
| 开发集裁片 | 36 | 2,541,404 | 2,521,903 | 0.77% |
| AEROD、density 裁片 | 24 | 270,702 | 254,404 | 6.02% |
| 完整 3D density，128 × 128 × 256，float64 | 3 | 752,156 | 722,025 | 4.01% |
| 完整 2D AEROD，3600 × 1800，float32 | 3 | 2,386,463 | 2,296,692 | 3.76% |

完整场合计节省 3.82%。在相同修正编码与舍入处理下，固定 1.8 倍使用 3,037,082 字节，自适应使用 3,018,717 字节，再少 0.60%。这个对照说明大部分收益来自调整步长。完整场每个配置交替顺序计时 5 次，汇总各配置耗时中位数，编码时间增加 5.35%，原版解码器读取新流的时间增加 3.26%。6 个完整场配置的 RMSE 比值中位数为 1.186。相同逐点上限下的平均重建误差有所增加。计时包含 C API 内存分配，不包含磁盘 I/O。

非二进制幂容差使用 `--exact-range` 直接传入值域与相对比例的乘积。完整场的 6 个配置，最终版均通过逐点比较。AEROD 最紧容差为 5.7155454e-5，原版最大误差为 5.7160854e-5，最终版为 5.7131052e-5。此组评估器会因原版越界返回非零，仍会写出双方的全部结果。结论限于所测数据、容差及本机单线程 CPU。

## 复现

从本实验仓库根目录运行下列命令。需要 CMake、C++ 编译器及安装 NumPy 的 Python。下例为 macOS；Linux 的动态库后缀为 .so。

```sh
git worktree add --detach build-upstream-src 9a16ab0ea3af8f4d534634a51d51d65acb9fcb37
cmake -S build-upstream-src -B build-upstream -DBUILD_UNIT_TESTS=OFF -DBUILD_CLI_UTILITIES=OFF
cmake --build build-upstream -j
cmake -S . -B build-pwe -DBUILD_UNIT_TESTS=OFF -DBUILD_CLI_UTILITIES=OFF
cmake --build build-pwe -j
python3 evaluations/pwe_search/evaluate.py build-upstream/src/libSPERR.dylib build-pwe/src/libSPERR.dylib holdout build-pwe/full.csv --full --repeat 5 --aerod ../SZ-Gen/AE/SZ-Gen_AE_submit/data/AEROD_v_1_1800_3600.dat
```

省略 `--aerod` 可仅使用仓库自带的 density 测试数据。用 `dev`、`holdout` 或 `check` 选择数据组，去掉 `--full` 切换为裁片。每行的 encode_ns 和 decode_ns 是单个配置的计时中位数。复现候选搜索时，将修改后的源文件复制到单独的源码目录，在该副本应用 `evaluations/pwe_search/search-only.patch` 后构建。将评估器第二个库参数改为该搜索库，搭配 `--factors 1.2 1.5 1.65 1.8 1.95` 或 `--factors a20 a40 a60 a020 a040 a060`。后面三个规则的低稀疏度分支为 1.8，前三个为 1.65。交付库直接执行选定规则。

`sweep.csv` 和 `adaptive.csv` 给出两轮筛选，`dev.csv`、`holdout.csv` 和 `full.csv` 是最终版的主比较。`full-ablation.csv` 给出完整场上的固定规则对照，`full-exact.csv` 记录直接按值域计算容差的结果，`additional.csv` 记录额外的三个输入。

算法依据见 [SPERR 原论文](https://doi.org/10.1109/IPDPS54959.2023.00104) 和 [AlphaEvolve 技术报告](https://arxiv.org/abs/2506.13131)。
