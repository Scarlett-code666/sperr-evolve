# SPERR-Research

三条实验线共用原版 SPERR 0.8.5、同一份样本清单和 256³ 目标分块。编码器不读取文件名。基准按 XYZ 传入维度，X 连续，原精度解码。Git 标签 `upstream-0.8.5` 保存本机源码快照。三个本地分支在同一实验引擎上分别提供对应的压缩与消融入口，main 汇合了全部入口。

## 自适应采样、探针复用与 GPU 编码

[优化报告](reports/optimization.md) · [采样逐点记录](reports/adaptive-points.csv) · [探针逐点记录](reports/probe-points.csv) · [GPU 逐点记录](reports/gpu-points.csv)

四个家族各取一个完整场复测。EXP01 的 cached 在 70 dB 下复现 V2 码流，搜索速度比为 1.18×。EXP02 的 pruned 在 0.75 BPP 下复现十点网格码流，三个多块场几何平均 1.61×，单块 Miranda 为 5.41×。两项搜索耗时均为单次配对估计。

RTX 5060 Laptop GPU 上，resident 对照原版的完整编码速度比在 0.75 BPP 和 70 dB 下分别为 1.38× 和 1.37×，包括传输，八个点码流完全一致。十个家族的子体积对应为 1.05× 和 0.985×，薄层数据可能减速。不同实验的收益不能直接相乘。

在 Windows 的 `SPERR-Research` 子目录运行，环境要求见下节。所有新方案都需显式选择。原始场、编译产物、运行日志和访问凭据不随实验记录发布。

| 入口 | 参数 | 适用条件 |
|---|---|---|
| EXP01 | `--variant cached` | 复用 V2 校准中的小波系数，额外内存约为每个元素 8 字节。 |
| EXP01 | `--variant polish` | 研究用。额外尝试更细的分配和量化候选，实际节省很小。 |
| EXP02 | `--variant pruned` | 需要复现 V1 网格分配时使用。单块直接截取，多块跳过没有机会改变最终分配的采样点。 |
| EXP02 | `--variant adaptive` 或 `aligned` | 允许一定质量波动时缩短搜索。aligned 再做四个量化相位的比较。 |
| EXP02 | `--variant focused` | 仅作消融，部分片段明显降质。 |
| EXP03 | `--variant planes` 或 `resident` | planes 将量化与部分 SPECK 工作放到 GPU。resident 同时在 GPU 做小波变换并复用显存。两者都验证原版码流和重建。 |

CPU 版从新副本构建并检查。

```powershell
python build.py
python build_v2.py
python build_probes.py
python test_v2.py
python test_optimization.py
python EXP01-PSNR/compress.py input.f32 cached.sp --xyz 500 500 100 --dtype f32 --variant cached --target 70 --threads 4
python EXP02-Bitrate/compress.py input.f32 pruned.sp --xyz 500 500 100 --dtype f32 --variant pruned --target 0.75 --threads 3
```

当常量块导致可用前缀不足时，新增采样入口尝试提高源编码预算，最终输出始终受用户给定的完整字节预算限制。无法满足预算时退出。全场恒定输入由原版无损常量路径处理，单列于预算实验之外。

GPU 版在上述 CPU 构建基础上使用 CUDA 12.8、MSVC、Windows SDK 和 sm_120。设置 `SPERR_TOOLS` 指向含 cuda、vs、sdk 的目录。复测第一轮 wave 对照还需要 `python build.py --gpu-only`。

```powershell
python build_planes.py
python build_resident.py
python planes.py
python resident.py
python EXP03-Speed/compress.py input.f32 resident.sp --xyz 500 500 100 --dtype f32 --variant resident --mode bpp --target 0.75 --threads 4
```

命令行入口包括原版校准与验证。需要对已知请求值单次编码时调用 `resident.encode(x,mode,q,threads)`，其中 x 为 ZYX 顺序的 C 连续、原生小端 FP32 或 FP64 数组，mode 为 1 时 q 是请求 BPP，mode 为 2 时 q 是请求 PSNR。请勿从多个 Python 线程同时配置同一动态库。原版解码器不需要改动。

### 复核或重做测量

只用 Python 标准库即可复核发布的两批记录。第二个命令重新生成优化报告，核对逐点约束、文件和汇总，不加载本机动态库。

```powershell
python verify_v2.py
python report_v3.py --portable --complete
```

从数据重新测量时，保留已完成的 V2 记录和冻结配置，把原有 `results/v3` 改名归档。按下节准备完整场、外测片段和构建产物。依次运行以下命令，GPU 正式测速期间避免其他重负载任务。

```powershell
python adaptive_study.py
python adaptive_study.py --full --threads 4
python focused_study.py
python pruned_study.py
python pruned_full.py
python probe_study.py
python probe_study.py --full
python plane_study.py
python gpu_trials.py
python gpu_trials.py --full
python report_v3.py --complete
```

## EXP01 / EXP02 第二轮泛化实验

见 [三方配对报告](reports/generalization.md)、[逐点对照](reports/v2-points.csv) 和 [逐场汇总](reports/v2-summary.csv)。对照包括同轮重新测量的原版、第一轮方案及第二轮方案。四个内部家族轮流留出，旧外测和新增的三个外测片段分别报告。阶段性提交以报告首行的完成数为准。

在发布分支的 `SPERR-Research` 子目录下运行 `python verify_v2.py`，只需 Python 3.11 或更新版本。这个独立检查会从子体积记录重算选型、逐点检查约束并核对三方汇总。阶段性提交请加 `--partial`，只检查已纳入逐点表的记录。检查不执行编码或解码。

在 Windows 上重建 CPU 版还需要 NumPy 2、MinGW-w64 GCC 和 Ninja。请在新副本构建，保留已冻结的实验环境。

```powershell
python build.py
python build_v2.py
python test_v2.py
python report_v2.py --portable --complete
```

`--portable` 允许文本换行差异并跳过本机动态库的哈希校验，仍检查代码、配置和用例。实验尚未完成时去掉 `--complete` 可汇总已落盘的点。无需原始场即可从记录重新生成报告。要在自己的数据上运行，请按输入实际情况设置 XYZ 维度和精度，输出路径须尚不存在。

```powershell
python EXP01-PSNR/compress.py input.f32 quality.sp --xyz 500 500 100 --dtype f32 --variant v2 --target 70 --threads 4
python EXP02-Bitrate/compress.py input.f32 rate.sp --xyz 500 500 100 --dtype f32 --variant v2 --target 0.75 --threads 3
```

两个入口默认保留第一轮方案。`--variant v2` 读取 [全训练集冻结参数](datasets/v2-defaults.json)。两条路径使用原版解码器测量候选，换取更低的码率或误差，编码搜索需要额外算力。只有满足要求的非恒定场才参与比较。

若要从原始数据重做第二轮，在另一份新副本完成构建，保留 `results/screen` 下的第一轮选型记录，将 `results/v2` 改名归档。按 [清单](datasets/manifest.csv) 将 12 个完整场放到 `../SDRBENCH-*/*/<field>`，每个文件只匹配一次。加载时核对 SHA-256。以下命令下载并核对外测片段、选型和验证。续跑时只需重启未完成的验证命令，保持线程数和代码不变。

```powershell
python datasets/external.py
python datasets/new_fields.py
python screen_v2.py
python campaign_v2.py A --workers 3 --threads 4
python campaign_v2.py B --workers 2 --threads 3
python report_v2.py --complete
```

## 第一轮结果和进度

- [EXP01 固定实际 PSNR](reports/EXP01.md) · [EXP02 固定码流预算](reports/EXP02.md) · [EXP03 CPU 和 GPU](reports/EXP03.md) · [消融与覆盖](reports/ablation.md)
- [300 个候选](reports/candidates.csv) · [逐场数据](reports/measurements.csv) · [家族等权汇总](reports/summary.csv) · [BD-Rate](reports/bd-rate.csv)
- [当前阶段](results/status.json) · [训练折排名](results/screen/ranking.json)
- [测试清单](reports/coverage.csv) · [逐场统计](reports/fields.csv) · [校准复测](reports/rate-retry.csv) · [并行效率](reports/scaling.csv) · [联合消融](reports/joint.md)

发布分支保留候选排名、冻结配置、逐点 JSON 和报告。原始场、构建产物和运行日志仅保留在本机。不要在已有验证目录上重编译或重复启动同一队列。

## 在这台 Windows 机器使用

用 PowerShell 7 在项目根目录执行。需要 NumPy、GCC 16、Ninja。编译 GPU 还需要 CUDA 12.8、MSVC 及 Windows SDK，脚本默认读取同一工作区 EXP07 的本地工具。可用 SPERR_TOOLS 指定包含 cuda、vs、sdk 的目录。GPU 目标是 sm_120。

```powershell
Set-Location 'E:\数据压缩\SPERR-Research'
$py = "$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe"
Get-Content results/status.json
Get-Content results/performance.log -Tail 10
& $py audit.py
```

需要停止时创建空文件 `results/STOP`。队列完成当前测量后写入 stopped 状态。确认进程已退出后，把 STOP 改名为其他文件，再运行 `& $py campaign.py` 即可续跑。脚本按已落盘用例跳过，不会把校准失败当作达标。

新工作副本可以按以下顺序重建。

```powershell
& $py build.py --gpu
& $py tests.py
& $py datasets/external.py
& $py search.py
& $py catalog.py
& $py -u campaign.py --quality-workers 4 | Tee-Object -FilePath results/performance.log
# campaign.py 在质量队列结束后自动运行 profile_cpu.py
& $py report.py
& $py audit.py --accounted --delivery
# 下条命令额外检查零未匹配。本轮 NYX 温度场 55 dB 超出匹配范围，预期返回非零。
& $py audit.py --complete
```

CPU 独立开发可用 `build.py` 和 `tests.py --cpu`。完整筛选含 GPU 候选，必须有 CUDA 设备。输入的 12 个原始文件从上一级 SDRBENCH 目录按 SHA-256 核验。原版与候选均使用 Release、OpenMP、SSE4.2、关闭乘加收缩。初次 MinGW AVX2 版本在本机出现访问异常，弃用该版本。历史 anchor.cpp 留作对照，当前 Python 测量器以原版 DLL 验收，并沿用其校准方法。

### 单文件压缩

在项目根目录调用。三个脚本均输出标准 SPERR 码流，拒绝覆盖现有文件。默认读取本次冻结的 [配置](datasets/frozen-defaults.json)。重做筛选时，验证队列直接使用新排名文件，不会覆盖交付的默认配置。

```powershell
$f = '../SDRBENCH-Hurricane-ISABEL-100x500x500/100x500x500/Uf48.bin.f32'
& $py EXP01-PSNR/compress.py $f build/u-p.sp --xyz 500 500 100 --dtype f32 --target 70
& $py EXP02-Bitrate/compress.py $f build/u-r.sp --xyz 500 500 100 --dtype f32 --target 0.75
& $py EXP03-Speed/compress.py $f build/u-gpu.sp --xyz 500 500 100 --dtype f32 --mode bpp --target 0.75 --backend gpu
& $py EXP03-Speed/compress.py $f build/u-cpu.sp --xyz 500 500 100 --dtype f32 --mode psnr --target 70 --backend cpu --threads 4
```

压缩入口包括校准、原版交叉解码和正确性校验。吞吐率按 C API 计时，不能用上述命令总用时替代。三个目录的 ablate.ps1 可按单场复跑机制消融，输出到 results/ablate-A、ablate-B、ablate-C。用 run.py --help 查看原始运行器参数。

## 第一轮机制与边界

- A1 用全场误差尺度及量化残差逆变换调整步长。A2 采样稀疏度决定死区。A3 按小波尺度和方向设置启发式权重。A4 对舍入整数、相邻整数和零比较失真加码长代价，用 8 系数邻域、符号和位宽估计显著性代价。它是代理模型，没有模拟全部 SPECK 分区树。A5 联合全场步长、死区、子带权重和代价选择。全场步长本身可能带来收益，只有独立 A4 结果可归给 A4。
- B1 用方差、各轴 Haar 差分能量和活跃度生成预测曲线。B23 实际解码多档前缀，计算各块 SSE 下凸包，按边际 SSE 降幅分配整字节预算，末段允许部分截断。B5 加复杂度权重。B4 在相同截断码流上改变重建中点，仅作独立解码实验。B23 会重复解码，时间包含在编码成本内。单块时几乎没有重分配空间。
- C1 改变 Z 列批处理宽度。C2 使用等价就近取整。C3 在 Morton 序列上分层存储最大有效位，对齐区段查索引，边缘扫描。C4 合并细化位写操作。C5 在线程内复用块缓冲。C6 用 OpenMP 扩展。CUDA 在 GPU 上用共享内存执行 CDF 9/7 正逆提升，保持 FP64，SPECK 仍由 CPU 完成。报告区分 CUDA 事件和包含传输的完整 C API 时间。CPU 与 GPU 均对原版逐字节和逐值验收。
- 筛选的 20 / 40 / 25 / 15 是预先生成的机制与参数组合，未使用测试折反馈改写候选。每组 100 个配置不等同于 100 种独立新算法。初筛取每场 X 全长、Y 和 Z 各 12 个等距位置，强制统一参数。验证恢复完整场。每折独立根据另三个家族排名，外测读取四家族共同选出的冻结配置。质量匹配失败以惩罚计入排名。C 排名用编解码相对速度的平均对数，验收按编码和解码分别报告。
- [外部数据](datasets/external.csv) 为 SDRBench 的固定版本前缀切片。S3D 是 CH4 的前 16 层，EXAFEL 是前 10 帧，Basilisk 是前 12 个时间步。下载时验证 HTTP 字节范围和切片哈希。三者不能替代完整外部场。NYX 的密度采用 log10 文件。
- 每个质量点先算比值或差值，再按字段、家族等权聚合。质量目标分别为省 5% 和提高 0.5 dB。单线程吞吐目标为 1.2 倍。覆盖完整且正收益家族至少 75% 才允许通过。BD-Rate 在共同区间按 PSNR 对 log BPP 分段线性积分。独立矩阵全部完成验证后才开展组合实验。达到 12 次上限仍不能匹配的 PSNR 基线不再调整，按最后一次请求复现，结果在 results/unmatched 单列，排除在主要指标和达标判定之外。audit.py --accounted 要求全部已验证且所有此类例外都有独立诊断，audit.py --complete 另要求零未匹配。未满足后者时不宣称全覆盖。性能门槛单独判定。组合消融以 4 条主机线程计时，以单线程码流和重建值作检查，按清单每个内部家族取第一个场，分别在 70 dB、0.75 BPP 测试 A+C 和 B+C，逐次核对独立方案的码流和重建值。A、B 是不同运行模式，不能把两个收益相加。
- 质量队列允许按场并发，单个 SPERR 调用仍使用 1 线程。质量校准的累计墙钟时间包括完整编码、原版解码与误差统计。等所有质量进程退出后串行测吞吐。历史固定码率基线有三个超限用例，原始 JSON 在 results/pre-guard。逐块字节取整可能使全场一字节修正失效，校准第 5 次及以后仍超限时，下一次额外减去 max(1, ⌊预算 / 100000⌋) 字节。PSNR 校准逻辑、校准上限、原始 DLL、筛选和冻结配置保持不变。
- audit.py --complete 逐项检查 15 个场，每场 10 点 × 5 条记录，加 2 点 × 4 个额外线程数 × 2 个版本，共 990 条。审核包含配置、维度、文件哈希、字节预算、原始试次统计、分配曲线重算和未匹配清单。profile_cpu.py 额外在独立进程测量 Hurricane U 的 C1 至 C5、CPU 组合、插桩对照和原版。
- 正式队列覆盖 12 个内部完整场和 3 个外部切片，各 5 个质量点、5 个码率点。多线程扩展性在 70 dB、0.75 bpp 两点上补测 2、4、8 和本机物理核心数。默认两次预热、七次正式测量。峰值内存使用进程历史高水位，无法用于比较独立方案的净增量。切换电源模式前的 230 份计时已移入 results/before-power-change。切换后从头测量，初筛排名保持冻结。计时前后检查 Windows 电源方案 GUID，无法检测厂商独立的功耗限制或温度变化。正式计时跨 12 月 20 日和 22 日。中断时未完成的 NYX 密度场 85 dB 组已归档并同组重测。
