# sperr-evolve

在 SPERR 上，我用原版解码器验证候选码流，分别研究逐点误差上限（PWE）、峰值信噪比（PSNR）和每值比特数（BPP）三种约束下的压缩效果。

**主要发现**　在四个完整场上，相对第二轮实验的 64³ 基线，单改分块就省了 **45.89%** 的总字节。加入按块自适应的小波系数裁剪后，合计省 **51.04%**，相对相同新分块再省 **9.52%**。留出裁片的组合收益只有 3.54%，完整场的收益主要来自 SCALE-LETKF。

| 实验与复现入口 | 改动 | 结果 |
| --- | --- | --- |
| [逐点误差编码](evaluations/pwe_search/README.md) | 按小系数比例选择量化步长，调整超差点修正，预留浮点舍入余量 | density 和 AEROD 完整场合计省 3.82%，编码耗时增加 5.35% |
| [第一轮 100 组](evaluations/pwe_search/branches/README.md) | 分别搜索分块、超差点编码和小系数置零 | 四个完整场分别省 20.775%、0.001%、3.133% |
| [第二轮 100 组](evaluations/evolve_next/README.md) | 比较分块、量化及组合，另测 PSNR 和 BPP | PSNR 目标为 70 dB 时合计省 91.22%，实际平均值从 92.21 降至 83.28 dB。固定各场字节预算时，平均 PSNR 提高 14.39 dB |

**换到新字段后**　冻结 [128 × 96 × 32 分块与 6:0.75 裁剪策略](https://github.com/Scarlett-code666/sperr-evolve/blob/783b9ba60972f490905f2d05aaa37d33737f4a29/evaluations/evolve_next/combined/pwe/validation-selected.json)，对比同形状、未改量化的上游 SPERR，逐点误差上限均为字段值域的 0.1%。

| 完整场 | 码流节省 | RMSE 增幅 |
| --- | ---: | ---: |
| Miranda 压力 | 13.07% | 32.87% |
| Nyx x 向速度 | 22.50% | 24.90% |
| CESM CLOUD | 7.94% | 22.24% |

[云端复测与原始数据](https://github.com/Scarlett-code666/sperr-evolve/blob/c97859277e75bbd9436e77831f993fe5336b818c/evaluations/cloud-cpu-2026-12-17/README.md)中，CESM 两个对照最初轻微超界。上表采用三方共同将内部目标收紧至验收上限 99.99% 后的复核结果。各阶段基线不同，节省率不能相加。组合策略保存在实验分支，需要单独启用。

**下一步**　固定分块，同时限制逐点误差和 RMSE 增幅，测量不同裁剪强度下的完整字节数及编解码耗时。

---

[![clang-format](https://github.com/NCAR/SPERR/actions/workflows/clang-format.yml/badge.svg)](https://github.com/NCAR/SPERR/actions/workflows/clang-format.yml)
[![unit-test](https://github.com/NCAR/SPERR/actions/workflows/unit-test.yml/badge.svg)](https://github.com/NCAR/SPERR/actions/workflows/unit-test.yml)
[![CodeQL](https://github.com/NCAR/SPERR/actions/workflows/codeql-analysis.yml/badge.svg)](https://github.com/NCAR/SPERR/actions/workflows/codeql-analysis.yml)
[![DOI](https://zenodo.org/badge/225491235.svg)](https://zenodo.org/badge/latestdoi/225491235)


## Overview

SPERR (pronounced like *spur*) is a lossy compressor for scientific data (2D or 3D floating-point data, mostly produced by numerical simulations). 
SPERR has one of the highest coding efficiencies among popular lossy compressors, meaning that it usually uses the least amount of storage
to satisfy a prescribed error tolerance (e.g., a maximum point-wise error tolerance).


Under the hood, SPERR uses wavelet transforms, [SPECK](https://ieeexplore.ieee.org/document/1347192) coding, 
and a custom outlier coding algorithm in its compression pipeline. 
This combination gives SPERR flexibility to compress targetting different quality controls, namely 1) bit-per-pixel (BPP), 
2) peak signal-to-noise ratio (PSNR), and 3) point-wise error (PWE).
The name of SPERR stands for **SP**eck with **ERR**or bounding.

## Quick Build
SPERR requires 1) a working C++ compiler and 2) CMake tools to build. On a Unix-like system,
the build steps are the following:

```bash
git clone https://github.com/NCAR/SPERR.git     # clone the repo
mkdir SPERR/build                               # create the build directory
cd SPERR/build                                  # enter the build directory
cmake ..                                        # use cmake to configure the project
cmake -DUSE_OMP=ON ..                           # Optional: enable OpenMP on 3D volumes.
cmake -DENABLE_AVX2=OFF ..                      # Optional: disable AVX2 instructions. The code is slightly faster with AVX2.
cmake -DCMAKE_CXX_STANDARD=17 ..                # Optional: use C++17 rather than C++20. The code is slightly faster with C++20.
cmake -DCMAKE_INSTALL_PREFIX=/my/install/dir .. # Optional: specify a directory to install SPERR. The default is /usr/local .
make -j 8                                       # build the project
ctest .                                         # run unit tests, which should have 100% tests passed
make install                                    # install the library and CLI tools to a specified directory.
```

## Plugin for HDF5
SPERR is available as a *dynamically loaded plugin* for HDF5 with a registered ID of `32028`.
This plugin, H5Z-SPERR, is available at this [repo](https://github.com/NCAR/H5Z-SPERR).

In the Python ecosystem, H5Z-SPERR is available through the [hdf5plugin](https://github.com/silx-kit/hdf5plugin) package.

## Wrapper for Fortran
A Fortran wrapper for SPERR has also been created by [ofmla](https://github.com/ofmla) 
at this [repo](https://github.com/ofmla/fortran-sperr).

## Documentation

SPERR documentation is hosted on Github [Wiki](https://github.com/NCAR/SPERR/wiki) pages. To get started, one might want to
[build SPERR from source](https://github.com/NCAR/SPERR/wiki/Build-SPERR-From-Source) and explore compression and decompression
utilities for [3D and 2D](https://github.com/NCAR/SPERR/wiki/CLI%3A-3D-and-2D-Compression-and-Decompression-Utilities) inputs.
One can also use [spack](https://spack.io/) to install SPERR by a single command `spack install sperr`.
Finally, a collection of canonical scientific data sets is available at [SDRBench](https://sdrbench.github.io/) for testing and evaluation purposes.

SPERR also provides programming [API in C++ and C](https://github.com/NCAR/SPERR/wiki#sperr-c-api).

## Publication

If SPERR benefits your work, please kindly cite [this publication](https://ieeexplore.ieee.org/document/10177487):
```Tex
@INPROCEEDINGS{10177487,
  author={Li, Shaomeng and Lindstrom, Peter and Clyne, John},
  booktitle={2023 IEEE International Parallel and Distributed Processing Symposium (IPDPS)}, 
  title={Lossy Scientific Data Compression With SPERR}, 
  year={2023},
  pages={1007-1017},
  doi={10.1109/IPDPS54959.2023.00104}}
```
(Author's copy is available [here](https://vast.ucar.edu/pdfs/SPERR_IPDPS.pdf).)

## Presentations
- SC'24 Tutorial: Nov 18 2024, Atlanta, GA. ([slides](./handout/SC24-Tutorial-SPERR.pdf) 
  by [lindstro](https://github.com/lindstro))
- FZ Workshop: Feb 15 2024, Sarasota, FL. ([handout and examples](https://vast.ucar.edu/pdfs/Li_FZ2024.pdf))
- SC'23 Tutorial: Nov 13 2023, Denver CO. ([slides](https://vast.ucar.edu/pdfs/Li_SC23_Slides.pdf))
- IPDPS'23: May 18 2023, St. Petersburg, FL. ([slides](https://vast.ucar.edu/pdfs/Li_IPDPS23_Slides.pdf))
