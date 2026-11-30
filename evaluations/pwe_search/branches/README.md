# Three-branch SPERR PWE search

The experiment starts from the working copy of SPERR based on upstream commit
`9a16ab0ea3af8f4d534634a51d51d65acb9fcb37`. Development and validation used the
same encoder baseline with an additional float64 rounding allowance. The stock
upstream decoder reconstructed every result in the input precision. The primary
score is the sum of complete 3D bitstream sizes after all pointwise error checks
pass. Timing covers the C API calls and excludes file I/O and metric computation.

## Data

The public [SDRBench catalogue](https://sdrbench.github.io/datasets.html)
lists the datasets. The experiment uses raw Miranda density, NYX baryon density,
SCALE-LETKF temperature, and Hurricane Isabel snapshot 48 pressure. Three
fields were downloaded from the SDRBench mirror and Hurricane was reused from
a local copy. All four complete fields matched the SHA-256 values from the
mirror. The manifest records source URLs, hashes, axis order, and crop coordinates.

For screening, each candidate was measured on four development crops and
three relative bounds, 0.01, 0.001, and 0.0001. The absolute bound is the product of
the relative bound and the range of the measured crop. The development leader
in each branch was frozen before scoring the disjoint holdout crops at the same
three relative bounds. Full-field checks use relative bound 0.001 times the full
field's range. Timing runs were single-threaded on Apple arm64 in Release mode.
The development branches ran concurrently. The full-field results record one
timed run per field and estimate throughput for that run only.

## Results

| Branch | Candidates | Selected setting | Development bytes saved | Holdout bytes saved | Full fields bytes saved |
|---|---:|---|---:|---:|---:|
| `evolve/chunk-geometry` | 34 | 64 × 64 × 64 target chunks | 8.852% | 11.525% | 20.775% |
| `evolve/outlier-coding` | 33 | Smallest admissible correction, 0.97 of the guarded error budget | 0.010% | 0.010% | 0.001% |
| `evolve/conditioning` | 33 | Zero coefficients with magnitude below 0.605 of the wavelet step | 0.737% | 1.257% | 3.133% |

All 1,200 development candidate cases passed. Each branch's winner also passed
its 12 holdout cases and 4 full-field cases. The baseline used 11,710,037
bytes across the four full fields. A 64³ target used 9,277,228 bytes,
saving 17.74% on Miranda, 56.74% on NYX, 20.49% on SCALE-LETKF,
and 21.24% on Hurricane. Some requested geometries collapse to the same
partition on small crops under the native SPERR splitting rule. The chosen
geometry uses the normal C API chunk arguments. The two coding branches expose
their experimental settings through environment variables for repeatable tests.

The earlier preflight used the previous float64 error allowance. Raw results are
kept under the directories ending in `-preflight`. The 100 candidate identities
and ranking above refer to the evaluations after the common rounding fix.

## Reproduction

The run needs a C++ compiler, CMake, curl, Python 3.11 or newer, and NumPy.
The raw fields are public and downloaded separately from the Git repository.

```sh
git clone https://github.com/NCAR/SPERR.git ../sperr-stock
git -C ../sperr-stock checkout 9a16ab0ea3af8f4d534634a51d51d65acb9fcb37
cmake -S ../sperr-stock -B ../sperr-stock-build -DBUILD_CLI_UTILITIES=OFF -DBUILD_UNIT_TESTS=OFF
cmake --build ../sperr-stock-build -j
git switch evolve/chunk-geometry
cmake -S . -B ../sperr-branch-build -DBUILD_CLI_UTILITIES=OFF -DBUILD_UNIT_TESTS=OFF
cmake --build ../sperr-branch-build -j
python3 evaluations/pwe_search/branches/prepare_data.py ../sperr-data
python3 evaluations/pwe_search/branches/run.py ../sperr-branch-build/src/libSPERR.dylib \
  ../sperr-stock-build/src/libSPERR.dylib ../sperr-data full \
  evaluations/pwe_search/branches/geometry/winner.json /tmp/geometry-full.csv
```

Replace `.dylib` with `.so` on Linux. Switch to the outlier or conditioning
branch and use the `outlier/winner.json` or `coefficient/winner.json` configuration
to reproduce those leaders. Every candidate's JSON and per-case CSV are stored
together in its branch's `g1`, `g2`, or `g3` directory. Use `run.py` with the
`dev` split to rerun a particular candidate. The three successive invocations of
`search.py` use the best prior results to choose subsequent settings.
