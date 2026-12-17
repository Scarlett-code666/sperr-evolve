# SPERR original-encoder chunk-geometry check (2026-12-17)

Pinned NCAR/SPERR 9a16ab0ea3af8f4d534634a51d51d65acb9fcb37, GNU C++14.2,
C++20, release, native AMD EPYC 9V74, single CPU, no OpenMP. Built the
upstream sources without modification, via build.sh (no CMake installed).
Only the arguments describing the preferred x/y/z chunk dimensions change.
All other parameters remain identical. This is configuration tuning, not a
new wavelet algorithm or a rerun of the earlier adaptive-quantization patch.

Screen on one large Pf48 crop with 64^3, six permutations of 128x96x32, and
two other shapes. Keep the shape with the smallest full stream on this one
crop. Compare the frozen shape against 64^3 and the previously used
128x96x32 geometry on complete TCf48. Both are from Isabel; the whole field
is independent of this crop selection but not a separate simulation. At each
case the absolute bound was 0.001 multiplied by the measured range. All calls receive 0.9999 times that bound after an exact-bound preflight narrowly exceeded it (see preflight.txt). A
reference build decodes every validation configuration, and no point exceeds
the bound. The byte count includes headers. Warmed orders cycle through every
permutation of distinct compared shapes once; the full-field encoding time is
the median. Selection/search-time cost is not included in the per-field timing.

```sh
bash build.sh /path/to/NCAR-SPERR .
taskset -c 0 python bench.py /path/to/Isabel-data
```

Dataset names, shapes, and checksums are in bench.py. Data are not distributed.
