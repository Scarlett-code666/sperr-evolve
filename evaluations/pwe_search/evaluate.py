"""Compare SPERR encoders through the C API using an independent upstream decoder."""
import argparse
import csv
import ctypes as C
import math
import os
from pathlib import Path
import statistics
import time

import numpy as np

P, Z, I, D = C.c_void_p, C.c_size_t, C.c_int, C.c_double
out, size = C.POINTER(P), C.POINTER(Z)
libc = C.CDLL(None)
libc.free.argtypes = [P]
ROOT = Path(__file__).resolve().parents[2]


def library(path):
    lib = C.CDLL(str(Path(path).resolve()))
    lib.sperr_comp_2d.argtypes = [P, I, Z, Z, I, D, I, out, size]
    lib.sperr_decomp_2d.argtypes = [P, Z, I, Z, Z, out]
    lib.sperr_comp_3d.argtypes = [P, I, Z, Z, Z, Z, Z, Z, I, D, Z, out, size]
    lib.sperr_decomp_3d.argtypes = [P, Z, I, Z, size, size, size, out]
    return lib


def roundtrip(enc, dec, data, tol):
    dims = data.shape[::-1]
    fp32 = int(data.dtype == np.float32)
    stream, values, length = P(), P(), Z()
    start = time.perf_counter_ns()
    try:
        if data.ndim == 2:
            code = enc.sperr_comp_2d(data.ctypes.data, fp32, *dims, 3, tol, 1,
                                     C.byref(stream), C.byref(length))
        else:
            chunks = [min(32, d) for d in dims]
            code = enc.sperr_comp_3d(data.ctypes.data, fp32, *dims, *chunks, 3, tol, 1,
                                     C.byref(stream), C.byref(length))
        if code:
            raise RuntimeError(f'encode status {code}')
        mid = time.perf_counter_ns()
        if data.ndim == 2:
            code = dec.sperr_decomp_2d(stream.value + 10, length.value - 10, fp32, *dims,
                                       C.byref(values))
        else:
            actual = [Z() for _ in dims]
            code = dec.sperr_decomp_3d(stream, length, fp32, 1, *map(C.byref, actual), C.byref(values))
            if tuple(d.value for d in actual) != dims:
                raise ValueError('decoded dimensions changed')
        end = time.perf_counter_ns()
        if code:
            raise RuntimeError(f'decode status {code}')
        ctype = C.c_float if fp32 else D
        reconstructed = np.ctypeslib.as_array(C.cast(values, C.POINTER(ctype)), shape=(data.size,))
        error = np.abs(data.ravel().astype('float64') - reconstructed)
        if not np.isfinite(error).all():
            raise ValueError('nonfinite reconstruction')
        return length.value, error.max(), np.sqrt(np.mean(error**2)), mid - start, end - mid
    finally:
        libc.free(stream)
        libc.free(values)


def fields(split, aerod, full):
    if split == 'dev':
        files = [('wmag128.float', 'f4', (128, 128, 128)),
                 ('vorticity.512_512', 'f4', (512, 512)),
                 ('lena512.float', 'f4', (512, 512))]
    elif split == 'check':
        files = [('vorticity.128_128_41', 'f4', (41, 128, 128)),
                 ('127x127.float', 'f4', (127, 127)),
                 ('const32x20x16.float', 'f4', (16, 20, 32))]
    else:
        files = [('density_128x128x256.d64', 'f8', (256, 128, 128))]
        if aerod:
            files.append((str(Path(aerod).resolve()), 'f4', (1800, 3600)))
    for filename, dtype, shape in files:
        field = np.memmap(ROOT / 'test_data' / filename, dtype=dtype, mode='r', shape=shape)
        if full:
            yield Path(filename).name, 'full', field
            continue
        edge = min(min(shape), 64 if len(shape) == 3 else 128)
        for i, fraction in enumerate((0, 0.31, 0.67, 1)):
            starts = [int((n - edge) * fraction) for n in shape]
            region = tuple(slice(s, s + edge) for s in starts)
            yield Path(filename).name, i, np.ascontiguousarray(field[region])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('upstream')
    parser.add_argument('candidate')
    parser.add_argument('split', choices=['dev', 'holdout', 'check'])
    parser.add_argument('output')
    parser.add_argument('--aerod')
    parser.add_argument('--exact-range', action='store_true')
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--factors', nargs='+', default=['candidate'])
    args = parser.parse_args()
    base, candidate = library(args.upstream), library(args.candidate)
    violations = []
    with open(args.output, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow('field crop rel tolerance rule bytes max_error rmse encode_ns decode_ns'.split())
        for field, crop, data in fields(args.split, args.aerod, args.full):
            for rel in (1e-2, 1e-3, 1e-4):
                span = float(np.ptp(data.astype('float64')))
                tol = 2.0 ** math.floor(math.log2(span * rel)) if span else rel
                if args.exact_range and span:
                    tol = span * rel
                rules = ['upstream', *args.factors]
                samples = {r: [] for r in rules}
                for rep in range(args.repeat):
                    for rule in rules[::1 if rep % 2 == 0 else -1]:
                        os.environ['SPERR_PROBE_FACTOR'] = rule
                        lib = base if rule == 'upstream' else candidate
                        samples[rule].append(roundtrip(lib, base, data, tol))
                for rule, runs in samples.items():
                    n, err, rmse = runs[0][:3]
                    if any(r[:3] != (n, err, rmse) for r in runs):
                        raise RuntimeError('nondeterministic output metrics')
                    times = [statistics.median(col) for col in zip(*[r[3:] for r in runs])]
                    writer.writerow((field, crop, rel, tol, rule, n, err, rmse, *times))
                    if err > tol:
                        violations.append(f'{field} crop {crop}: {rule} error {err} exceeds {tol}')
    if violations:
        raise ValueError('\n'.join(violations))


if __name__ == '__main__':
    main()
