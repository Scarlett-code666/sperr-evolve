"""Measure the finite-grid blockwise oracle at a common field-wide PWE bound."""
import argparse
import csv
import ctypes as C
import itertools
import math
import os
from pathlib import Path
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import fields, library, libc, P, Z

FACTORS = (1.0, 1.2, 1.35, 1.5, 1.65, 1.8, 1.95)
EBS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)


def segments(n, edge):
    count = max(1, n // edge + int(n % edge > edge // 2))
    return [slice(i * edge, (i + 1) * edge if i + 1 < count else n) for i in range(count)]


def encode(lib, data, bound):
    data = np.ascontiguousarray(data)
    dims = data.shape[::-1]
    fp = int(data.dtype == np.float32)
    ptr, length = P(), Z()
    try:
        if data.ndim == 3:
            status = lib.sperr_comp_3d(data.ctypes.data, fp, *dims, 32, 32, 32, 3, bound, 1,
                                       C.byref(ptr), C.byref(length))
        else:
            status = lib.sperr_comp_2d(data.ctypes.data, fp, *dims, 3, bound, 1,
                                       C.byref(ptr), C.byref(length))
        if status:
            raise RuntimeError(f'encode status {status}')
        return C.string_at(ptr, length.value)
    finally:
        libc.free(ptr)


def verify(decoder, data, stream, tol):
    dims = data.shape[::-1]
    fp = int(data.dtype == np.float32)
    ptr = P()
    try:
        if data.ndim == 3:
            actual = [Z(), Z(), Z()]
            status = decoder.sperr_decomp_3d(stream, len(stream), fp, 1, *map(C.byref, actual),
                                             C.byref(ptr))
            if tuple(n.value for n in actual) != dims:
                raise ValueError('unexpected decoded shape')
        else:
            if struct.unpack_from('<II', stream, 2) != dims:
                raise ValueError('unexpected tile shape')
            status = decoder.sperr_decomp_2d(stream[10:], len(stream)-10, fp, *dims, C.byref(ptr))
        if status:
            raise RuntimeError(f'decode status {status}')
        ctype = C.c_float if fp else C.c_double
        values = np.ctypeslib.as_array(C.cast(ptr, C.POINTER(ctype)), shape=(data.size,))
        error = float(np.max(np.abs(data.ravel().astype(np.float64) - values)))
        if not error <= tol:
            raise ValueError(f'pointwise error {error} exceeds {tol}')
        return error
    finally:
        libc.free(ptr)


def volume_parts(stream, count):
    prefix_size = 20 if count > 1 else 14
    prefix = stream[:prefix_size]
    sizes = struct.unpack_from(f'<{count}I', stream, prefix_size)
    pos = prefix_size + 4 * count
    parts = []
    for size in sizes:
        parts.append(stream[pos:pos+size])
        pos += size
    if pos != len(stream):
        raise ValueError('unexpected volume length table')
    return prefix, parts


def measure(data, rel, enc, dec, blocks, name):
    peak = float(max(abs(float(np.min(data))), abs(float(np.max(data)))))
    tol = (float(np.max(data)) - float(np.min(data))) * rel
    guarded = tol
    if data.dtype == np.float32:
        rounding = max(float(np.finfo(np.float32).smallest_subnormal), (peak + tol) * 2**-24)
        guarded = max(0.5 * tol, tol - rounding)
    is_volume = data.ndim == 3
    edge = 32 if is_volume else 128
    axes = [segments(n, edge) for n in data.shape]
    regions = list(itertools.product(*axes))
    alternatives, unblocked_sizes = [], []
    max_err = 0
    for factor in FACTORS:
        os.environ['SPERR_ORACLE_FACTOR'] = str(factor)
        stream = encode(enc, data, guarded)
        max_err = max(max_err, verify(dec, data, stream, tol))
        unblocked_sizes.append(len(stream))
        if is_volume:
            prefix, parts = volume_parts(stream, len(regions))
        else:
            parts = []
            for region in regions:
                tile = data[region]
                tile_stream = encode(enc, tile, guarded)
                max_err = max(max_err, verify(dec, tile, tile_stream, tol))
                parts.append(tile_stream)
        for block, part in enumerate(parts):
            payload = part if is_volume else part[10:]
            if not payload[0] & 1 and struct.unpack_from('<d', payload, 9)[0] != factor * guarded:
                raise ValueError('stored q differs from requested global step')
            blocks.writerow([name, rel, block, factor, len(part)])
        alternatives.append(parts)
    sizes = np.array([[len(part) for part in parts] for parts in alternatives])
    fixed = int(sizes.sum(axis=1).argmin())
    # Prefer the fixed factor on ties so constant blocks do not count as switches.
    winners = sizes.argmin(axis=0)
    winners[sizes[fixed] == sizes.min(axis=0)] = fixed
    chosen = [alternatives[r][i] for i, r in enumerate(winners)]
    overhead = 0
    if is_volume:
        sizes_table = struct.pack(f'<{len(chosen)}I', *(len(part) for part in chosen))
        overhead = len(prefix) + len(sizes_table)
        mixed = prefix + sizes_table + b''.join(chosen)
        oracle_error = verify(dec, data, mixed, tol)
    else:
        oracle_error = max(verify(dec, data[r], part, tol) for r, part in zip(regions, chosen))
    fixed_bytes = overhead + int(sizes[fixed].sum())
    oracle_bytes = overhead + sum(map(len, chosen))
    return [name, rel, tol, guarded, len(chosen), FACTORS[fixed], fixed_bytes, oracle_bytes,
            fixed_bytes - oracle_bytes, 100*(1-oracle_bytes/fixed_bytes), int(sum(winners != fixed)),
            min(unblocked_sizes), max_err/tol, oracle_error/tol]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('encoder')
    parser.add_argument('decoder')
    parser.add_argument('output', type=Path)
    parser.add_argument('--aerod')
    args = parser.parse_args()
    enc, dec = library(args.encoder), library(args.decoder)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'summary.csv').open('w', newline='') as sf, (args.output/'blocks.csv').open('w', newline='') as bf:
        summary, blocks = csv.writer(sf), csv.writer(bf)
        summary.writerow('field relative_eb absolute_eb guarded_bound blocks best_fixed_factor fixed_bytes oracle_bytes saved_bytes saved_percent improved_blocks best_native_whole_bytes max_candidate_error_ratio oracle_error_ratio'.split())
        blocks.writerow('field relative_eb block factor bytes'.split())
        for split in ('holdout','dev','check'):
            for name, _, data in fields(split, args.aerod, True):
                if np.min(data) == np.max(data):
                    continue
                for eb in EBS:
                    row = measure(data, eb, enc, dec, blocks, name)
                    summary.writerow(row)
                    sf.flush()
                print(name, flush=True)


if __name__ == '__main__':
    main()
