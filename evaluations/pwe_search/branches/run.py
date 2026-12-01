"""Evaluate a PWE candidate through the stock SPERR decoder."""
import argparse
import csv
import ctypes as C
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluate import library, libc, P, Z, D

RELATIVE_BOUNDS = (0.01, 0.001, 0.0001)


def measure(encoder, decoder, data, shape, tolerance, mode=3):
    stream, reconstruction, length = P(), P(), Z()
    actual_dims = (Z(), Z(), Z())
    dims = data.shape[::-1]
    fp32 = int(data.dtype == np.float32)
    start = time.perf_counter_ns()
    try:
        status = encoder.sperr_comp_3d(data.ctypes.data, fp32, *dims, *shape,
                                      mode, tolerance, 1, C.byref(stream), C.byref(length))
        mid = time.perf_counter_ns()
        if status:
            raise RuntimeError(f'compression status {status}')
        status = decoder.sperr_decomp_3d(
            stream, length, fp32, 1, *map(C.byref, actual_dims), C.byref(reconstruction)
        )
        end = time.perf_counter_ns()
        if status or tuple(d.value for d in actual_dims) != dims:
            raise RuntimeError(f'stock decoder status {status}, dimensions {actual_dims}')
        ctype = C.c_float if fp32 else D
        result = np.ctypeslib.as_array(C.cast(reconstruction, C.POINTER(ctype)),
                                     shape=(data.size,))
        original = data.ravel()
        max_error, squared_error = 0.0, 0.0
        step = 1 << 20
        for i in range(0, data.size, step):
            error = np.subtract(original[i:i + step], result[i:i + step], dtype=np.float64)
            block_error = float(np.max(np.abs(error)))
            if not np.isfinite(block_error):
                raise ValueError('nonfinite reconstruction')
            max_error = max(max_error, block_error)
            squared_error += float(np.dot(error, error))
        return (length.value, max_error, float(np.sqrt(squared_error / data.size)),
                mid - start, end - mid)
    finally:
        libc.free(stream)
        libc.free(reconstruction)


def cases(data_root, split):
    manifest = json.loads((data_root / 'manifest.json').read_text())
    for field in manifest:
        if field['split'] != split:
            continue
        source = Path(field['file'])
        if not source.is_absolute():
            source = data_root / source
        data = np.memmap(source, dtype=field['dtype'], mode='r', shape=tuple(field['shape']))
        region = tuple(slice(a, b) for a, b in field['roi'])
        volume = np.ascontiguousarray(data[region])
        span = float(np.max(volume)) - float(np.min(volume))
        if not np.isfinite(volume).all() or not span:
            raise ValueError(f'invalid sample {field["id"]}')
        for relative in ((0.001,) if split == 'full' else RELATIVE_BOUNDS):
            yield field['id'], relative, span * relative, volume


def run(encoder, decoder, data_root, split, variant, repeats=1):
    for name in ('SPERR_OUTLIER_POLICY', 'SPERR_COEFFICIENT_POLICY'):
        os.environ.pop(name, None)
    os.environ.update(variant.get('environment', {}))
    shape = tuple(variant.get('chunk_xyz', [32, 32, 32]))
    for field, relative, tolerance, data in cases(data_root, split):
        res = [measure(encoder, decoder, data, shape, tolerance) for _ in range(repeats)]
        size, max_error, rmse = res[0][:3]
        if any(row[:3] != res[0][:3] for row in res):
            raise ValueError('nondeterministic candidate')
        yield {'field': field, 'relative_bound': relative, 'absolute_bound': tolerance,
               'input_bytes': data.nbytes, 'compressed_bytes': size,
               'max_abs_error': max_error, 'rmse': rmse,
               'valid': bool(np.isfinite(max_error) and max_error <= tolerance),
               'encode_ns': int(statistics.median(row[3] for row in res)),
               'decode_ns': int(statistics.median(row[4] for row in res))}


def save(output, rows):
    if not rows:
        raise ValueError('empty evaluation split')
    with output.open('w', newline='') as dest:
        writer = csv.DictWriter(dest, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('encoder')
    parser.add_argument('stock_decoder')
    parser.add_argument('data_root', type=Path)
    parser.add_argument('split', choices=('dev', 'holdout', 'full'))
    parser.add_argument('variant', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--repeats', type=int, default=1)
    args = parser.parse_args()
    rows = list(run(library(args.encoder), library(args.stock_decoder), args.data_root,
                    args.split, json.loads(args.variant.read_text()), args.repeats))
    save(args.output, rows)
    return int(not all(row['valid'] for row in rows))


if __name__ == '__main__':
    sys.exit(main())
