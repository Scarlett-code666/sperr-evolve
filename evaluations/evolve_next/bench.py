"""Screen or verify SPERR variants with the unchanged upstream decoder."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pwe_search' / 'branches'))
from run import library, measure, save

ROOT = Path(__file__).resolve().parents[2]
MODES = {'pwe': 3, 'psnr': 2, 'bpp': 1}
QUALITY = {
    'pwe': ((0.01, 0.001, 0.0001), (0.001,)),
    'psnr': ((55, 70, 85), (70,)),
    'bpp': ((0.25, 0.75, 2.0), (0.75,)),
}
ENVIRONMENT = (
    'SPERR_COEFFICIENT_POLICY', 'SPERR_OUTLIER_POLICY',
    'SPERR_PSNR_RANGE_BLEND', 'SPERR_PSNR_STEP_SCALE', 'SPERR_BPP_ALLOCATION',
)


def volumes(data_root, split):
    manifest = json.loads((data_root / 'manifest.json').read_text())
    for item in (row for row in manifest if row['split'] == 'full'):
        data = np.memmap(data_root / item['file'], dtype=item['dtype'], mode='r',
                         shape=item['source_shape'])
        if split != 'full':
            depth, height, width = data.shape
            length = (72, 128, 176)
            start = (depth // 6, height // 5, 16) if split == 'dev' else (
                depth - length[0], height - length[1] - 24, width - length[2] - 16)
            region = tuple(slice(i, i + n) for i, n in zip(start, length))
            data = np.ascontiguousarray(data[region])
        span = float(np.max(data)) - float(np.min(data))
        if not np.isfinite(data).all() or not span:
            raise ValueError(f'invalid input {item["id"]}')
        yield item['id'].removesuffix('/full'), data, span


def resolved_shape(config, data):
    target = tuple(config.get('chunk_xyz', (32, 32, 32)))
    if config.get('orient'):
        # Mean absolute differences on a regular subsample in the original grid.
        # Adjacent pairs use distance one along the respective physical axis.
        scores = []
        for axis in (2, 1, 0):
            left = [slice(None, None, 8)] * 3
            right = left.copy()
            left[axis] = slice(0, -1, 8)
            right[axis] = slice(1, None, 8)
            delta = np.subtract(data[tuple(right)], data[tuple(left)], dtype=np.float64)
            scores.append(float(np.mean(np.abs(delta))))
        axes = sorted(range(3), key=lambda axis: (scores[axis], axis))
        lengths = sorted(target, reverse=config['orient'] == 'smooth-long')
        assigned = list(target)
        for axis, length in zip(axes, lengths):
            assigned[axis] = length
        target = tuple(assigned)
    return tuple(min(n, d) for n, d in zip(target, data.shape[::-1]))


def rate_search(encoder, decoder, data, shape, nominal, cap):
    """Find the highest measured PSNR at or below the full baseline stream size."""
    if cap is None:
        return measure(encoder, decoder, data, shape, nominal, mode=1), nominal, 1, 0
    n = data.size
    acceptable = []
    tried = set()
    quality = nominal
    lower, upper = 0.0, None
    total_time = 0
    used_quality = nominal
    for _ in range(8):
        if quality in tried:
            break
        tried.add(quality)
        used_quality = quality
        row = measure(encoder, decoder, data, shape, quality, mode=1)
        total_time += row[3]
        if row[0] <= cap:
            acceptable.append((row, quality))
            if cap - row[0] <= max(6, cap * 0.001):
                break
            lower = quality
        else:
            upper = quality
        proposed = max(0.00001, quality + (cap - row[0] - 2) * 8 / n)
        if upper is not None and not lower < proposed < upper:
            proposed = (lower + upper) / 2
        if proposed <= lower:
            proposed = 1.25 * lower
        quality = proposed
    if not acceptable:
        return row, used_quality, len(tried), total_time
    best, quality = min(acceptable, key=lambda result: (result[0][2], -result[0][0]))
    return best, quality, len(tried), total_time


def evaluate(encoder, decoder, samples, split, config, budgets):
    for name in ENVIRONMENT:
        os.environ.pop(name, None)
    if not set(config.get('environment', {})) <= set(ENVIRONMENT):
        raise ValueError('unknown encoder environment setting')
    os.environ.update(config.get('environment', {}))
    mode = config['mode']
    targets = QUALITY[mode][split == 'full']
    for field, data, span in samples:
        shape = resolved_shape(config, data)
        for target in targets:
            quality = target * span if mode == 'pwe' else target
            cap = budgets.get((field, float(target)))
            if mode == 'bpp':
                result, used, probes, search_ns = rate_search(encoder, decoder, data, shape,
                                                              quality, cap)
            else:
                result = measure(encoder, decoder, data, shape, quality, mode=MODES[mode])
                used, probes, search_ns = quality, 1, 0
            size, max_error, rmse, encode_ns, decode_ns = result
            psnr = 20 * math.log10(span / rmse) if rmse else math.inf
            valid = {
                'pwe': max_error <= quality, 'psnr': psnr >= target,
                'bpp': cap is None or size <= cap,
            }[mode]
            yield dict(field=field, mode=mode, target=target, encoder_quality=used,
                       chunk_x=shape[0], chunk_y=shape[1], chunk_z=shape[2], values=data.size,
                       compressed_bytes=size, cap_bytes=cap, actual_bpp=size * 8 / data.size,
                       max_abs_error=max_error, rmse=rmse, psnr_db=psnr, valid=valid,
                       encode_ns=encode_ns, decode_ns=decode_ns, probes=probes,
                       total_probe_encode_ns=search_ns)


def read_csv(file):
    with file.open(newline='') as raw:
        return list(csv.DictReader(raw))


def compare(rows):
    valid = all(row['valid'] for row in rows)
    size = sum(row['compressed_bytes'] for row in rows)
    mean_psnr = sum(row['psnr_db'] for row in rows) / len(rows)
    return f'{size} B, mean PSNR {mean_psnr:.4f} dB, valid={valid}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('encoder')
    parser.add_argument('stock_decoder')
    parser.add_argument('data_root', type=Path)
    parser.add_argument('split', choices=('dev', 'holdout', 'full'))
    parser.add_argument('candidates', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--budget', type=Path, help='baseline BPP CSV for this split')
    parser.add_argument('--commit', action='store_true')
    args = parser.parse_args()
    configs = json.loads(args.candidates.read_text())
    encoder, decoder = library(args.encoder), library(args.stock_decoder)
    budgets = {}
    if args.budget:
        budgets = {(row['field'], float(row['target'])): int(row['compressed_bytes'])
                   for row in read_csv(args.budget)}
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.split != 'full':
        samples = list(volumes(args.data_root, args.split))
    for config in configs:
        name = config['id']
        csv_file, json_file = (out / f'{name}.{suffix}' for suffix in ('csv', 'json'))
        if csv_file.exists() or json_file.exists():
            raise FileExistsError(csv_file)
        fields = volumes(args.data_root, args.split) if args.split == 'full' else samples
        rows = list(evaluate(encoder, decoder, fields, args.split, config, budgets))
        if budgets and config['mode'] == 'bpp' and any(row['cap_bytes'] is None for row in rows):
            raise ValueError('incomplete BPP baseline')
        save(csv_file, rows)
        json_file.write_text(json.dumps(config, indent=2) + '\n')
        summary = compare(rows)
        print(f'{name}: {summary}', flush=True)
        if args.commit:
            subprocess.run(['git', 'add', '--', str(csv_file), str(json_file)], cwd=ROOT, check=True)
            subprocess.run(['git', 'commit', '-qm', f'Experiment {name}: {summary}'],
                           cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
