"""Run one round and commit a reproducible record for each evaluated candidate."""
import argparse
import csv
import itertools
import json
from pathlib import Path
import subprocess

from run import library
from run import run, save


def shapes(first, results):
    if first:
        return [{'chunk_xyz': x} for x in (
            [16, 16, 16], [24, 24, 24], [40, 40, 40], [48, 48, 48], [64, 64, 64],
            [96, 80, 48], [64, 32, 16], [32, 64, 16], [64, 64, 16],
            [64, 32, 32], [32, 64, 32], [32, 32, 48])]
    leader = results[0][1]['chunk_xyz']
    seen = {tuple(config['chunk_xyz']) for _, config in results}
    seen.add((32, 32, 32))
    options = []
    for center in [leader, *[c['chunk_xyz'] for _, c in results[1:5]]]:
        for dim, step in itertools.product(range(3), (-8, 8, -16, 16)):
            candidate = center.copy()
            candidate[dim] += step
            key = tuple(candidate)
            if (key not in seen and all(8 <= n <= cap for n, cap in zip(key, (96, 80, 48)))):
                seen.add(key)
                options.append({'chunk_xyz': candidate})
    return options


def policies(direction, first, results, generation):
    if direction == 'outlier':
        name = 'SPERR_OUTLIER_POLICY'
        coarse = (0.45, 0.65, 0.82, 0.97)
        scale = 0.07 if generation == 2 else 0.025
        minimum, maximum = 0.05, 0.99
    else:
        name = 'SPERR_COEFFICIENT_POLICY'
        coarse = (0.65, 0.90, 1.15, 1.45)
        scale = 0.13 if generation == 2 else 0.045
        minimum, maximum = 0.505, 2.8
    if first:
        pairs = itertools.product(range(1, 4), coarse)
    else:
        leaders = {}
        for _, candidate in results:
            family, threshold = candidate['environment'][name].split(':')
            leaders.setdefault(int(family), float(threshold))
        pairs = ((family, round(threshold + offset * scale, 6))
                 for offset in (-1, 1, -2, 2, -3, 3, -4, 4, -5, 5)
                 for family, threshold in leaders.items())
    tested = {config['environment'][name] for _, config in results}
    return [{'environment': {name: f'{family}:{threshold:g}'}}
            for family, threshold in pairs
            if minimum <= threshold <= maximum and f'{family}:{threshold:g}' not in tested]


def prior_candidates(path):
    results = []
    for report in path.glob('g*/*.csv'):
        with report.open() as source:
            rows = list(csv.DictReader(source))
        if rows and all(row['valid'] == 'True' for row in rows):
            count = sum(int(row['compressed_bytes']) for row in rows)
            config = json.loads(report.with_suffix('.json').read_text())
            results.append((count, config))
    return sorted(results, key=lambda item: item[0])


def commit(root, files, message):
    subprocess.run(['git', 'add', '--', *map(str, files)], cwd=root, check=True)
    subprocess.run(['git', 'commit', '-qm', message], cwd=root, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('direction', choices=('geometry', 'outlier', 'coefficient'))
    parser.add_argument('generation', type=int, choices=(1, 2, 3))
    parser.add_argument('encoder')
    parser.add_argument('decoder')
    parser.add_argument('data_root', type=Path)
    parser.add_argument('--results', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    parent = args.results.resolve()
    current = parent / f'g{args.generation}'
    if current.exists():
        raise FileExistsError(current)
    first = args.generation == 1
    past = prior_candidates(parent)
    count = 12 if first else (12 if args.direction == 'geometry' and args.generation == 2
                             else 11 if args.generation == 2 else 10)
    candidates = (shapes(first, past) if args.direction == 'geometry'
                  else policies(args.direction, first, past, args.generation))
    candidates = candidates[:count]
    if len(candidates) != count:
        raise ValueError(f'expected {count} settings, got {len(candidates)}')
    current.mkdir(parents=True)
    encoder, decoder = library(args.encoder), library(args.decoder)
    if first:
        metadata = parent / 'seed.json'
        baseline = parent / 'seed.csv'
        metadata.write_text('{}\n')
        save(baseline, list(run(encoder, decoder, args.data_root, 'dev', {})))
        commit(root, (metadata, baseline), 'Measure the seed on four development samples')
    for idx, config in enumerate(candidates, start=1):
        name = f'{idx:02}'
        metadata, report = current / f'{name}.json', current / f'{name}.csv'
        rows = list(run(encoder, decoder, args.data_root, 'dev', config))
        save(report, rows)
        metadata.write_text(json.dumps(config, indent=2) + '\n')
        size = sum(row['compressed_bytes'] for row in rows)
        valid = all(row['valid'] for row in rows)
        label = f'G{args.generation}/{name}'
        print(label, config, size, valid, flush=True)
        commit(root, (metadata, report), f'{args.direction} {label}: {size} B, valid={valid}')


if __name__ == '__main__':
    main()
