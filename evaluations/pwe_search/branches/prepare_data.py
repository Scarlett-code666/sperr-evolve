"""Download and SHA-256 check SDRBench fields, then materialize benchmark regions."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


def digest(file):
    with file.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_root', type=Path)
    parser.add_argument('--mirror', default='https://huggingface.co')
    args = parser.parse_args()
    root = args.data_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest = Path(__file__).with_name('datasets.json')
    rows = json.loads(manifest.read_text())
    fields = {}
    for row in rows:
        if row['split'] != 'full':
            continue
        path = root / row['file']
        checksum = row['source_sha256']
        if not path.exists():
            url = row['source'].replace('https://huggingface.co', args.mirror.rstrip('/'), 1)
            temporary = path.with_suffix(path.suffix + '.partial')
            subprocess.run(['curl', '-fLsS', '--retry', '3', '-o', str(temporary), url], check=True)
            if digest(temporary) != checksum:
                raise ValueError(f'Download checksum mismatch for {url}')
            temporary.rename(path)
        elif digest(path) != checksum:
            raise ValueError(f'Checksum mismatch for existing file {path}')
        fields[row['source']] = path
    for row in rows:
        source = fields[row['source']]
        dest = root / row['file']
        if dest == source:
            continue
        if not dest.exists():
            region = tuple(slice(offset, offset + n)
                           for offset, n in zip(row['source_zyx_offset'], row['shape']))
            volume = np.memmap(source, dtype=row['dtype'], mode='r', shape=row['source_shape'])
            temporary = dest.with_suffix(dest.suffix + '.partial')
            volume[region].tofile(temporary)
            if digest(temporary) != row['sample_file_sha256']:
                raise ValueError(f'Region checksum mismatch for {dest}')
            temporary.rename(dest)
        elif digest(dest) != row['sample_file_sha256']:
            raise ValueError(f'Checksum mismatch for existing file {dest}')
    (root / 'manifest.json').write_text(manifest.read_text())


if __name__ == '__main__':
    main()
