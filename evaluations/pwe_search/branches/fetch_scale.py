from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess
import tempfile

root = Path(__file__).resolve().parent
url = ("https://hf-mirror.com/datasets/sdrbench/scale-letkf/resolve/main/"
       "98x1200x1200/T-98x1200x1200.f32?download=true")
x = 1200
y0, y1 = 432, 520
layers = range(32, 64)


def fetch(z):
    first = (z * 1200 + y0) * x * 4
    last = (z * 1200 + y1) * x * 4 - 1
    with tempfile.TemporaryDirectory(dir=root) as part:
        dest = Path(part) / 'layer'
        headers = Path(part) / 'headers'
        subprocess.run(['curl', '-fLsS', '--retry', '3', '--max-time', '70',
                        '-D', str(headers), '-r', f'{first}-{last}',
                        f'{url}&slab={z}', '-o', str(dest)], check=True)
        expected = f'content-range: bytes {first}-{last}/564480000'
        if expected not in headers.read_text().lower() or dest.stat().st_size != last - first + 1:
            raise ValueError(f'invalid HTTP range for layer {z}')
        return dest.read_bytes()


with ThreadPoolExecutor(max_workers=8) as pool:
    with (root / 'scale-band.partial').open('wb') as out:
        for data in pool.map(fetch, layers):
            out.write(data)
(root / 'scale-band.partial').rename(root / 'scale-band.raw')
