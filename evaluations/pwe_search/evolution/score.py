"""Score a compiled encoder on the same cases, decoding every stream with upstream."""
import csv
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import fields, library, roundtrip

baseline, encoder, output, split = sys.argv[1:5]
aerod = sys.argv[5] if len(sys.argv) > 5 else None
dec, enc = library(baseline), library(encoder)
with open(output, 'w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['field', 'region', 'relative_eb', 'bytes', 'max_error_over_bound', 'rmse'])
    for field, region, data in fields(split, aerod, split != 'dev'):
        span = float(np.ptp(data.astype('float64')))
        for rel in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
            tol = span * rel if span else rel
            n, err, rmse, _, _ = roundtrip(enc, dec, data, tol)
            writer.writerow((field, region, rel, n, err / tol, rmse))
