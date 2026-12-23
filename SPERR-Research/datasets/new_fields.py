"""Fetch only the three pinned byte ranges. No network access for verified local copies."""
import csv
import hashlib
from pathlib import Path
from urllib.request import Request,urlopen

# Raw storage order. QMCPACK selects one member of a 4D array. NWChem is a
# contiguous 1D sequence deliberately reshaped for a non-spatial stress test.
sources={
    'cesm-atm':('461ce06b8ae6e00a3192b3c1d523d3e4c8668901','26x1800x3600/T_1_26_1800_3600.f32',259200000,673920000),
    'qmcpack':('dff84aa6ddf69005ab349fe40a1882a1af0da5e5','115x69x69x288/einspline_115_69_69_288.f32',0,630737280),
    'nwchem':('5263287b2bb37acd19ee13742d3c34e0da9c46d5','nwchem/631-tst.bin.d64',0,823625984)
}

def fetch(row):
    family=row['family']
    rev,name,start,total=sources[family]
    url=f'https://huggingface.co/datasets/sdrbench/{family}/resolve/{rev}/{name}'
    path=Path(row['path'])
    n=int(row['x'])*int(row['y'])*int(row['z'])*(4 if row['dtype']=='f32' else 8)
    if path.exists():
        data=path.read_bytes()
    else:
        req=Request(url,headers={'Range':f'bytes={start}-{start+n-1}'})
        with urlopen(req,timeout=100) as response:
            if response.status!=206 or response.headers['Content-Range']!=f'bytes {start}-{start+n-1}/{total}':
                raise ValueError('Unexpected HTTP byte range')
            data=response.read(n+1)
    if len(data)!=n or hashlib.sha256(data).hexdigest()!=row['sha256']:
        raise ValueError(f'Incorrect data for {family}')
    if not path.exists():
        with path.open('xb') as f:f.write(data)
    print(family,n,'verified')

if __name__=='__main__':
    with open('datasets/holdout-v2.csv',encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):fetch(row)
