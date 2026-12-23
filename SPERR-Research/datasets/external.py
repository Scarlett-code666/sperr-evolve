"""Pinned validation slabs. Fetch byte ranges without reading the field for selection."""
from urllib.request import Request,urlopen
import csv,hashlib
from pathlib import Path
# family, revision, remote C-order data, XYZ dimensions of leading slab, type, full length
specs=[
 ('s3d','65350dbf8f4708ae6030af696e0ed28ea883d9a9','s3d/stat_planar.1.1000E-03.field.d64',500,500,16,'f64',11000000000),
 ('exafel','2dad783ecbc68c744bd60db82c280a9f4ba82f32','130x1480x1552/SDRBENCH-EXAFEL-data-130x1480x1552.f32',1552,1480,10,'f32',1194419200),
 ('basilisk-turbulence','8fce886decb12b9b15b283203260129c6fe22910','basilisk/u_1024x1024x1501Re10k.f32',1024,1024,12,'f32',6295650304)]
rows=[]
manifest=Path('datasets/external.csv')
with manifest.open(newline='') as f:
    expected={r['family']:r for r in csv.DictReader(f)}
for family,rev,remote,x,y,z,dtype,total in specs:
    url=f'https://huggingface.co/datasets/sdrbench/{family}/resolve/{rev}/{remote}'
    path=Path('datasets')/(family+'.'+dtype)
    n=x*y*z*(4 if dtype=='f32' else 8)
    if not path.exists():
        req=Request(url,headers={'Range':f'bytes=0-{n-1}'})
        with urlopen(req,timeout=60) as response:
            if response.status!=206 or response.headers.get('Content-Range')!=f'bytes 0-{n-1}/{total}':
                raise ValueError('Invalid range response')
            data=response.read(n+1)
        if len(data)!=n: raise ValueError('short read')
        path.write_bytes(data)
    if path.stat().st_size!=n: raise ValueError(path)
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    if sha!=expected[family]['sha256'] or url!=expected[family]['source']:
        raise ValueError('external sample or version changed')
    print(family,n,sha,flush=True)
    rows.append([family,path.name,x,y,z,dtype,sha,path.as_posix(),url])
