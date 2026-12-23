from pathlib import Path
from urllib.request import urlopen,Request
import json,hashlib
spec=[('cesm-atm','461ce06b8ae6e00a3192b3c1d523d3e4c8668901','26x1800x3600/T_1_26_1800_3600.f32',3600,1800,4,10,'f32'),('qmcpack','dff84aa6ddf69005ab349fe40a1882a1af0da5e5','115x69x69x288/einspline_115_69_69_288.f32',288,69,69,0,'f32'),('nwchem','5263287b2bb37acd19ee13742d3c34e0da9c46d5','nwchem/631-tst.bin.d64',512,256,64,0,'f64')]
for family,rev,name,x,y,z,offset,dt in spec:
 try:
  root=f'https://huggingface.co/datasets/sdrbench/{family}/resolve/{rev}/'
  records=[json.loads(s) for s in urlopen(root+'files.jsonl',timeout=45).read().decode().splitlines()]
  r=next((r for r in records if r['path']==name),None)
  if not r: print(family,[s['path'] for s in records[:10]]);continue
  print(r,flush=True)
  width=4 if dt=='f32' else 8
  start=offset*y*x*width
  size=z*y*x*width
  req=Request(root+name,headers={'Range':f'bytes={start}-{start+size-1}'})
  with urlopen(req,timeout=90) as response:
   assert response.status==206 and response.headers['Content-Range']==f"bytes {start}-{start+size-1}/{r['bytes']}"
   data=response.read(size+1)
  assert len(data)==size
  path=Path(f'datasets/{family}.{dt}')
  if path.exists() and path.read_bytes()!=data:raise ValueError('changed data')
  path.write_bytes(data)
  print(family,hashlib.sha256(data).hexdigest(),flush=True)
 except Exception as e: print(family,repr(e),flush=True)
