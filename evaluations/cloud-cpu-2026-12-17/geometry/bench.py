import csv, ctypes as c, hashlib, itertools, random, statistics, sys, time
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent; DATA=Path(sys.argv[1]); lib=c.CDLL(str(P/'libSPERR.so'))
ptr=c.c_void_p; s=c.c_size_t; i=c.c_int; ps=c.POINTER(s)
lib.sperr_comp_3d.argtypes=[ptr,i,*[s]*6,i,c.c_double,s,c.POINTER(ptr),ps]
lib.sperr_decomp_3d.argtypes=[ptr,s,i,s,ps,ps,ps,c.POINTER(ptr)]
lib.sperr_comp_3d.restype=lib.sperr_decomp_3d.restype=i
free=c.CDLL(None).free;free.argtypes=[ptr];free.restype=None
sha={'Pf48':'aeab396bf9c565544880ddeb665a4d98f9aeb65619a869adfea3936b46c2aff3','TCf48':'d170a0ce36a3eeb2f86598726d60cb1b5cc84cabdc76e036203eda994b213e31'}
def field(name):
 f=DATA/(name+'.bin.f32')
 with f.open('rb') as h:assert hashlib.file_digest(h,'sha256').hexdigest()==sha[name]
 return np.memmap(f,mode='r',dtype='<f4',shape=(100,500,500))
def run(x,g,eb,check):
 n=s();p=ptr()
 start=time.perf_counter_ns()
 rc=lib.sperr_comp_3d(x.ctypes.data,1,*x.shape[::-1],*g,3,eb*0.9999,1,c.byref(p),c.byref(n))
 dt=time.perf_counter_ns()-start
 try:
  assert rc==0,(g,rc)
  if not check:return n.value,dt,None
  y=ptr(); dims=[s() for _ in range(3)]
  try:
   rc=lib.sperr_decomp_3d(p,n.value,1,1,*(c.byref(v) for v in dims),c.byref(y))
   assert rc==0 and tuple(v.value for v in dims)==x.shape[::-1],(g,rc)
   a=np.ctypeslib.as_array(c.cast(y,c.POINTER(c.c_float)),shape=(x.size,)).reshape(x.shape)
   err=max(float(np.max(np.abs(a[j].astype('f8')-x[j]))) for j in range(len(x)))
   assert err<=eb,(g,err,eb)
   return n.value,dt,err
  finally:free(y)
 finally:free(p)
a=(64,64,64); b=(128,96,32)
candidates=[a,*itertools.permutations(b),(96,96,48),(128,128,64)]
pr=field('Pf48')
x=np.ascontiguousarray(pr[:,128:384,56:440])
with (P/'raw.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['stage','field','data_shape_zyx','chunk_xyz','abs_error_bound','round','order','bytes','encode_ns','max_abs_error'])
 eb=(float(x.max())-float(x.min()))*1e-3
 d={}
 for g in candidates:
  n,t,err=run(x,g,eb,True);d[g]=n
  w.writerow(['dev','Pf48-crop',x.shape,g,eb,0,'screen',n,t,err]);f.flush()
 winner=min(candidates,key=d.get)
 print('dev selection:',winner,d,flush=True)
 # Verify selected geometry (plus both pre-existing baselines where distinct).
 x=np.ascontiguousarray(field('TCf48'));eb=(float(x.max())-float(x.min()))*1e-3
 geoms=list(dict.fromkeys([a,b,winner]))
 verified={g:run(x,g,eb,True) for g in geoms};results={g:[] for g in geoms}
 orders=list(itertools.permutations(geoms));random.Random(61217).shuffle(orders)
 for rnd,order in enumerate(orders):
  for g in order:
   n,t,_=run(x,g,eb,False);assert n==verified[g][0]
   results[g].append(t)
   w.writerow(['validation','TCf48-full',x.shape,g,eb,rnd,';'.join(map(str,order)),n,t,verified[g][2]])
   f.flush()
 for g in geoms:print('TCf48 full',g,'bytes',verified[g][0],'median_seconds',statistics.median(results[g])/1e9,'max_error',verified[g][2],'abs_bound',eb,flush=True)
