from research_v2 import *
v2.check_transform.argtypes=[C.c_void_p,C.c_size_t,C.c_size_t,C.c_size_t,C.c_int]
rng=np.random.default_rng(805)
for shape in ((16,16,16),(21,29,17),(45,69,81),(12,180,360),(48,96,96),(98,256,256)):
 x=rng.normal(size=shape); y=rng.normal(size=shape)
 sx=x.copy(); ty=y.copy()
 for a,d in [(sx,0),(ty,1)]:v2.check_transform(a.ctypes.data,*shape[::-1],d)
 u=np.sum(sx*y); v=np.sum(ty*x)
 print(shape,abs(u-v)/(1+abs(u)))
 assert np.isclose(u,v,rtol=1e-10,atol=1e-10)
