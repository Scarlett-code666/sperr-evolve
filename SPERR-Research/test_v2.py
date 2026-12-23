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

def verify_streams():
    from campaign_v2 import read,Path
    from run import quality
    from allocation_v2 import rate_v2
    cfg=read(Path('datasets/v2-defaults.json'))
    for dtype in (np.float32,np.float64):
        for shape in ((21,29,37),(25,26,501)):
            x=rng.normal(size=shape).astype(dtype)
            span=float(x.max())-float(x.min())
            for n in (1,2):
                info,b,ref,prior=rate_v2(x,.75,cfg['B']['parent'],n)
                control=quality(x,1,.75,None,None,'B',cfg['B']['parent'])
                assert control['rmse']==prior['rmse']
                y,_=decode(stock,b,x,n)
                assert stats(x,y,span)['rmse']==info['rmse']<=min(prior['rmse'],ref['rmse'])
                assert .999*math.floor(x.size*.75/8)<=len(b)<=math.floor(x.size*.75/8)
                a,ab=quality_v2(x,70,cfg['A']['group'],cfg['A']['parent'],n)
                assert a['ok'] and len(a['probes'])<=11
                y,_=decode(stock,ab,x,n)
                assert 70<=stats(x,y,span)['psnr']<=70.1
                if n==1:streams=b,ab
                else:assert streams==(b,ab)
    print('V2 original decoder, budget, parent equivalence and thread checks passed')
verify_streams()
