"""Same input for each request in a bounded search. No state across volumes."""
import ctypes as C
import importlib.util
from pathlib import Path
from threading import Lock
import math

import research_v2 as original
from benchmark.codec import library,now

# Use a private copy of the frozen search so ordinary V2 calls cannot see
# this session's native cache, solver or encoder settings.
spec=importlib.util.spec_from_file_location('_probe_driver',Path(original.__file__))
driver=importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)
native=library('probes/codec')
native.configure.argtypes=original.v2.configure.argtypes
native.configure.restype=None
native.begin_volume.argtypes=[C.c_size_t]
native.begin_volume.restype=C.c_size_t
driver.v2=native
guard=Lock()

def pareto(errors,lengths,bound):
    """Keep the cheapest prefix at every distinct SSE, with a bounded fallback."""
    baseline=original.multiple_choice(errors,lengths,bound)
    # Do not exchange even a small amount of quality for a solver win.
    if baseline:bound=min(bound,baseline[0])
    states=[(0.,0,())]
    for ds,rs in zip(zip(*errors),zip(*lengths)):
        if len(states)*len(ds)>60000:return baseline
        candidates=sorted((d+di,r+ri,p+(i,)) for d,r,p in states
                          for i,(di,ri) in enumerate(zip(ds,rs)) if d+di<=bound)
        states=[]
        fewest=math.inf
        for d,r,p in candidates:
            if r<fewest:
                states.append((d,r,p))
                fewest=r
    if not states or (baseline and states[-1][1]>=baseline[1]):return baseline
    return states[-1]

def search(x,target,cfg,threads=1,*,polish=False):
    if any(not c['mask']&1 for c in (cfg['group'],cfg['parent'])):
        raise ValueError('global step required')
    with guard:
        start=now()
        blocks=driver.Blocks(x)
        native.begin_volume(blocks.n)
        try:
            driver.multiple_choice=pareto if polish else original.multiple_choice
            info,stream=driver.quality_v2(x,target,cfg['group'],cfg['parent'],threads)
            initial=info.get('bytes')
            if polish and blocks.n==1 and info['ok']:
                # In a single block there is no allocation search. Spend
                # remaining probes on alternative neighborhood penalties.
                probes=info['probes']
                center=probes[info['choice'][0]]['request']
                for multiplier in (.5,1.5,2.):
                    spare=11-len(probes)
                    if spare<=0:break
                    group=dict(cfg['group'],a=multiplier*cfg['group']['a'])
                    alt,b=driver.match(x,target,group,threads,limit=min(3,spare),initial=center)
                    probes.extend(dict(p,arm='polish',strength=group['a']) for p in alt['probes'])
                    if alt['ok'] and alt['bytes']<info['bytes'] and alt['rmse']<=info['rmse']:
                        stream=b
                        for name in ('bytes','psnr','rmse','max_error','nrmse'):info[name]=alt[name]
                        info['choice']=(len(probes)-1,)
        finally:
            hits=native.begin_volume(0)
        info.update(hits=hits,wall=now()-start,initial_bytes=initial,polish=polish)
        return info,stream
