"""Front end for adaptive variants on volumes containing constant chunks."""
from adaptive import adaptive
from focused import focused
from pruned import pruned
from benchmark.codec import now

def run_variant(x,t,parent,threads,variant):
    start=now()
    cfg=dict(parent)
    attempts=0
    while True:
        attempts+=1
        try:
            if variant in ('pruned','focused'):
                f=pruned if variant=='pruned' else focused
                info,b=f(x,t,cfg,threads)
            elif variant in ('adaptive','aligned'):
                info,b=adaptive(x,t,cfg,threads,align=variant=='aligned')
            else:raise ValueError('unknown variant')
        except ValueError as exc:
            # The source encoder gives a constant chunk almost no bytes.
            # Extend only the source, never the final allocation or the cap.
            if str(exc)!='unattainable budget' or cfg['over']*t>=32:raise
            cfg['over']*=2
            continue
        info.update(source_attempts=attempts,source_over=cfg['over'],wall=now()-start)
        return info,b
