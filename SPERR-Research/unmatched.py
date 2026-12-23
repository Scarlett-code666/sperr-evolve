"""Keep exhausted calibrations outside the paired data and verify their last stream."""
from matrix import plan
from validate import *

def read_json(path):
    return json.loads(path.read_text(encoding='utf8'))

def exceptions():
    for batch in ('cross','external'):
        for row,choice,mode,t,folder,variants in plan(batch):
            p=folder/'anchor.json'
            if not p.exists():continue
            base=read_json(p)
            if mode==2 and not base['ok'] and base.get('reason')=='unmatched' and len(base['probes'])==12:
                yield row,choice,base,Path('results/unmatched')/folder.relative_to('results'),variants

def verify():
    for row,choice,base,folder,variants in exceptions():
        if Path('results/STOP').exists():return
        print('Off-target verification only:',row['field'],base['target'],flush=True)
        lock(folder,'anchor.json',base)
        lock(folder,'assignment.json',choice)
        x=load(row)
        # The baseline search is over. Replay its last request without any adjustment.
        ref=base['probes'][-1]
        stream,_=encode(stock,x,2,ref['request'])
        y,_=decode(stock,stream,x)
        span=float(x.max())-float(x.min())
        if len(stream)!=ref['bytes'] or stats(x,y,span)['rmse']!=ref['rmse']:
            raise ValueError('last reconstruction changed')
        del y
        for name in variants[1:]:
            dst=folder/(name+'.json')
            if dst.exists():continue
            if name=='A':
                result,_=calibrate(x,2,base['target'],choice['A']['config'])
            else:
                variant,nt=name.split('-t')
                cfg=choice.get(variant,{}).get('config')
                result=timing(x,2,ref,stream,cfg,int(nt),7)
            emit(dst,result)
        del x

def diagnosed():
    keys=set()
    for row,choice,base,folder,variants in exceptions():
        if any(not (folder/(k+'.json')).exists() for k in variants+['assignment']):continue
        if read_json(folder/'assignment.json')!=choice or read_json(folder/'anchor.json')!=base:continue
        a=read_json(folder/'A.json')
        if not 1<=len(a['probes'])<=12 or (not a['ok'] and a.get('reason')!='unmatched'):continue
        if a['ok'] and not base['target']<=a['psnr']<=base['target']+.1:continue
        for k in variants[2:]:
            d=read_json(folder/(k+'.json'))
            if not (d['ok'] and d['byte_exact'] and d['value_exact'] and d['reps']==7 and
                    d['scheme']==read_json(Path('results/timing-scheme.json')) and
                    [v['rep'] for v in d['trials']]==list(range(-2,7))):break
        else:
            keys.add((folder.relative_to('results/unmatched').parts[0],row['family'],row['field'],2,base['target']))
    return keys

def evaluated(ledger):
    checked=diagnosed()
    return bool(ledger) and all(r['state']=='matched' or (
        r['state'] in ('failed','anchor_failed') and
        (r['batch'],r['family'],r['field'],r['mode'],r['target']) in checked) for r in ledger)

if __name__=='__main__':verify()
