"""Holdout assignment is frozen before evaluating fields. No field-specific tuning."""
from run import manifest,load,emit,Path,json,hashlib,calibrate,quality
from validate import select_configs,lock
from research_v2 import match,quality_v2
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,sys,time

root=Path('results/v2')
def read(p):return json.loads(p.read_text(encoding='utf8'))
def cases():
    return [(batch,r) for batch,file in [('cross','manifest'),('replay','external'),('new','holdout-v2')]
            for r in manifest(f'datasets/{file}.csv')]

def evaluate(job):
    batch,row,track,threads,config=job
    out=root/batch/row['family']/row['field']/track
    targets=[70.,55.,65.,75.,85.] if track=='A' else [.75,.25,.5,1.,2.]
    x=None
    for t in targets:
        p=out/(str(t)+'.json')
        if p.exists():continue
        if x is None:x=load(row)
        parent=config['parent']
        previous=Path('results',('external' if batch=='replay' else batch),row['family'],row['field'],'P' if track=='A' else 'R',str(t))
        if track=='A':
            ref,_=match(x,t,None,threads)
            prior,_=match(x,t,parent,threads)
            v,stream=quality_v2(x,t,config['group'],parent,threads)
        else:
            from allocation_v2 import rate_v2
            v,stream,ref,prior=rate_v2(x,t,parent,threads)
        record=dict(batch=batch,row=row,track=track,target=t,stock=ref,v1=prior,v2=v,threads=threads,
                    stream_sha256=hashlib.sha256(stream).hexdigest() if stream else None)
        if batch!='new':
            for k,f in [('old_stock','anchor'),('old_v1',track)]:
                file=previous/(f+'.json')
                if file.exists():
                    a=read(file)
                    record[k]={key:a.get(key) for key in ('ok','bytes','psnr','rmse')}
        emit(p,record)
        print(p,ref['ok'],prior['ok'],v['ok'],round(v['wall'],1),flush=True)
    return row['field']

def run(track,workers,threads):
    if track=='B':sys.path.insert(0,'EXP02-Bitrate')
    ranking=read(root/'screen/ranking.json')['selected']
    selected={}
    for fold,entry in ranking.items():
        selected[fold]=dict(parent=select_configs(fold)[track]['config'])
        if track=='A':selected[fold].update(group=entry['config'],id=entry['id'])
    paths=['research_v2.py','campaign_v2.py','datasets/holdout-v2.csv','build/v2/research.dll','build/stock.dll']
    if track=='B':paths+=['EXP02-Bitrate/allocation_v2.py','EXP02-Bitrate/allocation.py']
    hashes={k:hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in paths}
    lock(root,'freeze-'+track+'.json',dict(hashes=hashes,assignments=selected,threads=threads,cases=cases_as_lists()))
    jobs=[(b,r,track,threads,selected[r['family'] if b=='cross' else 'final']) for b,r in cases()]
    with ProcessPoolExecutor(workers) as pool:
        for task in as_completed([pool.submit(evaluate,j) for j in jobs]):print('finished',task.result(),flush=True)

def cases_as_lists():return [list(c) for c in cases()]
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('track',choices=['A','B'])
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--threads',type=int,default=4)
    args=parser.parse_args()
    run(args.track,args.workers,args.threads)
