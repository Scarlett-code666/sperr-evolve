"""Explicit validation design. A missing anchor cannot silently remove a case."""
from pathlib import Path
from validate import manifest, physical, select_configs

POINTS={2:(55.,65.,70.,75.,85.),1:(.25,.5,.75,1.,2.)}
PRIMARY={2:70.,1:.75}

def plan(batch):
    cores=physical()
    rows=manifest('datasets/'+('manifest' if batch=='cross' else 'external')+'.csv')
    for row in rows:
        choice=select_configs(row['family'] if batch=='cross' else 'final')
        for mode,targets in POINTS.items():
            for t in targets:
                directory=Path('results',batch,row['family'],row['field'],'P' if mode==2 else 'R',str(t))
                variants=['anchor','A' if mode==2 else 'B','stock-t1','Ccpu-t1','Cgpu-t1']
                if t==PRIMARY[mode]:
                    for n in sorted({n for n in (2,4,8,cores) if 1<n<=cores}):
                        variants.extend([f'stock-t{n}',f'Ccpu-t{n}'])
                yield row,choice,mode,t,directory,variants

def coverage(measurements):
    lookup={(r['batch'],r['family'],r['field'],r['mode'],r['target'],r['variant']):r
            for r in measurements}
    for batch in ('cross','external'):
        for row,choice,mode,t,_,variants in plan(batch):
            key=batch,row['family'],row['field'],mode,t
            for name in variants:
                base=lookup.get((*key,'anchor'))
                r=lookup.get((*key,name))
                if base and not base['ok'] and name!='anchor':
                    state='anchor_failed'
                elif not r:
                    state='pending'
                elif not r['ok']:
                    state='failed'
                else:
                    state='matched'
                yield dict(batch=batch,family=row['family'],field=row['field'],mode=mode,
                           target=t,variant=name,configuration=choice.get(name.split('-')[0],{}).get('id','stock'),
                           state=state,reason=(r or base or {}).get('reason',''))
