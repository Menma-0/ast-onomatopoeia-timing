"""Whole-type and whole-family deletion for duration contrasts, and peak analysis denominators."""
from pathlib import Path
import sys,re,json,csv
import pandas as pd
import numpy as np
from duration_check import eligible,run
cache,phones,out=map(Path,sys.argv[1:])
data=pd.read_csv(cache/'base.csv')
assert len(data)==4352
rows=[]
for item in ['H1','H4']:
    s=eligible(data if item=='H1' else data[data['onsets_0.20']==1])
    ref=run(s,item,'full')['D']
    for scope,v in [('type',s.source_type),('family',s.source_type.map(lambda x:re.sub(r'\d+$','',x).replace('c1/bells','c1/bell')))]:
        for name in sorted(set(v)):
            row=run(s[v.ne(name)],item,'full')
            rows.append(dict(test=item,scope=scope,omitted=name,full_D=ref,change=row['D']-ref,**{k:row[k] for k in ['groups','n','W','B','D','D_lo','D_hi']}))
a=pd.DataFrame(rows)
a.to_csv(out/'duration_deletions.csv',index=False)
for (item,scope),part in a.groupby(['test','scope']):
    z=part.loc[part.change.abs().idxmax()]
    print(item,scope,len(part),part.D.min(),part.D.max(),z.omitted,z.change,'spanning 0',sum((part.D_lo<=0)&(part.D_hi>=0)))
peak=eligible(data[data.reliable_peak])
assert len(peak)==3036
n=total=0
pairs=set()
for sid in peak.sound_id:
    with (phones/(sid+'.ono')).open(encoding='utf-8-sig') as f:
        for row in csv.reader(f):
            if not row: continue
            worker,rid,tokens,rating=row
            total+=1
            if any(t.removesuffix(':') in ('a','i','u','e','o') for t in tokens.split()):
                pairs.add((sid,int(worker)))
                n+=1
w=pd.read_csv(cache/'workers.csv')
w=w[w.sound_id.isin(peak.sound_id)].dropna(subset=list('aiueo'))
assert set(zip(w.sound_id,w.worker_id.astype(int)))==pairs and len(pairs)==len(w)
t=dict(recordings=len(peak),types=peak.source_type.nunique(),responses=total,eligible_responses=n,eligible_pairs=len(pairs),listeners=len({j for i,j in pairs}))
print(t)
(out/'peak_denominators.json').write_text(json.dumps(t,indent=2)+'\n')
