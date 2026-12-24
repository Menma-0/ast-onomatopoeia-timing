"""Check the distribution of submitted forms per unique listener and recording."""
from pathlib import Path
from collections import Counter
import sys,csv,json
import pandas as pd
from duration_check import eligible
cache,phones,out=map(Path,sys.argv[1:])
data=pd.read_csv(cache/'base.csv')
peak=eligible(data[data.reliable_peak])
result={}
for name,x in [('full',data),('peak',peak)]:
    counts=Counter()
    usable=Counter()
    ids=set()
    for s in x.sound_id:
        with (phones/(s+'.ono')).open(encoding='utf-8-sig') as f:
            for row in csv.reader(f):
                if not row: continue
                worker,rid,tokens,rating=row
                ids.add(worker)
                counts[(s,int(worker))]+=1
                if any(t.removesuffix(':') in ('a','i','u','e','o') for t in tokens.split()):
                    usable[(s,int(worker))]+=1
    a=dict(submitted=sorted(Counter(counts.values()).items()),identifiable=sorted(Counter(usable.values()).items()),pairs=len(counts),eligible_pairs=len(usable),total=counts.total(),eligible_total=usable.total(),listeners=len(ids))
    result[name]=a
    print(name,a)
(out/'response_counts.json').write_text(json.dumps(result,indent=2)+'\n')
