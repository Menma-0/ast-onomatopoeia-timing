"""Compare regenerated aggregate tables. Input files stay local."""
import json
import math
import sys
from pathlib import Path
import pandas as pd

def compare(ref,got,key):
    if isinstance(ref,dict):
        if got.keys()!=ref.keys():
            raise AssertionError(f"{key} fields differ: {got.keys() ^ ref.keys()}")
        for k in ref:
            compare(ref[k],got[k],key+'/'+k)
    elif isinstance(ref,list):
        if len(got)!=len(ref):raise AssertionError(key)
        for j,(a,b) in enumerate(zip(ref,got)):
            compare(a,b,key+'/'+str(j))
    elif isinstance(ref,float):
        if not math.isclose(ref,got,rel_tol=1e-6,abs_tol=1e-8):
            raise AssertionError(f"{key}: {ref} vs {got}")
    elif ref!=got:
        raise AssertionError(f"{key}: {ref} vs {got}")

def main(out):
    root=Path(__file__).resolve().parents[1]
    n=0
    for folder in ['base','results']:
        for p in sorted((root/folder).iterdir()):
            if p.suffix not in {'.json','.csv'} or p.name=='primary_sound_ids.json':continue
            q=out/folder/p.name
            if p.suffix=='.csv':
                pd.testing.assert_frame_equal(pd.read_csv(p),pd.read_csv(q),rtol=1e-6,atol=1e-8)
            else:
                a,b=(json.loads(i.read_text(encoding='utf-8')) for i in (p,q))
                if q.name=='alignment.json': b.pop('illustration')
                if p.name=='reference_results.json':
                    a.pop('environment');b.pop('environment')
                compare(a,b,p.name)
            n+=1
            print("OK",p.name)
    print(n,"tables checked.")

if __name__=='__main__':
    main(Path(sys.argv[1]))
