"""Locally rebuild duration features for all available nonshared recordings.
Arguments: analysis directory, drysrc WAV root, Japanese and phoneme drysrc roots, LOCAL output file.
"""
from concurrent.futures import ProcessPoolExecutor
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(sys.argv[1])/'base'))
from reanalyze_timing import measure_sound, build_labels
from extend_analysis import spectrum

if __name__=="__main__":
    analysis,wav,jp,en,out=map(Path,sys.argv[1:])
    primary=json.loads((analysis/'base/primary_sound_ids.json').read_text())['reconstructed_primary_ids']
    extras=json.loads((analysis/'base/sample_flow.json').read_text())['excluded_spectral_record_ids']
    ids=sorted(primary+extras)
    assert len(set(ids))==len(ids)==4354
    labels,n,people=build_labels(ids,jp,en)
    print('labels',len(labels),n,people,flush=True)
    for name in extras:
        spec=spectrum((name,wav/(name+'.wav')))
        print('spectral measurements finite',name,np.isfinite(spec[1:4]).all(),flush=True)
    jobs=[(i,wav/(i+'.wav')) for i in ids]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[]
        for i,row in enumerate(pool.map(measure_sound,jobs,chunksize=16)):
            rows.append(row)
            if i%500==0: print('processed',i,flush=True)
    d=labels.merge(pd.DataFrame(rows),on='sound_id',validate='one_to_one')
    assert np.isfinite(d.select_dtypes(include=[np.number])).all().all()
    d['is_primary']=d.sound_id.isin(primary)
    d.to_csv(out,index=False)
    print('finished',len(d),d.source_type.nunique(),flush=True)
