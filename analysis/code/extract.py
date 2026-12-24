"""Compute acoustic features in an explicitly local work directory. Never publish the cache."""
import argparse, sys, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

def measure(job):
    from extend_analysis import spectrum
    return spectrum(job)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for flag in ['analysis','features','wav-root','jp-root','en-root','cache']:
        p.add_argument('--'+flag,required=True,type=Path)
    p.add_argument('--processes',type=int,default=3)
    args=p.parse_args()
    sys.path.insert(0,str(args.analysis))
    from extend_analysis import response_data, VOWELS, vowels
    t=pd.read_csv(args.features)
    assert len(t)==4352 and t.sound_id.is_unique
    assert set(t.sound_id)==set(json.loads((args.analysis/'primary_sound_ids.json').read_text())['reconstructed_primary_ids'])
    sounds,workers,counts=response_data(set(t.sound_id),args.jp_root,args.en_root)
    d=t.merge(sounds[['sound_id','voicing',*VOWELS]],on='sound_id',validate='one_to_one')
    assert sum(v[0] for v in counts.values())==79845
    args.cache.mkdir(exist_ok=True,parents=True)
    workers.to_csv(args.cache/'workers.csv',index=False)
    print(len(d),len(workers),workers.worker_id.nunique(), flush=True)
    with ProcessPoolExecutor(max_workers=args.processes) as pool:
        z=list(pool.map(measure, [(i,args.wav_root/(i+'.wav')) for i in t.sound_id],chunksize=12))
    data=d.merge(pd.DataFrame(z,columns=['sound_id','low_ratio','log_centroid','log_peak','reliable_peak']),on='sound_id',validate='one_to_one')
    data.to_csv(args.cache/'base.csv',index=False)
    reference=json.loads((args.analysis/'submission_results.json').read_text())['vowel']
    for i,(sample,predictor) in enumerate([(data,'log_centroid'),(data[data.reliable_peak],'log_peak')]):
        check=vowels(sample,predictor)
        for side in ['within','between']:
            np.testing.assert_allclose(check[side]['p'],reference[i][side]['p'],rtol=1e-7)
        print(check,flush=True)
