"""Exploratory time-position tests.
Example:
    python locality.py --features timing_sound_features.csv --wav-root PATH \
        --jp-root PATH --en-root PATH --out results
Only aggregate results are written. No sound-to-mora alignment is assumed.
"""
import os
for name in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name]="1"

from collections import defaultdict
from pathlib import Path
import argparse
import csv
import json
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
from scipy.stats import t, f

VOWELS = "aiueo"
VOICED = {"g","z","d","b","j","dz","dʒ","gy","by","dy","zy"}
FREQ = np.fft.rfftfreq(2048,1/48000)
LOW = FREQ < 500
DV = ["first_minus_last_"+x for x in VOWELS]
IDENTITY=np.eye(5)


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as fp:
        return [[s.strip() for s in row] for row in csv.reader(fp) if len(row)==4]


def annotations(sid,jp,en):
    tokens={key:(worker,s.split()) for worker,key,s,_ in rows(en/(sid+".ono"))}
    all_ans=rows(jp/(sid+".ono"))
    assert len(all_ans)==len(tokens)
    people=defaultdict(list)
    repeated=0
    for worker,key,_,_ in all_ans:
        worker2,seq=tokens[key]
        assert worker2==worker
        voiced=int(bool(seq) and seq[0] in VOICED)
        nuclei=[]
        last=None
        for item in seq:
            # A colon or independent length token does not introduce a new nucleus.
            p=item.removesuffix(":")
            if item in ("H",":"):
                continue
            if len(p)==1 and p in VOWELS and p!=last:
                nuclei.append(VOWELS.index(p))
            last=p
        has=len(nuclei)>=2
        if has:
            repeated+=int(nuclei[0]==nuclei[-1])
        contrast=IDENTITY[nuclei[0]]-IDENTITY[nuclei[-1]] if has else None
        people[worker].append((voiced,contrast))
    d=[]
    v=[]
    total=0
    for worker,answers in people.items():
        v.append(np.mean([q[0] for q in answers]))
        pairs=[q[1] for q in answers if q[1] is not None]
        total+=len(pairs)
        if pairs:
            d.append(np.mean(pairs,axis=0))
    delta=np.mean(d,axis=0) if d else np.full(5,np.nan)
    return dict(n_ans=len(all_ans),n_people=len(v),n_mult=total,
                n_multi_people=len(d),same_ends=repeated,voiced=np.mean(v),
                **dict(zip(DV,delta)))


def spectral_features(sid,secs,wav):
    y,sr=sf.read(wav/(sid+".wav"),dtype="float64")
    assert sr==48000 and y.ndim==1
    s,_=librosa.effects.trim(y,top_db=30,frame_length=2048,hop_length=512)
    assert round(secs*sr)==len(s)
    if len(s)<sr*0.100:
        return {}
    m=np.abs(librosa.stft(s,n_fft=2048,hop_length=256))
    freq_total=m.sum(axis=0)
    whole_cent=np.mean((FREQ@m[:,freq_total>0])/freq_total[freq_total>0])
    whole_low=(m[LOW]**2).sum()/(m**2).sum()
    # Center each half's frame grid on that half. Frames never cross its boundary.
    half=len(s)//2
    margin=((half-2048)%256)//2
    parts=[s[:half],s[-half:]]
    both=np.stack([p[margin:] for p in parts])
    frames=np.lib.stride_tricks.sliding_window_view(both,2048,axis=-1)[:,::256,:]
    rms=np.sqrt(np.mean(frames**2,axis=-1))
    keep=(rms>rms.max()*10**(-30/20))
    if keep.sum(axis=1).min()<3:
        return {}
    mm=np.abs(librosa.stft(both,n_fft=2048,hop_length=256,center=False))
    assert mm.shape[2]==keep.shape[1]
    result={"whole_low":whole_low,"whole_cent":np.log2(whole_cent)}
    for k,part in enumerate(("early","late")):
        amp=mm[k][:,keep[k]]
        result[part+"_cent"]=np.log2(np.mean((FREQ@amp)/amp.sum(axis=0)))
        result[part+"_low"]=(amp[LOW]**2).sum()/(amp**2).sum()
    for feat in ("cent","low"):
        result["delta_"+feat]=result["early_"+feat]-result["late_"+feat]
        result["mean_"+feat]=(result["early_"+feat]+result["late_"+feat])/2
    return result


def load(args):
    table=pd.read_csv(args.features)
    assert len(table)==table.sound_id.nunique()==4352
    assert table.source_type.nunique()==102
    rec=[]
    for j,row in enumerate(table.itertuples()):
        a=annotations(row.sound_id,args.jp_root,args.en_root)
        assert a["n_people"]==row.n_workers
        s=spectral_features(row.sound_id,row.duration_30,args.wav_root)
        rec.append({**a,**s})
        if j%750==0:print(j,flush=True)
    d=pd.concat([table,pd.DataFrame(rec)],axis=1)
    assert d.n_ans.sum()==79845
    d["ok"]=d.delta_cent.notna()
    return d


def model_arrays(sample,feat,multi):
    outcomes=DV if multi else ["voiced"]
    predictors=["delta_"+feat,"mean_"+feat,"whole_"+feat,
                "log_duration_30","log1p_onsets"]
    group=sample.groupby("source_type")
    names=predictors+outcomes
    centered=sample[names]-group[names].transform("mean")
    labels,types=pd.factorize(sample.source_type)
    w=1/np.bincount(labels)[labels]
    x=centered[predictors].to_numpy()
    sd=np.sqrt(np.average(x*x,weights=w,axis=0))
    assert (sd>0).all()
    return x/sd, 100*centered[outcomes].to_numpy(),w,labels,sd


def fit(sample,feat,multi):
    x,y,w,lab,sd=model_arrays(sample,feat,multi)
    n,k=x.shape
    g=lab.max()+1
    bread=np.linalg.inv(x.T@(w[:,None]*x))
    coefs=bread@(x.T@(w[:,None]*y))
    resid=y-x@coefs
    influence=(w*(x@bread[:,0]))[:,None]*resid
    scores=np.zeros((g,y.shape[1]))
    np.add.at(scores,lab,influence)
    # Fixed source-type intercepts absorbed by demeaning. CR1 counts G intercepts.
    cov=scores.T@scores*g/(g-1)*(n-1)/(n-k-g)
    b=coefs[0]
    se=np.sqrt(np.diag(cov))
    q=4 if multi else 1
    if multi:
        np.testing.assert_allclose(b.sum(),0,atol=1e-8)
    test=b[:q]@np.linalg.solve(cov[:q,:q],b[:q])/q
    p=f.sf(test,q,g-1)
    half=t.ppf(.975,g-1)*se
    names=list(VOWELS) if multi else ["initial_voiced_obstruent"]
    # Sensitivity to influential types, using the same overall standardization.
    leave=[]
    for j in range(g):
        keep=lab!=j
        z=x[keep]
        ww=w[keep,None]
        leave.append(np.linalg.solve(z.T@(ww*z),z.T@(ww*y[keep]))[0])
    delta_resid=x[:,0]-x[:,1:]@np.linalg.solve(
        x[:,1:].T@(w[:,None]*x[:,1:]),x[:,1:].T@(w*x[:,0]))
    remaining_variance=np.average(delta_resid**2,weights=w)
    raw_b=b/sd[0]
    unit=1 if feat=="cent" else .10
    estimates={}
    for i,name in enumerate(names):
        estimates[name]=dict(pp_per_within_sd=b[i],
                   ci95_low=b[i]-half[i],ci95_high=b[i]+half[i],
                   pp_per_unit=raw_b[i]*unit,
                   ci95_unit_low=(b[i]-half[i])/sd[0]*unit,
                   ci95_unit_high=(b[i]+half[i])/sd[0]*unit,
                   leave_type_out_min=np.min(leave,axis=0)[i],
                   leave_type_out_max=np.max(leave,axis=0)[i])
    return dict(recordings=int(n),source_types=int(g),responses=int(sample.n_mult.sum() if multi else sample.n_ans.sum()),
                same_ends=int(sample.same_ends.sum()) if multi else None,
                listener_recording_pairs=int(sample.n_multi_people.sum() if multi else sample.n_people.sum()),
                change_unit="octave" if feat=="cent" else "0.10 early minus late low-band ratio",
                sd_delta=sd[0],remaining_variance_fraction=remaining_variance,
                F=test,df_num=q,df_den=int(g-1), p=p,slopes=estimates,
                p_bonferroni_across_four=min(1.,4*p))


def analyze(d):
    result={}
    result["flow"]=dict(primary=len(d),all_responses=int(d.n_ans.sum()),total_eligible_multivowel=int(d.n_mult.sum()),
              same_first_last=int(d.same_ends.sum()),at_least_100ms=int((d.duration_30>=.100).sum()),
              spectral_eligible=int(d.ok.sum()),two_listeners_and_spectral=int((d.ok&(d.n_multi_people>=2)).sum()))
    cases=[("vowel_centroid","cent",True),("vowel_low","low",True),("voiced_low","low",False)]
    for name,feature,multi in cases:
        subset=d[d.ok & ((d.n_multi_people>=2) if multi else True)]
        work=subset[subset.groupby("source_type").sound_id.transform("size")>=2].copy()
        result[name]=fit(work,feature,multi)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("features","wav-root","jp-root","en-root","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    args=p.parse_args()
    result=analyze(load(args))
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"locality.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
