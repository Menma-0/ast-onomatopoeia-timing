"""Two-onset analysis. Requires locality.py in the same directory.
python events.py --features timing_sound_features.csv --wav-root PATH \
   --jp-root PATH --en-root PATH --out results
"""
import argparse
from pathlib import Path
import json
import locality as loc
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal,stats


def dominant(x,sr):
    mag=np.abs(librosa.stft(x,n_fft=2048,hop_length=256))
    flat=np.maximum(mag**2,1e-10)
    flatness=np.mean(np.exp(np.mean(np.log(flat),axis=0))/np.mean(flat,axis=0))
    width=min(4096,len(x))
    freq,power=signal.welch(x,fs=sr,window="hann",nperseg=width,noverlap=width//2,
                            detrend="constant",scaling="spectrum")
    use=(freq>=80)&(freq<=8000)
    freq,power=freq[use],np.maximum(power[use],1e-12)
    peak=np.argmax(power)
    hz=freq[peak]
    prominence=10*np.log10(power[peak]/np.median(power))
    ok=(prominence>=12 and flatness<=.20 and len(x)*hz/sr>=4)
    return np.log2(hz),ok


def windows(record,wav):
    y,sr=sf.read(wav/(record.sound_id+".wav"),dtype="float64")
    assert sr==48000 and y.ndim==1
    _,(start,end)=librosa.effects.trim(y,top_db=30,frame_length=2048,hop_length=512)
    assert end-start==round(record.duration_30*sr)
    hop=round(.005*sr)
    strength=librosa.onset.onset_strength(y=y,sr=sr,hop_length=hop)
    frames=librosa.onset.onset_detect(onset_envelope=strength,sr=sr,hop_length=hop,
            backtrack=True,pre_max=3,post_max=3,pre_avg=3,post_avg=5,delta=.20,wait=3,units="frames")
    samples=librosa.frames_to_samples(frames,hop_length=hop)
    valid=np.unique(samples[(samples>=0)&(samples<len(y))])
    assert len(valid)==2
    u,v=valid
    # Keep both measurements inside the same active interval.
    u=max(u,start)
    n=min(round(.1*sr),v-u,end-v)
    if n<round(.05*sr):
        return {"long_enough":False,"reliable":False}
    a,oka=dominant(y[u:u+n],sr)
    b,okb=dominant(y[v:v+n],sr)
    return dict(long_enough=True,reliable=oka and okb,
                delta=a-b,mean=(a+b)/2,length_ms=1000*n/sr)


def load(args):
    d=pd.read_csv(args.features)
    assert len(d)==d.sound_id.nunique()==4352
    sample=d[d["onsets_0.20"]==2].reset_index(drop=True)
    results=[]
    for i,row in enumerate(sample.itertuples()):
        if i%150==0: print('onsets',i,flush=True)
        labels=loc.annotations(row.sound_id,args.jp_root,args.en_root)
        assert labels['n_people']==row.n_workers
        results.append({**labels,**windows(row,args.wav_root)})
    return pd.concat([sample,pd.DataFrame(results)],axis=1)


def select(d):
    flow={}
    for name,condition in (
        ("onsets_two",d["onsets_0.20"]==2),
        ("enough_time",d.long_enough),
        ("two_reliable_peaks",d.reliable),
        ("two_or_more_eligible_listeners",d.n_multi_people>=2)
    ):
        d=d.loc[condition.loc[d.index]].copy()
        flow[name]=dict(recordings=len(d),source_types=d.source_type.nunique())
    d=d[d.groupby("source_type").sound_id.transform("size")>=2].copy()
    flow["final"]=dict(recordings=len(d),source_types=d.source_type.nunique(),
        n_mult=int(d.n_mult.sum()),same_ends=int(d.same_ends.sum()),
        listener_recording_pairs=int(d.n_multi_people.sum()),
        window_ms_quartiles=d.length_ms.quantile([.25,.50,.75]).tolist(),
        zero_frequency_difference=int((d.delta==0).sum()),
        types_with_frequency_variation=int((d.groupby('source_type').delta.nunique()>1).sum()),
        types_with_response_variation=int((d.groupby('source_type')[loc.DV].nunique().max(axis=1)>1).sum()))
    return d,flow



def wild(x,y,w,lab,bread,observed_F,observed_abs_t,draws=99999,seed=527):
    """Null-imposed wild cluster bootstrap. Same sign across vowels in each type."""
    g=int(lab.max()+1)
    n,k=x.shape
    c=g/(g-1)*(n-1)/(n-k-g)
    xx=x[:,1:]
    xtw=xx.T*w
    e=y-xx@np.linalg.solve(xtw@xx,xtw@y)
    a=np.zeros((g,k,5))
    np.add.at(a,lab,(w[:,None]*x)[:,:,None]*e[:,None,:])
    c0=(w*(x@bread[:,0]))
    s0=np.zeros((g,5))
    np.add.at(s0,lab,c0[:,None]*e)
    adjust=np.zeros((g,k))
    np.add.at(adjust,lab,c0[:,None]*x)
    rng=np.random.default_rng(seed)
    exceed=0
    exceed_t=np.zeros(5)
    for start in range(0,draws,1000):
        signs=2*rng.integers(0,2,size=(min(1000,draws-start),g))-1
        coef=bread@(signs@a.reshape(g,-1)).reshape(-1,k,5)
        # The fitted portion under the restricted model cancels out.
        s=signs[:,:,None]*s0-adjust@coef
        cov=c*(s.swapaxes(1,2)@s)
        b=coef[:,0,:4,None]
        f=(b.swapaxes(1,2)@np.linalg.solve(cov[:,:4,:4],b)).ravel()/4
        exceed+=int((f>=observed_F).sum())
        abt=np.abs(coef[:,0,:])/np.sqrt(cov.diagonal(axis1=1,axis2=2))
        exceed_t+=(abt>=observed_abs_t).sum(axis=0)
    p=(exceed+1)/(draws+1)
    return dict(seed=seed,draws=draws,p_joint=p,p_bonferroni_across_four=min(1.,p*4),
                p_vowels_unadjusted=dict(zip(loc.VOWELS,(exceed_t+1)/(draws+1))),
                p_vowels_bonferroni=dict(zip(loc.VOWELS,np.minimum(1.,5*(exceed_t+1)/(draws+1)))))


def fit(d):
    names=["delta","mean","log_duration_30"]+loc.DV
    centered=d[names]-d.groupby("source_type")[names].transform("mean")
    x=centered[names[:3]].to_numpy()
    y=100*centered[loc.DV].to_numpy()
    lab,types=pd.factorize(d.source_type)
    g=len(types)
    w=1/np.bincount(lab)[lab]
    n,k=x.shape
    bread=np.linalg.inv(x.T@(w[:,None]*x))
    coef=bread@(x.T@(w[:,None]*y))
    e=y-x@coef
    s=np.zeros((g,5))
    np.add.at(s,lab,(w*(x@bread[:,0]))[:,None]*e)
    cov=s.T@s*g/(g-1)*(n-1)/(n-k-g)
    b=coef[0]
    se=np.sqrt(np.diag(cov))
    assert np.allclose(y.sum(axis=1),0)
    # Four coordinates suffice because vowel shares sum to 1 at each end.
    F=b[:4]@np.linalg.solve(cov[:4,:4],b[:4])/4
    p=stats.f.sf(F,4,g-1)
    half=stats.t.ppf(.975,g-1)*se
    sd=np.sqrt(np.average(x[:,0]**2,weights=w))
    # Re-estimate slopes after deleting one type at a time.
    slopes=np.empty((g,5))
    for j in range(g):
        keep=lab!=j
        xx=x[keep]
        xtw=xx.T*w[keep]
        slopes[j]=np.linalg.solve(xtw@xx,xtw@y[keep])[0]
    return dict(df=[4,g-1],F=F,p=p,p_bonferroni_across_four=min(1.,4*p),
        wild=wild(x,y,w,lab,bread,F,np.abs(b/se)),within_octaves_sd=sd,
        per_octave_pp={v:dict(b=bb,lower=bb-h,upper=bb+h,
                        omit_one_min=slopes[:,i].min(),omit_one_max=slopes[:,i].max())
                       for i,(v,bb,h) in enumerate(zip(loc.VOWELS,b,half))})


def analyze(data):
    d,flow=select(data)
    return dict(flow=flow,model=fit(d))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("features","jp-root","en-root","wav-root","out"):
        parser.add_argument("--"+arg,type=Path,required=True)
    args=parser.parse_args()
    result=analyze(load(args))
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"events.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",
                                       encoding="utf-8")
