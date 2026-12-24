"""Audit JP HTK alignments for primary sample; no listener/response IDs emitted.

Usage: python alignment.py --features timing_sound_features.csv --annotations annotations.zip --wav-root /path/to/wav --out output
Uses only the Japanese .ono and .lab directories from the original archive.
"""
import argparse
import csv
import io
import json
from collections import Counter,defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import soundfile as sf

# A conservative subset of moraic candidates. Only unambiguous simple
# full-size kana are used for the two-mora/ABAB subset. No long marks,
# small kana, moraic obstruents or moraic nasals. No English annotations.
VOWEL={kana:v for v,kana_list in [
    ('a','アカガサザタダナハバパマヤラワ'),('i','イキギシジチヂニヒビピミリ'),
    ('u','ウクグスズツヅヌフブプムユル'),('e','エケゲセゼテデネヘベペメレ'),
    ('o','オコゴソゾトドノホボポモヨロヲ')] for kana in kana_list}
REFERENCE="https://github.com/KeisukeImoto/RWCPSSD_Onomatopoeia/blob/f5b652bec9d9efda02df883800b8621b8e9c08a4/README_jp.md"


def activity(path,seconds):
    y,sr=sf.read(path)
    if sr!=48000 or y.ndim!=1: raise ValueError('48 kHz mono required')
    f=np.lib.stride_tricks.sliding_window_view(np.pad(y,1024),2048)[::512]
    rms=np.sqrt(np.mean(f*f,axis=1))
    keep=np.flatnonzero(20*np.log10(np.maximum(rms,1e-5)/max(rms.max(),1e-5))>-30.)
    st,end=int(keep[0])*512,min(len(y),int(keep[-1]+1)*512)
    if end-st!=round(seconds*sr): raise ValueError('Check active interval')
    return np.array([len(y),st,end])*(1000/sr)


def summarize(v):
    if not v: return {}
    return dict(zip(('min','q25','median','q75','max'),np.percentile(v,[0,25,50,75,100]).tolist()))


def audit(args):
    table=pd.read_csv(args.features,usecols=['sound_id','duration_30','source_type'])
    if len(table)!=4352 or not table.sound_id.is_unique:raise ValueError('Expected primary recordings')
    count=Counter()
    rec_counts=Counter()
    final_offsets=[]
    full_offset_by_record=[]
    groups={k:defaultdict(list) for k in ['all_exact_words','two_simple_different_vowels','four_simple_ABAB_different_vowels']}
    candidates=[]
    case={}
    td=defaultdict(list)
    with ZipFile(args.annotations) as z:
        roots=sorted({s.split('RWCP_SSD_Onomatopoeia_jp_lab/')[0] for s in z.namelist()
                      if 'RWCP_SSD_Onomatopoeia_jp_lab/nospeech/drysrc/' in s})
        if len(roots)!=1:raise ValueError('Expected the Japanese annotation archive at the documented revision')
        jp=roots[0]+'RWCP_SSD_Onomatopoeia_jp/nospeech/drysrc/'
        lab=roots[0]+'RWCP_SSD_Onomatopoeia_jp_lab/nospeech/drysrc/'
        names=Counter(n[len(lab):] for n in z.namelist() if n.startswith(lab) and n.endswith('.lab'))
        for row in table.itertuples():
            sid=row.sound_id
            duration,onset,end=activity(args.wav_root/(sid+'.wav'),row.duration_30)
            rows=[r for r in csv.reader(io.StringIO(z.read(jp+sid+'.ono').decode('utf-8-sig'))) if r]
            if len({r[1] for r in rows})!=len(rows):raise ValueError('Duplicate answer for recording')
            per=Counter()
            shift=[]
            for _,rid,word,_ in rows:
                per['responses']+=1
                file=sid+'-'+rid+'.lab'
                if names[file]!=1:continue
                per['matched_once']+=1
                raw=[line.split() for line in z.read(lab+file).decode('utf-8-sig').splitlines() if line.strip()]
                if not raw or any(len(t)!=3 for t in raw):continue
                per['structure_ok']+=1
                parts=[(float(l)*1000,float(r)*1000,k) for l,r,k in raw]
                nonsil=[t for t in parts if t[2]!='sil']
                if not nonsil:continue
                per['nonempty_nonsil']+=1
                timing_ok=all(0<=l<r and np.isfinite(r) for l,r,k in parts)
                per['positive_finite']+=int(timing_ok)
                contiguous=abs(parts[0][0])<1e-6 and all(abs(u[1]-v[0])<1e-6 for u,v in zip(parts,parts[1:]))
                per['contiguous_from_zero']+=int(contiguous)
                matches=''.join(t[2] for t in nonsil)==word
                per['exact_jp_without_sil']+=int(matches)
                shift.append(round(parts[-1][1]-duration,6))
                close=abs(shift[-1])<=5.000001+1000/48000
                covered=nonsil[-1][1]<=duration+1e-6
                per['lab_end_inside_file']+=int(shift[-1]<=.000001)
                per['lab_end_exactly_file']+=int(abs(shift[-1])<1e-6)
                per['lab_end_within_5ms']+=int(abs(shift[-1])<=5.000001)
                per['lab_end_within_5ms_plus_one_sample']+=int(close)
                per['lab_end_within_10ms']+=int(abs(shift[-1])<=10.000001)
                per['last_nonsil_inside_file']+=int(covered)
                if not (matches and timing_ok and contiguous and covered and close):continue
                per['joint_valid']+=1
                if len(nonsil)>=2:per['at_least_two_non_sil_labels']+=1
                lengths=np.array([b-a for a,b,_ in nonsil])
                if lengths.min()>=40-.000001:per['all_units_min40ms']+=1
                per['internal_silence']+=int(any(abs(a[1]-b[0])>1e-6 for a,b in zip(nonsil,nonsil[1:])))
                key=(sid,word)
                labels=[t[2] for t in nonsil]
                # All internal boundaries (end of each nonsil token except last).
                boundaries=tuple(round(t[1],6) for t in nonsil[:-1])
                if len(boundaries):
                    groups['all_exact_words'][key].append(boundaries)
                simple=(len(labels) in (2,4) and all(k in VOWEL for k in labels)
                        and VOWEL[labels[0]]!=VOWEL[labels[1]])
                if simple and (len(labels)==2 or labels[2:]==labels[:2]):
                    which='two_simple_different_vowels' if len(labels)==2 else 'four_simple_ABAB_different_vowels'
                    groups[which][key].append(boundaries)
                    if lengths.min()>=40-.000001:per[which+'_min40ms']+=1
                    if lengths.min()>=64-.000001:per[which+'_min64ms']+=1
                    active_lengths=[max(0,min(end,b)-max(onset,a)) for a,b,_ in nonsil]
                    candidates.append((key,which,round(lengths.min(),5),round(min(active_lengths),5)))
                a,b,k=nonsil[-1]
                cls='final_sokuon' if k=='ッ' else 'final_length_mark' if k=='ー' else 'other_final'
                overlap=max(0,min(end,b)-max(onset,a))/(b-a)
                td[cls].append(overlap)
                if sid=='c3/whistle3/034' and word=='ピッ':
                    case={'sound_id':sid,'word':word,'recording_ms':duration,
                          'active_ms':[round(float(v),3) for v in (onset,end)],
                          'labels_ms':[[round(a,3),round(b,3),k] for a,b,k in nonsil],
                          'final_token_fraction_in_active_window':round(float(overlap),5)}
            count.update(per)
            for key,n in per.items():
                if n:rec_counts[key+'_any']+=1
                if n==len(rows):rec_counts[key+'_all']+=1
            if shift:full_offset_by_record.append(float(np.median(shift)))
            final_offsets.extend(shift)
    if count['responses']!=79845:raise ValueError('Check release')
    repeat={}
    for label,gr in groups.items():
        multi={k:v for k,v in gr.items() if len(v)>=2}
        comparable={k:v for k,v in multi.items() if len(set(map(len,v)))==1}
        span={k:float(np.ptp(np.asarray(v),axis=0).max()) for k,v in comparable.items()}
        repeat[label]={
            'total_answers':sum(map(len,gr.values())),'sound_word_pairs':len(gr),
            'recordings':len({k[0] for k in gr}),'types':len({k[0].rsplit('/',1)[0] for k in gr}),
            'multirow_groups':len(multi),'multirow_answers':sum(map(len,multi.values())),
            'multirow_recordings':len({k[0] for k in multi}),'multirow_comparable_groups':len(comparable),
            'same_internal_boundaries':sum(v==0 for v in span.values()),
            'largest_internal_boundary_range_ms':summarize(list(span.values()))}
        if label!='all_exact_words':
            for threshold in (40,64):
                keys=[k for k,t,m,_ in candidates if t==label and m>=threshold]
                keys_active=[k for k,t,_,m in candidates if t==label and m>=threshold]
                repeat[label][f'all_units_min_{threshold}ms']={
                    'answers':len(keys),'recordings':len({k[0] for k in keys}),
                    'types':len({k[0].rsplit('/',1)[0] for k in keys}),
                    'active_window_min_answers':len(keys_active),
                    'active_window_min_recordings':len({k[0] for k in keys_active}),
                    'active_window_min_types':len({k[0].rsplit('/',1)[0] for k in keys_active})}
    def overlap_stats(x):
        a=np.asarray(x)
        return dict(n=len(x),no_overlap=int((a<=0).sum()),under_half=int((a<.5).sum()),share=summarize(x))
    result={'source':REFERENCE,'recordings':len(table),'responses':dict(count),'recording_coverage':dict(rec_counts),
            'lab_end_minus_wav_end_ms':summarize(final_offsets),
            'recording_median_lab_end_minus_wav_end_ms':summarize(full_offset_by_record),
            'repeated_same_recording_and_spelling':repeat,'illustration':case,
            'last_unit_overlap_with_active_interval':{k:overlap_stats(v) for k,v in td.items()}}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('features','wav-root','annotations','out'):p.add_argument('--'+arg,required=True,type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    result=audit(a)
    (a.out/'alignment.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps(result['responses'],ensure_ascii=False))


if __name__=='__main__':
    main()
