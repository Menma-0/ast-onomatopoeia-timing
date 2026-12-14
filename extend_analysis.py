"""Recompute spectral results and audit the coverage of the retained sounds."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import statsmodels.api as sm
from scipy import signal, stats
from statsmodels.stats.multitest import multipletests

from reanalyze_timing import annotation_rows, response_features

VOWELS = tuple("aiueo")
RESTRICTED_VOICED = {"g", "z", "d", "b", "j", "dz", "dʒ"}
PALATALIZED = {"gy", "by", "dy", "zy"}
VOICED = RESTRICTED_VOICED | PALATALIZED
OUTCOMES = ("sokuon", "long", "vowel_long", "mora", "voicing", *VOWELS, "restricted_voicing")
LOG2_PP = np.log(2) * 100


def annotation_inventory(jp_root):
    groups = defaultdict(list)
    files = sorted(jp_root.rglob("*.ono"))
    for file in files:
        sound_id = file.relative_to(jp_root).with_suffix("").as_posix()
        with file.open(encoding="utf-8-sig", newline="") as stream:
            exact_rows = "\n".join(f"{row[0]}\t{row[2]}" for row in csv.reader(stream) if len(row) >= 3)
        groups[hashlib.sha256(exact_rows.encode()).digest()].append(sound_id)
    return len(files), len(groups), {items[0] for items in groups.values() if len(items) == 1}


def response_data(sound_ids, jp, en):
    workers = []
    response_counts = {}
    for sound_id in sorted(sound_ids):
        path = sound_id + ".ono"
        by_id = {answer: (worker, value.split()) for worker, answer, value, _ in annotation_rows(en / path)}
        by_worker = defaultdict(list)
        count = changed = 0
        for worker, answer, surface, _ in annotation_rows(jp / path):
            source_worker, phones = by_id[answer]
            if source_worker != worker:
                raise ValueError(f"Worker mismatch for {sound_id}, {answer}")
            vowel = next((p.removesuffix(":") for p in phones if p.removesuffix(":") in VOWELS), None)
            coded = (*response_features(surface, phones), int(bool(phones) and phones[0] in VOICED),
                     *(int(vowel == v) for v in VOWELS),
                     int(bool(phones) and phones[0] in RESTRICTED_VOICED))
            changed += int(bool(phones) and phones[0] in PALATALIZED)
            by_worker[worker].append(coded)
            count += 1
        response_counts[sound_id] = (count, changed)
        for worker, coded in by_worker.items():
            values = np.mean(coded, axis=0)
            # Positions 5 through 9 hold the five vowel indicators.
            vowel_rates = values[5:5 + len(VOWELS)]
            n_vowel = vowel_rates.sum()
            vowel_rates[:] = vowel_rates / n_vowel if n_vowel else np.nan
            workers.append((sound_id, worker, *values))
    by_worker = pd.DataFrame(workers, columns=["sound_id", "worker_id", *OUTCOMES])
    by_sound = by_worker.groupby("sound_id", as_index=False)[list(OUTCOMES)].mean()
    by_sound["source_type"] = by_sound["sound_id"].str.rsplit("/", n=1).str[0]
    return by_sound, by_worker, response_counts


def spectrum(item):
    sound_id, file = item
    y, fs = sf.read(file, dtype="float64")
    if fs != 48000 or y.ndim != 1:
        raise ValueError(f"Expected a 48 kHz mono recording: {sound_id}")
    active, _ = librosa.effects.trim(y, top_db=30, frame_length=2048, hop_length=512)
    magnitude = np.abs(librosa.stft(active, n_fft=2048, hop_length=256))
    freq = np.fft.rfftfreq(2048, 1 / fs)
    power = magnitude**2
    low = power[freq < 500].sum() / power.sum()
    totals = magnitude.sum(axis=0)
    centroid = np.mean((freq @ magnitude[:, totals > 0]) / totals[totals > 0])
    flat = np.maximum(power, 1e-10)
    flatness = np.mean(np.exp(np.mean(np.log(flat), axis=0)) / np.mean(flat, axis=0))
    nperseg = min(4096, len(active))
    f, p = signal.welch(active, fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2,
                        detrend="constant", scaling="spectrum")
    band = (f >= 80) & (f <= 8000)
    f, p = f[band], np.maximum(p[band], 1e-12)
    peak = f[np.argmax(p)]
    prominence = 10 * np.log10(np.max(p) / np.median(p))
    eligible = prominence >= 12 and flatness <= 0.20 and len(active) * peak / fs >= 4
    return sound_id, low, np.log10(centroid), np.log(peak), eligible


def design(data, predictors, outcomes):
    data = data.dropna(subset=[*predictors, *outcomes])
    group = data.groupby("source_type")
    work = data[group["sound_id"].transform("size") >= 2].reset_index(drop=True)
    group = work.groupby("source_type")
    weights = 1.0 / group["sound_id"].transform("size").to_numpy()
    group_means = group[predictors].transform("mean").to_numpy()
    means = group[predictors].mean()
    raw_w = work[predictors].to_numpy() - group_means
    raw_b = group_means - means.mean().to_numpy()
    within_sd = np.sqrt(np.average(raw_w**2, axis=0, weights=weights))
    between_sd = means.std(ddof=1).to_numpy()
    x = np.column_stack([np.ones(len(work)), raw_w / within_sd, raw_b / between_sd])
    return work, x, weights, within_sd, between_sd


def score_cov(x, w, residuals, labels, bread):
    score = x * (w * residuals)[:, None]
    codes, values = pd.factorize(labels)
    s = np.zeros((len(values), x.shape[1]))
    np.add.at(s, codes, score)
    n, k = x.shape
    return bread @ (s.T @ s) @ bread * (len(values) / (len(values) - 1)) * ((n - 1) / (n - k))


def fit(x, y, w, labels, worker=None):
    bread = np.linalg.inv(x.T @ (w[:, None] * x))
    params = bread @ (x.T @ (w * y))
    e = y - x @ params
    cov = score_cov(x, w, e, labels, bread)
    if worker is not None:
        pairs = pd.MultiIndex.from_arrays([labels, worker])
        cov += score_cov(x, w, e, worker, bread) - score_cov(x, w, e, pairs, bread)
    return params, cov


def report(params, cov, j, groups):
    se = float(np.sqrt(cov[j, j]))
    beta = float(params[j])
    half = se * stats.t.ppf(.975, groups - 1)
    return dict(estimate=beta, low=beta-half, high=beta+half, se=se,
                p=2*stats.t.sf(abs(beta/se), groups-1))


def planned_fits(d, responses):
    cases = [
        ("H1", d, "sokuon", ["log_duration_30", "terminal_30"], 0, -1),
        ("H2", d, "sokuon", ["log_duration_30", "terminal_30"], 1, 1),
        ("H3", d, "voicing", ["low_ratio"], 0, 1),
        ("H4", d[d["onsets_0.20"].eq(1)], "long", ["log_duration_30"], 0, 1),
        ("H5", d, "mora", ["log1p_onsets"], 0, 1),
    ]
    rows = []
    fractional = []
    for label, sample, outcome, pred, k, direction in cases:
        work, x, w, s_w, s_b = design(sample, pred, [outcome])
        y, group = work[outcome].to_numpy(), work["source_type"].to_numpy()
        g = work["source_type"].nunique()
        j = k+1
        beta, cov = fit(x, y, w, group)
        # Split each sound's weight equally over its listeners.
        ix = work.reset_index()[["sound_id", "index"]].merge(responses, on="sound_id", validate="one_to_many")
        idx = ix["index"].to_numpy()
        worker_w = w[idx] / ix.groupby("sound_id")["index"].transform("size").to_numpy()
        b2, c2 = fit(x[idx], ix[outcome].to_numpy(), worker_w, group[idx], ix["worker_id"])
        np.testing.assert_allclose(b2, beta, rtol=1e-10, atol=1e-12)
        n_listeners = int(ix["worker_id"].nunique())
        two_way = report(b2, c2, j, min(g, n_listeners))
        wmean = work.groupby("source_type")[outcome].transform("mean").to_numpy()
        outcome_sd = np.sqrt(np.average((y-wmean)**2, weights=w))
        within = report(beta, cov, j, g)
        row = dict(hypothesis=label, n_sounds=len(work), n_source_types=g,
                   within=within, between=report(beta,cov,j+len(pred),g), within_sd=s_w[k],
                   between_sd=s_b[k], outcome_within_sd=outcome_sd, direction=direction,
                   two_way=two_way, two_way_p=two_way["p"], n_listeners=n_listeners,
                   n_listener_sound_pairs=len(ix), equal_sound_estimate=float(np.linalg.lstsq(x,y,rcond=None)[0][j]))
        if label in ("H1", "H4"):
            row["doubling"] = {k: within[k]*LOG2_PP / s_w[0] for k in ("estimate", "low", "high")}
            # Compare integer sample counts to include ratios of exactly 2.
            samples = work["duration_30"] * 48000
            np.testing.assert_allclose(samples, samples.round(), rtol=0, atol=1e-7)
            ranges = samples.round().astype("int64").groupby(work["source_type"]).agg(["min", "max"])
            row["types_spanning_doubling"] = int((ranges["max"] >= 2*ranges["min"]).sum())
            row["types_exactly_doubling"] = int((ranges["max"] == 2*ranges["min"]).sum())
            # Measure the reduction in within-type residual variance due to duration.
            centered_y = (y - wmean) * np.sqrt(w)
            within_x = x[:, 1:1 + len(pred)] * np.sqrt(w[:, None])
            reduced_x = np.delete(within_x, k, axis=1)
            reduced_beta = np.linalg.lstsq(reduced_x, centered_y, rcond=None)[0]
            reduced_error = centered_y - reduced_x @ reduced_beta
            full_error = centered_y - within_x @ beta[1:1 + len(pred)]
            row["within_partial_r2"] = float(1 - (full_error @ full_error) / (reduced_error @ reduced_error))
            logit = sm.GLM(y, x, family=sm.families.Binomial(), freq_weights=w).fit()
            mu = logit.fittedvalues
            slope = mu*(1-mu)
            bread = np.linalg.inv(x.T @ ((w*slope)[:,None]*x))
            cl = score_cov(x,w,y-mu,group,bread)
            gradient = np.average((slope*(1-2*mu))[:,None]*x,weights=w,axis=0)*logit.params[j]
            gradient[j] += np.average(slope,weights=w)
            effect = float(logit.params[j]*np.average(slope,weights=w))
            half = stats.t.ppf(.975,g-1)*np.sqrt(gradient @ cl @ gradient)
            fractional.append(dict(hypothesis=label,average_partial_effect=effect,
                                   ci95_low=effect-half,ci95_high=effect+half))
        rows.append(row)
    holm = multipletests([r["within"]["p"] for r in rows],method="holm")[1]
    robust_holm = multipletests([r["two_way_p"] for r in rows],method="holm")[1]
    for row, p, p2 in zip(rows, holm, robust_holm, strict=True):
        row["holm_p"] = p
        row["two_way_holm_p"] = p2
        row["predicted_sign_and_holm_below_005"] = bool(p<.05 and row["within"]["estimate"]*row["direction"]>0)
    return rows, fractional


def duration_checks(d):
    """Descriptive duration slopes in all source types, including multi-onset sounds."""
    models = {
        "H1_onset_adjusted": ("sokuon", ["log_duration_30", "terminal_30", "log1p_onsets"]),
        "H4_all_sounds": ("long", ["log_duration_30"]),
        "H4_all_sounds_onset_adjusted": ("long", ["log_duration_30", "log1p_onsets"]),
    }
    summaries = {}
    for name, (outcome, predictors) in models.items():
        work, x, w, sw, _ = design(d, predictors, [outcome])
        labels = work["source_type"]
        beta, cov = fit(x, work[outcome].to_numpy(), w, labels)
        slope = report(beta, cov, 1, labels.nunique())
        contrast = {k: slope[k] * LOG2_PP / sw[0] for k in ("estimate", "low", "high")}
        summaries[name] = dict(outcome=outcome, predictors=predictors, n_sounds=len(work),
                               n_source_types=labels.nunique(), within=slope, doubling_pp=contrast)
    return summaries


def voicing_checks(d, planned, counts):
    """Separate the sensitivity to the initial tokens from the archived extraction."""
    work, x, w, sw, _ = design(d, ["low_ratio"], ["restricted_voicing"])
    labels = work["source_type"]
    beta, cov = fit(x, work["restricted_voicing"].to_numpy(), w, labels)
    current = report(beta, cov, 1, labels.nunique())
    inputs = json.loads(Path(__file__).with_name("archived_h3.json").read_text())
    historical = report([inputs["estimate"]], np.array([[inputs["se"]**2]]), 0,
                        inputs["n_source_types"])
    # Repeat the five-test adjustment with just the H3 test replaced.
    for result in (current, historical):
        family = {r["hypothesis"]: r["within"]["p"] for r in planned}
        family["H3"] = result["p"]
        result["holm_p"] = multipletests(list(family.values()), method="holm")[1][list(family).index("H3")]
    return dict(n_responses=sum(counts[s][0] for s in work.sound_id),
                n_recoded_initials=sum(counts[s][1] for s in work.sound_id),
                added_tokens=sorted(PALATALIZED), current_within_sd=sw[0],
                current_extraction_restricted_coding=current,
                archived_extraction_restricted_coding_from_saved_coefficient=historical)


def vowels(d, predictor):
    work, x, w, _, _ = design(d, [predictor], list(VOWELS))
    y = work[list(VOWELS)].to_numpy()
    bread = np.linalg.inv(x.T@(w[:,None]*x))
    b = bread@(x.T@(w[:,None]*y))
    e = y-x@b
    label, types = pd.factorize(work["source_type"])
    n,k=x.shape
    g=len(types)
    statistics = {}
    for j, name in [(1,"within"),(2,"between")]:
        influence=(w*(x@bread[:,j]))[:,None]*e[:,:4]
        sums=np.zeros((g,4))
        np.add.at(sums,label,influence)
        cov=sums.T@sums*g/(g-1)*(n-1)/(n-k)
        f=float(b[j,:4]@np.linalg.pinv(cov)@b[j,:4]/4)
        statistics[name]=dict(F=f,p=stats.f.sf(f,4,g-1),slopes_pp=dict(zip(VOWELS,b[j]*100,strict=True)))
    return dict(predictor=predictor,n_sounds=n,n_types=g,**statistics)


def onset_comparison(d):
    group_counts=d.assign(single=d["onsets_0.20"].eq(1)).groupby(["source_type","single"]).size().unstack(fill_value=0)
    common=group_counts.index[(group_counts>=2).all(axis=1)]
    shared=d[d["source_type"].isin(common)]
    fits=[design(x, ["log_duration_30"], ["long"])
          for x in (shared[shared["onsets_0.20"].eq(1)], shared[shared["onsets_0.20"].ge(2)])]
    a,b=fits
    x=np.block([[a[1],np.zeros_like(a[1])],[np.zeros_like(b[1]),b[1]]])
    group=pd.concat([a[0]["source_type"],b[0]["source_type"]],ignore_index=True)
    beta,cov=fit(x,np.r_[a[0]["long"],b[0]["long"]],np.r_[a[2],b[2]],group)
    i,j=np.eye(6)[[1,4]]
    i*=LOG2_PP/a[3][0]
    j*=LOG2_PP/b[3][0]
    summaries={}
    for label,c in (("single",i),("multiple",j),("difference",i-j)):
        estimate=float(c@beta)
        width=stats.t.ppf(.975,len(common)-1)*np.sqrt(c@cov@c)
        summaries[label]=dict(estimate=estimate,low=estimate-width,high=estimate+width)
    return dict(n_types=len(common),n_single=len(a[0]),n_multiple=len(b[0]),**summaries)


def coverage(by_sound, wavs, selected):
    data=by_sound.copy()
    data["unavailable"]=~data["sound_id"].isin(wavs)
    data["included"]=data["sound_id"].isin(selected)
    by=data.groupby("source_type")
    counts=by.agg(eligible=("sound_id","size"),unavailable=("unavailable","sum"),included=("included","sum"))
    counts["included_fraction"]=counts["included"]/counts["eligible"]
    left=data[data["included"]].groupby("source_type")[["sokuon","long"]].mean()
    right=data[data["unavailable"]].groupby("source_type")[["sokuon","long"]].mean()
    match=left.add_suffix("_included").join(right.add_suffix("_unavailable"),how="inner")
    match["sokuon_delta_pp"]=(match["sokuon_included"]-match["sokuon_unavailable"])*100
    match["long_delta_pp"]=(match["long_included"]-match["long_unavailable"])*100
    results=dict(n_eligible=int(counts["eligible"].sum()),n_missing=int(counts["unavailable"].sum()),
                 missing_types=int((counts["unavailable"]>0).sum()),
                 types_missing_over_half=int((counts["unavailable"]>counts["eligible"]/2).sum()),
                 matched_types=len(match),comparison=match.mean().to_dict())
    return results,counts.join(match)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for option in ("features", "inventory", "wav-root", "jp-root", "en-root", "out"):
        parser.add_argument("--"+option,type=Path,required=True)
    parser.add_argument("--processes",type=int,default=4)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    timing=pd.read_csv(args.features)
    n_files,n_classes,eligible=annotation_inventory(args.jp_root)
    wavs=set(args.inventory.read_text().splitlines())
    selected=set(timing.sound_id)
    if len(wavs) != 8542 or not selected <= wavs:
        raise ValueError("The inventory does not match the documented waveform cohort")
    sounds,workers,token_counts=response_data(eligible,args.jp_root,args.en_root)
    sample=sounds[sounds.sound_id.isin(selected)]
    assert len(sample)==len(timing)
    check=timing.merge(sample,on="sound_id",validate="one_to_one")
    for key in ("sokuon","long","vowel_long","mora"):
        np.testing.assert_allclose(check[key+"_x"],check[key+"_y"],rtol=1e-12,atol=1e-12)
    audit,counts=coverage(sounds,wavs,selected)
    missing = eligible - wavs
    omitted_listeners = set(workers.loc[workers.sound_id.isin(missing), "worker_id"])
    retained_listeners = set(workers.loc[workers.sound_id.isin(selected), "worker_id"])
    audit.update(n_eligible_in_inventory=len(eligible & wavs),
                 n_eligible_in_inventory_excluded=len((eligible & wavs) - selected),
                 n_missing_listeners=len(omitted_listeners),
                 n_listeners_in_both_groups=len(omitted_listeners & retained_listeners))
    counts.to_csv(args.out/"sample_coverage.csv")
    print("Annotation coverage verified. Measuring spectra.",flush=True)
    items=[(i,args.wav_root/(i+".wav")) for i in timing.sound_id]
    with ProcessPoolExecutor(max_workers=args.processes) as workers_pool:
        spectral=list(workers_pool.map(spectrum,items,chunksize=20))
    spectral=pd.DataFrame(spectral,columns=["sound_id","low_ratio","log_centroid","log_peak","reliable_peak"])
    d=timing.merge(spectral,on="sound_id",validate="one_to_one").merge(
        sample[["sound_id","voicing","restricted_voicing",*VOWELS]],on="sound_id",validate="one_to_one")
    planned,fractional=planned_fits(d,workers)
    peak_sample = d[d.reliable_peak]
    peak_result = vowels(peak_sample, "log_peak")
    result=dict(annotation_files=n_files,response_classes=n_classes,coverage=audit,
                planned=planned,fractional=fractional,
                vowel=[vowels(d, "log_centroid"), peak_result],
                vowel_same_sample=[vowels(peak_sample, "log_centroid"), peak_result],
                onset_comparison=onset_comparison(d),
                duration_checks=duration_checks(d),
                voicing_checks=voicing_checks(d, planned, token_counts))
    (args.out/"submission_results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
