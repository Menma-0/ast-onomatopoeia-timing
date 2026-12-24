"""Recompute the annotation and inventory cross-tabulations for Table S1."""
import csv, json, sys
from pathlib import Path
from collections import Counter, defaultdict
JP, BASE, OUT = map(Path, sys.argv[1:])

def read(path):
    return path.read_text(encoding="utf-8-sig")


def rows(path):
    return [r for r in csv.reader(read(path).splitlines()) if r]


def source(sid):
    return sid.rsplit("/", 1)[0]


def annotations():
    groups, info = defaultdict(list), {}
    for f in sorted(JP.rglob("*.ono")):
        sid = f.relative_to(JP).with_suffix("").as_posix()
        items = rows(f)
        table = {i: (w, int(c)) for _, i, w, c in items}
        if sid in info or not items or len(items) != len(table):
            raise ValueError("Check annotation identifiers")
        groups[tuple((p, w) for p, _, w, _ in items)].append(sid)
        acc = f.with_name(f.name[:-4] + ".acc")
        ratings = defaultdict(list)
        if acc.is_file():
            for i, w, _, v in rows(acc):
                if table[i][0] != w or not 1 <= int(v) <= 5:
                    raise ValueError("Check acceptance rating ID and spelling")
                ratings[i].append(int(v))
        high = {i for i, (_, c) in table.items() if c >= 4}
        passed = {i for i, a in ratings.items() if i in high and sum(a) >= 4 * len(a)}
        data = Counter(files=1, acc_files=int(acc.is_file()), responses=len(items),
                       conf_ge4=len(high), rated=len(ratings), ratings=sum(map(len, ratings.values())),
                       rated_below_conf4=len(ratings.keys() - high), eligible_responses=len(passed),
                       conf_ge4_unrated=len(high - ratings.keys()),
                       conf_ge4_unrated_any=int(bool(high - ratings.keys())),
                       any_eligible=int(bool(passed)), any_conf_ge4=int(bool(high)),
                       any_rated=int(bool(ratings)), hidden=int(f.name == ".ono"))
        info[sid] = data, {p for p, *_ in items}
    return groups, info


def main():
    groups, info = annotations()
    single = {g[0] for g in groups.values() if len(g) == 1}
    shared = [g for g in groups.values() if len(g) > 1]
    known = set(info)
    present=set(read(BASE/"waveform_ids.txt").splitlines())
    eligible = {i for i, (c, _) in info.items() if c["any_eligible"]}
    hidden = {i for i, (c, _) in info.items() if c["hidden"]}
    matched, missing = single & present, single - present
    fixed = set(json.loads(read(BASE / "primary_sound_ids.json"))["reconstructed_primary_ids"])
    excluded = set(json.loads(read(BASE / "sample_flow.json"))["excluded_spectral_record_ids"])
    assert fixed == matched - excluded and len(present) == 8542

    def summarize(ids):
        c = Counter()
        for i in ids:
            c.update(info[i][0])
        c.update(types=len(set(map(source, ids))), listeners=len(set().union(*(info[i][1] for i in ids))))
        return c

    results = {
        "all": summarize(known), "distinct_sets": len(groups),
        "shared": summarize(known - single),
        "shared_groups": dict(total=len(shared), complete=sum(set(g) <= present for g in shared),
                              partial=sum(bool(set(g) & present) and bool(set(g) - present) for g in shared),
                              none=sum(not set(g) & present for g in shared),
                              multiple_types=sum(len(set(map(source, g))) > 1 for g in shared),
                              wavs=len((known - single) & present)),
        "eligibility": dict(all_eligible=len(eligible), unnumbered_eligible=len(hidden & eligible),
                            numbered_disagreement=len((eligible - hidden) ^ present),
                            singleton_disagreement=len((eligible & single) ^ matched)),
        "singleton": summarize(single), "matched": summarize(matched), "missing": summarize(missing),
        "missing_with_acc": summarize({i for i in missing if info[i][0]["acc_files"]}),
        "missing_without_acc": summarize({i for i in missing if not info[i][0]["acc_files"]}),
        "excluded": summarize(excluded),
        "primary": summarize(fixed),
    }
    path = OUT / "selection.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
