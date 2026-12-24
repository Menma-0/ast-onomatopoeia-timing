"""Reproduce the supplementary diagnostics and compare them with the distributed results."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE, RESULTS = ROOT / "base", ROOT / "results"
REFERENCE = RESULTS / "additional" / "diagnostics.json"
sys.path[:0] = [str(ROOT / "code"), str(BASE)]
sys.dont_write_bytecode = True
for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

from check import compare
from signs import SEED, vowel_tests


def recalculate(archive, wav_root):
    from inputs import reconstruct
    from models import models

    data, counts = reconstruct(BASE, archive, wav_root)
    print("Primary waveform measurements ready.", flush=True)
    reference = json.loads((BASE / "submission_results.json").read_text(encoding="utf-8"))
    result = models(data, reference)
    print("Duration and frequency checks ready.", flush=True)
    return dict(seed=SEED, acceptance=counts, **result, vowel_tests=vowel_tests(RESULTS, data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--within-only", action="store_true",
                        help="Check within-type vowel tests from aggregate tables only")
    parser.add_argument("archive", nargs="?", type=Path, metavar="ANNOTATIONS_ZIP")
    parser.add_argument("wav_root", nargs="?", type=Path, metavar="WAV_ROOT")
    parser.add_argument("output", nargs="?", type=Path, metavar="NEW_OUTPUT_DIR")
    args = parser.parse_args()
    expected = json.loads(REFERENCE.read_text(encoding="utf-8"))
    if args.within_only:
        if args.archive or args.wav_root or args.output:
            parser.error("--within-only takes no input or output paths")
        observed = vowel_tests(RESULTS)
        for model, tests in expected["vowel_tests"].items():
            tests["W"].pop("p_cr1_holm6", None)
            tests["W"].pop("p_wild_holm6", None)
            compare(tests["W"], observed[model]["W"], model)
            print(model, "W joint p =", observed[model]["W"]["p_wild"])
        print("Within-type vowel diagnostics verified.")
        return
    if not args.archive or not args.wav_root or not args.output:
        parser.error("Provide ANNOTATIONS_ZIP WAV_ROOT NEW_OUTPUT_DIR or use --within-only")
    if not args.archive.is_file() or not args.wav_root.is_dir() or args.output.exists():
        parser.error("Check the two input paths and choose a new output directory")
    result = recalculate(args.archive, args.wav_root)
    args.output.mkdir(parents=True, exist_ok=False)
    target = args.output / REFERENCE.name
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    compare(expected, json.loads(target.read_text(encoding="utf-8")), target.name)
    print("All additional diagnostics verified.")


if __name__ == "__main__":
    main()
