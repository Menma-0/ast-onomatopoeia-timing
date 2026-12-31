"""Check the 37 aggregate files from run.sh against the published references."""

import argparse
import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COUNTS = {"base": 9, "results": 28}
RTOL = 1e-6
ATOL = 1e-8


def compare(ref, got, key):
    if isinstance(ref, dict):
        if ref.keys() != got.keys():
            raise AssertionError(f"{key} fields differ: {ref.keys() ^ got.keys()}")
        for k in ref:
            compare(ref[k], got[k], f"{key}/{k}")
    elif isinstance(ref, list):
        if len(got) != len(ref):
            raise AssertionError(f"{key}: expected {len(ref)} entries, found {len(got)}")
        for i, (a, b) in enumerate(zip(ref, got)):
            compare(a, b, f"{key}/{i}")
    elif isinstance(ref, float):
        if not math.isclose(ref, got, rel_tol=RTOL, abs_tol=ATOL):
            raise AssertionError(f"{key}: {ref} vs {got}")
    elif ref != got:
        raise AssertionError(f"{key}: {ref} vs {got}")


def check_file(reference, generated):
    if reference.suffix == ".csv":
        pd.testing.assert_frame_equal(
            pd.read_csv(reference),
            pd.read_csv(generated),
            rtol=RTOL,
            atol=ATOL,
            obj=reference.name,
        )
        return

    ref, got = (json.loads(path.read_text(encoding="utf-8")) for path in (reference, generated))
    if reference.name == "alignment.json":
        # Only the local run contains the example used to draw Fig. S1.
        got.pop("illustration")
    if reference.name == "reference_results.json":
        ref.pop("environment")
        got.pop("environment")
    compare(ref, got, reference.name)


def main(out):
    checked = 0
    for folder, count in COUNTS.items():
        # The two fixed identifier lists are inputs. The separate command in
        # code/additional/ verifies its own output under results/additional/.
        references = sorted(
            p
            for p in (ROOT / folder).iterdir()
            if p.is_file()
            and p.suffix in {".json", ".csv"}
            and p.name != "primary_sound_ids.json"
        )
        if len(references) != count:
            raise ValueError(
                f"Expected {count} reference files in {folder}, found {len(references)}"
            )
        for reference in references:
            check_file(reference, out / folder / reference.name)
            checked += 1
            print("OK", reference.name)
    print(checked, "tables checked.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Output directory from run.sh")
    main(parser.parse_args().output)
