#!/usr/bin/env python
"""The choice of the rules of the reading of spicules on LIDC-IDRI 'misura' (8 December 2026).

The first contour run (72 of the 80 'misura' nodules outside the pilot release) read 14 of 15 spiculated nodules as
the readers do, but only 18 of 45 smooth ones: the starting values saw spicules and lobes where four radiologists see
none. The thresholds were starting values, to be chosen on 'misura' and verified on 'verifica'
(``imaging.spicules``). This script makes the choice, by a rule fixed before it is run:

* the replay of 'misura' (``lidc_probe.py --sweep-spicules``) keeps, for each nodule, the reading under every pair of
  the threshold over the tissue around and the least length of a strand (``SWEEP_NOISE_K x SWEEP_MIN_STRAND_MM``),
  with each strand's facts (length, base, taper, whether it goes on, lies against the lesion, reaches the pleura);
* each combination of that pair with the rules that turn strands into a category (``GRID``) is scored as a fifth
  reader against the four readers' ratings, as the lesion comparison bench scores it, by category;
* the chosen one has the highest share in its worst category (among the categories with at least
  ``MIN_LESIONS`` nodules), then the highest share overall, then the fewest values changed from the starting ones.

What is chosen here is verified on 'verifica', never seen while choosing; only there can the attribute qualify.

    python scripts/spicule_rule_choice.py --lidc lidc.json [--out choice.json]
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from melampo.evaluation import lesion_comparison_bench as bench

START = {"noise_k": 3.0, "min_strand_mm": 2.0, "tapers_below": 1.0, "max_base_mm": 3.0, "min_spicules": 2,
         "lobulated": 0.05, "continues_is_vessel": False, "fewer_spicules": "irregular"}
GRID = {"tapers_below": (1.0, 0.9, 0.8, 0.7, 0.6), "max_base_mm": (3.0, 2.5, 2.0, 1.5),
        "min_spicules": (2, 3, 4, 5, 6), "lobulated": (0.05, 0.08, 0.1, 0.15, 0.2),
        "continues_is_vessel": (False, True),
        # fewer spicules than a spiculated margin needs: a category of its own, or a margin the readers call smooth
        # (LIDC's spiculation 1-2 is "smooth" in data/imaging/lidc_ratings.json)
        "fewer_spicules": ("irregular", "smooth")}
MIN_LESIONS = 5


def kind_of(strand: dict[str, Any], transition: float, rules: dict[str, Any]) -> str:
    """The kind of a strand under ``rules``, in the order ``spicules.spicule_profile`` decides it."""
    if strand.get("reaches_edge"):
        return "pleural_tag"
    tapers = strand["taper"] < rules["tapers_below"]
    if (strand.get("continues") and (not tapers or rules["continues_is_vessel"])) or strand.get("lying"):
        return "vessel"
    if not tapers:
        return "not_tapering"
    if strand["base_width_mm"] > rules["max_base_mm"]:
        return "broad"
    if strand["base_width_mm"] < transition:
        return "fragment"
    return "spicule"


def category_of(reading: dict[str, Any] | None, rules: dict[str, Any]) -> str | None:
    """The category of one reading (``SpiculeProfile.as_dict``) under ``rules``; None when not read."""
    if not reading or reading.get("status") != "read":
        return None
    transition = float(reading.get("edge_transition_mm") or 0.0)
    spicules = sum(kind_of(s, transition, rules) == "spicule" for s in reading.get("strands") or ())
    if spicules >= rules["min_spicules"]:
        return "spiculated"
    if (reading.get("lobulation") or 0.0) >= rules["lobulated"] and reading.get("notched"):
        return "lobulated"
    return "smooth" if spicules == 0 else rules["fewer_spicules"]


def score(rows: list[dict[str, Any]], key: str, rules: dict[str, Any], table: dict[str, Any]) -> dict[str, Any]:
    by: dict[str, list[int]] = {}
    for row in rows:
        sweep = ((row.get("prompt") or {}).get("spicule_sweep") or {})
        _, readers = bench.readers_of(row, "spicules", table)
        outcome = bench.as_a_reader_category(category_of(sweep.get(key), rules), readers)
        given = [v for v in readers if v is not None]
        if outcome in (bench.LIKE, bench.UNLIKE) and given:
            for c in bench._most(given):
                by.setdefault(str(c), [0, 0])
                by[str(c)][0] += outcome == bench.LIKE
                by[str(c)][1] += 1
    counted = {c: v for c, v in by.items() if v[1] >= MIN_LESIONS}
    worst = min((v[0] / v[1] for v in counted.values()), default=0.0)
    like, judged = sum(v[0] for v in by.values()), sum(v[1] for v in by.values())
    return {"worst": round(worst, 4), "share": round(like / judged, 4) if judged else 0.0,
            "by_category": {c: f"{v[0]}/{v[1]}" for c, v in sorted(by.items())}}


def choose(rows: list[dict[str, Any]], table: dict[str, Any] | None = None) -> dict[str, Any]:
    table = table or bench.load_ratings()
    rows = [r for r in rows if not r.get("error")]
    keys = sorted({k for r in rows for k in ((r.get("prompt") or {}).get("spicule_sweep") or {})})
    if not keys:
        raise SystemExit("no spicule_sweep in the rows: replay with lidc_probe.py --sweep-spicules")
    names = list(GRID)
    results = []
    for key in keys:
        noise_k, min_strand = (float(x[1:]) for x in key.split("_"))
        for values in itertools.product(*(GRID[n] for n in names)):
            rules = dict(zip(names, values)) | {"noise_k": noise_k, "min_strand_mm": min_strand}
            s = score(rows, key, rules, table)
            changed = sum(rules[n] != START[n] for n in START)
            results.append((s["worst"], s["share"], -changed, key, rules, s))
    results.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    best = results[0]
    start_key = f"k{START['noise_k']:g}_m{START['min_strand_mm']:g}"
    start = score(rows, start_key, START, table) if start_key in keys else None
    return {"rule": f"highest share in the worst category (>= {MIN_LESIONS} nodules), then overall, then fewest "
                    "changes",
            "nodules": len(rows), "chosen": best[4], "chosen_score": best[5], "starting_score": start,
            "next": [{"rules": r[4], **r[5]} for r in results[1:6]]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lidc", required=True)
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    out = choose(json.loads(Path(args.lidc).read_text()))
    text = json.dumps(out, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
