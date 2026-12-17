"""Two diseases in one patient (17 December 2026): the intuition engine's pairs measured where they matter. No cost.

    python3 scripts/dual_cases.py --cases all_phenopackets.zip --mondo mondo.obo --profiles library/profiles \
        --names library/names.json --hpo hp.obo [--limit 200] --out out

The step-by-step bench holds Mendelian cases with one diagnosis each, where the intuition engine's pairs rarely
apply. A patient with two diseases is the case they are for. As the published benchmarks of dual diagnoses do
(cases made by joining two real cases), each case here joins two phenopackets of the same draw as
``phenopacket_cases`` -- the first with the second, the third with the fourth, in the order of the seeded draw:

- the features observed in either are observed; a feature excluded in one and observed in the other is observed;
- the diagnostic path runs on the whole case (``case_diagnosis.diagnose``) with every feature known;
- the same ranking is read twice: as it is (singles and the pairs the intuition engine let through), and without
  the pairs (the singles alone, which the pairs do not change).

Reported, fixed before the first run: both diseases within the first k (a pair holding both counts for both at its
rank; else each disease at the first entry that holds it), with and without the pairs, paired (McNemar); and how
often the pair of the two documented diseases is itself a hypothesis of the ranking, and where.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
TOP = (1, 3, 5, 10, 20)


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def joined(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """One patient with the features of both cases (an observed feature wins over the other's exclusion)."""
    observed: dict[str, dict[str, Any]] = {}
    excluded: dict[str, dict[str, Any]] = {}
    for p in (a, b):
        for f in p.get("phenotypicFeatures", []):
            code = (f.get("type") or {}).get("id", "")
            if not code:
                continue
            (excluded if f.get("excluded") else observed).setdefault(code, f)
    feats = list(observed.values()) + [f for c, f in excluded.items() if c not in observed]
    return {"id": f"{a.get('id')}+{b.get('id')}", "phenotypicFeatures": feats}


def both_rank(ranking: list[dict[str, Any]], pair: tuple[str, str], profile_of: dict[str, str],
              with_pairs: bool) -> tuple[int | None, int | None]:
    """(the rank at which both documented diseases are reached, the rank of the pair of both as one hypothesis)."""
    entries = [[profile_of.get(i, i) for i in str(r.get("disease")).split("+")] for r in ranking]
    if not with_pairs:
        entries = [e for e in entries if len(e) == 1]
    first: dict[str, int] = {}
    as_pair = None
    for n, e in enumerate(entries, 1):
        for d in e:
            first.setdefault(d, n)
        if as_pair is None and len(e) == 2 and set(e) == set(pair):
            as_pair = n
    reached = max(first[d] for d in pair) if all(d in first for d in pair) else None
    return reached, as_pair


def mcnemar(b: int, c: int) -> float:
    from math import comb
    n = b + c
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--mondo", type=Path, required=True)
    ap.add_argument("--profiles", default="")
    ap.add_argument("--names", default="")
    ap.add_argument("--hpo", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--out", type=Path, default=Path("dual_cases"))
    args = ap.parse_args(argv)
    pp, pc = _script("phenopacket_cases"), _script("published_cases")
    from melampo.app import build_default_runtime
    from melampo.memory import disease_profiles as dp
    from melampo.reasoning.case_diagnosis import diagnose, hpo_below

    mondo = dp.Terms.from_obo(args.mondo.read_text("utf-8", errors="replace").splitlines())
    mapping = pp.to_mondo(mondo.xrefs)
    library = pc.library_from(args.profiles, args.names)
    below = hpo_below(str(args.hpo))
    profile_of = {"cand:" + hashlib.sha256(k.encode()).hexdigest()[:12]: k for k in library.profiles}
    pipeline = build_default_runtime().pipeline
    drawn = []
    for p in pp.sample(pp.packets(args.cases), args.limit):
        d = next((m for i in pp.diagnosis_ids(p) for m in [i if i.startswith("MONDO:") else mapping.get(i, "")]
                  if m and m in library.profiles), "")
        if d:
            drawn.append((p, d))
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with (args.out / "results.jsonl").open("w", encoding="utf-8") as fh:
        for (a, da), (b, db) in zip(drawn[0::2], drawn[1::2]):
            case = joined(a, b)
            labels = [label for _, label, excluded in pp.features(case) if not excluded]
            out = diagnose(pp.graph_of(case), library, proposals=pipeline._graph_candidates_for(labels), below=below)
            with_p, as_pair = both_rank(out["ranking"], (da, db), profile_of, True)
            without_p, _ = both_rank(out["ranking"], (da, db), profile_of, False)
            row = {"case": case["id"], "diseases": [da, db], "both_with_pairs": with_p,
                   "both_without_pairs": without_p, "pair_rank": as_pair,
                   "pairs_in_ranking": sum(1 for r in out["ranking"] if "+" in str(r.get("disease"))),
                   "lateral_unclear": out["lateral"].get("unclear")}
            rows.append(row)
            fh.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
    n = len(rows)
    got: dict[str, Any] = {"cases": n, "with_a_pair_in_the_ranking": sum(1 for r in rows if r["pairs_in_ranking"]),
                           "the_pair_of_both_ranked": sum(1 for r in rows if r["pair_rank"])}
    K = lambda r, k: (r.get(k) or 10 ** 9)  # noqa: E731
    for k in TOP:
        w = sum(1 for r in rows if K(r, "both_with_pairs") <= k)
        wo = sum(1 for r in rows if K(r, "both_without_pairs") <= k)
        gained = sum(1 for r in rows if K(r, "both_with_pairs") <= k < K(r, "both_without_pairs"))
        lost = sum(1 for r in rows if K(r, "both_without_pairs") <= k < K(r, "both_with_pairs"))
        got[f"top{k}"] = {"with_pairs": w, "without_pairs": wo, "gained": gained, "lost": lost,
                          "p_mcnemar": round(mcnemar(gained, lost), 4), "interval_95": pc.wilson(w, n)}
    (args.out / "summary.json").write_text(json.dumps(got, indent=1) + "\n", "utf-8")
    print(json.dumps(got))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
