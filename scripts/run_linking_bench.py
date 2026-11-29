#!/usr/bin/env python
"""Run the linking bench (offline; ``src/melampo/evaluation/linking_bench.py`` says what it measures).

    python scripts/run_linking_bench.py [--uberon data/linking/uberon-basic.obo] [--out linking.json]
        [--markdown linking.md] [--workers 4]

The linker is the one ``data.report_reading.build_linker`` builds, with its deterministic stages only (no model),
which is what the one procedure codes a card's site with. With ``--uberon`` (the pinned release the workflow
downloads) the linker has UBERON's graph and its terms in the pool, as in use when ``MELAMPO_UBERON`` is set.
No network, no key, no patient data.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from melampo.data.report_reading import build_linker  # noqa: E402
from melampo.evaluation import linking_bench as lb  # noqa: E402
from melampo.reading.site import deterministic  # noqa: E402


def run(uberon: str | None = None, workers: int = 4) -> dict:
    linker, notes = build_linker(uberon)
    linker = deterministic(linker)
    sets = lb.load_sets()
    report = {"notes": notes, "uberon": bool(uberon and Path(uberon).exists()),
              "linker": {n: lb.evaluate_anatomy_linker(linker, rows, workers) for n, rows in sets.items()},
              "site_code": {n: lb.evaluate_site_code(linker, rows, workers=workers) for n, rows in sets.items()},
              "site_code_side_apart": {n: lb.evaluate_site_code(linker, rows, apart=True, workers=workers)
                                       for n, rows in sets.items()},
              "near_misses": lb.evaluate_near_misses(linker, lb.near_misses())}
    return report


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--uberon", default="")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--markdown", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    if args.uberon and not Path(args.uberon).exists():
        print(f"{args.uberon} not found: the linker runs without UBERON", file=sys.stderr)
    report = run(args.uberon or None, args.workers)
    text = lb.render_markdown(report)
    if args.out:
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")
    if args.markdown:
        args.markdown.write_text(text, "utf-8")
    print(text)
    wrong = sum(r["outcomes"].get("wrong", 0) for key in ("linker", "site_code", "site_code_side_apart")
                for r in report[key].values())
    near = sum(c.get("near_miss_given_the_class", 0) + c.get("paraphrase_given_another_class", 0)
               for c in report["near_misses"]["by_category"].values())
    return 1 if wrong or near else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
