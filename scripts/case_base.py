#!/usr/bin/env python
"""The archive of the confirmed cases in the database (28 November 2026): add, list, compare, remove, export.

    python scripts/case_base.py add --case CASE              # the diagnosis confirmed in the review mask
    python scripts/case_base.py add --graph graph.json --origin published_case:PMID:123 \
        --diagnosis "words" [--concept MONDO:...] --basis histopathology
    python scripts/case_base.py list
    python scripts/case_base.py similar (--case CASE | --graph graph.json) [--hpo hp.obo]
    python scripts/case_base.py remove --key c-...
    python scripts/case_base.py export --out cases.json [--k 12]

The archive is ``MELAMPO_CASE_BASE`` (``falkordb``, the project's connection, or a FalkorDBLite file ``*.db``), and
the cases are stored pseudonymised with the secret ``DB_PASSWORD`` (``memory/case_base.py``). ``add --case`` takes
the case of the review mask whose diagnosis a second person confirmed (the same as the mask's button); ``add
--graph`` adds a case report of the literature read by the same procedure (its graph only; its text is not kept),
with its diagnosis and the source that confirms it; ``--diagnosis`` can be given more than once, each with its
``--concept`` in the same order. ``export`` writes the cases that may leave the controller, anonymised, with the
report of the three criteria (``memory/case_anonymisation.py``); nothing else ever leaves.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from melampo.clinical.case_graph import CaseGraph
from melampo.data.case_review import CASES, CaseFolder
from melampo.memory.case_base import PUBLISHED, CaseBase


def _base() -> CaseBase:
    base = CaseBase.from_env()
    if base is None:
        raise SystemExit("MELAMPO_CASE_BASE is not set: 'falkordb' or the path of a FalkorDBLite file (.db)")
    return base


def _folder(args) -> CaseFolder:
    folder = next((c for c in CaseFolder.all(args.cases) if c.id == args.case), None)
    if folder is None:
        raise SystemExit(f"no case {args.case!r} in {args.cases}")
    return folder


def add(args) -> dict:
    base = _base()
    if args.case:
        return _folder(args).archive_diagnosis(base)
    if not args.graph or not args.origin.startswith(f"{PUBLISHED}:"):
        raise SystemExit(f"--case, or --graph with --origin {PUBLISHED}:<reference>")
    if not args.diagnosis:
        raise SystemExit("--diagnosis is needed for a published case")
    concepts = list(args.concept or [])
    if len(concepts) > len(args.diagnosis):
        raise SystemExit("more --concept than --diagnosis")
    diagnoses = [{"words": w, "concept": concepts[i] if i < len(concepts) else ""} for i, w in enumerate(args.diagnosis)]
    graph = CaseGraph.from_dict(json.loads(Path(args.graph).read_text("utf-8")))
    return base.add(graph, diagnoses, args.basis, args.origin, blinded=True if args.blinded else None)


def listing(args) -> dict:
    heads = [h for _, h in _base().confirmations()]
    return {"cases": len(heads), "by_part": dict(Counter(h["part"] for h in heads)),
            "by_basis": dict(Counter(h["basis"] for h in heads)),
            "by_origin": dict(Counter(h["origin"].partition(":")[0] for h in heads)),
            "diagnoses": dict(Counter(d.get("concept") or d.get("words") for h in heads for d in h["diagnoses"]))}


def similar(args) -> dict:
    from melampo.reasoning.case_analogy import similar as find
    from melampo.reasoning.case_diagnosis import hpo_below

    if args.case:
        data = _folder(args).graph()
        if not data:
            raise SystemExit(f"the case {args.case!r} has no graph yet: read it in the review mask first")
        graph = CaseGraph.from_dict(data)
    elif args.graph:
        graph = CaseGraph.from_dict(json.loads(Path(args.graph).read_text("utf-8")))
    else:
        raise SystemExit("--case or --graph")
    return find(graph, _base(), below=hpo_below(args.hpo or ""))


def remove(args) -> dict:
    _base().remove(args.key)
    return {"removed": args.key}


def export(args) -> dict:
    from melampo.memory.case_anonymisation import anonymise

    out = anonymise(_base().records(), k=args.k)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out["report"]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    a = sub.add_parser("add")
    a.add_argument("--case")
    a.add_argument("--cases", type=Path, default=CASES)
    a.add_argument("--graph", type=Path)
    a.add_argument("--origin", default="")
    a.add_argument("--diagnosis", action="append")
    a.add_argument("--concept", action="append")
    a.add_argument("--basis", default="")
    a.add_argument("--blinded", action="store_true")
    sub.add_parser("list")
    s = sub.add_parser("similar")
    s.add_argument("--case")
    s.add_argument("--cases", type=Path, default=CASES)
    s.add_argument("--graph", type=Path)
    s.add_argument("--hpo", default="")
    r = sub.add_parser("remove")
    r.add_argument("--key", required=True)
    x = sub.add_parser("export")
    x.add_argument("--out", type=Path, required=True)
    x.add_argument("--k", type=int, default=12)
    args = ap.parse_args(argv)
    try:
        out = {"add": add, "list": listing, "similar": similar, "remove": remove, "export": export}[args.command](args)
    except ValueError as error:
        print(json.dumps({"refused": str(error)}, ensure_ascii=False))
        return 1
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
