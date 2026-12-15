"""The diagnostic path on published cases already coded (15 December 2026): Phenopacket Store, at no cost.

    python3 scripts/phenopacket_cases.py pmids --cases all_phenopackets.zip > pmids.txt
    python3 scripts/phenopacket_cases.py coverage|run --cases all_phenopackets.zip --mondo mondo.obo \
        --profiles library/profiles --names library/names.json --hpo hp.obo [--limit 200] --out out

Phenopacket Store (Danis et al., HGG Advances 2025; https://github.com/monarch-initiative/phenopacket-store, CC BY
4.0): several thousand GA4GH phenopackets of individuals with Mendelian diseases, each curated from a published case
report -- the phenotypic features observed and excluded as HPO terms, the diagnosis, the publication. No text is
read, so no model is asked: what is measured is the **diagnostic path** (``case_diagnosis``: profiles, states,
ranking), with the rapid part of the intuition engine as in the pipeline, and the October path on the same
findings. The reading is measured apart (the output review; ``published_cases.py`` on MedCaseReasoning end to end).

**No circularity.** The HPO annotations cite their publications, and some cite the same case reports Phenopacket
Store curates. ``filter-hpoa`` writes the annotations without every line whose reference is a publication of the
store (the list ``pmids`` gives), and that file is the only one the evaluation reads: for the curated profiles AND for
the concept graph the rapid part and the October path rank on (``MELAMPO_HPOA_PATH``). The first run (15 December
2026) gave the concept graph the whole file: the October path's top 1 (30 of 84) was measured on annotations made
from those very cases, and that run decides nothing.

**The sample, fixed before**: one phenopacket per disease, the first by its id in each disease's cohort, the diseases
in the order of a draw with the seed below; ``--limit`` of them. The criterion is published_cases.py's (VALIDATION,
2026-12-15): top 1/3/5 of case_diagnosis with their 95% intervals; the October path removed when it does not find
the diagnosis in its first five more often (paired, exact McNemar).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import zipfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

SEED = 20261215


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def packets(path: Path) -> list[dict[str, Any]]:
    """The phenopackets of the store's release ZIP (or of a folder of JSON files)."""
    out = []
    if path.is_dir():
        for f in sorted(path.rglob("*.json")):
            out.append(json.loads(f.read_text("utf-8")))
        return out
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            if name.endswith(".json"):
                try:
                    out.append(json.loads(z.read(name)))
                except ValueError:
                    continue
    return [p for p in out if isinstance(p, dict) and p.get("phenotypicFeatures")]


def diagnosis_ids(packet: dict[str, Any]) -> list[str]:
    ids = [((i.get("diagnosis") or {}).get("disease") or {}).get("id", "") for i in packet.get("interpretations", [])]
    ids += [(d.get("term") or {}).get("id", "") for d in packet.get("diseases", []) if not d.get("excluded")]
    return list(dict.fromkeys(i for i in ids if i))


def pmids(packet: dict[str, Any]) -> list[str]:
    refs = (packet.get("metaData") or {}).get("externalReferences") or []
    return [str(r.get("id")) for r in refs if str(r.get("id", "")).startswith("PMID:")]


def features(packet: dict[str, Any]) -> list[tuple[str, str, bool]]:
    out = []
    for f in packet.get("phenotypicFeatures", []):
        t = f.get("type") or {}
        if str(t.get("id", "")).startswith("HP:"):
            out.append((t["id"], t.get("label", t["id"]), bool(f.get("excluded"))))
    return out


def graph_of(packet: dict[str, Any]):
    """The case's graph: one document, a finding per phenotypic feature (excluded = negated), nothing else -- the
    diagnosis is never in it."""
    from melampo.clinical import case_graph as cg

    graph = cg.CaseGraph(str(packet.get("id", "")))
    graph.documents.append(cg.Document("case", "published case"))
    for i, (code, label, excluded) in enumerate(features(packet)):
        graph.findings.append(cg.Finding(f"f{i}", "case", label, cg.Provenance("case", label),
                                         polarity=cg.NEGATED if excluded else cg.AFFIRMED,
                                         concept=cg.Concept("HPO", code, label), temporality="current"))
    return graph


def to_mondo(mondo_xrefs: dict[str, set[str]]) -> dict[str, str]:
    """OMIM / Orphanet id -> the one MONDO disease that cross-references it (two: none)."""
    seen: dict[str, set[str]] = {}
    for mondo_id, xrefs in mondo_xrefs.items():
        if mondo_id.startswith("MONDO:"):
            for x in xrefs:
                seen.setdefault(x.replace("Orphanet:", "ORPHA:"), set()).add(mondo_id)
    return {k: next(iter(v)) for k, v in seen.items() if len(v) == 1}


def sample(items: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    by_disease: dict[str, dict[str, Any]] = {}
    for p in sorted(items, key=lambda p: str(p.get("id", ""))):
        ids = diagnosis_ids(p)
        if ids and ids[0] not in by_disease:
            by_disease[ids[0]] = p
    diseases = sorted(by_disease)
    random.Random(SEED).shuffle(diseases)
    chosen = [by_disease[d] for d in diseases]
    return chosen[:limit] if limit else chosen


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("pmids", "filter-hpoa", "coverage", "run"))
    ap.add_argument("--hpoa", type=Path, help="filter-hpoa: phenotype.hpoa")
    ap.add_argument("--exclude", type=Path, help="filter-hpoa: the references to leave out (pmids)")
    ap.add_argument("--to", type=Path, help="filter-hpoa: the filtered annotations")
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--mondo", type=Path)
    ap.add_argument("--profiles", default="")
    ap.add_argument("--names", default="")
    ap.add_argument("--hpo", type=Path)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--no-october", action="store_true", help="the diagnostic path only (the October path is slow)")
    ap.add_argument("--out", type=Path, default=Path("phenopacket_cases"))
    args = ap.parse_args(argv)
    if args.cmd == "filter-hpoa":
        drop = set(args.exclude.read_text("utf-8").split()) if args.exclude else set()
        kept = removed = 0
        with args.hpoa.open(encoding="utf-8", errors="replace") as src, args.to.open("w", encoding="utf-8") as dst:
            for line in src:
                parts = line.rstrip("\n").split("\t")
                if not line.startswith(("#", "database_id")) and len(parts) > 4 and \
                        set(parts[4].replace(",", ";").split(";")) & drop:
                    removed += 1
                    continue
                kept += 1
                dst.write(line)
        print(json.dumps({"kept": kept, "removed": removed, "references": len(drop)}))
        return 0
    items = packets(args.cases)
    if args.cmd == "pmids":
        print("\n".join(sorted({x for p in items for x in pmids(p)})))
        return 0
    from melampo.memory import disease_profiles as dp

    pc = _script("published_cases")
    mondo = dp.Terms.from_obo(args.mondo.read_text("utf-8", errors="replace").splitlines())
    mapping = to_mondo(mondo.xrefs)
    library = pc.library_from(args.profiles, args.names)
    args.out.mkdir(parents=True, exist_ok=True)
    chosen = sample(items, args.limit)

    def target(p: dict[str, Any]) -> str:
        for i in diagnosis_ids(p):
            m = i if i.startswith("MONDO:") else mapping.get(i, "")
            if m and library is not None and m in library.profiles:
                return m
        return ""

    if args.cmd == "coverage":
        judged = [p for p in chosen if target(p)]
        got = {"phenopackets": len(items), "diseases": len(sample(items, 0)), "sample": len(chosen),
               "with_profile": len(judged), "knowledge": getattr(library, "version", ""),
               "profiles": len(getattr(library, "profiles", {}) or {}),
               "without_mondo": sum(1 for p in chosen if not any(
                   i.startswith("MONDO:") or i in mapping for i in diagnosis_ids(p)))}
        got["mondo_without_profile"] = got["sample"] - got["with_profile"] - got["without_mondo"]
        (args.out / "coverage.json").write_text(json.dumps(got, indent=1) + "\n", "utf-8")
        print(json.dumps(got))
        return 0
    from melampo.memory.profile_library import norm
    from melampo.reasoning.case_diagnosis import diagnose, hpo_below

    below = hpo_below(str(args.hpo)) if args.hpo else None
    from melampo.app import build_default_runtime

    pipeline = build_default_runtime().pipeline
    rows = []
    results = args.out / "results.jsonl"
    results.write_text("", "utf-8")
    for p in chosen:
        disease_id = target(p)
        if not disease_id:
            continue
        labels = [label for _, label, excluded in features(p) if not excluded]
        try:
            proposals = pipeline._graph_candidates_for(labels)
            out = diagnose(graph_of(p), library, proposals=proposals, below=below)
            ranking = out["ranking"]
            names = {k for k, ids in library.by_name.items() if disease_id in ids}
            proposed = pc.position([norm(str(x.get("condition") or x.get("name") or "")) for x in proposals], names)
            row = {"case": str(p.get("id", "")), "disease": disease_id, "status": "evaluated",
                   "case_diagnosis_status": "ok" if ranking else "no_ranking",
                   "rank_case_diagnosis": pc.ranking_position(ranking, disease_id, library),
                   "ranked": len(ranking), "proposals": len(proposals), "rank_proposed": proposed,
                   "exams_to_propose": len(out.get("exams_to_propose", [])), "rank_october": None}
            if not args.no_october:
                result = pipeline.run({"case_id": f"ppkt-{p.get('id', '')}", "findings": labels})
                october = [norm(str(h.get("label") or "")) for h in
                           (result.get("diagnostic_result") or {}).get("october_path", {}).get("differential", [])]
                row["rank_october"] = pc.position(october, names)
        except Exception as error:  # noqa: BLE001 -- one case must not stop the run; it says why
            row = {"case": str(p.get("id", "")), "disease": disease_id, "status": f"failed:{type(error).__name__}"}
        rows.append(row)
        with results.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    got = {**pc.summary(rows), "knowledge": getattr(library, "version", ""), "sample": len(chosen),
           "october_compared": not args.no_october}
    if args.no_october:         # nothing compared: nothing to decide about the October path
        got["october_comparison"] = {"not_compared": True, "remove_october_path": False}
    (args.out / "summary.json").write_text(json.dumps(got, indent=1) + "\n", "utf-8")
    print(json.dumps(got))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
