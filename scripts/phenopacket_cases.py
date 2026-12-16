"""The diagnostic path on published cases already coded (15 December 2026): Phenopacket Store, at no cost.

    python3 scripts/phenopacket_cases.py pmids --cases all_phenopackets.zip > pmids.txt
    python3 scripts/phenopacket_cases.py coverage|run --cases all_phenopackets.zip --mondo mondo.obo \
        --profiles library/profiles --names library/names.json --hpo hp.obo [--limit 200] --out out

Phenopacket Store (Danis et al., HGG Advances 2025; https://github.com/monarch-initiative/phenopacket-store, CC BY
4.0): several thousand GA4GH phenopackets of individuals with Mendelian diseases, each curated from a published case
report -- the phenotypic features observed and excluded as HPO terms, the diagnosis, the publication. No text is
read, so no model is asked: what is measured is the **diagnostic path** (``case_diagnosis``: profiles, states,
ranking), with the rapid part of the intuition engine as in the pipeline and, since 16 December 2026, every profile
of the library that shares a manifestation with the case (``case_diagnosis.add_library``). The reading is measured apart (the output review; ``published_cases.py`` on MedCaseReasoning end to end).

**No circularity.** The HPO annotations cite their publications, and some cite the same case reports Phenopacket
Store curates. ``filter-hpoa`` writes the annotations without every line whose reference is a publication of the
store (the list ``pmids`` gives), and that file is the only one the evaluation reads: for the curated profiles AND for
the concept graph the rapid part ranks on (``MELAMPO_HPOA_PATH``). The first run (15 December 2026) gave the concept
graph the whole file, and decides nothing.

**The sample, fixed before**: one phenopacket per disease, the first by its id in each disease's cohort, the diseases
in the order of a draw with the seed below; ``--limit`` of them. The criterion is published_cases.py's (VALIDATION,
2026-12-15): top 1/3/5 of case_diagnosis with their 95% intervals. The run of 16 December 2026 removed the October
path (paired top 5: 7 cases found only by the path, none only by the October path, p 0.016); a run is compared with
a reference run on the same cases (``--reference``: its results.jsonl; paired, exact McNemar).
Since 16 December 2026 each row also gives ``rank_class``, the rank of the first disease of the same OMIM
phenotypic series (``series``), and the summary ``class_top1/3/5`` beside the strict ``top1/3/5``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import sys
import zipfile
from pathlib import Path
from typing import Any, Callable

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


def series(mondo) -> Callable[[str], set[str]]:
    """The class of a disease for the evaluation (16 December 2026): the MONDO groupings above it (is_a, itself
    included) that cross-reference an OMIM phenotypic series (``OMIMPS:``). OMIM groups in a phenotypic series
    the diseases with a similar phenotype caused by different genes, the subtypes no clinician tells apart from the
    phenotype alone (Bardet-Biedl syndrome 1..26). A disease in no series is its own class. The strict rank stays
    the first result; the class rank is reported beside it, never in its place."""
    grouping = {t for t, xs in mondo.xrefs.items() if any(x.startswith("OMIMPS:") for x in xs)}
    memo: dict[str, set[str]] = {}

    def classes(term: str) -> set[str]:
        if term not in memo:
            seen, todo, out = set(), [term], set()
            while todo:
                t = todo.pop()
                if t in seen:
                    continue
                seen.add(t)
                if t in grouping:
                    out.add(t)
                todo.extend(mondo.parents.get(t, ()))
            memo[term] = out or {term}
        return memo[term]

    return classes


def class_position(ranking: list[dict[str, Any]], disease_id: str, profile_of: dict[str, str],
                   classes: Callable[[str], set[str]]) -> int | None:
    """Where the first disease of the documented disease's class stands in the ranking (``profile_of``: the
    ranking's ``cand:`` ids back to the profile ids)."""
    wanted = classes(disease_id)
    for i, r in enumerate(ranking, start=1):
        # a pair of the intuition engine (``a+b``) holds the class if either of its diseases does
        if any(classes(profile_of.get(x, x)) & wanted for x in str(r.get("disease")).split("+")):
            return i
    return None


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


def why(entry: dict[str, Any] | None, features_present: int, features_absent: int) -> dict[str, Any] | None:
    """What a ranked disease's odds rest on (16 December 2026, to understand the ranking before changing it): how
    many of its manifestations weighed present or absent, how many observations it left unexplained, the sum of
    each kind, and the five strongest contributions. More present contributions than present features means one
    observation counted through several manifestations."""
    if not entry:
        return None
    kinds: dict[str, list[float]] = {"present": [], "absent": [], "no_match": [], "other": []}
    for c in entry.get("contributions", []):
        kind = "no_match" if str(c["manifestation"]).startswith("observed:") else \
            "present" if c["state"] == "present" else "absent" if c["state"] == "absent" else "other"
        kinds[kind].append(c["log10_lr"])
    strongest = sorted(entry.get("contributions", []), key=lambda c: -abs(c["log10_lr"]))[:5]
    return {"words": entry.get("words"), "log10_odds": entry.get("log10_odds"),
            "features_present": features_present, "features_absent": features_absent,
            **{f"n_{k}": len(v) for k, v in kinds.items()},
            **{f"sum_{k}": round(sum(v), 3) for k, v in kinds.items()},
            "strongest": [(c["words"], c["state"], c["log10_lr"]) for c in strongest]}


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
    ap.add_argument("--reference", type=Path, help="a previous run's results.jsonl, compared case by case")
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
    classes = series(mondo)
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
    profile_of = {"cand:" + hashlib.sha256(k.encode()).hexdigest()[:12]: k for k in library.profiles}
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
                   "exams_to_propose": len(out.get("exams_to_propose", []))}
            row["rank_class"] = class_position(ranking, disease_id, profile_of, classes)
            row["class"] = sorted(classes(disease_id))
            at = row["rank_case_diagnosis"]
            n_present = sum(1 for _, _, ex in features(p) if not ex)
            n_absent = sum(1 for _, _, ex in features(p) if ex)
            row["why_first"] = why(ranking[0] if ranking else None, n_present, n_absent)
            row["why_documented"] = why(ranking[at - 1] if at else None, n_present, n_absent)
        except Exception as error:  # noqa: BLE001 -- one case must not stop the run; it says why
            row = {"case": str(p.get("id", "")), "disease": disease_id, "status": f"failed:{type(error).__name__}"}
        rows.append(row)
        with results.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    by_class = pc.summary(rows, key="rank_class", label="class_top")
    got = {**pc.summary(rows), **{k: v for k, v in by_class.items() if k.startswith("class_top")},
           "in_a_series": sum(1 for r in rows if r.get("class") and r["class"] != [r["disease"]]),
           "knowledge": getattr(library, "version", ""), "sample": len(chosen),
           "found_by_the_rapid_part": sum(1 for r in rows if r.get("rank_proposed")),
           "ranked_median": sorted(r.get("ranked", 0) for r in rows)[len(rows) // 2] if rows else 0}
    if args.reference and args.reference.exists():
        reference = [json.loads(x) for x in args.reference.read_text("utf-8").splitlines() if x.strip()]
        got["against_reference"] = {f"top{k}": pc.compare(rows, reference, k) for k in pc.TOP}
        if any("rank_class" in r for r in reference):
            got["against_reference_class"] = {f"top{k}": pc.compare(rows, reference, k, key="rank_class")
                                              for k in pc.TOP}
    (args.out / "summary.json").write_text(json.dumps(got, indent=1) + "\n", "utf-8")
    print(json.dumps(got))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
