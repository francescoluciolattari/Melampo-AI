"""The whole diagnostic path on published cases, revealed step by step (16 December 2026): Phenopacket Store, no cost.

    python3 scripts/sequential_cases.py --cases all_phenopackets.zip --mondo mondo.obo --profiles library/profiles \
        --names library/names.json --hpo hp.obo --genes genes_to_disease.txt [--limit 200] --out out

``phenopacket_cases.py`` gives the diagnostic path every finding of a case at once. A physician does not have them:
the patient presents with a few, and the rest is found by asking -- the exams. This bench measures the path as it
works, as the sequential benchmark of MAI-DxO did (Nori et al. 2025, SDBench: a gatekeeper reveals only what is
asked):

1. **The presentation.** Melampo sees only the features of the earliest onset the case records (an age, or HPO's
   onset classes in their order); without any onset, the first third of the observed features, in the order the
   case lists them. Every excluded feature is hidden: an absence is learned by looking.
2. **The exams.** Each round the path (``case_diagnosis.diagnose``: profiles, rapid part, the intuition engine's
   lateral cycle, the ranking) proposes the exams by expected information gain (``next_exam``); the first not yet
   asked is asked.
3. **The gatekeeper** answers only with what the case holds: present if a hidden observed feature is that term or
   below it (the patient's own, more specific finding is revealed), absent if a hidden excluded feature is that
   term or above it, else "not recorded" -- the exam stays unanswered, as an exam nobody did.
4. **The budget** is the case's own: as many exams as the case has hidden features -- what the physicians of the
   report examined. The rounds stop earlier when the loop has nothing left to ask.
5. **The genetic test.** At the end, exome or genome sequencing (ACMG, Manickam et al. 2021: a first- or
   second-tier test for suspected Mendelian disease). Its result is the case's causative gene; the diseases the
   public gene-disease associations link to it (HPO's genes_to_disease, from OMIM and Orphanet) come first, in the
   path's order, the others after them. Nothing is removed.

**The criterion, fixed before the first run (16 December 2026)**: the documented disease within the first 10 in at
least 90% of the cases and within the first 20 in all of them, at the end of the whole path; reported beside it
the same at the presentation and after the exams (before the genetic test), strict and by class (the OMIM
phenotypic series, ``phenopacket_cases.series``), and for each case where the diagnosis was lost: ``not_in_reach``
(no profile shares a feature), ``below`` (ranked, not high enough).

The same leak-free knowledge as ``phenopacket_cases.py``: the annotations citing the store's publications are left
out of the profiles and of the concept graph (``filter-hpoa``). The gene-disease associations are knowledge of the
disease, not of the case; but for a disease first described in the case's own publication, the association is that
publication's finding, and the genetic step is easier than it was for the physicians of the report. This is why the
path before the genetic test is reported apart, and judged apart.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

# HPO's onset classes, in the order their definitions give (Onset, HP:0003674)
# (antenatal: embryonal, late first trimester, fetal, second and third trimester; congenital, neonatal, infantile,
# pediatric, childhood, juvenile; adult: young adult, middle age, late)
ONSET_ORDER = ["HP:0030674", "HP:0011460", "HP:0034199", "HP:0011461", "HP:0034198", "HP:0034197", "HP:0003577",
               "HP:0003623", "HP:0003593", "HP:0410280", "HP:0011463", "HP:0003621", "HP:0003581", "HP:0011462",
               "HP:0003596", "HP:0003584"]
TOP = (1, 3, 5, 10, 20)


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _days(duration: str) -> float | None:
    m = re.fullmatch(r"P(?:(\d+)Y)?(?:(\d+)M)?(?:(\d+)W)?(?:(\d+)D)?", duration or "")
    if not m or not any(m.groups()):
        return None
    y, mo, w, d = (int(x or 0) for x in m.groups())
    return y * 365.25 + mo * 30.44 + w * 7 + d


def onset(feature: dict[str, Any]) -> tuple[int, float] | None:
    """The feature's onset, comparable: an age in days, or an HPO onset class by its place in the order."""
    o = feature.get("onset") or {}
    days = _days(((o.get("age") or {}).get("iso8601duration")) or "")
    if days is not None:
        return (1, days)
    term = (o.get("ontologyClass") or {}).get("id", "")
    if term in ONSET_ORDER:
        return (0, float(ONSET_ORDER.index(term)))
    return None


def split(packet: dict[str, Any]) -> tuple[list[tuple[str, str, bool]], list[tuple[str, str, bool]]]:
    """(shown, hidden): the presentation and what is found by asking."""
    feats = [((f.get("type") or {}).get("id", ""), (f.get("type") or {}).get("label", ""), bool(f.get("excluded")),
              onset(f)) for f in packet.get("phenotypicFeatures", [])]
    feats = [f for f in feats if f[0].startswith("HP:")]
    present = [f for f in feats if not f[2]]
    if not present:
        return [], [f[:3] for f in feats]
    timed = [f for f in present if f[3] is not None]
    if timed:
        # an age and a class are not compared: the ages when there are ages, else the classes
        kind = max(f[3][0] for f in timed)
        first = min(f[3][1] for f in timed if f[3][0] == kind)
        shown = [f for f in timed if f[3] == (kind, first)]
    else:
        shown = present[: math.ceil(len(present) / 3)]
    keep = {id(f) for f in shown}
    return [f[:3] for f in shown], [f[:3] for f in feats if id(f) not in keep]


def answer(code: str, hidden: list[tuple[str, str, bool]], ancestors) -> list[tuple[str, str, bool]]:
    """What the gatekeeper reveals for an exam of ``code``: the hidden observed features that are that term or
    below it; else the hidden excluded features that are that term or above it; else nothing."""
    seen = [h for h in hidden if not h[2] and (h[0] == code or code in ancestors(h[0]))]
    if seen:
        return seen
    return [h for h in hidden if h[2] and (h[0] == code or h[0] in ancestors(code))]


def graph_of(case_id: str, known: list[tuple[str, str, bool]]):
    from melampo.clinical import case_graph as cg

    graph = cg.CaseGraph(case_id)
    graph.documents.append(cg.Document("case", "published case"))
    for i, (code, label, excluded) in enumerate(known):
        graph.findings.append(cg.Finding(f"f{i}", "case", label, cg.Provenance("case", label),
                                         polarity=cg.NEGATED if excluded else cg.AFFIRMED,
                                         concept=cg.Concept("HPO", code, label), temporality="current"))
    return graph


def genes(packet: dict[str, Any]) -> list[str]:
    out = []
    for i in packet.get("interpretations", []):
        for g in (i.get("diagnosis") or {}).get("genomicInterpretations", []):
            v = g.get("variantInterpretation") or {}
            if g.get("interpretationStatus") == "CAUSATIVE" or v.get("acmgPathogenicityClassification") in (
                    "PATHOGENIC", "LIKELY_PATHOGENIC"):
                symbol = ((v.get("variationDescriptor") or {}).get("geneContext") or {}).get("symbol")
                if symbol:
                    out.append(symbol)
    return sorted(set(out))


def gene_diseases(path: Path, mapping: dict[str, str]) -> dict[str, set[str]]:
    """gene symbol -> the MONDO diseases the public associations link it to."""
    out: dict[str, set[str]] = {}
    for line in path.read_text("utf-8", errors="replace").splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) >= 4:
            d = parts[3].replace("Orphanet:", "ORPHA:")
            m = d if d.startswith("MONDO:") else mapping.get(d, "")
            if m:
                out.setdefault(parts[1], set()).add(m)
    return out


def positions(ranking, disease_id, profile_of, classes, first: set[str] | None = None) -> tuple[int | None, int | None]:
    """The strict and the class rank; ``first``: the diseases the genetic result puts first (stable order). A
    hypothesis of two diseases (``a+b``, the intuition engine's pairs) holds the documented disease if either is."""
    entries = [[profile_of.get(i, i) for i in str(r.get("disease")).split("+")] for r in ranking]
    if first:
        entries = [e for e in entries if set(e) & first] + [e for e in entries if not set(e) & first]
    strict = next((n for n, e in enumerate(entries, 1) if disease_id in e), None)
    wanted = classes(disease_id)
    by_class = next((n for n, e in enumerate(entries, 1) if any(classes(i) & wanted for i in e)), None)
    return strict, by_class


def coverage(packet: dict[str, Any], profile, ancestors) -> float:
    """How much of what the case shows its disease's (leak-free) profile describes (17 December 2026): the share of
    the observed features that are a term of the profile, below one, or above one. Over one half: the knowledge is
    present (``knowledge_present``). It reads the case and the profile, never the ranking, and is reported beside
    every result: without the case's own publication, many diseases of the store are known by little else."""
    terms = {m.concept.curie for m in profile.manifestations if m.concept is not None}
    feats = [((f.get("type") or {}).get("id", "")) for f in packet.get("phenotypicFeatures", [])
             if not f.get("excluded")]
    feats = [q for q in feats if q.startswith("HP:")]
    if not feats:
        return 0.0
    up = {t: set(ancestors(t)) for t in terms}
    hit = sum(1 for q in feats if q in terms or (set(ancestors(q)) & terms) or any(q in up[t] for t in terms))
    return hit / len(feats)


def run_case(packet, disease_id, *, library, below, pipeline, profile_of, classes, by_gene,
             keep: dict[str, Any] | None = None) -> dict[str, Any]:
    """One case through the whole path; ``keep`` receives what the path knows after the exams (the result and the
    features known), for the reading of the differential (``differential_reading``)."""
    from melampo.reasoning.case_diagnosis import diagnose

    ancestors = below.ancestors
    shown, hidden = split(packet)
    known, asked = list(shown), set()
    budget = len(hidden)
    answers = {"present": 0, "absent": 0, "not_recorded": 0}
    row: dict[str, Any] = {"case": str(packet.get("id", "")), "disease": disease_id, "status": "evaluated",
                           "shown": len(shown), "hidden": len(hidden), "budget": budget,
                           "coverage": round(coverage(packet, library.profiles[disease_id], ancestors), 4)}
    row["knowledge_present"] = row["coverage"] > 0.5

    def diagnose_known(extra_names=()):
        labels = [label for _, label, excluded in known if not excluded]
        proposals = pipeline._graph_candidates_for(labels) if labels else []
        proposals = list(proposals) + [{"condition": n} for n in extra_names]
        return diagnose(graph_of(row["case"], known), library, proposals=proposals, below=below)

    out = diagnose_known()
    row["rank_presentation"], row["class_presentation"] = positions(out["ranking"], disease_id, profile_of, classes)
    stop = "budget_used"
    for _ in range(budget):
        exams = [e for e in out.get("exams_to_propose", []) if e.get("concept") and e["concept"] not in asked]
        if not exams:
            stop = out.get("diagnostic_loop", {}).get("stop") or "nothing_left_to_ask"
            break
        code = exams[0]["concept"]
        asked.add(code)
        got = answer(code, hidden, ancestors)
        if not got:
            answers["not_recorded"] += 1
            continue
        answers["absent" if got[0][2] else "present"] += 1
        known += got
        hidden = [h for h in hidden if h not in got]
        out = diagnose_known()
    row.update({"exams_asked": len(asked), "answers": answers, "stop": stop, "still_hidden": len(hidden),
                "ranked": len(out["ranking"])})
    row["rank_after_exams"], row["class_after_exams"] = positions(out["ranking"], disease_id, profile_of, classes)
    # the competitors before the genetic test (18 December 2026): a review of the knowledge must reach them too,
    # or the documented disease alone would gain from it
    row["top_after_exams"] = list(dict.fromkeys(
        profile_of.get(i, i) for r in out["ranking"][:10] for i in str(r.get("disease")).split("+")))
    if keep is not None:
        keep.update({"out": out, "known": list(known)})
    # the genetic test: the case's causative genes, the diseases linked to them first
    found = set().union(*(by_gene.get(g, set()) for g in genes(packet))) if genes(packet) else set()
    found &= set(library.profiles)
    row["genes"], row["gene_diseases"] = genes(packet), len(found)
    if found:
        names = [library.profiles[d].words for d in sorted(found)]
        out = diagnose_known(names)
    row["rank_final"], row["class_final"] = positions(out["ranking"], disease_id, profile_of, classes, first=found)
    row["lost"] = "" if (row["rank_final"] or 10 ** 9) <= 10 else (
        "not_in_reach" if row["rank_final"] is None else "below")
    return row


def summary(rows: list[dict[str, Any]], wilson, strata: bool = True) -> dict[str, Any]:
    done = [r for r in rows if r.get("status") == "evaluated"]
    n = len(done)
    out: dict[str, Any] = {"evaluated": n, "failed": len(rows) - n}
    for stage in ("presentation", "after_exams", "final"):
        for kind, key in (("strict", f"rank_{stage}"), ("class", f"class_{stage}")):
            got = {}
            for k in TOP:
                hits = sum(1 for r in done if (r.get(key) or 10 ** 9) <= k)
                got[f"top{k}"] = {"hits": hits, "rate": round(hits / n, 4) if n else 0.0,
                                  "interval_95": wilson(hits, n)}
            out[f"{stage}_{kind}"] = got
    final = out.get("final_strict", {})
    out["criterion"] = {"top10_at_least_90": final.get("top10", {}).get("rate", 0) >= 0.9,
                        "top20_all": final.get("top20", {}).get("hits", -1) == n}
    out["lost"] = {k: sum(1 for r in done if r.get("lost") == k) for k in ("below", "not_in_reach")}
    if strata and any("knowledge_present" in r for r in done):
        # the same, apart for the cases whose disease's knowledge describes most of what they show
        for name, keep in (("knowledge_present", True), ("knowledge_missing", False)):
            part = [r for r in done if r.get("knowledge_present") is keep]
            sub = summary(part, wilson, strata=False) if part else {}
            out[name] = {k: v for k, v in sub.items() if k.endswith(("_strict", "_class")) or k == "evaluated"}
    out["exams_asked_mean"] = round(sum(r["exams_asked"] for r in done) / n, 2) if n else 0.0
    out["answers"] = {k: sum(r["answers"][k] for r in done) for k in ("present", "absent", "not_recorded")}
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--mondo", type=Path, required=True)
    ap.add_argument("--profiles", default="")
    ap.add_argument("--names", default="")
    ap.add_argument("--hpo", type=Path, required=True)
    ap.add_argument("--genes", type=Path, required=True, help="HPO's genes_to_disease.txt")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--part", default="1/1", help="k/n: this process evaluates every n-th case from the k-th")
    ap.add_argument("--out", type=Path, default=Path("sequential_cases"))
    args = ap.parse_args(argv)
    pp, pc = _script("phenopacket_cases"), _script("published_cases")
    from melampo.app import build_default_runtime
    from melampo.memory import disease_profiles as dp
    from melampo.reasoning.case_diagnosis import hpo_below

    mondo = dp.Terms.from_obo(args.mondo.read_text("utf-8", errors="replace").splitlines())
    mapping = pp.to_mondo(mondo.xrefs)
    classes = pp.series(mondo)
    library = pc.library_from(args.profiles, args.names)
    below = hpo_below(str(args.hpo))
    by_gene = gene_diseases(args.genes, mapping)
    profile_of = {"cand:" + hashlib.sha256(k.encode()).hexdigest()[:12]: k for k in library.profiles}
    pipeline = build_default_runtime().pipeline
    k, n = (int(x) for x in args.part.split("/"))
    args.out.mkdir(parents=True, exist_ok=True)
    results = args.out / (f"results.{k}.jsonl" if n > 1 else "results.jsonl")
    results.write_text("", "utf-8")
    rows, seen = [], 0
    for p in pp.sample(pp.packets(args.cases), args.limit):
        disease_id = ""
        for i in pp.diagnosis_ids(p):
            m = i if i.startswith("MONDO:") else mapping.get(i, "")
            if m and m in library.profiles:
                disease_id = m
                break
        if not disease_id:
            continue
        seen += 1
        if (seen - 1) % n != k - 1:
            continue
        try:
            row = run_case(p, disease_id, library=library, below=below, pipeline=pipeline, profile_of=profile_of,
                           classes=classes, by_gene=by_gene)
        except Exception as error:  # noqa: BLE001 -- one case must not stop the run; it says why
            row = {"case": str(p.get("id", "")), "disease": disease_id, "status": f"failed:{type(error).__name__}"}
        rows.append(row)
        with results.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k_: row.get(k_) for k_ in ("case", "rank_presentation", "rank_after_exams",
                                                     "rank_final", "exams_asked")}), flush=True)
    if n == 1:
        got = summary(rows, pc.wilson)
        (args.out / "summary.json").write_text(json.dumps(got, indent=1) + "\n", "utf-8")
        print(json.dumps(got))
    return 0


def merge(out: Path) -> dict[str, Any]:
    """The summary of a run made in parts (``--part``)."""
    pc = _script("published_cases")
    parts = sorted(out.glob("results.*.jsonl"))
    if not parts:
        # a run in one part already wrote its results and summary: nothing to merge, nothing overwritten
        raise SystemExit(f"no parts to merge in {out}")
    rows = [json.loads(x) for f in parts for x in f.read_text("utf-8").splitlines() if x.strip()]
    (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    got = summary(rows, pc.wilson)
    (out / "summary.json").write_text(json.dumps(got, indent=1) + "\n", "utf-8")
    return got


def bench_diseases(argv: list[str]) -> dict[str, Any]:
    """What the research partition reviews for this bench (18 December 2026): the diseases of the drawn cases (with
    ``--knowledge-present``, only those whose profile describes most of their case), the PMIDs of every case of the
    store (never read), and for each disease the year of its case's publication (only texts published before it
    are read: what was known before the case)."""
    import urllib.parse
    import urllib.request

    ap = argparse.ArgumentParser()
    for a in ("--cases", "--mondo", "--hpo", "--profiles", "--names", "--out"):
        ap.add_argument(a, required=a in ("--cases", "--mondo", "--hpo", "--out"), default="")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--knowledge-present", action="store_true")
    ap.add_argument("--reference", default="", help="results.jsonl of a sequential-cases run: the diseases whose "
                                                     "case was not in the first 10 before the genetic test come first")
    ap.add_argument("--competitors", type=int, default=0,
                    help="with --reference, also the first N diseases ranked before the genetic test in each case: "
                         "the review must reach them too, or only the documented disease would gain")
    ap.add_argument("--cases-max", type=int, default=0, help="at most this many cases (0: all), in the order above")
    args = ap.parse_args(argv)
    pp, pc = _script("phenopacket_cases"), _script("published_cases")
    from melampo.memory import disease_profiles as dp
    from melampo.reasoning.case_diagnosis import hpo_below

    mondo = dp.Terms.from_obo(Path(args.mondo).read_text("utf-8", errors="replace").splitlines())
    mapping = pp.to_mondo(mondo.xrefs)
    library = pc.library_from(args.profiles, args.names)
    below = hpo_below(args.hpo)
    packets = pp.packets(Path(args.cases))
    every_pmid = sorted({x.split(":")[-1] for p in packets for x in pp.pmids(p)})
    names, before = [], {}
    for p in pp.sample(packets, args.limit):
        d = next((m for i in pp.diagnosis_ids(p) for m in [i if i.startswith("MONDO:") else mapping.get(i, "")]
                  if m and m in library.profiles), "")
        if not d or (args.knowledge_present and coverage(p, library.profiles[d], below.ancestors) <= 0.5):
            continue
        name = mondo.names.get(d) or library.profiles[d].words
        years = []
        for pmid in (x.split(":")[-1] for x in pp.pmids(p)):
            q = urllib.parse.urlencode({"query": f"EXT_ID:{pmid} AND SRC:MED", "format": "json",
                                        "resultType": "lite"})
            try:
                with urllib.request.urlopen(f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?{q}",
                                            timeout=30) as r:
                    hit = json.loads(r.read()).get("resultList", {}).get("result", [])
            except Exception:  # noqa: BLE001 -- a year not found leaves the disease without a cutoff, said below
                hit = []
            years += [int(h["pubYear"]) for h in hit if str(h.get("pubYear", "")).isdigit()]
        names.append(name)
        if years:
            before[name] = min(years)
    missed, rivals = set(), {}
    if args.reference:
        for line in Path(args.reference).read_text("utf-8").splitlines():
            r = json.loads(line) if line.strip() else {}
            name = mondo.names.get(r.get("disease", "")) or r.get("disease", "")
            if r.get("status") == "evaluated" and not (0 < int(r.get("rank_after_exams") or 0) <= 10):
                missed.add(name)
            rivals[name] = [mondo.names.get(i) or library.profiles[i].words for i in r.get("top_after_exams", [])
                            if i in library.profiles and i.startswith("MONDO:") and i != r.get("disease")
                            ][:args.competitors]
    # the budget may stop a run: what the diagnostic path missed is reviewed first (a stable order otherwise)
    names = sorted(names, key=lambda n: n not in missed)
    if args.cases_max:
        names = names[:args.cases_max]
    cases = list(names)
    if args.competitors:
        if not rivals:
            raise SystemExit("--competitors needs a --reference run that records top_after_exams")
        for n in list(names):
            for x in rivals.get(n, []):       # the window of the case it competes in: the earliest of them
                if n in before:
                    before[x] = min(before.get(x, before[n]), before[n])
        names = list(dict.fromkeys(x for n in names for x in [n] + rivals.get(n, [])))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "diagnoses.txt").write_text("\n".join(names) + "\n", "utf-8")   # one per line: names hold commas
    (out / "pmids.txt").write_text("\n".join(every_pmid) + "\n", "utf-8")
    before = {n: y for n, y in before.items() if n in names}
    (out / "published_before.json").write_text(json.dumps(before, indent=1), "utf-8")
    return {"diseases": len(names), "cases": len(cases), "cases_missed": sum(1 for n in cases if n in missed),
            "competitors": len(names) - len(cases),
            "with_a_cutoff_year": len(before), "pmids_never_read": len(every_pmid)}


if __name__ == "__main__":
    if sys.argv[1:2] == ["bench-diseases"]:
        print(json.dumps(bench_diseases(sys.argv[2:])))
        raise SystemExit(0)
    if sys.argv[1:2] == ["merge"]:
        print(json.dumps(merge(Path(sys.argv[2]))))
        raise SystemExit(0)
    raise SystemExit(main(sys.argv[1:]))
