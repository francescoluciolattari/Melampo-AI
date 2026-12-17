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


def branch_rank(out: dict[str, Any], disease_id: str) -> int | None:
    """Where the documented disease stands among the lateral branch's proposals (by orthologue, 17 December)."""
    got = (out.get("ortholog_analogy") or {}).get("diseases", [])
    return next((n for n, d in enumerate(got, 1) if d["disease"] == disease_id), None)


def run_case(packet, disease_id, *, library, below, pipeline, profile_of, classes, by_gene,
             model_organisms=None) -> dict[str, Any]:
    from melampo.reasoning.case_diagnosis import diagnose

    ancestors = below.ancestors
    shown, hidden = split(packet)
    known, asked = list(shown), set()
    budget = len(hidden)
    answers = {"present": 0, "absent": 0, "not_recorded": 0}
    row: dict[str, Any] = {"case": str(packet.get("id", "")), "disease": disease_id, "status": "evaluated",
                           "shown": len(shown), "hidden": len(hidden), "budget": budget}

    def diagnose_known(extra_names=()):
        labels = [label for _, label, excluded in known if not excluded]
        proposals = pipeline._graph_candidates_for(labels) if labels else []
        proposals = list(proposals) + [{"condition": n} for n in extra_names]
        return diagnose(graph_of(row["case"], known), library, proposals=proposals, below=below,
                        model_organisms=model_organisms)

    out = diagnose_known()
    row["rank_presentation"], row["class_presentation"] = positions(out["ranking"], disease_id, profile_of, classes)
    row["branch_presentation"] = branch_rank(out, disease_id)
    row["with_model_data"] = bool(model_organisms) and disease_id in model_organisms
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
    row["branch_after_exams"] = branch_rank(out, disease_id)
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


def summary(rows: list[dict[str, Any]], wilson) -> dict[str, Any]:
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
        # the lateral branch by analogy of mechanism (apart, 17 December 2026): the documented disease among the
        # first k diseases it proposes; and reached by the k first hypotheses or the k first proposals
        if stage != "final" and any(f"branch_{stage}" in r for r in done):
            got = {}
            for k in TOP:
                hits = sum(1 for r in done if (r.get(f"branch_{stage}") or 10 ** 9) <= k)
                both = sum(1 for r in done if min(r.get(f"rank_{stage}") or 10 ** 9,
                                                  r.get(f"branch_{stage}") or 10 ** 9) <= k)
                got[f"top{k}"] = {"branch": hits, "ranking_or_branch": both, "interval_95": wilson(both, n)}
            out[f"{stage}_branch"] = got
    out["with_model_data"] = sum(1 for r in done if r.get("with_model_data"))
    final = out.get("final_strict", {})
    out["criterion"] = {"top10_at_least_90": final.get("top10", {}).get("rate", 0) >= 0.9,
                        "top20_all": final.get("top20", {}).get("hits", -1) == n}
    out["lost"] = {k: sum(1 for r in done if r.get("lost") == k) for k in ("below", "not_in_reach")}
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
    ap.add_argument("--mouse", type=Path, default=None,
                    help="a folder with MGI_GenePheno.rpt, HMD_HumanPhenotype.rpt, mp.obo and the MP-HP mapping sets "
                         "(mp_hp_mgi_all, mp_hp_mgi_lex, upheno-cross-species .sssom.tsv): the lateral branch by "
                         "orthologue, apart")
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
    model_organisms = None
    if args.mouse:
        from melampo.reasoning import ortholog_analogy as oa
        sets = [args.mouse / n for n in ("mp_hp_mgi_all.sssom.tsv", "mp_hp_mgi_lex.sssom.tsv",
                                         "upheno-cross-species.sssom.tsv") if (args.mouse / n).exists()]
        built = oa.index(sssom=sets,
                         mp_terms=dp.Terms.from_obo((args.mouse / "mp.obo").read_text("utf-8", errors="replace")
                                                    .splitlines()),
                         gene_pheno=args.mouse / "MGI_GenePheno.rpt", hmd=args.mouse / "HMD_HumanPhenotype.rpt",
                         gene_diseases=by_gene)
        print(json.dumps({"model_organisms": built["counts"]}), flush=True)
        if not built["counts"]["diseases"]:
            raise SystemExit("the mouse data gave no disease: read the files' format")
        model_organisms = built["diseases"]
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
                           classes=classes, by_gene=by_gene, model_organisms=model_organisms)
        except Exception as error:  # noqa: BLE001 -- one case must not stop the run; it says why
            row = {"case": str(p.get("id", "")), "disease": disease_id, "status": f"failed:{type(error).__name__}"}
        rows.append(row)
        with results.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k_: row.get(k_) for k_ in ("case", "rank_presentation", "rank_after_exams",
                                                     "rank_final", "exams_asked", "branch_presentation",
                                                     "branch_after_exams")}), flush=True)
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


if __name__ == "__main__":
    if sys.argv[1:2] == ["merge"]:
        print(json.dumps(merge(Path(sys.argv[2]))))
        raise SystemExit(0)
    raise SystemExit(main(sys.argv[1:]))
