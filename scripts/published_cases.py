"""Melampo's diagnostic path on published cases (15 December 2026), end to end: the reading and the path.

The cases: MedCaseReasoning's test split (Wu et al. 2025, arXiv:2505.11733; 897 cases from open-access case
reports, MIT licence; https://huggingface.co/datasets/zou-lab/MedCaseReasoning), or PMC-Patients. Each case's
presentation is read as a document of a case -- the one procedure, its two interpreters, through OpenRouter as a
public corpus (``ReportReaders.public_corpus``: published, de-identified; never a patient of this practice) -- and
the whole pipeline runs on it: the graph of the case and the diagnostic path (``case_diagnosis``). The documented diagnosis is never shown to anything: ``case_corpus`` keeps it
apart and rejects a case whose presentation already states it.

The criterion, fixed before the first run (docs/en/VALIDATION.md, 2026-12-15):

* only the cases whose documented diagnosis has a profile in the knowledge version used are evaluated (the
  others say ``no_profile``: they measure the library, not the path) -- ``coverage`` counts them, with no model;
* the measure: where the documented diagnosis stands in case_diagnosis's ranking -- top 1, top 3, top 5 -- each
  with its 95% interval (Wilson); a case that ends without a ranking says why;
* no absolute level is set before a first run, because no published figure measures a library of disease profiles
  in this setting; a later run is compared with an earlier one on the same cases (``compare``, paired, exact
  McNemar). The October path was removed on 16 December 2026, after its comparison on Phenopacket Store
  (``phenopacket_cases.py``).

Commands: ``coverage`` (no model, no cost), ``estimate`` (the cost before reading), ``run`` (the reading and the
path, the budget never passed, resumable). The texts stay in the run's artifact; nothing of them is committed.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

from melampo.evaluation import case_corpus as cc

TOP = (1, 3, 5, 10, 20)   # 10 and 20: the goal set for the path (22 December 2026)


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def records(path: Path) -> list[dict[str, Any]]:
    """The corpus's rows: a JSONL file, or a Parquet file (pyarrow)."""
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]


def load(path: Path, corpus: str) -> cc.LoadReport:
    lines = [json.dumps(r, default=str) for r in records(path)]
    return cc.load_medcasereasoning(lines) if corpus == "medcasereasoning" else cc.load_pmc_patients(lines)


EUROPE_PMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
PAUSES = (0, 5, 20, 60, 120)    # seconds before each attempt: a server that asks to wait (429) or does not answer


def case_pmids(pmcids: list[str], fetch=None, wait=None) -> tuple[list[str], list[str]]:
    """The PubMed ids of the cases' articles (20 December 2026), through Europe PMC's search, 50 at a time: the HPO
    annotations that cite them are left out of the curated profiles and of the concept graph, as on Phenopacket
    Store, so that no case is judged by a profile made from its own report. A server that asks to wait is asked
    again after a pause (21 December 2026: NCBI's ID converter answered 429 to the fifth request in a row and the run
    stopped); a batch never answered stops the run, never a run with the annotations it could not check. Returns
    (``PMID:...`` lines, the PMCIDs without a PubMed id)."""
    import time
    import urllib.error
    import urllib.parse
    import urllib.request

    def default(url: str) -> dict:
        req = urllib.request.Request(url, headers={"User-Agent": "melampo-published-cases/1.0",
                                                   "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode("utf-8"))

    fetch, wait = fetch or default, wait or time.sleep
    found: dict[str, str] = {}
    ids = sorted({i.strip().upper() for i in pmcids if str(i).strip().upper().startswith("PMC")})
    for start in range(0, len(ids), 50):
        batch = ids[start:start + 50]
        query = urllib.parse.urlencode({"query": " OR ".join(f"PMCID:{i}" for i in batch), "resultType": "lite",
                                        "format": "json", "pageSize": 1000})
        last: Exception | None = None
        for pause in PAUSES:
            wait(max(pause, 1))
            try:
                got = fetch(f"{EUROPE_PMC_SEARCH}?{query}")
                break
            except (urllib.error.URLError, TimeoutError, ValueError) as error:
                last = error
        else:
            raise RuntimeError(f"Europe PMC did not answer for the cases' articles: {last}")
        for rec in (got.get("resultList") or {}).get("result", []):
            if rec.get("pmid") and str(rec.get("pmcid", "")).upper() in batch:
                found[str(rec["pmcid"]).upper()] = f"PMID:{rec['pmid']}"
    return sorted(set(found.values())), [i for i in ids if i not in found]


def library_from(path: str, names: str = "", keep: bool = False):
    """The profiles of a knowledge Release: its ``profiles.json`` with ``names.json`` (the same content and the same
    version as its ``knowledge.db``, without starting FalkorDBLite), or any path ``MELAMPO_DISEASE_PROFILES`` takes."""
    from melampo.memory.profile_library import ENV, ENV_NAMES, ProfileLibrary

    before = {k: os.environ.get(k) for k in (ENV, ENV_NAMES)}
    os.environ[ENV] = path
    if names:
        os.environ[ENV_NAMES] = names
    try:
        return ProfileLibrary.from_env()
    finally:
        if not keep:            # the pipeline of a run reads them from the environment; a count does not
            for k, v in before.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def with_profile(report: cc.LoadReport, library) -> list[tuple[Any, str]]:
    """The cases whose documented diagnosis has one profile in the library, with its disease id."""
    out = []
    for case in report.cases:
        profile, _ = library.find(words=case.documented_diagnosis) if library is not None else (None, "no_library")
        if profile is not None:
            out.append((case, profile.disease_id))
    return out


def coverage(report: cc.LoadReport, library, top: int = 60) -> dict[str, Any]:
    """How many cases the library can judge, by disease; and the documented diagnoses it has no profile for, the
    most frequent first (the order of the systematic reviews to come): names only, never a presentation."""
    from melampo.memory.profile_library import norm

    found = with_profile(report, library)
    by_disease: dict[str, int] = {}
    for _, did in found:
        by_disease[did] = by_disease.get(did, 0) + 1
    judged = {c.case_id for c, _ in found}
    missing: dict[str, int] = {}
    for case in report.cases:
        if case.case_id not in judged:
            key = norm(case.documented_diagnosis)
            missing[key] = missing.get(key, 0) + 1
    return {**report.as_dict(), "knowledge": getattr(library, "version", ""),
            "profiles": len(getattr(library, "profiles", {}) or {}), "with_profile": len(found),
            "by_disease": dict(sorted(by_disease.items(), key=lambda kv: -kv[1])),
            "without_profile": len(report.cases) - len(found),
            "without_profile_most_frequent": dict(sorted(missing.items(), key=lambda kv: (-kv[1], kv[0]))[:top])}


def wilson(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value on the discordant pairs (b: only the first finds it, c: only the second)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def position(ranking: list[str], target: set[str]) -> int | None:
    for i, item in enumerate(ranking, start=1):
        if item in target:
            return i
    return None


def ranking_position(ranking: list[dict[str, Any]], disease_id: str, library) -> int | None:
    """Where the documented disease stands in case_diagnosis's ranking: a candidate the path added from the profile
    (its id in the graph is ``cand:`` + the profile id's digest, ``case_diagnosis._candidate``), or a disease named
    in the case by one of the profile's names."""
    from melampo.memory.profile_library import norm

    own = {disease_id, "cand:" + hashlib.sha256(disease_id.encode()).hexdigest()[:12]}
    names = {k for k, ids in library.by_name.items() if disease_id in ids} if library is not None else set()
    for i, r in enumerate(ranking, start=1):
        # a pair of the intuition engine (``a+b``, "x + y") holds the disease if either of its diseases is it
        parts = str(r.get("disease")).split("+")
        words = [norm(w) for w in str(r.get("words") or "").split(" + ")]
        if own & set(parts) or names & set(words):
            return i
    return None


def compare(rows: list[dict[str, Any]], reference: list[dict[str, Any]], k: int = 5,
            key: str = "rank_case_diagnosis") -> dict[str, Any]:
    """This run against a reference run on the same cases (16 December 2026, after the October path was removed):
    paired on the cases both evaluated -- found in the first ``k`` only now, only before (exact McNemar)."""
    before = {r["case"]: r for r in reference if r.get("status") == "evaluated"}
    pairs = [(r, before[r["case"]]) for r in rows if r.get("status") == "evaluated" and r["case"] in before]
    hit = lambda r: (r.get(key) or 10 ** 9) <= k  # noqa: E731
    gained = sum(1 for now, then in pairs if hit(now) and not hit(then))
    lost = sum(1 for now, then in pairs if hit(then) and not hit(now))
    return {"paired_cases": len(pairs), f"only_now_top{k}": gained, f"only_reference_top{k}": lost,
            "mcnemar_p": round(mcnemar_exact(gained, lost), 4)}


def summary(rows: list[dict[str, Any]], key: str = "rank_case_diagnosis", label: str = "top") -> dict[str, Any]:
    """Top 1/3/5 with their 95% intervals; ``key`` is the row's rank (``rank_class``: the class of the disease,
    phenopacket_cases.series)."""
    done = [r for r in rows if r.get("status") == "evaluated"]
    n = len(done)
    out: dict[str, Any] = {"evaluated": n, "not_evaluated": len(rows) - n,
                           "without_ranking": sum(1 for r in done if r["case_diagnosis_status"] != "ok")}
    for k in TOP:
        hits = sum(1 for r in done if r.get(key) is not None and r[key] <= k)
        out[f"{label}{k}"] = {"hits": hits, "rate": round(hits / n, 4) if n else 0.0, "interval_95": wilson(hits, n)}
    return out


def _pipeline(readers):
    from melampo.app import build_default_runtime

    pipeline = build_default_runtime().pipeline
    pipeline.ingestion.report_readers = readers
    return pipeline


STEP_MEASURED = "kind_of_in_context"     # the step of the codes measured on the diagnosis (24 December 2026)


def _diagnosed_again(pipeline, change, disease_id: str, library) -> dict[str, Any]:
    """The case diagnosed again on what was read, changed by ``change(graph)`` (how many findings it changed): no
    interpreter is asked again."""
    from melampo.clinical.case_graph import CaseGraph
    from melampo.reasoning.case_diagnosis import diagnose

    data = getattr(pipeline, "last_case_graph_read", None)
    if not data or getattr(pipeline, "_profile_library", None) is None:
        return {"changed": 0, "rank": None}
    graph = CaseGraph.from_dict(copy.deepcopy(data))
    changed = change(graph)
    if not changed:
        return {"changed": 0, "rank": None}
    try:
        got = diagnose(graph, pipeline._profile_library, proposals=list(getattr(pipeline, "last_proposals", [])),
                       below=getattr(pipeline, "_hpo_below", None), case_base=getattr(pipeline, "_case_base", None))
    except Exception as error:  # noqa: BLE001
        return {"changed": changed, "rank": None, "failed": f"{type(error).__name__}: {error}"[:200]}
    return {"changed": changed, "rank": ranking_position(got.get("ranking", []) or [], disease_id, library)}


def rank_without(pipeline, how: str, disease_id: str, library) -> dict[str, Any]:
    """The case diagnosed again, on what was read, with the codes given by the step ``how`` left as words (24 December
    2026: coding-bench found 40 of that step's 266 codes different from the curators'; the documented diagnosis, a
    certain source, says whether they help or harm)."""
    def without(graph) -> int:
        coded = [f for f in graph.findings if f.concept is not None and (f.details or {}).get("coded_how") == how]
        for f in coded:
            f.concept = None
        return len(coded)

    got = _diagnosed_again(pipeline, without, disease_id, library)
    return {"codes_of_the_step": got["changed"], "rank_without_the_step": got["rank"],
            **({"without_the_step_failed": got["failed"]} if "failed" in got else {})}


def as_before_the_second_look(graph) -> int:
    """Every finding as the first reading had left it (30 December 2026): what the second look closed is a doubt
    again, a state it closed is emptied (a finding without a state is affirmed and uncertain), what one interpreter
    alone had found has no code, and two statements in contrast stand against each other."""
    from melampo.clinical import case_graph as cg
    from melampo.clinical.case_graph_builder import doubts_the_finding

    changed = 0
    for f in graph.findings:
        details = f.details or {}
        closed = (details.get("second_look") or {}).get("closed") or []
        if not closed and not details.get("settled"):
            continue
        changed += 1
        details.pop("settled", None)
        if any(map(doubts_the_finding, closed)):
            f.certainty = "uncertain"
        if "state" in closed:
            f.polarity = cg.AFFIRMED
        if "one_interpreter" in closed:
            f.concept = None
    return changed


def rank_before_the_second_look(pipeline, disease_id: str, library) -> dict[str, Any]:
    got = _diagnosed_again(pipeline, as_before_the_second_look, disease_id, library)
    return {"findings_of_the_second_look": got["changed"], "rank_before_the_second_look": got["rank"],
            **({"before_the_second_look_failed": got["failed"]} if "failed" in got else {})}


def as_when_a_detail_doubted_the_finding(graph) -> int:
    """As before 31 December 2026: a doubt on a detail (``case_graph_builder.DETAIL_DOUBTS``) made the whole finding
    uncertain, and it weighed nothing."""
    changed = 0
    for f in graph.findings:
        doubts = [d for d in (f.details or {}).get("doubts") or [] if not d.endswith("_given_by_one")]
        if doubts and f.certainty == "certain":
            f.certainty = "uncertain"
            changed += 1
    return changed


def rank_with_details_doubting(pipeline, disease_id: str, library) -> dict[str, Any]:
    got = _diagnosed_again(pipeline, as_when_a_detail_doubted_the_finding, disease_id, library)
    return {"findings_with_a_doubted_detail": got["changed"], "rank_with_details_doubting": got["rank"],
            **({"with_details_doubting_failed": got["failed"]} if "failed" in got else {})}


def step_effect(rows: list[dict[str, Any]], step: str = STEP_MEASURED, changed: str = "codes_of_the_step",
                without: str = "rank_without_the_step") -> dict[str, Any]:
    """With a step against without it, on the cases it changed: the documented disease higher, lower, at the same
    place; in the first 10 and 20 only with it or only without (exact McNemar). ``changed``, ``without``: the row's
    count of what the step changed and the rank without it."""
    pairs = [r for r in rows if r.get("status") == "evaluated" and r.get(changed)]
    big = 10 ** 9
    rank = lambda r, k: r.get(k) or big  # noqa: E731
    out: dict[str, Any] = {"step": step, "cases_it_changed": len(pairs),
                           "higher_with_it": sum(1 for r in pairs if rank(r, "rank_case_diagnosis")
                                                 < rank(r, without)),
                           "lower_with_it": sum(1 for r in pairs if rank(r, "rank_case_diagnosis")
                                                > rank(r, without)),
                           }
    out["same"] = len(pairs) - out["higher_with_it"] - out["lower_with_it"]
    out["sign_p"] = round(mcnemar_exact(out["higher_with_it"], out["lower_with_it"]), 4)
    for k in (10, 20):
        hit = lambda r, key: rank(r, key) <= k  # noqa: E731
        only_with = sum(1 for r in pairs if hit(r, "rank_case_diagnosis") and not hit(r, without))
        only_without = sum(1 for r in pairs if hit(r, without) and not hit(r, "rank_case_diagnosis"))
        out[f"top{k}"] = {"only_with_it": only_with, "only_without_it": only_without}
    return out


def effects(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The steps measured on the diagnosis at no further cost: the codes chosen among candidates, the second look, and
    a doubt that holds only for the detail it is on. Fixed before the run: a step with which the documented disease falls in more cases than it rises leaves
    the diagnosis."""
    return {"codes_step_effect": step_effect(rows),
            "second_look_effect": step_effect(rows, "second_look", "findings_of_the_second_look",
                                              "rank_before_the_second_look"),
            "doubt_on_the_detail_effect": step_effect(rows, "doubt_on_the_detail", "findings_with_a_doubted_detail",
                                                      "rank_with_details_doubting")}


def evaluate(case, disease_id: str, library, pipeline) -> dict[str, Any]:
    result = pipeline.run({"case_id": f"published-{case.case_id}", "report_text": case.presentation,
                           "data_class": "public"})
    cd = result.get("case_diagnosis") or {}
    ranking = cd.get("ranking", []) or []
    final = result.get("diagnostic_result") or {}
    unread = ((result.get("discordances") or {}).get("kinds") or {}).get("unread", 0)
    if unread:      # the presentation was not read (20 December 2026: an interpreter that did not answer): a case
        # with nothing read is not a case the path missed
        return {"case": case.case_id, "disease": disease_id, "status": "not_read"}
    detail = case_detail(getattr(pipeline, "last_case_graph", None) or {}, disease_id, library, ranking,
                         getattr(getattr(pipeline, "_hpo_below", None), "ancestors", None))
    return {"case": case.case_id, "disease": disease_id, "status": "evaluated",
            "case_diagnosis_status": cd.get("status", "missing"),
            "rank_case_diagnosis": ranking_position(ranking, disease_id, library),
            "ranked": len(ranking), "exams_to_propose": len(cd.get("exams_to_propose", []) or []),
            "result_label": final.get("result_label", ""),
            **{k: detail[k] for k in ("findings", "findings_coded", "documented_manifestations",
                                      "documented_met")}, "detail": detail,
            "second_look": result.get("second_look") or {},
            **rank_without(pipeline, STEP_MEASURED, disease_id, library),
            **rank_before_the_second_look(pipeline, disease_id, library),
            **rank_with_details_doubting(pipeline, disease_id, library)}


def case_detail(graph: dict, disease_id: str, library, ranking: list, ancestors=None) -> dict[str, Any]:
    """Where a case is lost (22 December 2026: nine cases read, none in the first five, and nothing to say why):
    what the reading gave (each finding's words, code, polarity, certainty, problem), which manifestations of the
    documented disease's profile meet a coded finding (the same code or a code below it), and the first ten
    hypotheses. Published cases only (a public corpus): never a patient's case."""
    findings = [{"words": f.get("words", ""), "code": ((f.get("concept") or {}).get("code") or ""),
                 "polarity": f.get("polarity", ""), "certainty": f.get("certainty", ""),
                 "problem": f.get("problem", "")} for f in graph.get("findings", [])]
    affirmed = {f["code"] for f in findings if f["code"] and f["polarity"] != "negated"}
    profile = library.profiles.get(disease_id) if library is not None else None
    manifestations, met = [], []
    for m in (profile.manifestations if profile else []):
        code = m.concept.curie if m.concept is not None else ""
        hit = sorted(c for c in affirmed if c == code or (ancestors is not None and code in ancestors(c)))
        manifestations.append({"words": m.words, "code": code, "frequency": m.frequency, "met_by": hit})
        if hit:
            met.append(m.words)
    return {"findings": len(findings), "findings_coded": sum(1 for f in findings if f["code"]),
            "documented_manifestations": len(manifestations), "documented_met": len(met),
            "read": findings, "documented_profile": manifestations,
            "first_ten": [{"words": r.get("words", ""), "log10_odds": r.get("log10_odds")} for r in ranking[:10]]}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("pmids", "coverage", "estimate", "run", "summary"))
    ap.add_argument("--corpus", choices=("medcasereasoning", "pmc_patients"), default="medcasereasoning")
    ap.add_argument("--cases", type=Path, required=True, help="the corpus file (JSONL or Parquet)")
    ap.add_argument("--profiles", default="", help="MELAMPO_DISEASE_PROFILES: profiles.json, a folder or a knowledge.db")
    ap.add_argument("--names", default="", help="the Release's names.json (MELAMPO_DISEASE_NAMES)")
    ap.add_argument("--limit", type=int, default=0, help="at most this many cases with a profile (0: all)")
    ap.add_argument("--budget", type=float, default=5.0)
    ap.add_argument("--free", action="store_true")
    ap.add_argument("--hpo", type=Path)
    ap.add_argument("--uberon", type=Path)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--out", type=Path, default=Path("published_cases"))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    report = load(args.cases, args.corpus)
    if args.cmd == "pmids":       # the cases' articles, for the leak-free annotations (written to --out)
        lines, missing = case_pmids([c.case_id for c in report.cases])
        (args.out / "pmids.txt").write_text("\n".join(lines) + "\n", "utf-8")
        print(json.dumps({"cases": len(report.cases), "pmids": len(lines), "without_pmid": len(missing)}))
        return 0
    library = library_from(args.profiles, args.names, keep=args.cmd == "run") if args.profiles else None
    if args.cmd == "coverage":
        got = coverage(report, library)
        (args.out / "coverage.json").write_text(json.dumps(got, indent=1) + "\n", "utf-8")
        print(json.dumps(got))
        return 0
    todo = with_profile(report, library)
    if args.limit:
        todo = todo[:args.limit]
    results = args.out / "results.jsonl"
    rows = [json.loads(x) for x in results.read_text("utf-8").splitlines()] if results.exists() else []
    if args.resume and (args.resume / "results.jsonl").exists() and not rows:
        rows = [json.loads(x) for x in (args.resume / "results.jsonl").read_text("utf-8").splitlines()]
        results.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    rows = [r for r in rows if r.get("status") == "evaluated"]     # a case not read or failed is read again
    if results.exists():
        results.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    done = {r["case"] for r in rows}
    todo = [(c, d) for c, d in todo if c.case_id not in done]
    sr = _script("sample_reading")
    if args.cmd == "estimate":
        print(json.dumps(sr.estimate([{"text": c.presentation, "lines": [0]} for c, _ in todo], args.free)))
        return 0
    if args.cmd == "summary":
        print(json.dumps({**summary(rows), **effects(rows)}))
        return 0
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        print("OPENROUTER_API_KEY is not set", file=sys.stderr)
        return 1
    from melampo.data.report_reading import ReportReaders, build_linker
    from melampo.models.openrouter import OverBudget

    rs = _script("reference_sources")
    router = rs.Router(key, args.budget)
    names = rs.free_readers(rs.READERS) if args.free else rs.READERS
    kept: dict[str, str] = {}

    def chat_of(reader: str):
        def chat(prompt: str) -> str:
            k = hashlib.sha1((names[reader] + "\n" + prompt).encode()).hexdigest()
            if k not in kept:
                room = rs.READER_ROOM if prompt.startswith(("You read", "You and another reader", "What was understood")) else sr.QUESTION_ROOM
                answer, finish = router.chat(names[reader], prompt, reasoning=True, max_tokens=room)
                if finish != "stop":
                    raise RuntimeError(f"{reader}: {finish or 'no answer'}")
                kept[k] = answer
            return kept[k]
        return chat

    hpo = None
    if args.hpo:
        from melampo.memory import disease_profiles as dp
        from melampo.reading.normalize import HpoIndex

        hpo = HpoIndex(dp.Terms.from_obo(args.hpo.read_text("utf-8", errors="replace").splitlines()))
    readers = ReportReaders(build_linker()[0], interpreters={r: chat_of(r) for r in names}, hpo=hpo,
                            knowledge=sr.load_knowledge(args.uberon), public_corpus=True)
    # each interpreter answers one short question before any case (20 December 2026: thirty cases ran with an
    # interpreter answering none, and were counted as read): if one does not, the run stops and says why
    for reader in names:
        try:
            chat_of(reader)("Answer with the single word: ready")
        except Exception as error:  # noqa: BLE001
            print(json.dumps({"stopped": f"{reader} ({names[reader]}) does not answer: {error}"}))
            return 1
    pipeline = _pipeline(readers)
    stopped, unread_in_a_row, stopped_unread = False, 0, False
    for case, disease_id in todo:
        try:
            row = evaluate(case, disease_id, library, pipeline)
        except OverBudget:
            stopped = True
            break
        except Exception as error:  # noqa: BLE001 -- one case must not stop the run; it says why
            row = {"case": case.case_id, "disease": disease_id, "status": f"failed:{type(error).__name__}"}
        rows.append(row)
        with results.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        unread_in_a_row = unread_in_a_row + 1 if row["status"] != "evaluated" else 0
        if unread_in_a_row >= 3:      # three cases in a row not read: the interpreters, not the cases
            stopped_unread = True
            print(json.dumps({"stopped": "three cases in a row not read"}))
            break
    got = {**summary(rows), **effects(rows), "stopped_by_budget": stopped, "stopped_not_read": stopped_unread,
           "spent": round(getattr(router, "cost", 0.0), 4),
           "knowledge": getattr(library, "version", "")}
    (args.out / "summary.json").write_text(json.dumps(got, indent=1) + "\n", "utf-8")
    print(json.dumps(got))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
