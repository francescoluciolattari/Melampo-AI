"""The differential read as the best diagnostician reads it (17 December 2026; step 5 of the plan of 16 December).

    python3 scripts/differential_reading.py estimate|run --cases all_phenopackets.zip --mondo mondo.obo \
        --profiles library/profiles --names library/names.json --hpo hp.obo --genes genes_to_disease.txt \
        [--budget 5] [--total-cap 33] [--spent-before 0] [--resume dir] --out out

On Phenopacket Store (public, CC BY 4.0; coded features, no patient's text). For the cases whose disease's knowledge
is present (``sequential_cases.coverage`` over one half, fixed before any reading), the step-by-step path runs to
the end of the exams; then the differential -- the first ``WIDTH`` hypotheses of the ranking -- is read:

1. **The two interpreters** (the one procedure's pair: Nemotron 3 Ultra, free on OpenRouter for public corpora, and
   Muse Spark Open) each receive the whole case -- the features observed, those looked for and absent, the onset,
   the sex -- and each hypothesis with what the knowledge says of it (the facts it makes more likely, the absences
   that weigh against it, the facts it leaves unexplained). Each orders all the hypotheses as a diagnostician would,
   judging how the findings fit together and with the onset, not by counting, and gives for each a reason citing
   the facts by their ids. They may add no hypothesis and no fact; an id that is not in the list is dropped.
2. **The devil's advocate** (Nemotron, free): for the leading hypothesis of the fused order, what would falsify it
   and which hypothesis of the list explains better what it leaves; its alternative enters the fusion.
3. **The fusion**: reciprocal rank fusion (Cormack, Clarke and Buettcher, SIGIR 2009, its constant 60) of the path's
   order, the two interpreters' orders and the devil's advocate's alternative -- orders by rank, never scores
   (as PhenoGate). The two interpreters disagreeing on the first hypothesis is a doubt, reported.

Criterion, fixed before the first paid run: on the cases with the knowledge present, the documented disease within
the first 10 of the fused order more often than within the first 10 of the path's order (paired, McNemar p < 0.05),
the first place not worse. Reported beside it: top 1/3/5/10, both orders, the doubts, the cost.

Spending: ``estimate`` builds every prompt and prices it from OpenRouter's list (no model asked); ``run`` asks the
models within ``--budget`` (the router never passes it) and stops before the spending of every run of this step
(``--spent-before``, from the previous run's summary) would pass ``--total-cap``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
WIDTH = 20          # the differential read: the first 20, the width the bench's criterion already names
RRF_K = 60          # reciprocal rank fusion's constant (Cormack et al. 2009)
ROOM = 16000        # the most an interpreter may write, its reasoning included
# the free interpreter writes at no cost: room for its reasoning twice as wide (17 December 2026, the first run:
# Nemotron gave no usable order in 21 of 40 cases, Muse in none)
ROOM_FREE = 2 * ROOM
TOP = (1, 3, 5, 10, 20)


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def facts_of(known: list[tuple[str, str, bool]]) -> dict[str, tuple[str, bool]]:
    """The facts of the graph by id, as ``sequential_cases.graph_of`` numbers them."""
    return {f"f{i}": (label, excluded) for i, (_, label, excluded) in enumerate(known)}


def differential(out: dict[str, Any], width: int = WIDTH) -> list[dict[str, Any]]:
    """The first ``width`` hypotheses, each with what the knowledge says of it."""
    rows = []
    for n, r in enumerate(out["ranking"][:width], 1):
        support = r.get("support", {})
        for_it = [f for f in r.get("explains", []) if support.get(f, 1.0) > 0]
        against = sorted({c["words"] for c in r.get("contributions", [])
                          if c.get("state") == "absent" and c.get("log10_lr", 0) < 0})
        rows.append({"id": f"H{n}", "disease": r["disease"], "words": r["words"], "explains": for_it,
                     "absent_but_expected": against, "unexplained": list(r.get("unexplained", []))})
    return rows


def case_text(packet: dict[str, Any], facts: dict[str, tuple[str, bool]], onset: str | None) -> str:
    seen = [f"{fid}: {label}" for fid, (label, ex) in facts.items() if not ex]
    absent = [f"{fid}: {label}" for fid, (label, ex) in facts.items() if ex]
    sex = ((packet.get("subject") or {}).get("sex") or "unknown").lower()
    lines = ["Findings observed:", *seen, "", "Findings looked for and absent:", *(absent or ["none"]), "",
             f"Sex: {sex}", f"Age at onset: {onset or 'not recorded'}"]
    return "\n".join(lines)


def hypotheses_text(rows: list[dict[str, Any]]) -> str:
    out = []
    for h in rows:
        out.append(f"{h['id']}: {h['words']}\n  makes more likely: {', '.join(h['explains']) or 'none'}\n"
                   f"  expected but absent: {'; '.join(h['absent_but_expected']) or 'none'}\n"
                   f"  leaves unexplained: {', '.join(h['unexplained']) or 'none'}")
    return "\n".join(out)


ORDER = """You are an experienced clinical diagnostician reviewing the differential diagnosis of one patient.

THE PATIENT (each fact has an id):
{case}

THE DIFFERENTIAL (each hypothesis has an id; under it, what a knowledge base of curated disease profiles says of it,
by fact id):
{hypotheses}

Judge every hypothesis against the whole patient, as the best diagnostician would: how the findings fit together
as a picture, the age at onset and the sex, the findings that are absent, what each hypothesis leaves unexplained.
Do not count findings: weigh them. Rules: use only the hypotheses and the facts above; add no hypothesis and no
fact; cite facts by their ids.

Answer with one JSON object and nothing else:
{{"order": ["H..", ...every hypothesis id, from the most to the least likely],
  "reasons": {{"H..": "one sentence, citing fact ids", ...}}}}"""

ADVOCATE = """You are the devil's advocate in a diagnostic panel.

THE PATIENT (each fact has an id):
{case}

THE DIFFERENTIAL:
{hypotheses}

The panel leads with {lead}. Argue against it: which facts it does not explain or contradicts, and which other
hypothesis of the list (if any) explains the patient better. Use only the hypotheses and facts above.

Answer with one JSON object and nothing else:
{{"falsifiers": ["f..", ...], "better": "H.." or null, "reason": "one sentence, citing fact ids"}}"""


def parse(answer: str) -> dict[str, Any] | None:
    m = re.search(r"\{.*\}", answer or "", re.S)
    if not m:
        return None
    try:
        got = json.loads(m.group(0))
    except ValueError:
        return None
    return got if isinstance(got, dict) else None


def clean_order(order: Any, ids: list[str]) -> list[str] | None:
    """The interpreter's order with only the ids of the list, each once; None when it gave none of them."""
    if not isinstance(order, list):
        return None
    seen = [i for i in dict.fromkeys(str(x).strip() for x in order) if i in ids]
    return seen or None


def fuse(lists: list[list[str]], ids: list[str], k: int = RRF_K) -> list[str]:
    """Reciprocal rank fusion: each id scores the sum of 1/(k + rank) over the lists that hold it."""
    score = {i: 0.0 for i in ids}
    for lst in lists:
        for r, i in enumerate(lst, 1):
            if i in score:
                score[i] += 1.0 / (k + r)
    return sorted(ids, key=lambda i: (-score[i], ids.index(i)))


def read_case(packet, row, keep, chat, cost_only=None) -> dict[str, Any]:
    """The reading of one case's differential; ``cost_only``: a function pricing a (model role, prompt) instead."""
    facts = facts_of(keep["known"])
    hyps = differential(keep["out"])
    ids = [h["id"] for h in hyps]
    case = case_text(packet, facts, row.get("onset"))
    prompt = ORDER.format(case=case, hypotheses=hypotheses_text(hyps))
    if cost_only is not None:
        lead_prompt = ADVOCATE.format(case=case, hypotheses=hypotheses_text(hyps), lead="H1")
        return {"usd": cost_only("nemotron", prompt) + cost_only("muse", prompt) + cost_only("nemotron", lead_prompt),
                "characters": len(prompt) * 2 + len(lead_prompt)}
    orders, reasons, failures = {}, {}, []
    for who in ("nemotron", "muse"):
        got = parse(chat(who, prompt))
        order = clean_order((got or {}).get("order"), ids)
        if order is None:
            failures.append(who)
            continue
        orders[who] = order + [i for i in ids if i not in order]
        reasons[who] = (got or {}).get("reasons", {})
    lists = [ids, *orders.values()]
    lead = fuse(lists, ids)[0]
    adv = parse(chat("nemotron", ADVOCATE.format(case=case, hypotheses=hypotheses_text(hyps), lead=lead))) or {}
    better = str(adv.get("better") or "")
    if better in ids and better != lead:
        lists.append([better])
    fused = fuse(lists, ids)
    by_id = {h["id"]: h["disease"] for h in hyps}
    doubt = len(orders) < 2 or orders["nemotron"][0] != orders["muse"][0]
    return {"fused": [by_id[i] for i in fused], "orders": {w: [by_id[i] for i in o] for w, o in orders.items()},
            "reasons": reasons, "advocate": adv, "doubt_first": doubt, "failed": failures}


def position(order: list[str], disease_id: str, profile_of: dict[str, str]) -> int | None:
    for n, entry in enumerate(order, 1):
        if disease_id in [profile_of.get(i, i) for i in str(entry).split("+")]:
            return n
    return None


def summarize(rows: list[dict[str, Any]], pc) -> dict[str, Any]:
    done = [r for r in rows if r.get("status") == "read"]
    n = len(done)
    K = lambda r, k: (r.get(k) or 10 ** 9)  # noqa: E731
    got: dict[str, Any] = {"read": n, "doubts_on_the_first": sum(1 for r in done if r.get("doubt_first")),
                           "interpreter_failures": sum(len(r.get("failed", [])) for r in done),
                           "read_by_both": sum(1 for r in done if not r.get("failed"))}
    ends: dict[str, int] = {}
    for r in done:
        for c in r.get("calls", []):
            ends[f"{c['who']} {c['finish'] or 'none'}"] = ends.get(f"{c['who']} {c['finish'] or 'none'}", 0) + 1
    got["calls_ended"] = dict(sorted(ends.items()))
    both = [r for r in done if not r.get("failed")]
    K = lambda r, k: (r.get(k) or 10 ** 9)  # noqa: E731
    got["read_by_both_top10"] = {"path": sum(1 for r in both if K(r, "rank_path") <= 10),
                                 "fused": sum(1 for r in both if K(r, "rank_fused") <= 10)}
    for k in TOP:
        a = sum(1 for r in done if K(r, "rank_path") <= k)
        b = sum(1 for r in done if K(r, "rank_fused") <= k)
        gained = sum(1 for r in done if K(r, "rank_fused") <= k < K(r, "rank_path"))
        lost = sum(1 for r in done if K(r, "rank_path") <= k < K(r, "rank_fused"))
        got[f"top{k}"] = {"path": a, "fused": b, "gained": gained, "lost": lost,
                          "p_mcnemar": round(pc.mcnemar_exact(gained, lost), 4), "interval_95": pc.wilson(b, n)}
    t10, t1 = got.get("top10", {}), got.get("top1", {})
    got["criterion"] = {"top10_better": t10.get("gained", 0) > t10.get("lost", 0) and t10.get("p_mcnemar", 1) < 0.05,
                        "top1_not_worse": t1.get("fused", 0) >= t1.get("path", 0)}
    return got


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("estimate", "run"))
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--mondo", type=Path, required=True)
    ap.add_argument("--profiles", default="")
    ap.add_argument("--names", default="")
    ap.add_argument("--hpo", type=Path, required=True)
    ap.add_argument("--genes", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--budget", type=float, default=5.0, help="USD this run may spend (never passed)")
    ap.add_argument("--total-cap", type=float, default=33.0, help="USD every run of this step may spend together")
    ap.add_argument("--spent-before", type=float, default=0.0, help="USD the previous runs of this step spent")
    ap.add_argument("--resume", type=Path, default=None, help="a previous run's folder: its readings are kept")
    ap.add_argument("--minutes", type=float, default=0.0,
                    help="stop reading after this many minutes and write the summary (0: no limit); resume later")
    ap.add_argument("--out", type=Path, default=Path("differential_reading"))
    args = ap.parse_args(argv)
    import time
    started = time.monotonic()
    sq, pp, pc = _script("sequential_cases"), _script("phenopacket_cases"), _script("published_cases")
    rs = _script("reference_sources")
    from melampo.app import build_default_runtime
    from melampo.memory import disease_profiles as dp
    from melampo.models.openrouter import OverBudget
    from melampo.reasoning.case_diagnosis import hpo_below

    args.out.mkdir(parents=True, exist_ok=True)
    room = args.total_cap - args.spent_before
    budget = min(args.budget, room)
    if args.cmd == "run" and budget <= 0:
        print(json.dumps({"stopped": "total_cap_reached", "spent_before": args.spent_before}))
        return 0
    mondo = dp.Terms.from_obo(args.mondo.read_text("utf-8", errors="replace").splitlines())
    mapping = pp.to_mondo(mondo.xrefs)
    classes = pp.series(mondo)
    library = pc.library_from(args.profiles, args.names)
    below = hpo_below(str(args.hpo))
    by_gene = sq.gene_diseases(args.genes, mapping)
    profile_of = {"cand:" + hashlib.sha256(k.encode()).hexdigest()[:12]: k for k in library.profiles}
    pipeline = build_default_runtime().pipeline
    readers = rs.free_readers(rs.READERS)        # Nemotron free (public corpus), Muse paid
    results = args.out / "results.jsonl"
    rows = []
    if args.resume and (args.resume / "results.jsonl").exists():
        rows = [json.loads(x) for x in (args.resume / "results.jsonl").read_text("utf-8").splitlines() if x.strip()]
    # a case read with an interpreter that gave no order is read again (its answers are not kept)
    done = {r["case"] for r in rows if r.get("status") == "read" and not r.get("failed")}
    rows = [r for r in rows if r["case"] in done]
    results.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    router = rs.Router(os.environ.get("OPENROUTER_API_KEY", ""), budget)
    kept: dict[str, str] = {}

    calls: list[dict[str, Any]] = []

    def chat(who: str, prompt: str) -> str:
        key = hashlib.sha1((readers[who] + "\n" + prompt).encode()).hexdigest()
        if key not in kept:
            room = ROOM_FREE if readers[who].endswith(":free") else ROOM
            try:
                answer, finish = router.chat(readers[who], prompt, reasoning=True, max_tokens=room)
            except OverBudget:
                raise
            except Exception as error:  # noqa: BLE001 -- the call failed: said, and read as no answer
                answer, finish = "", f"error:{type(error).__name__}"
            # why each call ended, so a missing order says why (17 December 2026)
            calls.append({"who": who, "finish": finish, "characters": len(answer)})
            kept[key] = answer if finish == "stop" else ""
        return kept[key]

    total_usd, stopped = 0.0, ""
    for p in pp.sample(pp.packets(args.cases), args.limit):
        disease_id = next((m for i in pp.diagnosis_ids(p) for m in [i if i.startswith("MONDO:") else mapping.get(i, "")]
                           if m and m in library.profiles), "")
        if not disease_id or str(p.get("id", "")) in done:
            continue
        if args.minutes and time.monotonic() - started > args.minutes * 60:
            stopped = "time"                            # the job's time: the summary is written, resume later
            break
        if sq.coverage(p, library.profiles[disease_id], below.ancestors) <= 0.5:
            continue                                    # the knowledge is missing: not this bench's cases
        keep: dict[str, Any] = {}
        row = sq.run_case(p, disease_id, library=library, below=below, pipeline=pipeline, profile_of=profile_of,
                          classes=classes, by_gene=by_gene, keep=keep)
        if args.cmd == "estimate":
            got = read_case(p, row, keep, chat, cost_only=lambda who, prompt: router.most(readers[who], prompt, ROOM))
            total_usd += got["usd"]
            print(json.dumps({"case": row["case"], "usd_at_most": round(got["usd"], 4)}), flush=True)
            continue
        calls.clear()
        try:
            got = read_case(p, row, keep, chat)
        except OverBudget:
            stopped = "budget"
            break
        except Exception as error:  # noqa: BLE001 -- one case must not stop the run; it says why
            print(json.dumps({"case": row["case"], "failed": type(error).__name__}), flush=True)
            continue
        out = {"case": row["case"], "disease": disease_id, "status": "read",
               "rank_path": position([r["disease"] for r in keep["out"]["ranking"]], disease_id, profile_of),
               "rank_fused": position(got["fused"] + [r["disease"] for r in keep["out"]["ranking"][WIDTH:]],
                                      disease_id, profile_of),
               **{k: got[k] for k in ("doubt_first", "failed", "advocate")},
               "orders_first": {w: (o[0] if o else None) for w, o in got["orders"].items()},
               "calls": list(calls)}
        rows.append(out)
        with results.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")
        print(json.dumps({k: out[k] for k in ("case", "rank_path", "rank_fused", "doubt_first")}), flush=True)
    if args.cmd == "estimate":
        got = {"cases": "knowledge present", "usd_at_most": round(total_usd, 2),
               "note": "every call priced at its prompt plus all it may write (16,000 tokens): a ceiling"}
    else:
        got = {**summarize(rows, pc), "stopped": stopped, "spent_this_run": round(router.cost, 4),
               "spent_total": round(args.spent_before + router.cost, 4), "total_cap": args.total_cap,
               "usage": router.usage}
    (args.out / "summary.json").write_text(json.dumps(got, indent=1) + "\n", "utf-8")
    print(json.dumps(got))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
