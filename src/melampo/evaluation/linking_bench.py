"""The linking bench: how the anatomy is coded, measured offline (29 November 2026).

What it measures, on the linking sets (synthetic sentences written for the bench, no patient):

* **the anatomy linker's deterministic stages** (lexicon, table of parts, checks of the sentence, level codes with
  their evidence; no model), as ``data.report_reading.build_linker`` builds them, which is what the one procedure
  codes a card's site with (``reading.site``) and what the reader before (``MELAMPO_REPORT_READER=anatomy``) reads
  the anatomy with until the December bench;
* **the one procedure's site code** (``reading.site.site_code``) twice: the site as written, and the side given in
  the card's own field (``side apart``), as the interpreters may write it;
* **the near misses**: a paraphrase of a site must get the same class, and a near miss (the other side, a structure
  with a similar name, another liver segment, another vertebral level) never the class of the original.

The outcomes are four, never two: correct, wrong (silent), another concept (not a class), abstained; a wrong one is
counted against the one-sided 95% bound of the error (``utils.bounds``, Clopper-Pearson), the bound of Melampo's
criteria (each error under 2%). The sets: ``dev_it`` (189 Italian phrases put in the sentences of their region, the
set the rules were written on: optimistic), ``heldout_it/en`` and ``heldout2_it/en`` (written apart, with mentions
that must not be linked).

Before 29 November 2026 the bench also measured, with paid calls, a CIFSYN-style re-ranking and a DeepEL-style
linking by embeddings and models (5 October 2026: the model's choice helps, the embedding does not decide), and
the linker with the October models and an embedding retriever, which the linker in use does not have. Those
results are in the decision record; the code is in the history of the repository. Nothing here runs in the
diagnosis: the bench reads the linker, the linker does not read the bench.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..utils.bounds import upper_error_bound

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "linking"
SETS = ("dev_it", "heldout_it", "heldout_en", "heldout2_it", "heldout2_en")
NEAR_MISS_KINDS = ("laterality", "adjacent_or_similar_name", "liver_segment", "vertebral_level")
_SIDE_WORD = re.compile(r"\b(?:(?:di|a|on the) )?(destr[oaie]|sinistr[oaie]|dx|sn|sx|right|left)\b", re.IGNORECASE)
_RIGHT = re.compile(r"\b(destr[oaie]|dx|right)\b", re.IGNORECASE)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


# -- the sets ------------------------------------------------------------------------------------------------------
def dev_rows(data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    """The 189 dev phrases, each in a sentence of its region (the region's templates, taken in turn)."""
    pool = _read_jsonl(data_dir / "dev_pool.jsonl")
    queries = _read_jsonl(data_dir / "dev_queries_it.jsonl")
    contexts = json.loads((data_dir / "dev_contexts.json").read_text("utf-8"))
    ids = [p["id"] for p in pool]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ids in the dev pool")
    group_of: dict[str, str] = {}
    for name, group in contexts["groups"].items():
        for member in group["members"]:
            if member in group_of:
                raise ValueError(f"{member!r} is in two context groups")
            group_of[member] = name
    missing = [i for i in ids if i not in group_of]
    if missing:
        raise ValueError(f"no context group for: {missing}")
    seen: Counter[str] = Counter()
    rows = []
    for q in queries:
        if q["target"] not in group_of:
            raise ValueError(f"query {q['query']!r} targets unknown id {q['target']!r}")
        templates = contexts["groups"][group_of[q["target"]]]["templates"]
        template = templates[seen[q["target"]] % len(templates)]
        seen[q["target"]] += 1
        rows.append({"mention": q["query"], "sentence": template.format(m=q["query"]), "target": q["target"],
                     "kind": q["kind"]})
    return rows


def load_sets(data_dir: Path = DATA_DIR) -> dict[str, list[dict[str, Any]]]:
    sets = {"dev_it": dev_rows(data_dir)}
    for name in SETS[1:]:
        path = data_dir / f"{name}.jsonl"
        if path.exists():
            sets[name] = _read_jsonl(path)
    return sets


def near_misses(data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    return [r for r in _read_jsonl(data_dir / "near_misses.jsonl") if r["category"] in NEAR_MISS_KINDS]


def _run(workers: int, function: Callable[[Any], Any], items: Sequence[Any]) -> list[Any]:
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return list(pool.map(function, items))


# -- the four outcomes ---------------------------------------------------------------------------------------------
def _score(rows: Sequence[dict[str, Any]], got: Sequence[tuple[str | None, str, str]],
           classes: Any) -> dict[str, Any]:
    """``got``: per row the class given (None when abstained), the stage and the reason."""
    tally: Counter[str] = Counter()
    by_stage: dict[str, Counter[str]] = defaultdict(Counter)
    reasons: Counter[str] = Counter()
    details: list[dict[str, Any]] = []
    for row, (cid, stage, reason) in zip(rows, got, strict=True):
        target = row.get("target")
        if cid:
            outcome = "correct" if cid == target else "wrong" if cid in classes else "other_concept"
        else:
            outcome = "abstained_as_expected" if target is None else "abstained"
            reasons[reason] += 1
        tally[outcome] += 1
        by_stage[stage][outcome] += 1
        if outcome not in ("correct", "abstained_as_expected"):
            details.append({"mention": row["mention"], "sentence": row.get("sentence", ""), "target": target,
                            "kind": row.get("kind"), "outcome": outcome, "chosen": cid, "stage": stage,
                            "reason": reason})
    accepted = tally["correct"] + tally["wrong"]
    with_target = sum(1 for r in rows if r.get("target") is not None)
    return {"n": len(rows), "with_target": with_target, "outcomes": dict(tally),
            "by_stage": {k: dict(v) for k, v in by_stage.items()}, "abstention_reasons": dict(reasons),
            "precision_of_accepted": round(tally["correct"] / accepted, 4) if accepted else None,
            "error_rate_upper_95": round(upper_error_bound(tally["wrong"], accepted), 4),
            "coverage": round(tally["correct"] / with_target, 4) if with_target else None,
            "details": details}


def evaluate_anatomy_linker(linker: Any, rows: Sequence[dict[str, Any]], workers: int = 4) -> dict[str, Any]:
    """The linker on each mention in its sentence."""
    from ..memory.anatomy_linker import ACCEPTED

    results = _run(workers, lambda r: linker.link(r["mention"], r["sentence"]), rows)
    got = [(r.cid if r.status == ACCEPTED else None, r.stage, r.reason) for r in results]
    return _score(rows, got, getattr(linker.lexicon, "classes", {}))


def side_apart(mention: str) -> tuple[str, str]:
    """The mention without its side words, and the side they said ("right", "left" or "")."""
    if not _SIDE_WORD.search(mention):
        return mention, ""
    side = "right" if _RIGHT.search(mention) else "left"
    return " ".join(_SIDE_WORD.sub(" ", mention).split()), side


def evaluate_site_code(linker: Any, rows: Sequence[dict[str, Any]], *, apart: bool = False,
                       workers: int = 4) -> dict[str, Any]:
    """The one procedure's site code (``reading.site.site_code``) on each mention as a card's site, its sentence
    as the card's quote; ``apart``: the side in the card's own field, not in the site."""
    from ..reading.site import site_code

    def one(row: dict[str, Any]) -> tuple[str | None, str, str]:
        site, side = side_apart(row["mention"]) if apart else (row["mention"], "")
        cid, why = site_code(linker, site, row.get("sentence", ""), side)
        stage, _, reason = why.partition(":")
        return (cid or None, stage, reason)

    return _score(rows, _run(workers, one, rows), getattr(linker.lexicon, "classes", {}))


def evaluate_near_misses(linker: Any, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """A paraphrase linked gets the class of the original; a near miss linked never does."""
    from ..memory.anatomy_linker import ACCEPTED

    def cid(text: str) -> str | None:
        r = linker.link(text, text)
        return r.cid if r.status == ACCEPTED else None

    out: dict[str, Counter[str]] = defaultdict(Counter)
    failures = []
    for row in rows:
        a, p, n = cid(row["anchor"]), cid(row["positive"]), cid(row["negative"])
        c = out[row["category"]]
        c["n"] += 1
        if a and n and a == n:
            c["near_miss_given_the_class"] += 1
            failures.append({**row, "class": a, "failure": "near_miss_given_the_class"})
        if a and p:
            c["paraphrase_linked"] += 1
            if a != p:
                c["paraphrase_given_another_class"] += 1
                failures.append({**row, "class": a, "other": p, "failure": "paraphrase_given_another_class"})
    return {"by_category": {k: dict(v) for k, v in sorted(out.items())}, "failures": failures}


# -- the report ----------------------------------------------------------------------------------------------------
def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def _table(title: str, report: dict[str, dict[str, Any]]) -> list[str]:
    lines = [f"## {title}", "",
             ("| Set | n | correct | wrong (silent) | other concept | abstained | of which expected | precision of "
              "accepted | error-rate upper bound (95%) | coverage |"), "|---|---|---|---|---|---|---|---|---|---|"]
    for name, row in report.items():
        o = row["outcomes"]
        lines.append(f"| {name} | {row['n']} | {o.get('correct', 0)} | {o.get('wrong', 0)} | "
                     f"{o.get('other_concept', 0)} | {o.get('abstained', 0) + o.get('abstained_as_expected', 0)} | "
                     f"{o.get('abstained_as_expected', 0)} | {_pct(row['precision_of_accepted'])} | "
                     f"{_pct(row['error_rate_upper_95'])} | {_pct(row['coverage'])} |")
    lines.append("")
    for name, row in report.items():
        flagged = [d for d in row["details"] if d["outcome"] in ("wrong", "other_concept")]
        if flagged:
            lines.append(f"**{name}: links to check**")
            lines += [f"- {d['outcome']}: «{d['mention']}» expected {d['target']}, got {d['chosen']} ({d['stage']})"
                      for d in flagged]
            lines.append("")
    return lines


def render_markdown(report: dict[str, Any]) -> str:
    lines = ["# Linking bench (deterministic, offline)", ""]
    if report.get("linker"):
        lines += _table("Anatomy linker, deterministic stages (as build_linker, no model)", report["linker"])
    if report.get("site_code"):
        lines += _table("Site code of the one procedure, the site as written", report["site_code"])
    if report.get("site_code_side_apart"):
        lines += _table("Site code of the one procedure, the side in its own field", report["site_code_side_apart"])
    near = report.get("near_misses")
    if near:
        lines += ["## Near misses", "", ("| category | n | paraphrase linked | paraphrase given another class | "
                                          "near miss given the class |"), "|---|---|---|---|---|"]
        for k, c in near["by_category"].items():
            lines.append(f"| {k} | {c.get('n', 0)} | {c.get('paraphrase_linked', 0)} | "
                         f"{c.get('paraphrase_given_another_class', 0)} | {c.get('near_miss_given_the_class', 0)} |")
        lines.append("")
    return "\n".join(lines)


__all__ = ["DATA_DIR", "NEAR_MISS_KINDS", "SETS", "dev_rows", "evaluate_anatomy_linker", "evaluate_near_misses",
           "evaluate_site_code", "load_sets", "near_misses", "render_markdown", "side_apart"]
