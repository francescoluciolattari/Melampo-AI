"""One directive at a time, measured on texts never seen (29 December 2026).

    python3 scripts/directives_bench.py form-estimate|form --hpo hp.obo --cases cases.jsonl --controls exam/ \\
        --uberon uberon.obo --out out/ --budget 3.5
    python3 scripts/directives_bench.py state-estimate|state ...      # on the readings of ``form``
    python3 scripts/directives_bench.py reserve-estimate|reserve ...  # on the readings of ``form``
    python3 scripts/directives_bench.py second-look-estimate|second-look ...  # on the texts ``form`` has read

Three directives, off until each passes its own measure, and one in use whose measure is still to be made:

* ``form`` (``reading/prompt.ONE_FORM``, with the manual's section 8): the result of a test written in one form. Each
  text is read twice by the one procedure, as today and with the directive;
* ``state`` (``reading/normalize.TERM_AND_STATE``): the HPO term and whether the patient has what it names, decided
  together, the manual before the question;
* ``reserve`` (``reading/normalize.SEARCH_NAMES``): a finding left without a code looked up under other names;
* ``second-look`` (``reading/second_look.py``, in use since 30 December 2026 by the owner's decision): what the two
  read differently, read again by both on the whole text. Only the second look is asked: the first readings are those
  ``form`` made as today, already paid.

Texts: MedCaseReasoning's train split (open-access case reports), a sentence that reports a result as not found with
the sentence before and after it, one for each case, the cases of the earlier measures left out
(``data/reading/seen_cases.txt``). The words looked for only draw the sample: no rule of Melampo reads them. The
texts are never committed.

The judges (no two people available): a statement about the patient ("Fever: the patient does not have it") and the
sentence it comes from, yes or no, never saying which way gave it; hidden among the statements, controls of known
answer from BioCreative VIII Track 3 (physical examinations annotated with HPO by physicians): the annotated finding
in its state (yes) and in the opposite one (no). The state is judged by Gemma alone in ``form``: on 28 December Claude
Sonnet 5 accepted 38 wrong states of 80, Gemma 1. In ``state`` and ``reserve`` a statement is right when both say yes.

Criteria, fixed before any run. The judges count when their wrong verdicts on the controls stay under 5% (95% upper
bound): both ways are judged by the same judges, which is why the bound is not the 2% asked of Melampo. Then:

* ``form``: fewer findings with an emptied state than today, Fisher's exact test p < 0.05; the share of the states
  judged wrong, and that of the findings read by one interpreter alone, not significantly higher than today;
* ``state``: more findings won than lost, exact sign test p < 0.05, and not more wrong statements than today. Won: a
  right statement where today's was wrong or missing, or no statement where today's was wrong; lost: the reverse;
* ``reserve``: more right codes than wrong ones among those it adds, exact sign test p < 0.05 (today's codes cannot
  change);
* ``second-look``: more findings won than lost (as ``state``), exact sign test p < 0.05, and of the statements it
  closes not one in ten judged wrong (95% upper bound under 10%: what a sample of this size can show; the 2% asked of
  Melampo needs about 150 closed statements without an error, gathered over the runs). What does not pass is turned
  off in the diagnosis. It can close only fields in contrast; a closed part, category, side or value is counted and
  not judged (side and value have the text's own check, ``reading/checks.py``).

With fewer than 6 findings changed no test can reach p < 0.05: the result is "too_few", neither passed nor failed.
A pass is not yet the switch: a sample this small cannot show an
error rate under 2%, so every statement judged wrong is read again on its sentence (``*_statements.jsonl``) before the
directive is turned on, and its effect on the diagnosis is measured apart (published-cases). A run stopped
by the budget or the time is resumed from its answers. A person's review stays to be done.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from coding_bench import definitions, digest, replaced  # noqa: E402

from melampo.memory import disease_profiles as dp  # noqa: E402
from melampo.memory.reading_memory import manual_text  # noqa: E402
from melampo.reading import read_text  # noqa: E402
from melampo.reading.normalize import HpoIndex, normalize_all  # noqa: E402
from melampo.reading.prompt import FORM  # noqa: E402
from melampo.reading.thesaurus import Thesaurus  # noqa: E402
from melampo.utils.bounds import upper_error_bound  # noqa: E402

SEEN = ROOT / "data" / "reading" / "seen_cases.txt"     # the cases of every earlier measure (PMCIDs)
SAMPLE = re.compile(r"\b(negative|non-?reactive|undetectable|not detected|no growth|sterile)\b", re.I)
TEXTS = 12
READ_USD = 0.14         # one reading of such a text (3.00 USD for 22 readings and part of two, 29 December 2026)
CODES_USD = 0.03        # one more question of the codes for a text (about 6 USD for 210, 28 December 2026)
LOOK_USD = round(READ_USD / 3, 3)     # one more question to each of the two, of the six a reading asks (not measured yet)
JUDGE_RESERVE = {"form": 0.1, "state": 0.4, "reserve": 0.4, "second-look": 0.15}
JUDGE_ROOM = 4000
PER_QUESTION = 20
CONTROLS = {"present, said present": 60, "absent, said absent": 60, "absent, said present": 60,
            "present, said absent": 60}
STATES = {"present": "the patient has it", "absent": "the patient does not have it",
          "uncertain": "it is uncertain whether the patient has it"}
WAYS = ("today", "with")


def texts_of(cases: list[dict], seen: set[str], total: int = TEXTS, salt: str = "29 December 2026") -> list[dict]:
    """One passage for each case, in the order of their digests: the first sentence reporting a result as not found,
    with the sentence before and after it."""
    out, used = [], set(seen)
    for case in sorted(cases, key=lambda c: digest(salt, str(c.get("pmcid") or c.get("case_id") or ""),
                                                   str(c.get("case_prompt", ""))[:200])):
        name = str(case.get("pmcid") or case.get("case_id") or "")
        if name in used:
            continue
        sentences = [x.strip() for x in re.split(r"(?<=[.!?])\s+", str(case.get("case_prompt") or "")) if x.strip()]
        k = next((k for k, x in enumerate(sentences) if SAMPLE.search(x)), None)
        if k is None:
            continue
        used.add(name)
        out.append({"case": name, "key": digest(name, sentences[k]),
                    "window": " ".join(sentences[max(0, k - 1):k + 2])[:2000]})
        if len(out) == total:
            break
    return out


def controls_of(folder: Path, terms, instead: dict[str, str]) -> list[dict]:
    """Statements of known answer: a finding annotated by the physicians, in its state and in the opposite one, one
    for each finding."""
    pools: dict[str, dict[str, dict]] = {k: {} for k in CONTROLS}
    for path in sorted(folder.glob("*.tsv")):
        with path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                term = instead.get(row.get("Term") or "", row.get("Term") or "")
                if term not in terms.names:
                    continue
                text = row.get("Text") or ""
                try:
                    words = " ".join(text[int(a):int(b)] for a, b in (x.split("-") for x in row["Spans"].split(",")))
                except (KeyError, ValueError):
                    continue
                true = "absent" if row.get("Negated") == "X" else "present"
                key = digest("control", text, words, term)
                right = int(digest("half", key)[-1], 16) % 2 == 0
                said = true if right else {"absent": "present", "present": "absent"}[true]
                pools[f"{true}, said {said}"].setdefault(key, {
                    "key": key, "of": f"{true}, said {said}", "known": "yes" if right else "no", "words": words,
                    "sentence": text, "thing": terms.names[term], "code": term, "state": said, "subject": ""})
    return [x for of, n in CONTROLS.items() for _, x in sorted(pools[of].items())[:n]]


def of_the_card(card: dict) -> dict | None:
    """What a card states of the patient, for the judges; None when its state is emptied."""
    if card.get("state") not in STATES:
        return None
    result = card.get("interpretation") or ""
    return _statement(card, str(card.get("name") or "") + (
        f", result: {result}" if result not in ("", "present") else ""), "", card["state"])


def of_the_code(card: dict, concept: dict, terms) -> dict | None:
    """What the case will hold of a coded finding: the term, in the state said with it (uncertain when the interpreters
    differ on it) or in the card's (uncertain when emptied), as in ``case_graph_builder``. None without a code."""
    code = concept.get("code") or ""
    if code not in terms.names:
        return None
    state = concept["state"] if "state" in concept else card.get("state")
    return _statement(card, terms.names[code], code, state or "uncertain")


def _statement(card: dict, thing: str, code: str, state: str) -> dict:
    out = {"words": card.get("words") or card.get("name") or "", "sentence": card.get("quote") or "", "thing": thing,
           "code": code, "state": state, "subject": card.get("subject") or ""}
    return {**out, "key": digest(*(out[k] for k in sorted(out)))}


def judges_prompt(batch: list[dict], defs: dict[str, str]) -> str:
    lines = ["Each item gives a sentence from a clinical text, the words of a finding in it, and one statement. Is the "
             "statement what those words say in that sentence? Answer no when the thing stated is not what the words "
             "are about, when the sentence says otherwise whether the patient has it, or when the statement says "
             "more than the sentence does; a thing more general than the words is not wrong for that.",
             'Answer with JSON only: [{"item": 1, "answer": "yes" or "no"}, ...], one object per item.', ""]
    for n, item in enumerate(batch, start=1):
        meaning = defs.get(item["code"], "")
        who = "" if item["subject"] in ("", "patient") else f" (said of a {item['subject'].replace('_', ' ')})"
        lines += [f"Item {n}", f"Sentence: {item['sentence']}", f"Words: {item['words']}",
                  f"Statement: {item['thing']}{f' ({meaning[:240]})' if meaning else ''} -- "
                  f"{STATES[item['state']]}{who}", ""]
    return "\n".join(lines)


def yes_or_no(answer: str, size: int) -> dict[int, str]:
    start, end = answer.find("["), answer.rfind("]")
    try:
        rows = json.loads(answer[start:end + 1]) if start >= 0 < end else []
    except ValueError:
        return {}
    out = {}
    for x in rows if isinstance(rows, list) else []:
        if isinstance(x, dict) and isinstance(x.get("item"), int) and 1 <= x["item"] <= size:
            said = str(x.get("answer", "")).strip().lower()
            if said in ("yes", "no"):
                out.setdefault(x["item"], said)
    return out


def ask_judges(items: list[dict], judges: dict[str, str], router, defs: dict[str, str], out: Path) -> str:
    """Every statement to every judge, in batches drawn by a digest of their own (the controls stand among the
    others); one left without an answer asked again, twice, in smaller questions. Returns "budget" when stopped."""
    from melampo.models.openrouter import OverBudget

    order = sorted(items, key=lambda i: digest("order of the judges", i["key"]))
    for item in order:
        item["verdicts"] = {}
    for name, model in judges.items():
        for size in (PER_QUESTION, PER_QUESTION // 2, PER_QUESTION // 4):
            left = [i for i in order if name not in i["verdicts"]]
            for k in range(0, len(left), size):
                batch = left[k:k + size]
                try:
                    answer, finish = router.chat(model, judges_prompt(batch, defs), reasoning=False,
                                                 max_tokens=JUDGE_ROOM)
                except OverBudget:
                    return "budget"
                with (out / "judge_answers.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"judge": name, "items": [i["key"] for i in batch], "finish": finish,
                                        "answer": answer}, ensure_ascii=False) + "\n")
                for n, said in yes_or_no(answer, len(batch)).items():
                    batch[n - 1]["verdicts"][name] = said
    return ""


def verdict(item: dict | None, judges: dict[str, str]) -> str:
    """yes (every judge says yes), no (one says no), "" when an answer is missing."""
    if item is None or len(item.get("verdicts", {})) < len(judges):
        return ""
    return "yes" if set(item["verdicts"].values()) == {"yes"} else "no"


def on_the_controls(controls: list[dict], judges: dict[str, str]) -> dict:
    by: dict[str, dict] = {}
    for c in controls:
        row = by.setdefault(c["of"], {"judged": 0, "wrong": 0})
        said = verdict(c, judges)
        row["judged"] += bool(said)
        row["wrong"] += bool(said) and said != c["known"]
    judged, wrong = sum(r["judged"] for r in by.values()), sum(r["wrong"] for r in by.values())
    bound = upper_error_bound(wrong, judged) if judged else 1.0
    return {"judged": judged, "wrong": wrong, "wrong_upper_95": round(bound, 4), "count": bound < 0.05, "by_kind": by}


def sign_p(won: int, lost: int) -> float:
    n = won + lost
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(won, lost) + 1)) / 2 ** n) if n else 1.0


def fisher_p(a: int, n: int, b: int, m: int) -> float:
    """Fisher's exact test, two-sided: ``a`` of ``n`` against ``b`` of ``m``."""
    k, whole = a + b, comb(n + m, a + b)
    p = [comb(n, x) * comb(m, k - x) / whole for x in range(max(0, k - m), min(k, n) + 1)]
    here = p[a - max(0, k - m)]
    return min(1.0, sum(x for x in p if x <= here * (1 + 1e-9)))


class Measure:
    """What the three measures share: the texts, the interpreters (every answer kept), the judges."""

    def __init__(self, args, terms, hpo, instead, defs, rs, sr):
        self.args, self.terms, self.hpo, self.defs, self.sr = args, terms, hpo, defs, sr
        cases = [json.loads(x) for x in args.cases.read_text("utf-8").splitlines() if x.strip()]
        self.texts = texts_of(cases, set(SEEN.read_text("utf-8").split()) if SEEN.exists() else set(), args.texts)
        self.controls = controls_of(args.controls, terms, instead)
        self.names = rs.free_readers(rs.READERS) if args.free else dict(rs.READERS)
        both = dict(rs.JUDGES)
        self.judges = {k: v for k, v in both.items() if "gemma" in k} if args.stage in ("form", "second-look") else both
        self.router = rs.Router(os.environ.get("OPENROUTER_API_KEY", ""), args.budget)
        self.out, self.lock, self.start = args.out, threading.Lock(), time.monotonic()
        self.stopped, self.not_read = "", []
        self.kept = {r["key"]: r["answer"] for r in self.lines("questions.jsonl")}
        # a reading made with another wording of the directive is not this directive's
        self.directive = digest(FORM, manual_text(denied=True))[:12]
        self.readings = {(r["key"], r["way"]): r for r in self.lines("readings.jsonl")
                         if r["way"] == "today" or r.get("directive") == self.directive}
        if args.stage == "second-look":     # the texts themselves, among those already read as today
            self.texts = [t for t in self.texts if (t["key"], "today") in self.readings]
        elif args.stage != "form":      # what was read, whatever sample it was drawn in
            self.texts = [{"key": k, "case": r["case"]} for (k, way), r in sorted(self.readings.items())
                          if way == "today"]
        self.chats = {r: self._chat(r) for r in self.names}

    def lines(self, name: str) -> list[dict]:
        path = self.out / name
        return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()] if path.exists() else []

    def keep(self, name: str, row: dict) -> None:
        with (self.out / name).open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _chat(self, reader: str):
        def chat(prompt: str) -> str:
            key = hashlib.sha1((self.names[reader] + "\n" + prompt).encode()).hexdigest()
            if key not in self.kept:
                room = 60000 if prompt.startswith(("You read", "You and another reader")) else self.sr.QUESTION_ROOM
                answer, finish = self.router.chat(self.names[reader], prompt, reasoning=True, max_tokens=room)
                if finish == "error":       # the provider broke off: asked once more
                    answer, finish = self.router.chat(self.names[reader], prompt, reasoning=True, max_tokens=room)
                if finish != "stop":
                    raise RuntimeError(f"{reader}: {finish or 'no answer'}")
                with self.lock:
                    self.kept[key] = answer
                    self.keep("questions.jsonl", {"key": key, "reader": reader, "answer": answer})
            return self.kept[key]
        return chat

    def kept_chat(self, reader: str):
        """The interpreter as it has already answered: a question never asked is an error, not a cost."""
        def chat(prompt: str) -> str:
            key = hashlib.sha1((self.names[reader] + "\n" + prompt).encode()).hexdigest()
            if key not in self.kept:
                raise RuntimeError("the first reading is not among the kept answers (another atlas or model)")
            return self.kept[key]
        return chat

    def each_text(self, work) -> None:
        """``work(text)`` for every text, two at a time, until the budget (the judges' part kept) or the time ends."""
        from melampo.models.openrouter import OverBudget

        def one(t: dict) -> None:
            if self.stopped:
                return
            if time.monotonic() - self.start > self.args.minutes * 60:
                self.stopped = "time"
                return
            try:
                work(t)
            except OverBudget:
                self.stopped = "budget"
            except Exception as error:  # noqa: BLE001  one text not read does not stop the run
                with self.lock:
                    self.not_read.append(f"{t['case']}: {error}"[:200])

        self.router.budget = max(0.0, self.args.budget - JUDGE_RESERVE[self.args.stage])
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(one, self.texts))
        self.router.budget = self.args.budget

    def judged(self, items: dict[str, dict]) -> dict:
        """The statements judged among the controls; what the controls say of the judges."""
        if ask_judges(list(items.values()) + self.controls, self.judges, self.router, self.defs, self.out):
            self.stopped = "budget (judges)"
        return on_the_controls(self.controls, self.judges)

    def finish(self, summary: dict, name: str = "") -> int:
        name = name or self.args.stage
        summary = {"measure": name, "texts": len(self.texts), "not_read": self.not_read,
                   "stopped": self.stopped, **summary, "spent": round(getattr(self.router, "cost", 0.0), 4)}
        (self.out / f"{name}.json").write_text(json.dumps(summary, indent=1), "utf-8")
        print(json.dumps(summary, indent=1))
        return 0


def form(m: Measure) -> int:
    """``ONE_FORM``: every text read as today and with the directive and the manual's section 8."""
    knowledge = {way: m.sr.load_knowledge(m.args.uberon, one_form=way == "with") for way in WAYS}

    def read(t: dict) -> None:
        for way in WAYS:
            if (t["key"], way) in m.readings:
                continue
            got = read_text([("", t["window"])], "case", m.chats, hpo=m.hpo, public=True, knowledge=knowledge[way],
                            one_form=way == "with", second_look=False)
            if got.get("status") != "read":
                raise RuntimeError(f"{way}: {got.get('status')}")
            row = {"key": t["key"], "case": t["case"], "way": way, "directive": m.directive if way == "with" else "",
                   "cards": [{k: v for k, v in c.items() if k != "readings"} for c in got["cards"]]}
            with m.lock:
                m.readings[(t["key"], way)] = row
                m.keep("readings.jsonl", row)

    m.each_text(read)
    whole = [t for t in m.texts if all((t["key"], way) in m.readings for way in WAYS)]
    summary: dict = {"read_both_ways": len(whole)}
    if m.stopped:
        return m.finish({**summary, "to_resume": True})
    items: dict[str, dict] = {}
    rows, counts = [], {}
    for way in WAYS:
        cards = [(t, c) for t in whole for c in m.readings[(t["key"], way)]["cards"]
                 if c.get("category") == "manifestation"]
        both = [(t, c) for t, c in cards if "one_interpreter" not in c.get("doubts", ())]
        counts[way] = {"findings": len(cards), "read_by_one_alone": len(cards) - len(both), "read_by_both": len(both),
                       "state_emptied": sum(1 for _, c in both if not c.get("state")),
                       "denial_in_the_interpretation": sum(1 for _, c in both if c.get("interpretation") == "negative")}
        for t, c in both:
            item = of_the_card(c)
            if item is not None:
                item = items.setdefault(item["key"], item)
            rows.append({"way": way, "case": t["case"], "item": item, "card": c})
    checked = m.judged(items)
    for way in WAYS:
        said = [verdict(r["item"], m.judges) for r in rows if r["way"] == way and r["item"]]
        counts[way].update({"states_judged": sum(1 for x in said if x), "states_wrong": said.count("no")})
    a, b = counts["today"], counts["with"]
    share = lambda x, k, n: x[k] / x[n] if x[n] else 0.0  # noqa: E731
    p_empty = fisher_p(b["state_emptied"], b["read_by_both"], a["state_emptied"], a["read_by_both"])
    p_alone = fisher_p(b["read_by_one_alone"], b["findings"], a["read_by_one_alone"], a["findings"])
    p_wrong = fisher_p(b["states_wrong"], b["states_judged"], a["states_wrong"], a["states_judged"])
    whole_judged = all(verdict(r["item"], m.judges) for r in rows if r["item"])
    checks = {"judges_count": checked["count"], "every_statement_judged": whole_judged,
              "fewer_emptied": share(b, "state_emptied", "read_by_both") < share(a, "state_emptied", "read_by_both")
              and p_empty < 0.05,
              "not_more_wrong_states": not (share(b, "states_wrong", "states_judged")
                                            > share(a, "states_wrong", "states_judged") and p_wrong < 0.05),
              "not_more_read_by_one_alone": not (share(b, "read_by_one_alone", "findings")
                                                 > share(a, "read_by_one_alone", "findings") and p_alone < 0.05)}
    _written(m, rows)
    return m.finish({**summary, "ways": counts, "emptied_p": round(p_empty, 4), "read_by_one_alone_p": round(p_alone, 4),
                     "wrong_states_p": round(p_wrong, 4), "judges_on_the_controls": checked, "checks": checks,
                     "result": "passed" if all(checks.values()) else "too_few" if a["state_emptied"] < 6
                     else "not_passed"})


def look(m: Measure) -> int:
    """The second look on the texts read as today: the first reading comes from its kept answers, only what is in
    contrast is asked. The two readings of a text have the same findings in the same order."""
    knowledge = m.sr.load_knowledge(m.args.uberon, one_form=False)
    found: dict[str, dict] = {}

    def read(t: dict) -> None:
        # no terms: the codes come after, and are not what is measured here. The first reading is never paid again
        got = {way: read_text([("", t["window"])], "case", chats, public=True, knowledge=knowledge,
                              second_look=way == "with")
               for way, chats in (("today", {r: m.kept_chat(r) for r in m.names}), ("with", m.chats))}
        if any(g.get("status") != "read" for g in got.values()) or got["with"]["second_look"].get("not_answered"):
            raise RuntimeError(str(got["with"].get("second_look") or got["today"].get("status")))
        with m.lock:
            found[t["key"]] = {"case": t["case"], "pairs": list(zip(got["today"]["cards"], got["with"]["cards"])),
                               "counts": got["with"]["second_look"]}

    m.each_text(read)
    counts = {k: sum(int(x["counts"].get(k, 0)) for x in found.values())
              for k in ("findings", "fields", "closed", "found_by_both_now", "left")}
    summary: dict = {"looked_at_again": len(found), "second_look": counts}
    if m.stopped or not found:
        return m.finish({**summary, "to_resume": True})
    items: dict[str, dict] = {}
    rows = []
    stated = lambda card: None if "one_interpreter" in card.get("doubts", ()) else of_the_card(card)  # noqa: E731
    for got in found.values():
        for before, after in got["pairs"]:
            closed = (after.get("second_look") or {}).get("closed") or []
            if not closed or after.get("category") != "manifestation":
                continue
            said = {"today": stated(before), "with": stated(after)}
            row = {"case": got["case"], "closed": closed, "name": after.get("name", ""), "quote": after.get("quote", "")}
            if (said["today"] or {}).get("key") == (said["with"] or {}).get("key"):
                rows.append({**row, "outcome": "same"})
                continue
            rows.append({**row, **{w: items.setdefault(x["key"], x) if x else None for w, x in said.items()}})
    checked = m.judged(items)
    for r in rows:
        if "outcome" not in r:
            r["outcome"] = outcome(r["today"], r["with"], m.judges)
    tally = {k: sum(1 for r in rows if r["outcome"] == k) for k in ("same", "won", "lost", "tie", "not_judged")}
    closed_said = [verdict(r["with"], m.judges) for r in rows if r.get("with")]
    wrong, judged = closed_said.count("no"), sum(1 for x in closed_said if x)
    bound = upper_error_bound(wrong, judged) if judged else 1.0
    p = sign_p(tally["won"], tally["lost"])
    checks = {"judges_count": checked["count"], "every_statement_judged": not tally["not_judged"],
              "more_won_than_lost": tally["won"] > tally["lost"] and p < 0.05, "few_closed_wrong": bound < 0.10}
    _written(m, [r for r in rows if r["outcome"] != "same"])
    return m.finish({**summary, "findings_closed": len(rows), "outcomes": tally, "sign_p": round(p, 4),
                     "closed_judged": judged, "closed_wrong": wrong, "closed_wrong_upper_95": round(bound, 4),
                     "judges_on_the_controls": checked, "checks": checks,
                     "result": "passed" if all(checks.values()) else "too_few" if tally["won"] + tally["lost"] < 6
                     else "not_passed"})


def _written(m: Measure, rows: list[dict]) -> None:
    """Every finding with its statement and its verdict: the cases' words, never committed."""
    with (m.out / f"{m.args.stage}_statements.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def passed(m: Measure, stage: str) -> bool:
    path = m.out / f"{stage}.json"
    return path.exists() and json.loads(path.read_text("utf-8")).get("result") == "passed"


def codes(m: Measure) -> int:
    """``TERM_AND_STATE`` or ``SEARCH_NAMES`` on the findings already read: the readings with ``ONE_FORM`` when it has
    passed, today's otherwise; ``reserve`` over the question of the codes with the state when that has passed."""
    way = "with" if passed(m, "form") else "today"
    manual = m.sr.load_knowledge(None, one_form=way == "with").manual
    state_in = m.args.stage == "reserve" and passed(m, "state")
    flags = {"today": {"together": state_in, "search": False},
             "with": {"together": m.args.stage == "state" or state_in, "search": m.args.stage == "reserve"}}
    found: dict[str, dict] = {}

    def code(t: dict) -> None:
        reading = m.readings.get((t["key"], way))
        if reading is None:
            raise RuntimeError("not read by the measure of the form")
        cards = [c for c in reading["cards"] if "one_interpreter" not in c.get("doubts", ()) and c.get("specific", True)]
        got = {w: normalize_all([dict(c) for c in cards], "case", m.hpo, Thesaurus(), lambda r, p: m.chats[r](p),
                                list(m.names), manual=manual, **flags[w]) for w in WAYS}
        with m.lock:
            found[t["key"]] = {"case": t["case"], "cards": cards, **got}

    m.each_text(code)
    summary: dict = {"readings": way, "coded": len(found)}
    if m.stopped or not found:
        return m.finish({**summary, "to_resume": True})
    items: dict[str, dict] = {}
    rows = []
    for got in found.values():
        for card, a, b in zip(got["cards"], got["today"], got["with"]):
            said = {w: of_the_code(card, x, m.terms) for w, x in (("today", a), ("with", b))}
            if (said["today"] or {}).get("key") == (said["with"] or {}).get("key"):
                rows.append({"case": got["case"], "outcome": "same", "coded": bool(a.get("code"))})
                continue
            said = {w: items.setdefault(x["key"], x) if x else None for w, x in said.items()}
            rows.append({"case": got["case"], "how": {"today": a.get("how"), "with": b.get("how")}, **said})
    checked = m.judged(items)
    for r in rows:
        if "outcome" not in r:
            r["outcome"] = outcome(r["today"], r["with"], m.judges)
    tally = {k: sum(1 for r in rows if r["outcome"] == k) for k in ("same", "won", "lost", "tie", "not_judged")}
    wrong = {w: sum(1 for r in rows if r.get(w) and verdict(r[w], m.judges) == "no") for w in WAYS}
    p = sign_p(tally["won"], tally["lost"])
    checks = {"judges_count": checked["count"], "every_statement_judged": not tally["not_judged"],
              "more_won_than_lost": tally["won"] > tally["lost"] and p < 0.05}
    if m.args.stage == "state":
        checks["wrong_statements_not_more"] = wrong["with"] <= wrong["today"]
    _written(m, [r for r in rows if r["outcome"] != "same"])
    return m.finish({**summary, "findings": len(rows), "outcomes": tally, "sign_p": round(p, 4),
                     "wrong_among_the_changed": wrong, "judges_on_the_controls": checked, "checks": checks,
                     "result": "passed" if all(checks.values()) else "too_few" if tally["won"] + tally["lost"] < 6
                     else "not_passed"})


def outcome(today: dict | None, new: dict | None, judges: dict[str, str]) -> str:
    """One finding, today's statement against the directive's: a right statement is worth more than none, none more
    than a wrong one."""
    worth = []
    for item in (today, new):
        said = verdict(item, judges)
        if item is not None and not said:
            return "not_judged"
        worth.append(0 if item is None else 1 if said == "yes" else -1)
    return "won" if worth[1] > worth[0] else "lost" if worth[1] < worth[0] else "tie"


def estimate(m: Measure) -> int:
    """What the measure should cost: the readings and the questions at their measured cost, the judges at the most
    their questions may cost. Today's questions of the codes were asked by ``form`` and are not asked again; ``state``
    asks one more, ``reserve`` two."""
    n = len(m.texts)
    left = sum(1 for t in m.texts for w in WAYS if (t["key"], w) not in m.readings)
    usd = left * READ_USD if m.args.stage == "form" else n * LOOK_USD if m.args.stage == "second-look" else n * CODES_USD * (1 if m.args.stage == "state" else 2)
    fake = m.controls + m.controls[:n * (12 if m.args.stage == "form" else 5 if m.args.stage == "second-look" else 4)]
    judges = 0.0
    for k in range(0, len(fake), PER_QUESTION):
        prompt = judges_prompt(fake[k:k + PER_QUESTION], m.defs)
        judges += sum(m.router.most(x, prompt, m.router.room(x, prompt, JUDGE_ROOM)) for x in m.judges.values())
    return m.finish({"controls": len(m.controls), "readings_to_do": left if m.args.stage == "form" else 0,
                     "usd_interpreters": round(usd, 2), "usd_judges_at_most": round(judges, 2)}, f"{m.args.stage}_estimate")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=[x for s in JUDGE_RESERVE for x in (f"{s}-estimate", s)])
    ap.add_argument("--hpo", type=Path, required=True)
    ap.add_argument("--cases", type=Path, required=True, help="MedCaseReasoning's cases (jsonl, case_prompt)")
    ap.add_argument("--controls", type=Path, required=True, help="BioCreative VIII Track 3's tsv files")
    ap.add_argument("--uberon", type=Path, help="the atlas of the interpreters' knowledge")
    ap.add_argument("--out", type=Path, required=True, help="also what an earlier run left, resumed")
    ap.add_argument("--texts", type=int, default=TEXTS)
    ap.add_argument("--budget", type=float, default=3.5)
    ap.add_argument("--minutes", type=float, default=200, help="the reading stops after these minutes")
    ap.add_argument("--free", action="store_true")
    args = ap.parse_args(argv)
    args.stage = args.cmd.removesuffix("-estimate")
    args.out.mkdir(parents=True, exist_ok=True)
    import reference_sources as rs
    import sample_reading as sr

    obo = args.hpo.read_text("utf-8", errors="replace").splitlines()
    terms = dp.Terms.from_obo(obo)
    m = Measure(args, terms, HpoIndex(terms), replaced(obo), definitions(obo), rs, sr)
    if args.cmd.endswith("-estimate"):
        return estimate(m)
    if not m.router.key:
        print("OPENROUTER_API_KEY is not set", file=sys.stderr)
        return 1
    return form(m) if args.stage == "form" else look(m) if args.stage == "second-look" else codes(m)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
