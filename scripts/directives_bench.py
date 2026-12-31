"""One directive at a time, measured on texts never seen (29 December 2026).

    python3 scripts/directives_bench.py form-estimate|form --hpo hp.obo --cases cases.jsonl --controls exam/ \\
        --uberon uberon.obo --out out/ --budget 3.5
    python3 scripts/directives_bench.py state-estimate|state ...      # on the readings of ``form``
    python3 scripts/directives_bench.py reserve-estimate|reserve ...  # on the readings of ``form``
    python3 scripts/directives_bench.py second-look-estimate|second-look ...  # on the texts ``form`` has read
    python3 scripts/directives_bench.py told-back-estimate|told-back ...      # on the readings of ``form``
    python3 scripts/directives_bench.py in-document-estimate|in-document ...  # on the texts ``form`` has read

The directives are off until each passes its own measure; one (the second look) is in use, its measure still to be made:

* ``form`` (``reading/prompt.ONE_FORM``, with the manual's section 8): the result of a test written in one form. Each
  text is read twice by the one procedure, as today and with the directive;
* ``state`` (``reading/normalize.TERM_AND_STATE``): the HPO term and whether the patient has what it names, decided
  together, the manual before the question;
* ``reserve`` (``reading/normalize.SEARCH_NAMES``): a finding left without a code looked up under other names;
* ``second-look`` (``reading/second_look.py``, in use since 30 December 2026 by the owner's decision): what the two
  read differently, read again by both on the whole text. Only the second look is asked: the first readings are those
  ``form`` made as today, already paid;
* ``told-back`` (``reading/told_back.py``, off, 31 December 2026): what was understood, set out as a form, is set by both
  against the text. The findings are those ``form`` read as today: about one in three is altered on purpose (its state,
  side, number, result, the thing, the term), and in a text with enough of them one is left out; the interpreters are not
  told how many. With them, when ``coding_judged.jsonl`` is there (coding-bench, 25 December 2026), the codes both
  judges had found wrong, each asked on its whole note, and the right ones of as many other notes. Counted apart: those the
  program had given by the name alone, without the context (5 of 7), and those both interpreters had chosen (2);
* ``in-document`` (``reading/reader.IN_DOCUMENT``, off, 31 December 2026): the comparison of the two readings and the
  choice of the code asked on the whole document -- the whole case report, the passage read being part of it -- and the
  codes given by a name asked with the others. The first readings are those ``form`` made as today, already paid.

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
  not judged (side and value have the text's own check, ``reading/checks.py``);
* ``told-back``: of the statements altered, those one interpreter at least does not find the same: 95% lower bound over
  80%; of those left as they were, the false alarms (an objection to a statement Gemma finds right: when she finds it
  wrong, the check has found a true error): 95% upper bound under 20% -- a false alarm is no error: the
  finding is read again, at worst it is in doubt. An altered statement is an error the interpreters
  do not hold themselves: a pass says the check sees errors, not that it sees THEIRS. For that there are the few real
  ones, told apart and too few for a criterion;
* ``in-document``: as ``state``: more findings won than lost, exact sign test p < 0.05, and not more wrong statements than
  today. The judges see the case report too.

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
from melampo.reading import told_back as tb  # noqa: E402
from melampo.reading.agreement import same_sentence  # noqa: E402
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
JUDGE_RESERVE = {"form": 0.1, "state": 0.4, "reserve": 0.4, "second-look": 0.15, "told-back": 0.15,
                 "in-document": 0.4}
JUDGE_ROOM = 4000
PER_QUESTION = 20
CONTROLS = {"present, said present": 60, "absent, said absent": 60, "absent, said present": 60,
            "present, said absent": 60}
STATES = {"present": "the patient has it", "absent": "the patient does not have it",
          "uncertain": "it is uncertain whether the patient has it"}
WAYS = ("today", "with")
ON_THE_TEXTS = ("second-look", "told-back", "in-document")      # the measures on the texts ``form`` has read
OPPOSITE = {"increased": "decreased", "decreased": "increased", "normal": "abnormal", "abnormal": "normal",
            "positive": "negative", "negative": "positive", "left": "right", "right": "left",
            "present": "absent", "absent": "present"}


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
        lines += [f"Item {n}", *([f"The document it is in: {item['document']}"] if item.get("document") else []),
                  f"Sentence: {item['sentence']}", f"Words: {item['words']}",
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
        self.reports = [(str(c.get("pmcid") or c.get("case_id") or ""), " ".join(str(c.get("case_prompt") or "").split()))
                        for c in cases]
        self.controls = controls_of(args.controls, terms, instead)
        self.names = rs.free_readers(rs.READERS) if args.free else dict(rs.READERS)
        both = dict(rs.JUDGES)
        self.judges = {k: v for k, v in both.items() if "gemma" in k} if args.stage in ("form", "second-look", "told-back") else both
        self.router = rs.Router(os.environ.get("OPENROUTER_API_KEY", ""), args.budget)
        self.out, self.lock, self.start = args.out, threading.Lock(), time.monotonic()
        self.stopped, self.not_read = "", []
        self.kept = {r["key"]: r["answer"] for r in self.lines("questions.jsonl")}
        # a reading made with another wording of the directive is not this directive's
        self.directive = digest(FORM, manual_text(denied=True))[:12]
        self.readings = {(r["key"], r["way"]): r for r in self.lines("readings.jsonl")
                         if r["way"] == "today" or r.get("directive") == self.directive}
        if args.stage in ON_THE_TEXTS:     # the texts themselves, among those already read as today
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
                room = 60000 if prompt.startswith(("You read", "You and another reader", tb.START)) else self.sr.QUESTION_ROOM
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


def altered(card: dict, term: str, other: dict, other_term: str, used: dict[str, int]) -> tuple[str, dict, str]:
    """The finding with one thing changed, of the kind least used so far among those it allows: (kind, card, term)."""
    kinds = {"state": True, "thing": bool(other), "side": card.get("side") in OPPOSITE,
             "interpretation": card.get("interpretation") in OPPOSITE, "value": isinstance(card.get("value"), dict),
             "term": bool(term and other_term and other_term != term)}
    kind = min((k for k, ok in kinds.items() if ok), key=lambda k: used.get(k, 0))
    used[kind] = used.get(kind, 0) + 1
    if kind == "term":
        return kind, card, other_term
    if kind == "thing":                     # another text's finding, on this sentence
        return kind, {**card, **{k: other.get(k) for k in ("name", "what", "site")}}, ""
    if kind == "value":
        n = card["value"]["number"]
        return kind, {**card, "value": {**card["value"], "number": round(n * 1.5, 2) if n else 5.0}}, term
    return kind, {**card, kind: OPPOSITE[card[kind]]}, term


def told_items(m: Measure) -> list[dict]:
    """What is asked of each text: its statements, altered or not, and the finding left out."""
    names, out, used = m.terms.names, [], {}
    pools = {}
    for t in m.texts:
        cards = [c for c in m.readings[(t["key"], "today")]["cards"] if c.get("category") == "manifestation"
                 and "one_interpreter" not in c.get("doubts", ()) and c.get("state") in ("present", "absent")]
        pools[t["key"]] = sorted(cards, key=lambda c: digest("told back", t["key"], json.dumps(c, sort_keys=True)))
    term = lambda c: names.get((c.get("concept") or {}).get("code") or "", "")  # noqa: E731
    for i, t in enumerate(m.texts):
        cards = pools[t["key"]]
        others = [c for j in range(1, len(m.texts)) for c in pools[m.texts[(i + j) % len(m.texts)]["key"]]]
        gone = cards[-1] if len(cards) >= 4 else None
        items = []
        for k, card in enumerate(c for c in cards if c is not gone):
            row = {"card": card, "term": term(card), "altered": ""}
            if k % 3 == 0:
                other = next((c for c in others[k:] if c.get("name") != card.get("name")), {})
                coded = next((term(c) for c in others[k:] if term(c) and term(c) != term(card)), "")
                kind, changed, filed = altered(card, term(card), other, coded, used)
                row.update({"card": changed, "term": filed, "altered": kind})
            items.append(row)
        if items:
            out.append({"key": t["key"], "case": t["case"], "window": t["window"], "items": items, "gone": gone})
    return out


def real_errors(m: Measure) -> list[dict]:
    """The notes of coding-bench with a code both judges found wrong, and as many others with one they found right where
    the curators had coded otherwise (hard right answers); each note asked whole, on its own (31 December 2026: before,
    ten sentences of different notes were asked together, without the context that settles them). None without the notes.
    ``by``: who gave the code, the name alone (the program) or both interpreters."""
    from coding_bench import documents

    notes = {(d["corpus"], d["id"]): d["text"] for d in documents(m.args.corpora)} if m.args.corpora else {}
    rows = [r for r in m.lines("coding_judged.jsonl") if r.get("kind") == "discordance"
            and len(r.get("verdicts", {})) == 2 and len(set(r["verdicts"].values())) == 1]
    rows = sorted((r for r in rows if set(r["verdicts"].values()) <= {"gold", "melampo"}), key=lambda r: digest("real", r["key"]))
    of: dict[tuple, list[dict]] = {}
    for r in rows:
        if notes.get((r["corpus"], r["document"])):
            of.setdefault((r["corpus"], r["document"]), []).append(r)
    bad = [k for k, part in of.items() if any("gold" in r["verdicts"].values() for r in part)]
    good = sorted((k for k in of if k not in bad), key=lambda k: len(notes[k]) > 8000)[:len(bad)]     # no whole chapter
    return [{"key": f"real-{'-'.join(k)}", "case": "coding-bench", "gone": None, "window": notes[k], "items": [
        {"card": {"name": r["words"], "quote": r["sentence"]}, "term": r["second_name"], "altered": "",
         "by": "name" if r.get("how") == "hpo_name" else "interpreters",
         "real": "wrong" if "gold" in r["verdicts"].values() else "right"} for r in of[k]]} for k in bad + good]


def told(m: Measure) -> int:
    """The check on the statements, altered or not, and on the real errors. Nothing read again: only the objections."""
    knowledge = m.sr.load_knowledge(m.args.uberon, one_form=False)
    senses = tb.Senses()
    found: dict[str, dict] = {}
    m.texts = told_items(m) + real_errors(m)

    def check(t: dict) -> None:
        real = t["key"].startswith("real-")
        cards, terms = [x["card"] for x in t["items"]], [x["term"] for x in t["items"]]
        said = [f"finding: {x['card']['name']}\nfiled under: {x['term']}" for x in t["items"]] if real else None
        got = tb.ask(cards, terms, [("", t["window"])], m.chats, knowledge.block(t["window"], list(m.chats)), senses, said)
        if got.get("not_answered"):
            raise RuntimeError(str(got["not_answered"]))
        with m.lock:
            found[t["key"]] = {**t, "got": got}

    m.each_text(check)
    summary: dict = {"checked": len(found)}
    if m.stopped or not found:
        return m.finish({**summary, "to_resume": True})
    items: dict[str, dict] = {}
    rows, gone, real = [], [], {k: [0, 0] for k in ("wrong_by_name", "wrong_by_interpreters", "right")}
    for t in found.values():
        for n, x in enumerate(t["items"]):
            objection = t["got"]["objections"].get(n)
            row = {"case": t["case"], "altered": x["altered"], "objection": objection, "quote": x["card"].get("quote", ""),
                   "told": "; ".join(
                       r for r in tb.told(x["card"], x["term"]).splitlines() if not r.startswith("state: ")), "item": None}
            if "real" in x:
                row["real"] = x["real"]
                kind = "right" if x["real"] == "right" else f"wrong_by_{x['by']}"
                row["by"] = x["by"]
                real[kind][0] += bool(objection)
                real[kind][1] += 1
            elif objection and not x["altered"]:
                item = _statement(x["card"], row["told"], "", x["card"]["state"])
                row["item"] = items.setdefault(item["key"], item)
            rows.append(row)
        if t["gone"] is not None:
            gone.append(any(same_sentence(x["quote"], t["gone"].get("quote", "")) for x in t["got"]["missing"]))
    checked = m.judged(items)
    changed = [r for r in rows if r["altered"]]
    intact = [r for r in rows if not r["altered"] and "real" not in r]
    unseen = sum(1 for r in changed if not r["objection"])
    said = [verdict(r["item"], m.judges) for r in intact if r["item"]]
    false_alarms = said.count("yes")
    low = 1 - upper_error_bound(unseen, len(changed)) if changed else 0.0
    high = upper_error_bound(false_alarms, len(intact)) if intact else 1.0
    kinds = {k: [sum(1 for r in changed if r["altered"] == k and r["objection"]), sum(1 for r in changed if r["altered"] == k)]
             for k in sorted({r["altered"] for r in changed})}
    checks = {"judges_count": checked["count"], "every_objection_judged": all(said),
              "sees_the_altered": low > 0.80, "few_false_alarms": high < 0.20}
    enough = changed and intact and 1 - upper_error_bound(0, len(changed)) > 0.80 and upper_error_bound(0, len(intact)) < 0.20
    _written(m, rows)
    return m.finish({**summary, "altered": len(changed), "altered_seen": len(changed) - unseen,
                     "altered_seen_lower_95": round(low, 4), "seen_by_kind": kinds, "intact": len(intact),
                     "false_alarms": false_alarms, "false_alarms_upper_95": round(high, 4),
                     "true_errors_found_among_the_intact": said.count("no"), "left_out": len(gone), "left_out_found": sum(gone),
                     "real_errors_of_the_name_alone_seen": real["wrong_by_name"],
                     "real_errors_of_both_interpreters_seen": real["wrong_by_interpreters"], "real_right_ones_doubted": real["right"],
                     "abbreviations": sum(len(t["got"]["abbreviations"]) for t in found.values()),
                     "abbreviations_in_two_ways": sum(a["in_two_ways"] for t in found.values()
                                                      for a in t["got"]["abbreviations"].values()),
                     "judges_on_the_controls": checked, "checks": checks,
                     "result": "passed" if all(checks.values()) else "not_passed" if enough else "too_few"})


def report_of(m: Measure, t: dict) -> str:
    """The whole case report a passage was taken from."""
    return next((text for name, text in m.reports if name == t["case"] and " ".join(t["window"].split())[:200] in text), "")


def paired(today: list[dict], new: list[dict]) -> list[tuple[dict | None, dict | None]]:
    """The findings of two agreements on the same first readings: the same sentence and name, or alone in either."""
    left, out = list(new), []
    for a in today:
        b = next((b for b in left if same_sentence(a.get("quote", ""), b.get("quote", ""))
                  and (a.get("name"), a.get("state")) == (b.get("name"), b.get("state"))), None) \
            or next((b for b in left if same_sentence(a.get("quote", ""), b.get("quote", "")) and a.get("name") == b.get("name")), None)
        if b is not None:
            left = [x for x in left if x is not b]
        out.append((a, b))
    return out + [(None, b) for b in left]


def in_document(m: Measure) -> int:
    """``reader.IN_DOCUMENT``: the comparison and the codes asked on the whole case report; the first reading comes from
    its kept answers."""
    knowledge = m.sr.load_knowledge(m.args.uberon, one_form=False)
    found: dict[str, dict] = {}

    def chat_of(reader: str):
        kept, asks = m.kept_chat(reader), m.chats[reader]
        return lambda prompt: (kept if prompt.startswith("You read") else asks)(prompt)

    chats = {r: chat_of(r) for r in m.names}

    def read(t: dict) -> None:
        report = report_of(m, t)
        if not report:
            raise RuntimeError("its case report is not among the cases")
        got = read_text([("", t["window"])], "case", chats, hpo=m.hpo, public=True, knowledge=knowledge, one_form=False,
                        second_look=False, told_back=False, in_document=True, document=[("", report)])
        if got.get("status") != "read":
            raise RuntimeError(str(got.get("status")))
        with m.lock:
            found[t["key"]] = {"case": t["case"], "report": report,
                               "pairs": paired(m.readings[(t["key"], "today")]["cards"], got["cards"])}

    m.each_text(read)
    summary: dict = {"asked_in_the_document": len(found)}
    if m.stopped or not found:
        return m.finish({**summary, "to_resume": True})
    items: dict[str, dict] = {}
    rows = []

    def stated(card: dict | None, coded: bool) -> dict | None:
        if card is None or "one_interpreter" in card.get("doubts", ()):
            return None
        return of_the_code(card, card.get("concept") or {}, m.terms) if coded else of_the_card(card)

    for got in found.values():
        for pair in got["pairs"]:
            if all(c is None or c.get("category") != "manifestation" for c in pair):
                continue
            # by their terms when either has one, by their words otherwise
            coded = any(stated(c, True) is not None for c in pair)
            said = dict(zip(WAYS, (stated(c, coded) for c in pair)))
            how = dict(zip(WAYS, (((c or {}).get("concept") or {}).get("how", "") for c in pair)))
            row = {"case": got["case"], "how": how, "name": (pair[0] or pair[1])["name"]}
            if (said["today"] or {}).get("key") == (said["with"] or {}).get("key"):
                rows.append({**row, "outcome": "same"})
                continue
            for x in said.values():
                if x:
                    x["document"] = got["report"][:6000]
            rows.append({**row, **{w: items.setdefault(x["key"], x) if x else None for w, x in said.items()}})
    checked = m.judged(items)
    for r in rows:
        if "outcome" not in r:
            r["outcome"] = outcome(r["today"], r["with"], m.judges)
    return compared(m, rows, checked, {**summary, "codes_by_name_changed": sum(
        r["how"]["today"] in ("hpo_name", "thesaurus") and r["how"]["with"] == "kind_of_in_context" for r in rows)}, True)


def compared(m: Measure, rows: list[dict], checked: dict, summary: dict, not_more_wrong: bool) -> int:
    """Today's statements against the directive's, finding by finding: won, lost, and the criterion."""
    tally = {k: sum(1 for r in rows if r["outcome"] == k) for k in ("same", "won", "lost", "tie", "not_judged")}
    wrong = {w: sum(1 for r in rows if r.get(w) and verdict(r[w], m.judges) == "no") for w in WAYS}
    p = sign_p(tally["won"], tally["lost"])
    checks = {"judges_count": checked["count"], "every_statement_judged": not tally["not_judged"],
              "more_won_than_lost": tally["won"] > tally["lost"] and p < 0.05}
    if not_more_wrong:
        checks["wrong_statements_not_more"] = wrong["with"] <= wrong["today"]
    _written(m, [r for r in rows if r["outcome"] != "same"])
    return m.finish({**summary, "findings": len(rows), "outcomes": tally, "sign_p": round(p, 4),
                     "wrong_among_the_changed": wrong, "judges_on_the_controls": checked, "checks": checks,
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
    return compared(m, rows, checked, summary, m.args.stage == "state")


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
    more = {}
    if m.args.stage == "told-back":     # one question to each of the two for a text: as the second look, not measured yet
        real = real_errors(m)
        m.texts = told_items(m)
        items = [x for t in m.texts for x in t["items"]]
        more = {"altered": sum(bool(x["altered"]) for x in items), "intact": sum(not x["altered"] for x in items),
                "left_out": sum(t["gone"] is not None for t in m.texts),
                "real_errors_of_the_name_alone": sum(x["real"] == "wrong" and x["by"] == "name" for t in real for x in t["items"]),
                "real_errors_of_both_interpreters": sum(
                    x["real"] == "wrong" and x["by"] == "interpreters" for t in real for x in t["items"]),
                "real_notes": len(real),
                "real_right_ones": sum(x["real"] == "right" for t in real for x in t["items"])}
        m.texts = m.texts + real
    n = len(m.texts)
    left = sum(1 for t in m.texts for w in WAYS if (t["key"], w) not in m.readings)
    usd = left * READ_USD if m.args.stage == "form" else n * LOOK_USD * (2 if m.args.stage == "in-document" else 1) if m.args.stage in ON_THE_TEXTS \
        else n * CODES_USD * (1 if m.args.stage == "state" else 2)
    fake = m.controls + m.controls[:n * (12 if m.args.stage == "form" else 5 if m.args.stage == "second-look" else 4)]
    judges = 0.0
    for k in range(0, len(fake), PER_QUESTION):
        prompt = judges_prompt(fake[k:k + PER_QUESTION], m.defs)
        judges += sum(m.router.most(x, prompt, m.router.room(x, prompt, JUDGE_ROOM)) for x in m.judges.values())
    return m.finish({"controls": len(m.controls), **more, "readings_to_do": left if m.args.stage == "form" else 0,
                     "usd_interpreters": round(usd, 2), "usd_judges_at_most": round(judges, 2)}, f"{m.args.stage}_estimate")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=[x for s in JUDGE_RESERVE for x in (f"{s}-estimate", s)])
    ap.add_argument("--hpo", type=Path, required=True)
    ap.add_argument("--cases", type=Path, required=True, help="MedCaseReasoning's cases (jsonl, case_prompt)")
    ap.add_argument("--controls", type=Path, required=True, help="BioCreative VIII Track 3's tsv files")
    ap.add_argument("--corpora", type=Path, help="coding-bench's notes (told-back: its real errors, asked on the whole note)")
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
    return form(m) if args.stage == "form" else look(m) if args.stage == "second-look" \
        else told(m) if args.stage == "told-back" else in_document(m) if args.stage == "in-document" else codes(m)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
