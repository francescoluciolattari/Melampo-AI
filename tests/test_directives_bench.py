"""29 December 2026: one directive at a time on texts never seen -- the form of what is denied, the term with its
state, the reserve."""

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

from melampo.reading import prompt as pr
from melampo.reading.agreement import crosscheck_prompt
from melampo.reading.knowledge import Knowledge

ROOT = Path(__file__).resolve().parents[1]
OBO = """[Term]
id: HP:0000118
name: Phenotypic abnormality

[Term]
id: HP:0001945
name: Fever
is_a: HP:0000118

[Term]
id: HP:0001259
name: Coma
is_a: HP:0000118

[Term]
id: HP:0003493
name: Antinuclear antibody positivity
is_a: HP:0000118
"""
SENTENCE = "Antinuclear antibody was negative and she was semicomatose."


@pytest.fixture()
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("directives_bench", ROOT / "scripts" / "directives_bench.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_form_of_what_is_denied_is_off_and_goes_with_its_section_of_the_manual():
    asked = [("", "x")]
    assert pr.FORM not in pr.reading_prompt("case", asked) and pr.FORM in pr.reading_prompt("case", asked, one_form=True)
    assert pr.FORM not in pr.reading_prompt("publication", asked, one_form=True)
    finding = [{"name": "a", "quote": "b"}]
    assert pr.FORM not in crosscheck_prompt("case", finding, []) and pr.FORM in crosscheck_prompt("case", finding, [],
                                                                                                   True)
    today, more = Knowledge.load(None), Knowledge.load(None, one_form=True)
    assert more.manual.startswith(today.manual.rstrip()) and "8. What is denied" in more.manual
    assert "8. What is denied" not in today.manual and today.version() != more.version()


def test_the_passages_are_one_for_each_case_never_seen(bench):
    cases = [{"pmcid": "PMC1", "case_prompt": f"A woman was seen. {SENTENCE} She went home. She came back."},
             {"pmcid": "PMC1", "case_prompt": "Cultures were sterile."},
             {"pmcid": "PMC2", "case_prompt": "She had fever."},
             {"pmcid": "PMC3", "case_prompt": "Serology was negative."}]
    got = bench.texts_of(cases, {"PMC3"})
    assert len(got) == 1 and got[0]["case"] == "PMC1"


def test_a_right_statement_is_worth_more_than_none_and_none_more_than_a_wrong_one(bench):
    judges = {"x": "", "y": ""}
    right = {"verdicts": {"x": "yes", "y": "yes"}}
    wrong = {"verdicts": {"x": "yes", "y": "no"}}
    assert bench.outcome(None, right, judges) == "won" and bench.outcome(wrong, None, judges) == "won"
    assert bench.outcome(right, None, judges) == "lost" and bench.outcome(None, wrong, judges) == "lost"
    assert bench.outcome(right, right, judges) == "tie"
    assert bench.outcome(right, {"verdicts": {"x": "yes"}}, judges) == "not_judged"
    assert bench.sign_p(6, 0) < 0.05 <= bench.sign_p(5, 0)
    assert round(bench.fisher_p(1, 10, 9, 10), 4) == 0.0011      # 1 of 10 against 9 of 10


def _card(**more):
    return {"words": "x", "category": "manifestation", "specific": True, "observed_by": "laboratory", "problem": "no",
            "problem_why": "", "part": "findings", "temporality": "current", "subject": "patient", "quote": SENTENCE,
            **more}


def test_the_three_measures_one_after_the_other(bench, tmp_path, monkeypatch):
    (tmp_path / "cases.jsonl").write_text(json.dumps(
        {"pmcid": "PMC9", "case_prompt": f"A woman was seen. {SENTENCE} She went home."}) + "\n")
    exam = tmp_path / "exam"
    exam.mkdir()
    rows = ["StringID\tText\tTerm\tNegated\tSpans"]
    for i in range(300):
        rows += [f"p{i}\tCASE {i:03d}: fever\tHP:0001945\tNA\t10-15",
                 f"n{i}\tCASE {i:03d}: no fever\tHP:0001945\tX\t10-18"]
    (exam / "train.tsv").write_text("\n".join(rows) + "\n")
    (tmp_path / "hp.obo").write_text(OBO)

    looked, read, told, coded_on = [], [], [], []
    from melampo.reading.reader import DOCUMENT as bench_document

    class Router:
        key = "k"

        def __init__(self, key, budget):
            self.budget, self.cost = budget, 0.0

        def chat(self, model, prompt, reasoning=False, max_tokens=0):
            if model.startswith("judge"):
                got = []
                for n, item in enumerate(prompt.split("\nItem ")[1:], 1):
                    said = item.split("Statement: ")[1].splitlines()[0]
                    true = "no fever" not in item if "Fever" in said else "ntinuclear" not in said
                    got.append({"item": n, "answer": "yes" if ("does not have it" in said) != true else "no"})
                return json.dumps(got), "stop"
            if prompt.startswith("You and another reader read the same document"):
                looked.append(prompt)
                return json.dumps([{"item": 1, "fields": {"state": "absent"}}]), "stop"
            if prompt.startswith(bench.tb.START):
                told.append(prompt)
                n = prompt.count("understood as:")
                wrong = [k for k, x in enumerate(prompt.split("understood as:")[1:], 1) if "finding: semicoma\n      state: absent" in x
                         or "filed under: Wrong term" in x]
                return json.dumps({"statements": [{"item": k, "means": "x", "answer": "different" if k in wrong else "same",
                                                   "differs": ["state"] if k in wrong else [], "why": ""}
                                                  for k in range(1, n + 1)]}), "stop"
            if prompt.startswith("You read"):
                read.append(prompt)
                b = model == "reader-b" and pr.FORM not in prompt       # two forms of one negative result
                return json.dumps([
                    _card(name="antinuclear antibody", what="antinuclear antibody", interpretation="positive",
                          state="present" if b else "absent"),
                    _card(name="semicoma", what="consciousness", interpretation="present", state="present")]), "stop"
            if "write up to three names" in prompt:
                assert "antinuclear" not in prompt.split("Finding: ", 1)[1]     # it has a code: never looked up
                return '[{"item": 1, "names": ["Coma"]}]', "stop"
            if "The document:" in prompt:
                coded_on.append(prompt)
            options = [x.strip() for x in prompt.splitlines() if x.startswith("   ") and "(HP:" in x]
            return json.dumps([{"item": 1, "same": 1 if options else None, "state": "absent"
                                if "Antinuclear" in options[0] else "present"}]), "stop"

        def most(self, *a):
            return 0.01

        def room(self, *a):
            return 100

    readers = {"a": "reader-a", "b": "reader-b"}
    monkeypatch.setitem(sys.modules, "reference_sources", types.SimpleNamespace(
        READERS=readers, JUDGES=(("sonnet", "judge-s"), ("gemma", "judge-g")), Router=Router, free_readers=dict))
    monkeypatch.setattr(bench, "SEEN", tmp_path / "none.txt")
    monkeypatch.setenv("MELAMPO_UNCERTAINTY_FROM", "all")
    out = tmp_path / "out"

    def run(mode):
        assert bench.main([mode, "--hpo", str(tmp_path / "hp.obo"), "--cases", str(tmp_path / "cases.jsonl"),
                           "--controls", str(exam), "--corpora", str(tmp_path / "corpora"), "--out", str(out)]) == 0
        return json.loads((out / f"{mode.replace('-estimate', '_estimate')}.json").read_text())

    assert run("form-estimate")["readings_to_do"] == 2
    got = run("form")
    assert got["ways"]["today"]["state_emptied"] == 1 and got["ways"]["with"]["state_emptied"] == 0
    assert got["judges_on_the_controls"]["count"] and got["judges_on_the_controls"]["wrong"] == 0
    assert got["judges_on_the_controls"]["judged"] == 240 and got["result"] == "too_few"
    state = run("state")
    assert state["readings"] == "today" and state["outcomes"]["won"] == 1 and state["outcomes"]["lost"] == 0
    reserve = run("reserve")
    assert reserve["outcomes"]["won"] == 1 and reserve["outcomes"]["lost"] == 0     # semicoma: Coma
    [changed] = [json.loads(x) for x in (out / "reserve_statements.jsonl").read_text().splitlines()]
    assert changed["how"] == {"today": "none", "with": "found_by_name"} and changed["today"] is None
    # the second look on the text already read: the first reading is not paid again, the state both now give alike and
    # one had read closes, and what it states is judged against nothing stated before
    paid = len(read)
    assert run("second-look-estimate")["usd_interpreters"] == round(bench.LOOK_USD, 2)
    look = run("second-look")
    assert len(looked) == 2 and len(read) == paid
    assert look["second_look"]["closed"] == 1 and look["outcomes"]["won"] == 1 and look["outcomes"]["lost"] == 0
    assert look["closed_judged"] == 1 and look["closed_wrong"] == 0 and look["result"] == "too_few"
    # what was understood told back: the one finding with a state, altered in it, is seen; the first reading is not paid
    # again; a code the interpreters had really got wrong is told apart from the altered ones
    (out / "coding_judged.jsonl").write_text("".join(json.dumps({
        "kind": "discordance", "key": k, "corpus": "ID-68", "document": k, "how": how, "words": "weakness",
        "sentence": f"She has weakness {k}.", "second_name": name, "verdicts": {"s": v, "g": v}}) + "\n"
        for k, name, v, how in (("a", "Wrong term", "gold", "hpo_name"), ("b", "Asthenia", "melampo", "kind_of_in_context"))))
    notes = tmp_path / "corpora" / "ID-68"
    notes.mkdir(parents=True)
    (notes / "ID-68.json").write_text(json.dumps([
        {"id": k, "corpus": f"She has weakness {k}. Her limbs do not move.", "ann": "8\t16\tweakness\tHP:0001324"} for k in "ab"]))
    guess = run("told-back-estimate")
    assert (guess["altered"], guess["intact"], guess["real_errors_of_the_name_alone"], guess["real_errors_of_both_interpreters"],
            guess["real_right_ones"]) == (1, 0, 1, 0, 1)
    back = run("told-back")
    assert len(read) == paid and len(told) == 6                         # the text and the two notes, asked of both
    assert all("Her limbs do not move." in x for x in told if "weakness" in x)      # the whole note, not the sentence
    assert back["altered"] == back["altered_seen"] == 1 and back["false_alarms"] == 0
    assert back["real_errors_of_the_name_alone_seen"] == [1, 1] and back["real_errors_of_both_interpreters_seen"] == [0, 0]
    assert back["real_right_ones_doubted"] == [0, 1]
    assert back["result"] == "too_few"
    # the comparison and the codes on the whole case report: the first reading is not paid again, the report is shown
    assert run("in-document-estimate")["usd_interpreters"] == round(2 * bench.LOOK_USD, 2)
    inside = run("in-document")
    assert len(read) == paid and inside["asked_in_the_document"] == 1 and coded_on and inside["not_read"] == []
    assert all("She went home." in x and bench_document in x for x in coded_on)
    assert inside["outcomes"]["same"] == inside["findings"] and inside["result"] == "too_few"


def test_one_thing_is_altered_and_the_kinds_take_turns(bench):
    card = {"name": "effusion", "what": "effusion", "state": "present", "side": "left", "interpretation": "increased",
            "value": {"number": 12, "unit": "mm"}, "site": "pleura"}
    other = {"name": "fever", "what": "temperature", "site": ""}
    used, seen = {}, {}
    for _ in range(6):
        kind, changed, term = bench.altered(card, "Pleural effusion", other, "Fever", used)
        seen[kind] = ({k for k in card if changed.get(k) != card[k]}, term)
    assert set(seen) == {"state", "thing", "side", "interpretation", "value", "term"}
    assert seen["side"] == ({"side"}, "Pleural effusion") and seen["term"] == (set(), "Fever")
    assert seen["thing"][0] == {"name", "what", "site"} and seen["value"][0] == {"value"}
