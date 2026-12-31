"""The reading told back and set against the document (31 December 2026, the owner's idea): an error both interpreters make
alike has no disagreement to start a second look; here a difference starts one, and corrects nothing by itself."""

import json

import pytest

from melampo.clinical import case_graph as cg
from melampo.clinical.case_graph_builder import add_cards
from melampo.data.case_review import card_questions
from melampo.memory import disease_profiles as dp
from melampo.models.openrouter import OverBudget
from melampo.reading import read_text
from melampo.reading import told_back as tb
from melampo.reading.normalize import HpoIndex

TEXT = "Echocardiogram: severe MI, dilated left atrium. Pleural effusion on the right. No fever."
HPO = HpoIndex(dp.Terms.from_obo(["[Term]", "id: HP:0002202", "name: Pleural effusion", "", "[Term]",
                                  "id: HP:0001658", "name: Myocardial infarction"]))
SENSES = tb.Senses({"MI": ["myocardial infarction", "mitral insufficiency"], "MRI": ["magnetic resonance imaging"]})
LOOK = "You and another reader read the same document"


def base(**kw):
    out = {"words": "", "name": "", "category": "manifestation", "specific": True, "what": "", "interpretation":
           "present", "value": None, "threshold": None, "site": "", "side": "", "observed_by": "imaging", "time": "",
           "problem": "yes", "problem_why": "", "part": "findings", "state": "present", "temporality": "current",
           "subject": "patient", "quote": ""}
    return {**out, **kw}


MI = base(words="severe MI", name="myocardial infarction", what="heart", quote="Echocardiogram: severe MI, dilated left atrium.")
EFFUSION = base(words="Pleural effusion on the right", name="pleural effusion", what="pleural effusion", side="right",
                quote="Pleural effusion on the right.")
FEVER = base(words="No fever", name="fever", what="fever", state="absent", quote="No fever.")


def same(item):
    return {"item": item, "means": "in full", "answer": "same", "differs": [], "why": ""}


def interpreter(cards, told=None, again=None, seen=None):
    def chat(prompt):
        if seen is not None:
            seen.append(prompt)
        if prompt.startswith(tb.START):
            if isinstance(told, Exception):
                raise told
            return json.dumps(told if told is not None else {"statements": []})
        if prompt.startswith(LOOK):
            return json.dumps(again or [])
        return json.dumps(cards) if prompt.startswith("You read") else "[]"
    chat.local_only = True
    return chat


def read(cards, told, again=(None, None), seen=None, **kw):
    told = told if isinstance(told, tuple) else (told, told)
    return read_text([("", TEXT)], "case", {"nemotron": interpreter(cards, told[0], again[0], seen),
                                            "muse": interpreter(cards, told[1], again[1])},
                     hpo=HPO, told_back=True, **kw)


@pytest.fixture(autouse=True)
def few_senses(monkeypatch):
    monkeypatch.setattr(tb.Senses, "_load", staticmethod(lambda: SENSES.known))


def test_it_is_off_until_measured_and_for_a_case_only():
    seen = []
    chat = interpreter([EFFUSION], seen=seen)
    assert tb.ON is False
    assert "told_back" not in read_text([("", TEXT)], "case", {"a": chat, "b": chat}, hpo=HPO)
    assert "told_back" not in read_text([("", TEXT)], "publication", {"a": chat, "b": chat}, told_back=True, subject="x")
    assert not any(p.startswith(tb.START) for p in seen)


def test_what_was_understood_is_set_out_by_the_program_as_a_form():
    card = {**EFFUSION, "value": {"number": 12.0, "unit": "mm"}, "threshold": {"comparator": ">", "number": 10.0, "unit": "mm"}}
    assert tb.told(card, "Fluid in the pleura").splitlines() == [
        "finding: pleural effusion", "state: present", "when: current", "whose: patient", "result: present", "value: 12 mm",
        "threshold: > 10 mm", "side: right", "observed by: imaging", "filed under: Fluid in the pleura"]
    # an emptied state is said; an error of the card is shown as it is, never mended
    assert "state: in doubt" in tb.told({**FEVER, "state": None})
    assert tb.told({**FEVER, "name": "absent bands"}).startswith("finding: absent bands\nstate: absent")


def test_nothing_is_lost_or_changed_whatever_the_card_holds():
    """31 December 2026, the owner's doubt: can a program write every case well? Every combination of the fields with a
    list, filled or empty, is written and read back: the same card comes out, so no two cards give the same form."""
    import itertools

    from melampo.reading import card as c

    seen = 0
    for state, when, whose, result, side, by in itertools.product(
            (None, *c.STATES), ("", *c.TEMPORALITIES), ("", *c.SUBJECTS), ("", *c.INTERPRETATIONS), ("", *c.SIDES),
            ("", *c.OBSERVED_BY)):
        card = {"name": "x: y; z", "state": state, "temporality": when, "subject": whose, "interpretation": result,
                "side": side, "observed_by": by}
        back = dict(line.split(": ", 1) for line in tb.told(card).splitlines())
        got = {field: back.pop(line, "") for line, field in tb.LINES}
        assert not back
        assert got["state"] == (state or "in doubt") and got["name"] == card["name"]
        assert all(got[f].replace(" ", "_") == card[f] for f in ("temporality", "subject", "interpretation", "side", "observed_by"))
        seen += 1
    assert seen == 4 * 4 * 3 * 8 * 4 * 9


def test_the_question_asks_the_meaning_before_the_comparison_and_never_the_copy():
    seen = []
    read([MI, EFFUSION], {"statements": [same(1), same(2)]}, seen=seen)
    [asked] = [p for p in seen if p.startswith(tb.START)]
    assert asked.endswith(TEXT)
    assert "- MI: 1) myocardial infarction; 2) mitral insufficiency; or another" in asked
    assert asked.index("choose the meaning") < asked.index("first write in means") < asked.index("Only then compare")
    assert "never the sentence copied, never an abbreviation" in asked
    assert "nemotron" not in asked.lower() and "muse" not in asked.lower()


def test_an_error_both_had_made_alike_becomes_a_doubt_and_no_correction():
    wrong = {"abbreviations": [{"form": "MI", "number": 2, "meaning": "mitral insufficiency", "proof": "dilated left atrium"}],
             "statements": [{**same(1), "answer": "different", "differs": ["finding", "filed under"], "why": "dilated left atrium"},
                            same(2)]}
    got = read([MI, EFFUSION], (wrong, {**wrong, "statements": [same(1), same(2)]}))      # one of the two is enough
    mi, effusion = got["cards"]
    assert mi["name"] == "myocardial infarction" and mi["state"] == "present"             # nothing is corrected
    assert mi["doubts"] == ["told_back"] and mi["told_back"]["others"] == ["thing", "term"]
    assert effusion["doubts"] == [] and "told_back" not in effusion
    assert got["told_back"]["objections"] == got["told_back"]["left"] == 1
    assert got["told_back"]["abbreviations"]["MI"] == {
        "meanings": {"nemotron": "mitral insufficiency", "muse": "mitral insufficiency"}, "in_two_ways": False, "proved": True}
    graph = cg.CaseGraph("c")
    findings, _ = add_cards(graph, "d", TEXT, got["cards"])
    assert [f.certainty for f in findings] == ["uncertain", "certain"]
    [question] = card_questions({"texts": [{"report": "d", "cards": got["cards"]}]})
    assert question["options"][0]["code"] == "yes" and question["doubt"] == "told_back"


def test_a_field_is_read_again_and_closes_only_on_what_was_there():
    side = {"statements": [{**same(1), "answer": "different", "differs": ["side"], "why": ""}]}
    again = lambda s: [{"item": 1, "fields": {"side": s, "state": "absent"}}]  # noqa: E731
    seen = []
    got = read([EFFUSION], (side, {"statements": [same(1)]}), (again("right"), again("right")), seen=seen)
    [card] = got["cards"]
    assert card["side"] == "right" and card["doubts"] == [] and card["state"] == "present"
    assert card["told_back"]["closed"] == ["side"] and got["told_back"]["confirmed"] == 1
    [look] = [p for p in seen if p.startswith(LOOK)]
    assert "read differently: side" in look and '"side": "right"' not in look
    for new in (("left", "left"), ("right", "left"), ("doubt", "right")):     # another answer is a doubt, never a value
        [card] = read([EFFUSION], side, tuple(again(s) for s in new))["cards"]
        assert card["side"] is None and card["doubts"] == ["side"] and card["told_back"]["left"] == ["side"]


def test_an_abbreviation_read_in_two_ways_or_not_settled_is_a_doubt():
    def said(n, meaning=""):
        return {"abbreviations": [{"form": "MI", "number": n, "meaning": meaning, "proof": ""}], "statements": [same(1)]}

    assert read([MI], (said(1), said(2)))["cards"][0]["told_back"]["others"] == ["abbreviation:MI"]
    assert read([MI], (said(1), said(0, "doubt")))["cards"][0]["doubts"] == ["told_back"]
    assert read([MI], (said(1), said(0, "Myocardial infarction")))["cards"][0]["doubts"] == []
    assert read([MI], (said(1), said(0, "heart attack")))["cards"][0]["doubts"] == []     # other words: not compared
    assert not tb.in_two_ways([{"number": 0, "meaning": "scan"}, {"number": 0, "meaning": "tomography"}], [])


def test_two_wordings_of_one_meaning_are_no_two_meanings():
    assert tb.says_no_other("magnetic resonance imaging", "Magnetic resonance image")
    assert tb.says_no_other("left anterior descending", "left anterior descending artery")
    assert tb.says_no_other("right atrium", "right atrial") and tb.says_no_other("Antinuclear antibodies", "antinuclear antibody")
    for a, b in (("intramuscular", "intramedullary"), ("myocardial infarction", "mitral insufficiency"),
                 ("atrial fibrillation", "atrial flutter"), ("hypertension", "hypotension"), ("hyperthyroidism", "hypothyroidism")):
        assert not tb.says_no_other(a, b)


def test_a_finding_both_had_missed_enters_only_when_both_read_it():
    missing = {"statements": [same(1)], "missing": [{"quote": "No fever.", "name": "fever"},
                                                    {"quote": "She has a rash.", "name": "rash"}]}     # not in the document
    both = [{"item": 1, "card": FEVER}]
    got = read([EFFUSION], (missing, {"statements": [same(1)]}), (both, both))
    assert [c["name"] for c in got["cards"]] == ["pleural effusion", "fever"]
    assert got["cards"][1]["paired_by"] == "told_back" and got["cards"][1]["concept"]["how"] == "none"
    assert got["told_back"]["added"] == 1 and got["told_back"]["missing"] == []
    got = read([EFFUSION], missing, (both, [{"item": 1, "card": "not_stated"}]))
    assert len(got["cards"]) == 1 and got["told_back"]["missing"] == [
        {"quote": "No fever.", "name": "fever", "by": ["nemotron", "muse"]}]


@pytest.mark.parametrize("told", [RuntimeError("length"), {"items": []}, []])
def test_a_check_that_fails_never_costs_the_reading(told):
    got = read([EFFUSION], told)
    assert got["status"] == "read" and got["cards"][0]["doubts"] == [] and got["told_back"]["not_answered"]


def test_the_budget_stops_the_run():
    with pytest.raises(OverBudget):
        read([EFFUSION], OverBudget("x"))


def test_the_abbreviations_of_a_text():
    of = tb.Senses({"MI": ["a", "b"], "BP": ["blood pressure"], "Dx": ["diagnosis"], "ALL": ["leukemia"]}).of
    assert of("severe MI, BP 120/80, Dx unclear, all well, XRT given; he is fine") == {
        "MI": ["a", "b"], "BP": ["blood pressure"], "XRT": []}
    assert "MI" in of("severe M.I. was seen")


def test_the_inventory_has_the_meanings_and_its_source(monkeypatch):
    monkeypatch.undo()
    known = tb.Senses().known
    assert {"myocardial infarction", "mitral insufficiency"} <= set(known["MI"])
    assert "gallbladder" in known["GB"] and "white blood cells" in known["GB"]           # English, and Italian's
    assert len(known) > 15000
