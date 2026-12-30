"""The second look (30 December 2026): what the two interpreters read differently is read again by the same two, on the
whole document, and two statements in contrast are looked at together -- in place of a search by two other models."""

import json

import pytest

from melampo.clinical import case_graph as cg
from melampo.clinical.case_graph_builder import add_cards
from melampo.clinical.manifestation_state import assess
from melampo.data.case_review import card_questions
from melampo.data.report_reading import ReportReaders, build_linker
from melampo.memory import disease_profiles as dp
from melampo.models.openrouter import OverBudget
from melampo.reading import read_text, second_look
from melampo.reading.normalize import HpoIndex
from melampo.reasoning.case_discordances import case_discordances

HPO = HpoIndex(dp.Terms.from_obo(["[Term]", "id: HP:0002202", "name: Pleural effusion"]))
TEXT = "Il paziente riferisce dolore. Versamento pleurico destro. Non febbre."
WHOLE = "You and another reader read the same document of one patient, each on your own, and on the findings"
TOGETHER = "You and another reader read the same documents of one patient"


def base(**kw):
    out = {"words": "", "name": "", "category": "manifestation", "specific": True, "what": "", "interpretation":
           "present", "value": None, "threshold": None, "site": "", "side": "", "observed_by": "imaging", "time": "",
           "problem": "yes", "problem_why": "", "part": "findings", "state": "present", "temporality": "current",
           "subject": "patient", "quote": ""}
    return {**out, **kw}


EFFUSION = dict(words="Versamento pleurico destro", name="pleural effusion", what="pleural effusion",
                quote="Versamento pleurico destro.")


def interpreter(cards, again=None, together=None, seen=None):
    """``cards``: the first reading; ``again``: the answer to the second look; ``together``: on the documents."""
    def chat(prompt):
        if seen is not None:
            seen.append(prompt)
        if prompt.startswith(TOGETHER):
            return json.dumps(together or [])
        if prompt.startswith(WHOLE):
            if isinstance(again, Exception):
                raise again
            return json.dumps(again or [])
        if prompt.startswith("You read"):
            return json.dumps(cards if isinstance(cards, list) else cards(prompt))
        return "[]"
    chat.local_only = True
    return chat


def read(a, b, **kw):
    return read_text([("", TEXT)], "case", {"nemotron": a, "muse": b}, **kw)


def test_a_field_closes_when_both_now_read_it_alike_and_one_had_read_it_so():
    seen = []
    got = read(interpreter([base(**EFFUSION, side="right", observed_by="imaging")],
                           [{"item": 1, "fields": {"side": "right", "observed_by": "imaging"}}], seen=seen),
               interpreter([base(**EFFUSION, side="", observed_by="examination")],
                           [{"item": 1, "fields": {"side": "right", "observed_by": "examination"}}]))
    [card] = got["cards"]
    assert card["side"] == "right" and card["doubts"] == ["observed_by"] and card["observed_by"] is None
    assert card["second_look"]["closed"] == ["side"] and card["second_look"]["left"] == ["observed_by"]
    assert card["second_look"]["first"]["side"] == {"nemotron": "right", "muse": ""}       # both first readings kept
    assert got["second_look"] == {"findings": 1, "fields": 2, "closed": 1, "found_by_both_now": 0, "left": 1}
    # the whole document again, which fields differ, and never what either had answered
    [asked] = [p for p in seen if p.startswith(WHOLE)]
    assert asked.endswith(TEXT) and "read differently: side, observed_by" in asked
    items = asked.split("The findings:")[1].split("Answer only JSON")[0]
    assert "right" not in items and "examination" not in items and "muse" not in asked.lower()


@pytest.mark.parametrize("a, b", [
    ("absent", "present"),                  # still read differently
    ("doubt", "present"),                   # the document does not settle it for one of them
    ("uncertain", "uncertain"),             # an answer neither had given: not a settled one
    ("maybe", "maybe"),                     # not a value of the field
])
def test_anything_else_stays_the_doubt_it_was(a, b, monkeypatch):
    monkeypatch.setenv("MELAMPO_UNCERTAINTY_FROM", "all")
    got = read(interpreter([base(**EFFUSION, state="present")], [{"item": 1, "fields": {"state": a}}]),
               interpreter([base(**EFFUSION, state="absent")], [{"item": 1, "fields": {"state": b}}]))
    [card] = got["cards"]
    assert card["state"] is None and card["doubts"] == ["state"] and card["second_look"]["closed"] == []


def test_what_both_had_read_alike_is_never_changed():
    got = read(interpreter([base(**EFFUSION, side="right")], [{"item": 1, "fields": {"side": "right", "state": "absent"}}]),
               interpreter([base(**EFFUSION, side="")], [{"item": 1, "fields": {"side": "right", "state": "absent"}}]))
    assert got["cards"][0]["state"] == "present" and got["cards"][0]["side"] == "right"


def test_nothing_in_contrast_nothing_asked_and_a_problem_is_a_judgement_not_a_contrast():
    seen = []
    card = base(**EFFUSION, side="right")
    got = read(interpreter([card], seen=seen), interpreter([{**card, "problem": "no"}], seen=seen))
    assert got["cards"][0]["doubts"] == ["problem"] and not any(p.startswith(WHOLE) for p in seen)
    assert got["second_look"]["findings"] == 0


def test_a_finding_one_had_written_is_agreed_when_both_now_read_it():
    fever = base(words="Non febbre", name="fever", what="fever", state="absent", quote="Non febbre.",
                 observed_by="examination")
    second = [{"item": 1, "card": fever}]
    got = read(interpreter([fever], second), interpreter([], second))
    [card] = got["cards"]
    assert card["paired_by"] == "second_look" and card["doubts"] == [] and card["state"] == "absent"
    assert card["readers"] == ["nemotron", "muse"] and got["second_look"]["found_by_both_now"] == 1
    # one of the two still does not find it: one interpreter's, as before
    got = read(interpreter([fever], second), interpreter([], [{"item": 1, "card": "not_stated"}]))
    [card] = got["cards"]
    assert "one_interpreter" in card["doubts"] and card["second_look"]["not_stated_for"] == ["muse"]
    assert card["concept"]["how"] == "not_coded:one_interpreter"


def test_a_second_look_that_fails_never_costs_the_first_reading():
    a = interpreter([base(**EFFUSION, side="right")], RuntimeError("length"))
    b = interpreter([base(**EFFUSION, side="")])
    got = read(a, b)
    assert got["status"] == "read" and got["cards"][0]["doubts"] == ["side"]
    assert got["second_look"]["not_answered"] == {"nemotron": "RuntimeError"}
    with pytest.raises(OverBudget):         # the budget of a run stops the run, as for a reading
        read(interpreter([base(**EFFUSION, side="right")], OverBudget("x")), b)


def test_a_publication_is_not_read_again_its_statements_have_their_judges():
    seen = []
    chat = interpreter(lambda p: [], seen=seen)
    got = read_text([("", TEXT)], "publication", {"a": chat, "b": chat}, subject="x")
    assert "second_look" not in got


# -- two statements in contrast ------------------------------------------------------------------------------------

FIRST, SECOND = "TC del 3 marzo. Versamento pleurico destro.", "RX del 20 marzo. Non versamento pleurico."


class _Attachment:
    def __init__(self, index, text):
        self.index, self.text, self.routing, self.pathology, self.lab = index, text, {
            "kinds": ["note"], "interpreters": ["narrative_reader"]}, {}, None


class _Bundle:
    def __init__(self, *texts):
        self.attachments = [_Attachment(i, t) for i, t in enumerate(texts, 1)]

    def imaging_studies(self):
        return []


def _case(answers, first=FIRST, second=SECOND, second_card=None, seen=None):
    def cards(prompt):
        if first in prompt:
            return [base(**EFFUSION, side="")]
        return [second_card or base(words="Non versamento pleurico", name="pleural effusion", what="pleural effusion",
                                    state="absent", quote="Non versamento pleurico.")]

    said = [[{"item": 1, "answer": a, "why": "3 marzo, 20 marzo"}] for a in answers]
    readers = ReportReaders(build_linker()[0], interpreters={
        "nemotron": interpreter(cards, together=said[0], seen=seen), "muse": interpreter(cards, together=said[1])}, hpo=HPO)
    return readers.read_one("c", "", _Bundle(first, second))


def _state(reading):
    graph = cg.CaseGraph(case_id="c")
    for t, text in zip(reading["texts"], (FIRST, SECOND)):
        add_cards(graph, t["report"], text, t["cards"])
    return assess(cg.Manifestation("m", "pleural effusion", cg.Concept("HPO", "HP:0002202")), graph)


def test_two_documents_explained_alike_by_both_do_not_stand_against_each_other():
    seen = []
    got = _case(["other_time", "other_time"], seen=seen)
    [asked] = [p for p in seen if p.startswith(TOGETHER)]
    assert FIRST in asked and SECOND in asked                                     # both documents, whole, together
    assert got["second_look"]["contrasts"] == 1 and got["second_look"]["settled"] == 1
    assert got["to_a_person"] == [] and card_questions(got) == []
    assert _state(got).state == cg.PRESENT                         # it was there on the 3rd, gone on the 20th


@pytest.mark.parametrize("answers, outcome", [(["contradiction", "contradiction"], "contradiction"),
                                              (["other_time", "contradiction"], "in_doubt"),
                                              (["other_time", "other_place"], "in_doubt"),
                                              (["doubt", "doubt"], "in_doubt"), (["", ""], "in_doubt")])
def test_a_contradiction_or_two_explanations_go_to_a_person_and_change_nothing(answers, outcome):
    got = _case(answers)
    assert got["second_look"]["items"][0]["outcome"] == outcome and got["second_look"]["settled"] == 0
    assert [t["cards"][0]["state"] for t in got["texts"]] == ["present", "absent"]
    assert _state(got).state == cg.DOUBTFUL
    kinds = case_discordances({"report_reading": got})["kinds"]
    assert kinds["contradiction"] == 2 and kinds["card"] == 0
    [question] = card_questions(got)                                # one question, with both sentences
    assert question["kind"] == "card:contrast" and "3 marzo" not in question["sentence"]
    assert "Versamento pleurico destro." in question["sentence"] and "Non versamento" in question["sentence"]


def test_one_side_here_and_the_other_there_is_a_contrast_and_both_sides_are_not():
    def docs(*sides):
        return [(f"d{i}", "", [{**base(**EFFUSION, side=s), "doubts": []} for s in group])
                for i, group in enumerate(sides)]

    assert [c["kind"] for c in second_look.contrasts(docs(["right"], ["left"]))] == ["side"]
    assert second_look.contrasts(docs(["right"], ["left", "right"])) == []
    assert second_look.contrasts(docs(["right"], ["both"])) == []
    assert second_look.contrasts(docs(["right"], ["right"])) == []


def test_a_patients_documents_are_looked_at_only_on_this_machine():
    documents = [("d1", FIRST, [{**base(**EFFUSION), "doubts": []}]),
                 ("d2", SECOND, [{**base(**EFFUSION, state="absent"), "doubts": []}])]
    far = {"a": lambda p: "[]", "b": lambda p: "[]"}
    with pytest.raises(ValueError, match="only on this machine"):
        second_look.compare_statements(documents, far)
    assert second_look.compare_statements(documents, far, public=True)["left"] == 1
