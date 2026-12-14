"""The one procedure of reading (25 November 2026): the same card, comparison and coding for every text."""

import json

import pytest

from melampo.memory import disease_profiles as dp
from melampo.reading import Thesaurus, read_text
from melampo.reading import agreement as ag
from melampo.reading import card as c
from melampo.reading.normalize import HpoIndex
from melampo.reading.prompt import reading_prompt

OBO = """[Term]
id: HP:0001945
name: Fever
synonym: "Pyrexia" EXACT []

[Term]
id: HP:0011227
name: Elevated circulating C-reactive protein concentration
synonym: "Elevated C-reactive protein" EXACT []

[Term]
id: HP:0002027
name: Abdominal pain
"""
HPO = HpoIndex(dp.Terms.from_obo(OBO.splitlines()))
REPORT = "Paziente con dolore in fossa iliaca destra. PCR 52 mg/L, elevata. Non febbre."


def card(**kw):
    base = {"words": "", "name": "", "category": "manifestation", "specific": True, "what": "",
            "interpretation": "present", "value": None, "threshold": None, "site": "", "side": "",
            "observed_by": "laboratory", "time": "", "problem": "yes", "problem_why": "a sign to explain", "part": "findings", "state": "present",
            "temporality": "current", "subject": "patient", "quote": ""}
    return {**base, **kw}


def local(answers):
    """A local interpreter: the reading, then the answer to each question by its first words."""
    def chat(prompt):
        if prompt.startswith("You read"):
            return json.dumps(answers["reading"])
        for start, answer in answers.get("questions", {}).items():
            if start in prompt:
                return answer
        return "[]"
    chat.local_only = True
    return chat


CRP_A = card(words="PCR 52 mg/L, elevata", name="elevated CRP", what="CRP", interpretation="increased",
             value={"number": 52, "unit": "mg/L"}, quote="PCR 52 mg/L, elevata.")
CRP_B = card(words="PCR 52 mg/L", name="elevated C-reactive protein", what="C-reactive protein",
             interpretation="increased", value={"number": 52, "unit": "mg/L"}, quote="PCR 52 mg/L, elevata.")
FEVER = card(words="Non febbre", name="fever", what="body temperature", observed_by="examination", state="absent",
             quote="Non febbre.")


def test_one_card_one_directive_for_every_context():
    assert c.problems(c.EXAMPLE["case"], "case") == [] and c.problems(c.EXAMPLE["publication"], "publication") == []
    assert "field_of_the_publication:measures" in c.problems({**c.EXAMPLE["case"], "measures": {"a": 1}}, "case")
    case, pub = reading_prompt("case", [("", "x")]), reading_prompt("publication", [("", "x")], "appendicitis")
    shared = case.split("- quote:")[0].split("one object:\n", 1)[1].split("- state:")[0]
    assert shared in pub                                  # the same description, word for word
    assert "give no code" in case and "hpo_term" not in case


def test_other_words_for_one_finding_are_paired_when_each_interpreter_says_it_of_the_other():
    """Each interpreter is shown, once, what only the other named (name and sentence) and its own unpaired cards
    in those sentences; "the same" pairs only when both say it of each other."""
    readings = {"nemotron": [c.read(CRP_A, "case")], "muse": [c.read(CRP_B, "case")]}
    shown = {}

    def ask(reader, prompt):
        shown[reader] = prompt
        return '[{"item": 1, "same_as": "a"}]'
    agreed, asked = ag.agree(readings, "case", ask)
    assert len(agreed) == 1 and agreed[0]["paired_by"] == "same_in_context" and agreed[0]["doubts"] == []
    assert len(asked) == 2 and "elevated CRP" in shown["muse"] and "a. elevated C-reactive protein" in shown["muse"]
    assert '"increased"' not in shown["muse"].split("every field of")[0]      # the other's fields are never shown
    # one says "the same", the other says the sentence does not state it: nothing paired, the second a doubt
    answers = {"muse": '[{"item": 1, "same_as": "a"}]', "nemotron": '[{"item": 1, "same_as": null, "card": null}]'}
    agreed, _ = ag.agree(readings, "case", lambda r, p: answers[r])
    assert [x["paired_by"] for x in agreed] == ["one_interpreter", "one_interpreter"]
    by = {x["readers"][0]: x for x in agreed}
    assert "not_stated_for_the_other" in by["muse"]["doubts"] and "not_stated_for_the_other" not in by["nemotron"]["doubts"]


def test_a_finding_only_one_named_is_read_again_by_the_other_independently():
    """Muse never wrote Nemotron's finding: shown its name and sentence, it gives its own card, and the two
    readings are compared field by field (25 November 2026, after the sixth run)."""
    readings = {"nemotron": [c.read(CRP_A, "case"), c.read(FEVER, "case")], "muse": [c.read(CRP_A, "case")]}
    own = {**FEVER, "state": "absent", "observed_by": "examination", "value": None}
    agreed, _ = ag.agree(readings, "case",
                         lambda r, p: json.dumps([{"item": 1, "same_as": None, "card": own}]) if r == "muse" else "[]")
    fever = next(x for x in agreed if x["name"] == "fever")
    assert fever["paired_by"] == "read_again_by_the_other" and fever["readers"] == ["nemotron", "muse"]
    assert fever["state"] == "absent" and fever["doubts"] == []


def test_a_field_read_differently_is_a_doubt_never_resolved():
    other = {**CRP_A, "value": {"number": 5.2, "unit": "mg/dL"}}
    agreed, _ = ag.agree({"nemotron": [c.read(CRP_A, "case")], "muse": [c.read(other, "case")]}, "case", None)
    assert agreed[0]["paired_by"] == "same_name" and agreed[0]["value"] is None and agreed[0]["doubts"] == ["value"]


def test_cards_of_different_sentences_are_never_paired():
    elsewhere = {**CRP_B, "name": "elevated CRP", "what": "CRP", "quote": "Paziente con dolore in fossa iliaca destra."}
    agreed, _ = ag.agree({"a": [c.read(CRP_A, "case")], "b": [c.read(elsewhere, "case")]}, "case",
                         lambda r, p: '[{"item": 1, "same_as": "a"}]')
    assert len(agreed) == 2 and {x["paired_by"] for x in agreed} == {"one_interpreter"}


def test_a_patients_text_is_read_only_on_this_machine():
    far = lambda p: "[]"
    with pytest.raises(ValueError, match="only on this machine"):
        read_text([("", REPORT)], "case", {"remote": far})


def test_the_same_procedure_codes_afterwards_and_a_patient_never_writes_the_thesaurus():
    chats = {"nemotron": local({"reading": [CRP_A, FEVER],
                                "questions": {"You and another reader": '[{"item": 1, "same_as": "a"}]', "Findings agreed": '[{"item": 1, "same": 1}]'}}),
             "muse": local({"reading": [CRP_B, FEVER],
                            "questions": {"You and another reader": '[{"item": 1, "same_as": "a"}]', "Findings agreed": '[{"item": 1, "same": 1}]'}})}
    thesaurus = Thesaurus()
    got = read_text([("", REPORT)], "case", chats, hpo=HPO, thesaurus=thesaurus)
    by = {x["name"]: x for x in got["cards"]}
    assert by["fever"]["concept"]["code"] == "HP:0001945" and by["fever"]["state"] == "absent"
    assert by["elevated CRP"]["concept"]["code"] == "HP:0011227"     # chosen by both, in the sentence
    assert thesaurus.concepts == {}                                   # a patient's sentence is never knowledge
    assert got["format"]["nemotron"] == {"objects": 2}


def test_a_publication_writes_what_both_agreed_into_the_thesaurus_and_finds_it_again():
    pub_a = {k: v for k, v in CRP_A.items() if k not in ("state", "temporality", "subject")}
    pub_a.update(words="CRP elevated", quote="An elevated CRP was found in 49% of patients.", value=None,
                 direction=None, compares="disease_vs_without", measures=None)
    pub_b = {**pub_a, "name": "elevated C-reactive protein", "what": "C-reactive protein"}
    chats = {"n": lambda p: json.dumps([pub_a]) if p.startswith("You read") else (
                 '[{"item": 1, "same_as": "a"}]' if p.startswith("You and another") else '[{"item": 1, "same": 1}]'),
             "m": lambda p: json.dumps([pub_b]) if p.startswith("You read") else (
                 '[{"item": 1, "same_as": "a"}]' if p.startswith("You and another") else '[{"item": 1, "same": 1}]')}
    thesaurus = Thesaurus()
    text = [("Abstract", "An elevated CRP was found in 49% of patients.")]
    got = read_text(text, "publication", chats, subject="appendicitis", hpo=HPO, thesaurus=thesaurus,
                    evidence={"source": "PMID:1"})
    assert got["cards"][0]["concept"]["code"] == "HP:0011227"
    concept = thesaurus.concepts["HP:0011227"]
    assert [x["label"] for x in concept.labels] == ["elevated CRP", "elevated C-reactive protein"]
    assert concept.labels[0]["source"] == "PMID:1"
    again = read_text(text, "publication", chats, subject="appendicitis", hpo=HPO, thesaurus=thesaurus)
    assert again["cards"][0]["concept"]["how"] == "thesaurus"


def test_when_one_interpreter_gives_no_reading_nothing_is_agreed_and_nothing_is_coded():
    """(25 November 2026, after the fifth run) Nemotron's answer was cut off: Muse's cards had counted as agreed
    with themselves and written the thesaurus."""
    chats = {"nemotron": local({"reading": "cut"}), "muse": local({"reading": [CRP_B]})}
    chats["nemotron"] = (lambda p: '[{"words": "PCR 52 mg/L", "name": ')
    chats["nemotron"].local_only = True
    thesaurus = Thesaurus()
    got = read_text([("", REPORT)], "case", chats, hpo=HPO, thesaurus=thesaurus)
    assert got["not_read"] == {"nemotron": "no_json_list"} and got["asked"] == []
    [card] = got["cards"]
    assert card["paired_by"] == "one_interpreter" and card["concept"]["how"] == "not_coded:one_interpreter"


def test_a_label_agreed_by_one_interpreter_alone_never_enters_a_thesaurus():
    from melampo.reading.thesaurus import signature
    other = Thesaurus.from_rows([{"id": "MLP:1", "name": "ultrasound", "code": "", "labels": [
        {"label": "ultrasound", "signature": signature({}), "readers": ["muse"]},
        {"label": "abdominal ultrasound", "signature": signature({}), "readers": ["nemotron", "muse"]}]}])
    mine = Thesaurus()
    mine.merge(other)
    assert [x["label"] for x in mine.concepts["MLP:1"].labels] == ["abdominal ultrasound"]


def test_a_field_one_reading_does_not_give_is_not_a_field_read_otherwise():
    """(26 November 2026, after the seventh run) 270 second readings came without a category: a required field
    given by one reading alone is that reading's, with a doubt; a field both give differently stays a doubt."""
    a = c.read(CRP_A, "case")
    b = c.read({k: v for k, v in CRP_A.items() if k not in ("category", "specific")}, "case")
    card = ag.merged([("nemotron", a), ("muse", b)], "case")
    assert card["category"] == "manifestation" and card["specific"] is True
    assert sorted(card["doubts"]) == ["category_given_by_one", "specific_given_by_one"]
    other = ag.merged([("nemotron", a), ("muse", {**a, "category": "test"})], "case")
    assert other["category"] is None and other["doubts"] == ["category"]


def test_one_finding_that_is_several_of_the_others_pairs_each_part(monkeypatch):
    """11 December 2026, after the first output review: "radius and ulna fracture" and "radius fracture", "ulna
    fracture" stayed three findings. One says "these together", the other says each is its finding: each part is
    a pair, and no third card."""
    both = card(words="left radius and ulnar fractures", name="radius and ulna fracture", what="radius and ulna",
                observed_by="imaging", side="left", quote="left radius and ulnar fractures")
    radius = {**both, "name": "left radius fracture", "what": "radius"}
    ulna = {**both, "name": "left ulna fracture", "what": "ulna"}
    readings = {"nemotron": [c.read(both, "case")], "muse": [c.read(radius, "case"), c.read(ulna, "case")]}
    shown = {}

    def ask(reader, prompt):
        shown[reader] = prompt
        return '[{"item": 1, "same_as": ["a", "b"]}]' if reader == "muse" else \
            '[{"item": 1, "same_as": "a"}, {"item": 2, "same_as": "a"}]'
    agreed, _ = ag.agree(readings, "case", ask)
    assert [x["paired_by"] for x in agreed] == ["parts_in_context", "parts_in_context"]
    assert sorted(x["labels"]["muse"] for x in agreed) == ["left radius fracture", "left ulna fracture"]
    assert "together they are this finding" in shown["muse"] and "a descriptor more or less" in shown["muse"]
    # the parts said by one only: the whole is another name of the parts, read again by the other, never a third
    def again(reader, prompt):
        if reader == "muse":
            return '[{"item": 1, "same_as": ["a", "b"]}]'
        return json.dumps([{"item": 1, "card": radius}, {"item": 2, "card": ulna}])
    agreed, _ = ag.agree(readings, "case", again)
    assert len(agreed) == 2 and all(x["paired_by"] == "read_again_by_the_other" for x in agreed)
    assert all(x["also_named"][0]["name"] == "radius and ulna fracture" for x in agreed)


def test_the_same_words_read_once_by_each_are_one_finding():
    one = card(words="hyperdense lobulated mass in the right middle cranial fossa", observed_by="imaging",
               name="hyperdense lobulated mass in middle cranial fossa", quote="hyperdense lobulated mass in the right")
    two = {**one, "name": "mass in right middle cranial fossa"}
    agreed, _ = ag.agree({"nemotron": [c.read(one, "case")], "muse": [c.read(two, "case")]}, "case",
                         lambda r, p: "[]")
    assert len(agreed) == 1 and agreed[0]["paired_by"] == "same_words"
    # said "not stated" by the other: never paired by the words
    agreed, _ = ag.agree({"nemotron": [c.read(one, "case")], "muse": [c.read(two, "case")]}, "case",
                         lambda r, p: '[{"item": 1, "same_as": null, "card": null}]')
    assert [x["paired_by"] for x in agreed] == ["one_interpreter", "one_interpreter"]


def test_the_uncertainty_is_read_as_measured(monkeypatch):
    """The reading of the uncertainty chosen by measure on 14 November 2026 (Muse's) is applied to the one
    procedure; with no chosen reader among the two, it stays a doubt."""
    hedged = card(words="likely meniscal degeneration", name="meniscal degeneration", observed_by="imaging",
                  quote="likely meniscal degeneration", state="uncertain")
    stated = {**hedged, "state": "present"}
    monkeypatch.delenv("MELAMPO_UNCERTAINTY_FROM", raising=False)
    agreed, _ = ag.agree({"nemotron": [c.read(stated, "case")], "muse": [c.read(hedged, "case")]}, "case", None)
    assert agreed[0]["state"] == "uncertain" and agreed[0]["state_from"] == ["muse"] and "state" not in agreed[0]["doubts"]
    agreed, _ = ag.agree({"nemotron": [c.read(hedged, "case")], "muse": [c.read(stated, "case")]}, "case", None)
    assert agreed[0]["state"] == "present"                       # Muse's reading, both ways
    agreed, _ = ag.agree({"one": [c.read(stated, "case")], "two": [c.read(hedged, "case")]}, "case", None)
    assert agreed[0]["state"] is None and "state" in agreed[0]["doubts"]
    absent = {**hedged, "state": "absent"}
    agreed, _ = ag.agree({"nemotron": [c.read(stated, "case")], "muse": [c.read(absent, "case")]}, "case", None)
    assert agreed[0]["state"] is None                            # present against absent: a doubt, always


def test_the_directive_names_the_errors_of_the_first_output_review():
    prompt = reading_prompt("case", [("", "x")])
    for words in ("never a direction", "convex to the right", "never deduced from the anatomy", "15x",
                  "bowel distension, absent", "absent left pedicle, present", "never a lesion", "suggestive of"):
        assert words in prompt
    assert c.read({**c.EXAMPLE["case"], "value": {"number": 15, "unit": "x"}}, "case")["value"] is None
    assert c.read({**c.EXAMPLE["case"], "value": {"number": 15, "unit": "mm"}}, "case")["value"]["number"] == 15


def test_the_knowledge_is_rules_and_facts_never_examples(tmp_path):
    """12 December 2026: the interpreters are given knowledge that holds whatever the text says -- the manual, the
    atlas -- never a reading of the text; since 14 December no verified examples either (the owner's decision: the
    reading must be contextual and semantic on any report, not by likeness to reports already read)."""
    from melampo.reading.knowledge import Knowledge

    k = Knowledge(manual="MANUAL TEXT")
    blocks = k.block("a nodule in the lung", ["one", "two"])
    assert "MANUAL TEXT" in blocks["one"] and blocks["one"] == blocks["two"]
    assert "already read and verified" not in blocks["one"] and set(k.version()) == {"manual", "atlas"}
    prompts = {}

    def chat(name):
        def ask(prompt):
            prompts.setdefault(name, prompt)
            return "[]"
        return ask
    read_text([("", "a nodule in the lung")], "case", {"one": chat("one"), "two": chat("two")}, public=True,
              knowledge=k)
    assert prompts["one"].rstrip().endswith("a nodule in the lung") and "MANUAL TEXT" in prompts["one"]
    assert "it prevails over everything above" in prompts["one"]


class _Uberon:      # what the atlas needs of UBERON (hpo_candidates.Anatomy)
    def __init__(self):
        self.labels, self.names, self.organs, self.parents, self.part_of = _LABELS, {"UBERON:2": ["liver"]}, \
            {"UBERON:2", "UBERON:3", "UBERON:4", "UBERON:5"}, \
            {"UBERON:1": ["UBERON:2"], "UBERON:2": ["UBERON:3"], "UBERON:4": ["UBERON:5"]}, {"UBERON:1": ["UBERON:2"]}


_LABELS = {"UBERON:1": "caudate lobe of liver", "UBERON:2": "liver", "UBERON:3": "organ kind",
           "UBERON:4": "femur", "UBERON:5": "bone element"}


class _Anatomy:
    def __init__(self):
        self.uberon = _Uberon()

    def find(self, text, short=False):
        found = {"caudate lobe": {"UBERON:1"}, "femur": {"UBERON:4"}, "tendon": {"UBERON:9"},
                 "spleen": {"UBERON:7", "UBERON:8"}}
        return [(n, ids) for n, ids in found.items() if n in text.lower()]


def test_the_atlas_gives_only_the_organ_a_named_part_belongs_to():
    from melampo.reading.knowledge import Knowledge

    k = Knowledge(anatomy=_Anatomy(), names=dict(_LABELS))
    assert k.atlas("caudate lobe hypertrophy, femur fracture, spleen") == ['- "caudate lobe": a part of the liver']
    # a name standing before another structure's name is not given ("caudate lobe tendon": whose tendon)
    assert k.atlas("caudate lobe tendon") == []


def test_the_readers_checks_empty_what_the_text_does_not_write():
    from melampo.reading.checks import check

    cards = [{"words": "mild lumbar scoliosis, convex to the right", "site": "lumbar spine", "side": "right",
              "quote": "mild lumbar scoliosis, convex to the right", "doubts": []},
             {"words": "florid periosteal reaction", "site": "femur", "side": "left",
              "quote": "images of the left femur with florid periosteal reaction", "doubts": []},
             {"words": "areas of soft tissue", "site": "renal mass", "side": "left", "doubts": [],
              "quote": "areas of soft tissue"},
             {"words": "normal adrenals", "site": "adrenals", "side": "both", "quote": "normal adrenals", "doubts": []},
             {"words": "a mass", "value": {"number": 2.1, "unit": "cm"}, "quote": "a 2,1 x 1,5 cm mass", "doubts": []},
             {"words": "a mass", "value": {"number": 15.0, "unit": "mm"}, "quote": "a 15x mass", "doubts": []}]
    text = "a mass fungating from the lower pole of the left kidney, with areas of soft tissue\nnormal adrenals"
    assert check(cards, text) == 3
    assert cards[0]["side"] is None and cards[0]["doubts"] == ["checked:side"]
    assert cards[1]["side"] == "left" and cards[2]["side"] == "left"     # the only side the sentence names
    assert cards[3]["side"] is None                                       # a plural does not write the sides
    assert cards[4]["value"]["number"] == 2.1
    assert cards[5]["value"] is None and cards[5]["doubts"] == ["checked:value"]


def test_a_case_is_coded_by_the_most_specific_phenotype_it_is_a_kind_of():
    """13 December 2026, after the first review of the whole output (33 cards of 310 coded): the candidates are
    HPO's phenotypic abnormalities only, and a case's finding takes the most specific term it is a kind of; a
    publication's keeps the same meaning, since it writes the thesaurus."""
    from melampo.reading.normalize import choice_prompt, normalize_all
    from melampo.reading.thesaurus import Thesaurus

    obo = OBO + """
[Term]
id: HP:0000118
name: Phenotypic abnormality

[Term]
id: HP:0012831
name: Distal
is_a: HP:0012823

[Term]
id: HP:0012823
name: Clinical modifier

[Term]
id: HP:0100545
name: Carotid artery occlusion
is_a: HP:0000118
"""
    hpo = HpoIndex(dp.Terms.from_obo(obo.splitlines()))
    assert hpo.find("Distal") == "" and hpo.find("Carotid artery occlusion") == "HP:0100545"
    card = {"name": "right internal carotid artery occlusion", "what": "carotid artery", "quote": "the rica is occluded"}
    assert [t for t, _ in hpo.candidates({"name": "distal carotid artery occlusion"})] == ["HP:0100545"]
    assert "kind of" in choice_prompt("case", [(card, ["Carotid artery occlusion (HP:0100545)"])])
    assert "not a broader" in choice_prompt("publication", [(card, ["Carotid artery occlusion (HP:0100545)"])])
    got = normalize_all([card], "case", hpo, Thesaurus(), lambda r, p: '[{"item": 1, "same": 1}]', ["a", "b"])
    assert got == [{"concept": "HP:0100545", "code": "HP:0100545", "how": "kind_of_in_context"}]


def test_a_card_placed_elsewhere_is_never_folded_into_another_as_a_name_of_it():
    """13 December 2026, after the first runs of one-bench: "several nodules in both lungs, the largest in the
    superior segment of the left lower lobe"; one interpreter wrote the nodules and the largest one, the other one
    card; the largest one, said "the same" by the other only, was folded into the nodules and its site was lost."""
    quote = "several nodules in both lungs, the largest in the superior segment of the left lower lobe"
    nodules = card(words="several nodules in both lungs", name="pulmonary nodules", what="nodules",
                   observed_by="imaging", site="both lungs", quote=quote)
    largest = {**nodules, "words": "the largest in the superior segment", "name": "largest pulmonary nodule",
               "site": "superior segment of the left lower lobe", "side": "left"}
    lumped = {**nodules, "name": "lung nodules", "site": "superior segment of the left lower lobe"}
    readings = {"nemotron": [c.read(nodules, "case"), c.read(largest, "case")], "muse": [c.read(lumped, "case")]}

    def ask(reader, prompt):
        return '[{"item": 1, "same_as": "a"}]' if reader == "nemotron" else \
            '[{"item": 1, "same_as": "a"}, {"item": 2, "same_as": "a"}]'
    agreed, _ = ag.agree(readings, "case", ask)
    kept = [x for x in agreed if x["name"] == "largest pulmonary nodule"]
    assert kept and "one_interpreter" in kept[0]["doubts"]
    assert kept[0]["site"] == "superior segment of the left lower lobe"


def test_a_case_asks_whether_it_is_a_problem_and_no_problem_is_lost():
    """14 December 2026 (the owner's decision): a case's card says whether it is a problem for the patient, judged in
    context, instead of pathological or physiological; two readings that differ give "possible", a doubt -- "no"
    only when every interpreter says it."""
    assert "problem" in c.STATEMENT["case"] and "nature" not in c.DESCRIPTION and "nature" in c.STATEMENT["publication"]
    assert "is it a problem for this patient" in reading_prompt("case", [("", "x")])
    yes, no = card(problem="yes", problem_why="a sign"), card(problem="no", problem_why="expected")
    assert ag.merged([("a", no), ("b", no)], "case")["problem"] == "no"
    got = ag.merged([("a", yes), ("b", no)], "case")
    assert got["problem"] == "possible" and "problem" in got["doubts"]
    assert got["problem_why"] == {"a": "a sign", "b": "expected"}
    assert ag.merged([("a", {**no, "problem": ""}), ("b", no)], "case")["problem"] == "possible"
