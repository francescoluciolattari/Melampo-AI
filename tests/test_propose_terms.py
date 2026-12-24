"""The interpreters choose the term among HPO's, not only among candidates sharing words (22 December 2026)."""

import json

from melampo.memory import disease_profiles as dp
from melampo.reading.normalize import HpoIndex, normalize_all, verified
from melampo.reading.thesaurus import Thesaurus

OBO = """[Term]
id: HP:0000118
name: Phenotypic abnormality

[Term]
id: HP:0002094
name: Dyspnea
synonym: "Shortness of breath" EXACT []
is_a: HP:0000118

[Term]
id: HP:0001945
name: Fever
is_a: HP:0000118

[Term]
id: HP:0003676
name: Progressive
"""


def _hpo():
    return HpoIndex(dp.Terms.from_obo(OBO.splitlines()))


def test_a_proposed_term_is_checked_in_hpo():
    hpo = _hpo()
    assert verified(hpo, "HP:0002094 Dyspnea") == "HP:0002094"
    assert verified(hpo, "HP:0002094 Shortness of breath") == "HP:0002094"
    assert verified(hpo, "HP:0002094 Fever") == ""                 # an identifier with another name
    assert verified(hpo, "HP:0003676 Progressive") == ""            # not a phenotypic abnormality
    assert verified(hpo, "HP:9999999 Something") == ""              # does not exist
    assert verified(hpo, "Dyspnea") == "HP:0002094"


def _ask(terms):
    def ask(reader, prompt):
        return json.dumps([{"item": 1, "same": None, "term": terms[reader]}])
    return ask


def test_the_same_term_from_both_interpreters_stands_else_the_words_stay():
    card = {"name": "breathless on exertion", "what": "breathless on exertion", "quote": "She was breathless."}
    hpo = _hpo()
    got = normalize_all([card], "case", hpo, Thesaurus(), _ask({"a": "HP:0002094 Dyspnea", "b": "HP:0002094"}),
                        ["a", "b"], propose=True)
    assert got[0]["code"] == "HP:0002094" and got[0]["how"] == "proposed_in_context"
    got = normalize_all([card], "case", hpo, Thesaurus(), _ask({"a": "HP:0002094 Dyspnea", "b": "HP:0001945 Fever"}),
                        ["a", "b"], propose=True)
    assert got[0] == {"concept": "", "code": "", "how": "none"}
    # without the directive the card has no candidate and is not even asked
    got = normalize_all([card], "case", hpo, Thesaurus(), _ask({"a": "HP:0002094", "b": "HP:0002094"}),
                        ["a", "b"], propose=False)
    assert got[0]["code"] == ""


def test_the_bench_reads_the_corpora_and_scores_against_the_curators(tmp_path):
    import importlib.util
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("coding_bench", root / "scripts" / "coding_bench.py")
    bench = importlib.util.module_from_spec(spec)
    sys.modules["coding_bench"] = bench
    spec.loader.exec_module(bench)
    text = "A boy with fever. He was breathless on exertion."
    (tmp_path / "ID-68").mkdir()
    (tmp_path / "ID-68" / "ID-68.json").write_text(json.dumps([{"id": "n1", "corpus": text,
        "annotation": "11\t16\tfever\tHP:0001945\n25\t47\tbreathless on exertion\tHP:0002094"}]))
    docs = bench.documents(tmp_path)
    assert [m["words"] for m in docs[0]["mentions"]] == ["fever", "breathless on exertion"]
    assert docs[0]["mentions"][1]["sentence"] == "He was breathless on exertion."
    terms = dp.Terms.from_obo(OBO.splitlines())
    assert bench.score("HP:0002094", "HP:0002094", terms.ancestors) == "correct"
    assert bench.score("HP:0000118", "HP:0002094", terms.ancestors) == "correct"     # a term above it
    assert bench.score("HP:0001945", "HP:0002094", terms.ancestors) == "wrong"
    rows = [{"with": "correct", "without": "none"}, {"with": "wrong", "without": "none"}]
    assert bench.tally(rows, "with")["given"] == 2 and bench.tally(rows, "without")["given"] == 0


def test_many_findings_go_in_several_questions():
    asked = []

    def ask(reader, prompt):
        asked.append(reader)
        return "[]"

    cards = [{"name": f"finding {i}", "what": f"finding {i}", "quote": "x"} for i in range(45)]
    normalize_all(cards, "case", _hpo(), Thesaurus(), ask, ["a", "b"], propose=True)
    assert len(asked) == 6          # 20 + 20 + 5 findings, two interpreters


def test_a_question_out_of_room_is_asked_again_in_halves():
    sizes = []

    def ask(reader, prompt):
        n = prompt.count('"item"') or prompt.count("\n- ")
        sizes.append(prompt)
        if len(sizes) == 1:
            raise RuntimeError(f"{reader}: length")
        return "[]"

    cards = [{"name": f"finding {i}", "what": f"finding {i}", "quote": "x"} for i in range(10)]
    asked = []
    got = normalize_all(cards, "case", _hpo(), Thesaurus(), ask, ["a", "b"], asked=asked, propose=True)
    assert len(got) == 10
    assert [a["choices"] for a in asked] == [5, 5]


def test_a_single_finding_out_of_room_keeps_its_words():
    def ask(reader, prompt):
        raise RuntimeError(f"{reader}: length")

    asked = []
    got = normalize_all([{"name": "odd", "what": "odd", "quote": "x"}], "case", _hpo(), Thesaurus(), ask, ["a"],
                        asked=asked, propose=True)
    assert got == [{"concept": "", "code": "", "how": "none"}]
    assert asked == [{"choices": 1, "out_of_room": True}]
