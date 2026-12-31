"""The question of the codes: at most 20 findings at a time, out of room asked again in halves; coding-bench."""

import json

from melampo.memory import disease_profiles as dp
from melampo.reading.normalize import HpoIndex, normalize_all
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
    assert bench.score("HP:0002094", "HP:0009999", terms.ancestors, {"HP:0009999": "HP:0002094"}) == "correct"
    assert bench.replaced(["id: HP:0009999", "is_obsolete: true", "replaced_by: HP:0002094"]) == {
        "HP:0009999": "HP:0002094"}
    rows = [{"score": "correct"}, {"score": "wrong"}, {"score": "none"}]
    assert bench.tally(rows, "score")["given"] == 2


def test_many_findings_go_in_several_questions():
    asked = []

    def ask(reader, prompt):
        asked.append(reader)
        return "[]"

    cards = [{"name": f"fever {i}", "what": f"fever {i}", "quote": "x"} for i in range(45)]
    normalize_all(cards, "case", _hpo(), Thesaurus(), ask, ["a", "b"])
    assert len(asked) == 6          # 20 + 20 + 5 findings, two interpreters


def test_a_question_out_of_room_is_asked_again_in_halves():
    sizes = []

    def ask(reader, prompt):
        sizes.append(prompt)
        if len(sizes) == 1:
            raise RuntimeError(f"{reader}: length")
        return "[]"

    cards = [{"name": f"fever {i}", "what": f"fever {i}", "quote": "x"} for i in range(10)]
    asked = []
    got = normalize_all(cards, "case", _hpo(), Thesaurus(), ask, ["a", "b"], asked=asked)
    assert len(got) == 10
    assert [a["choices"] for a in asked] == [5, 5]


def test_a_single_finding_out_of_room_keeps_its_words():
    def ask(reader, prompt):
        raise RuntimeError(f"{reader}: length")

    asked = []
    got = normalize_all([{"name": "fever odd", "what": "fever odd", "quote": "x"}], "case", _hpo(), Thesaurus(), ask, ["a"],
                        asked=asked)
    assert got == [{"concept": "", "code": "", "how": "none"}]
    assert asked == [{"choices": 1, "out_of_room": True}]


def _bench():
    import importlib.util
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("coding_bench", root / "scripts" / "coding_bench.py")
    bench = importlib.util.module_from_spec(spec)
    sys.modules["coding_bench"] = bench
    spec.loader.exec_module(bench)
    return bench


JUDGE_OBO = OBO + """
[Term]
id: HP:0001250
name: Seizure
def: "A seizure is an intermittent abnormality of nervous system physiology." []
is_a: HP:0000118

[Term]
id: HP:0001251
name: Ataxia
is_a: HP:0000118

[Term]
id: HP:0002093
name: Respiratory insufficiency
is_a: HP:0000118
"""


def test_the_judges_see_discordances_and_hidden_controls_blind():
    bench = _bench()
    terms = dp.Terms.from_obo(JUDGE_OBO.splitlines())
    hpo = HpoIndex(terms)
    rows = [{"corpus": "c", "document": "1", "words": "fits", "gold": "HP:0001250", "code": "HP:0001251",
             "how": "kind_of_in_context", "sentence": "She had fits."},
            {"corpus": "c", "document": "1", "words": "respiratory dyspnea", "gold": "HP:0002094",
             "code": "HP:0002094", "how": "hpo_name", "sentence": "Respiratory dyspnea at rest."}]
    items = bench.judge_items(rows, terms, {}, hpo)
    assert sorted(i["kind"] for i in items) == ["control", "discordance"]
    control = next(i for i in items if i["kind"] == "control")
    assert control["second"] == "HP:0002093"        # the nearest other term, not above nor below
    prompt = bench.judge_prompt(items, terms, bench.definitions(JUDGE_OBO.splitlines()))
    assert "gold" not in prompt.lower() and "melampo" not in prompt.lower() and "control" not in prompt.lower()
    assert "intermittent abnormality" in prompt
    assert bench.read_answers('x [{"item": 1, "answer": "a"}, {"item": 2, "answer": "Neither"}]', 2) == {
        1: "A", 2: "neither"}
    discordance = next(i for i in items if i["kind"] == "discordance")
    gold_letter = "A" if discordance["gold_is_a"] else "B"
    assert bench.verdict(discordance, gold_letter) == "gold"
    assert bench.verdict(discordance, "B" if gold_letter == "A" else "A") == "melampo"


def test_the_judges_count_only_when_reliable_on_the_controls():
    bench = _bench()
    terms = dp.Terms.from_obo(JUDGE_OBO.splitlines())
    controls = [{"kind": "control", "verdicts": {"x": "gold", "y": "gold"}} for _ in range(300)]
    discordance = {"kind": "discordance", "corpus": "c", "document": "1", "words": "fits", "second": "HP:0001251",
                   "verdicts": {"x": "melampo", "y": "melampo"}}
    rows = [{"corpus": "c", "document": "1", "words": "fits", "gold": "HP:0001250", "code": "HP:0001251",
             "how": "kind_of_in_context"}]
    got = bench.judged_summary(controls + [discordance], ["x", "y"], rows, terms, {})
    assert got["pair"]["reliable"] and got["discordances_by_verdict"]["melampo"] == 1
    assert got["codes_after_the_judges"]["wrong"] == 0
    controls[0]["verdicts"] = {"x": "melampo", "y": "melampo"}
    controls[1]["verdicts"] = {"x": "melampo", "y": "melampo"}
    got = bench.judged_summary(controls + [discordance], ["x", "y"], rows, terms, {})
    assert not got["pair"]["reliable"] and "codes_after_the_judges" not in got


RISKY_OBO = OBO + """
[Term]
id: HP:0025406
name: Asthenia
synonym: "Weakness" EXACT layperson []
is_a: HP:0000118

[Term]
id: HP:0001324
name: Muscle weakness
is_a: HP:0000118

[Term]
id: HP:0030319
name: Facial weakness
is_a: HP:0000118

[Term]
id: HP:0001250
name: Seizure
synonym: "Fits" EXACT layperson []
is_a: HP:0000118
"""


def test_the_term_and_whether_the_patient_has_it_are_decided_together():
    """29 December 2026: a negative test, read "negative, present", is the positivity it denies, absent."""
    from melampo.reading import normalize as nz

    terms = dp.Terms.from_obo((OBO + """
[Term]
id: HP:0003493
name: Antinuclear antibody positivity
is_a: HP:0000118
""").splitlines())
    hpo = HpoIndex(terms)
    card = {"name": "negative antinuclear antibody", "what": "antinuclear antibody", "interpretation": "negative",
            "state": "present", "quote": "Antinuclear antibody was negative."}
    prompts, said = [], {"a": "absent", "b": "absent"}

    def ask(reader, prompt):
        prompts.append(prompt)
        return json.dumps([{"item": 1, "same": 1, "state": said[reader]}])

    def code(**flags):
        return normalize_all([dict(card)], "case", hpo, Thesaurus(), ask, ["a", "b"], manual="THE MANUAL", **flags)[0]

    assert code() == {"concept": "HP:0003493", "code": "HP:0003493", "how": "kind_of_in_context"}    # off: as today
    assert nz.TOGETHER not in prompts[-1] and "THE MANUAL" not in prompts[-1]
    got = code(together=True)
    assert got["code"] == "HP:0003493" and got["state"] == "absent"
    assert nz.TOGETHER in prompts[-1] and "THE MANUAL" in prompts[-1] and '"negative antinuclear' in prompts[-1]
    said["b"] = "present"                                       # the same term, two states: the term, and a doubt
    assert code(together=True)["state"] == ""
    assert nz.TOGETHER not in nz.choice_prompt("publication", [(card, ["x"])], True, "THE MANUAL")


def test_the_state_said_with_the_term_reaches_the_case():
    from melampo.clinical import case_graph as cg
    from melampo.clinical.case_graph_builder import add_cards

    def finding(card_state, doubts=(), **concept):
        graph = cg.CaseGraph("c")
        quote = "Antinuclear antibody was negative."
        add_cards(graph, "note", quote, [{
            "name": "antinuclear antibody", "words": "antinuclear antibody", "quote": quote, "state": card_state,
            "category": "manifestation", "doubts": list(doubts),
            "concept": {"concept": "HP:0003493", "code": "HP:0003493", "how": "kind_of_in_context", **concept}}])
        [f] = graph.findings
        return f.polarity, f.certainty, f.details.get("doubts", [])

    assert finding(None, ["state"]) == (cg.AFFIRMED, "uncertain", ["state"])            # today: an emptied state
    assert finding(None, ["state"], state="absent") == (cg.NEGATED, "certain", [])      # settled with the term
    assert finding("absent", state="absent") == (cg.NEGATED, "certain", [])
    assert finding("present", state="absent") == (cg.NEGATED, "certain", [])   # a negative result, stated; its term absent
    assert finding("absent", state="") == (cg.NEGATED, "uncertain", ["state_of_the_term"])


def test_the_interpreters_say_how_to_look_a_finding_up():
    """28 December 2026, a reserve since 29 December: only for a finding without a code; a name only searches."""
    from melampo.reading.normalize import read_names

    terms = dp.Terms.from_obo((OBO + """
[Term]
id: HP:0001259
name: Coma
is_a: HP:0000118

[Term]
id: HP:0000842
name: Hyperinsulinemia
synonym: "Increased insulin level" EXACT []
is_a: HP:0000118
""").splitlines())
    hpo = HpoIndex(terms)
    card = {"name": "semicoma", "what": "level of consciousness", "quote": "She was semicomatose.",
            "category": "manifestation", "state": "present"}
    asked = []

    def ask(reader, prompt):
        asked.append(prompt)
        if "write up to three names" in prompt:
            return '[{"item": 1, "names": ["Coma", "Stupor"]}]'
        if "Coma (HP:0001259)" not in prompt:
            return '[{"item": 1, "same": null}]'
        line = next(x for x in prompt.splitlines() if "Coma (HP:0001259)" in x)
        return f'[{{"item": 1, "same": {int(line.strip().split(".")[0])}}}]'

    got = normalize_all([card], "case", hpo, Thesaurus(), ask, ["a", "b"], search=True)
    assert got[0]["code"] == "HP:0001259" and got[0]["how"] == "found_by_name"
    assert "1. Coma (HP:0001259)" in asked[-1]                  # the exact term of a name, first
    fever = {**card, "name": "fever", "what": "fever"}          # a finding with a code is never looked up
    asked.clear()
    assert normalize_all([fever], "case", hpo, Thesaurus(), ask, ["a", "b"], search=True)[0]["how"] == "hpo_name"
    assert asked == []
    assert normalize_all([card], "case", hpo, Thesaurus(), ask, ["a", "b"])[0]["code"] == ""   # off: not found
    assert read_names('[{"item": 1, "names": ["a", "b", "c", "d"]}, {"item": 9, "names": ["x"]}]', 2) == {
        1: ["a", "b", "c"]}


def test_an_answer_cut_is_asked_again_and_the_controls_stand_among_the_items(tmp_path):
    """28 December 2026: a whole question of a judge was lost and its 20 items counted as doubts; the 300 controls
    with the smallest digests all stood in the first questions, 78 of 98 items in questions without one."""
    import json

    bench = _bench()
    items = [{"key": f"{'0' if k < 60 else 'f'}{k:03d}", "kind": "control" if k < 60 else "context",
              "gold_is_a": True} for k in range(120)]
    seen = []

    class Router:
        def chat(self, model, prompt, reasoning=False, max_tokens=0):
            seen.append((model, len(prompt)))
            if model == "judge-x" and len(seen) == 1:
                return '[{"item": 1, "ans', "length"
            return json.dumps([{"item": n, "answer": "A"} for n in range(1, len(prompt) + 1)]), "stop"

    assert bench.ask_judges(items, {"x": "judge-x", "y": "judge-y"}, Router(), lambda batch: batch, tmp_path) == ""
    assert all(len(i["verdicts"]) == 2 for i in items)
    first = json.loads((tmp_path / "judge_answers.jsonl").read_text().splitlines()[1])["items"]
    assert any(k.startswith("0") for k in first) and any(k.startswith("f") for k in first)


def test_with_the_document_a_name_s_code_is_asked_too_and_never_lost():
    """31 December 2026, the owner: the context is part of the reading, of the interpretation and of the check."""
    terms = dp.Terms.from_obo(OBO_WEAK.splitlines())
    hpo, card = HpoIndex(terms), {"name": "weakness", "what": "weakness", "quote": "Hypotonia and weakness of the limbs."}
    seen = []

    def code(picks, every=True):
        def ask(reader, prompt):
            seen.append(prompt)
            lines = [x.strip() for x in prompt.splitlines() if "(HP:" in x and x.startswith("   ")]
            k = next((i for i, x in enumerate(lines, 1) if picks[reader] in x), None) if picks[reader] else None
            return json.dumps([{"item": 1, "same": k}])
        return normalize_all([dict(card)], "case", hpo, Thesaurus(), ask, ["a", "b"], every=every)[0]

    assert code({"a": "Muscle", "b": "Muscle"}, every=False)["code"] == "HP:0025406" and not seen     # as today: not asked
    got = code({"a": "Muscle weakness", "b": "Muscle weakness"})
    assert (got["code"], got["how"], got["instead_of"]) == ("HP:0001324", "kind_of_in_context", "HP:0025406")
    assert code({"a": "Asthenia", "b": "Asthenia"}) == {"concept": "HP:0025406", "code": "HP:0025406", "how": "hpo_name",
                                                       "in_the_document": True}
    for picks in ({"a": "Muscle weakness", "b": "Asthenia"}, {"a": "Muscle weakness", "b": ""}, {"a": "", "b": ""}):
        assert code(picks)["code"] == "HP:0025406"          # one alone changes nothing, and nothing is lost


def test_every_question_carries_the_document_when_it_is_on_and_only_in_a_case():
    from melampo.reading import reader

    assert reader.IN_DOCUMENT is False
    text = "She has weakness. The muscles of the limbs do not move."
    row = {"words": "x", "name": "weakness", "what": "weakness", "category": "manifestation", "specific": True,
           "observed_by": "examination", "problem": "yes", "problem_why": "", "part": "findings", "temporality": "current",
           "subject": "patient", "state": "present", "interpretation": "present", "quote": "She has weakness."}
    for on, context in ((True, "case"), (None, "case"), (True, "publication")):
        later = []

        def chat(name):
            def answer(prompt):
                if prompt.startswith("You read"):
                    return json.dumps([row, *([{**row, "name": "limb palsy"}] if name == "b" else [])])
                later.append(prompt)
                return "[]"
            return answer

        reader.read_text([("", text)], context, {n: chat(n) for n in "ab"}, public=True, second_look=False,
                         hpo=HpoIndex(dp.Terms.from_obo(OBO_WEAK.splitlines())), in_document=on)
        assert later and all((reader.DOCUMENT in p and "do not move" in p) == (on is True and context == "case") for p in later)


OBO_WEAK = """[Term]
id: HP:0000118
name: Phenotypic abnormality

[Term]
id: HP:0025406
name: Asthenia
synonym: "Weakness" EXACT []
is_a: HP:0000118

[Term]
id: HP:0001324
name: Muscle weakness
is_a: HP:0000118
"""
