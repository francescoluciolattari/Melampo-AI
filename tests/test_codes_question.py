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


def test_an_exact_synonym_whose_words_hpo_uses_elsewhere_is_chosen_in_context():
    """25 December 2026: "weakness", exact synonym of Asthenia, is also in Muscle weakness and Facial weakness."""
    terms = dp.Terms.from_obo(RISKY_OBO.splitlines())
    hpo = HpoIndex(terms)
    assert hpo.risky("weakness", "HP:0025406") and not hpo.risky("fits", "HP:0001250")
    assert not hpo.risky("muscle weakness", "HP:0001324")       # a term's own name is never risky
    card = {"name": "weakness", "what": "weakness", "quote": "Severe hypotonia, weakness and hyporeflexia."}
    prompts = []

    def ask(reader, prompt):
        prompts.append(prompt)
        n = next(line for line in prompt.splitlines() if "Muscle weakness" in line).strip().split(".")[0]
        return f'[{{"item": 1, "same": {int(n.split()[-1])}}}]'

    got = normalize_all([dict(card)], "case", hpo, Thesaurus(), ask, ["a", "b"], risky=True)
    assert got[0]["code"] == "HP:0001324" and got[0]["how"] == "kind_of_in_context"
    assert "Asthenia (HP:0025406)" in prompts[0]                 # the synonym's term, the first candidate
    off = normalize_all([dict(card)], "case", hpo, Thesaurus(), ask, ["a", "b"], risky=False)
    assert off[0] == {"concept": "HP:0025406", "code": "HP:0025406", "how": "hpo_name"}


def test_the_risky_synonyms_measured_on_a_reading(tmp_path, monkeypatch):
    """27 December 2026: each sentence is read first; the agreed cards named by a risky synonym are coded with the
    directive and without it, the judges settle the differences and the findings left without a code."""
    import json
    import sys
    import types

    bench = _bench()
    terms = dp.Terms.from_obo(RISKY_OBO.splitlines())
    hpo = HpoIndex(terms)
    sentence = "He had severe hypotonia, weakness and areflexia."
    cases = [{"pmcid": "PMC1", "case_prompt": f"A boy was seen. {sentence} No fits."}]
    mentions = bench.risky_mentions(cases, hpo)
    assert [(m["words"], m["code"]) for m in mentions] == [("weakness", "HP:0025406")]
    assert mentions[0]["window"] == f"A boy was seen. {sentence} No fits."
    assert bench.risky_mentions(cases, hpo, skip={"PMC1"}) == []
    (tmp_path / "cases.jsonl").write_text(json.dumps(cases[0]) + "\n")
    exam = tmp_path / "exam"
    exam.mkdir()
    rows = ["StringID\tParticipantCount\tText\tTerm\tNegated\tSpans"]
    rows += [f"id{i}\t1\tNEURO: muscle weakness\tHP:0001324\tNA\t7-22" for i in range(3)]
    (exam / "train.tsv").write_text("\n".join(rows) + "\n")
    card = {"words": "weakness", "name": "weakness", "category": "manifestation", "specific": True,
            "what": "muscle strength", "interpretation": "decreased", "observed_by": "examination", "problem": "yes",
            "problem_why": "a sign to explain", "part": "findings", "state": "present", "temporality": "current",
            "subject": "patient", "quote": sentence}

    class Router:
        cost, key, budget = 0.0, "k", 0.0

        def __init__(self, key, budget):
            pass

        def chat(self, model, prompt, reasoning=False, max_tokens=0):
            if prompt.startswith("You read"):
                return json.dumps([card]), "stop"
            if model.startswith("judge"):       # the term the words name in the sentence: Muscle weakness
                items = prompt.split("Item ")[1:]
                got = [{"item": n, "answer": "A" if "\nA: Muscle weakness" in it else "B"}
                       for n, it in enumerate(items, 1)]
                return json.dumps(got), "stop"
            if "Muscle weakness" in prompt and "most specific candidate" in prompt:
                assert "muscle strength" in prompt          # the card whole: what the interpreters read
                line = next(x for x in prompt.splitlines() if "Muscle weakness" in x)
                return f'[{{"item": 1, "same": {int(line.strip().split(".")[0].split()[-1])}}}]', "stop"
            return "[]", "stop"

        def most(self, *a):
            return 0.0

        def room(self, *a):
            return 100

    fake = types.SimpleNamespace(READERS={"a": "reader-a", "b": "reader-b"}, JUDGES=(("x", "judge-x"),
                                 ("y", "judge-y")), Router=Router, free_readers=lambda r: r)
    monkeypatch.setitem(sys.modules, "reference_sources", fake)
    monkeypatch.setattr(bench, "SEEN", tmp_path / "none.txt")
    hp = tmp_path / "hp.obo"
    hp.write_text(RISKY_OBO)
    out = tmp_path / "out"
    assert bench.main(["synonyms", "--hpo", str(hp), "--cases", str(tmp_path / "cases.jsonl"), "--controls",
                       str(exam), "--out", str(out), "--budget", "1"]) == 0
    got = json.loads((out / "synonyms.json").read_text())
    assert got["findings_named_by_a_risky_synonym"] == 1
    assert got["outcomes"]["won_different"] == 1 and got["outcomes"]["lost"] == 0
    assert (out / "questions.jsonl").read_text().count("\n") >= 2         # every answer kept
    again = tmp_path / "again"                      # resumed: nothing read twice
    assert bench.main(["synonyms", "--hpo", str(hp), "--cases", str(tmp_path / "cases.jsonl"), "--controls",
                       str(exam), "--out", str(again), "--budget", "1", "--resume", str(out)]) == 0
    assert json.loads((again / "synonyms.json").read_text())["read"] == 1


def test_a_finding_left_without_a_code_is_lost_only_when_the_synonym_was_right():
    bench = _bench()
    judged = lambda kind, v: {"code": "HP:1", "with": "" if kind == "no_code" else "HP:2",  # noqa: E731
                              "item": {"kind": kind, "verdicts": {"x": v, "y": v}}}
    findings = [judged("no_code", "gold"), judged("no_code", "melampo"), judged("no_code", "neither"),
                judged("difference", "melampo"), judged("difference", "both"),
                {"code": "HP:1", "with": "HP:1"}, {"code": "HP:1", "with": "", "item": {"kind": "no_code",
                                                                                     "verdicts": {"x": "gold"}}}]
    got = bench.synonym_outcomes(findings, ["x", "y"])
    assert (got["same"], got["won_no_code"], got["lost_no_code"], got["won_different"], got["tie_different"],
            got["doubt"]) == (1, 2, 1, 1, 1, 1)
    assert (got["won"], got["lost"]) == (3, 2)


STATED_OBO = RISKY_OBO + """
[Term]
id: HP:0001880
name: Increased total eosinophil count
is_a: HP:0000118

[Term]
id: HP:0031891
name: Decreased total eosinophil count
is_a: HP:0000118
"""


def test_the_two_directives_of_the_codes_are_off_until_measured():
    """28 December 2026: the state in the question, the candidates of the whole card."""
    from melampo.reading import normalize as nz

    card = {"name": "weakness", "what": "weakness", "words": "progressive generalized weakness",
            "site": "generalized", "quote": "x"}
    assert nz.STATED not in nz.choice_prompt("case", [(card, ["a"])])
    assert nz.STATED in nz.choice_prompt("case", [(card, ["a"])], stated=True)
    hpo = HpoIndex(dp.Terms.from_obo((RISKY_OBO + """
[Term]
id: HP:0003324
name: Generalized muscle weakness
is_a: HP:0001324
""").splitlines()))
    today = hpo.candidates(card, limit=2)
    whole = hpo.candidates(card, limit=2, whole=True)
    assert "HP:0003324" not in [t for t, _ in today] and whole[:len(today)] == today
    assert "HP:0003324" in [t for t, _ in whole]


def test_a_changed_code_is_won_or_lost_by_the_judges():
    bench = _bench()
    assert bench.context_outcome("HP:1", "HP:1", None) == "same"
    assert bench.context_outcome("HP:1", "HP:2", "melampo") == "won"
    assert bench.context_outcome("HP:1", "HP:2", "gold") == "lost"
    assert bench.context_outcome("HP:1", "HP:2", "neither") == "tie"
    assert bench.context_outcome("", "HP:2", "gold") == "won"          # a right code given
    assert bench.context_outcome("", "HP:2", "neither") == "lost"      # a wrong code given
    assert bench.context_outcome("HP:1", "", "both") == "lost"         # a right code lost
    assert bench.context_outcome("HP:1", "", "melampo") == "won"       # a wrong code avoided
    assert bench.context_outcome("HP:1", "", None) == "lost"           # in doubt


def test_the_codes_in_context_measured_on_every_card_read(tmp_path, monkeypatch):
    """28 December 2026: each card coded as today and with each directive alone; the judges settle the changes."""
    import json
    import sys
    import types

    bench = _bench()
    sentence = "Blood counts were normal, without eosinophilia, and he had weakness."
    cases = [{"pmcid": "PMC9", "case_prompt": f"A man was seen. {sentence} He went home."}]
    (tmp_path / "cases.jsonl").write_text(json.dumps(cases[0]) + "\n")
    exam = tmp_path / "exam"
    exam.mkdir()
    rows = ["StringID\tParticipantCount\tText\tTerm\tNegated\tSpans"]
    rows += [f"id{i}\t1\tNEURO: muscle weakness\tHP:0001324\tNA\t7-22" for i in range(2)]
    rows += ["id9\t1\tNEURO: no muscle weakness\tHP:0001324\tX\t10-25"]
    (exam / "train.tsv").write_text("\n".join(rows) + "\n")
    cards = [{"words": "without eosinophilia", "name": "eosinophilia", "category": "manifestation",
              "specific": True, "what": "eosinophil count", "observed_by": "laboratory", "problem": "no",
              "problem_why": "normal", "part": "findings", "state": "absent", "temporality": "current",
              "subject": "patient", "quote": sentence},
             {"words": "weakness", "name": "weakness", "category": "manifestation", "specific": True,
              "what": "muscle strength", "observed_by": "history", "problem": "yes", "problem_why": "a symptom",
              "part": "history", "state": "present", "temporality": "current", "subject": "patient",
              "quote": sentence}]

    class Router:
        cost, key, budget = 0.0, "k", 0.0

        def __init__(self, key, budget):
            pass

        def chat(self, model, prompt, reasoning=False, max_tokens=0):
            if prompt.startswith("You read"):
                return json.dumps(cards), "stop"
            if model.startswith("judge"):
                items = prompt.split("Item ")[1:]
                good = ("Increased total eosinophil count", "Muscle weakness")
                got = [{"item": n, "answer": "A" if any(f"\nA: {g}" in it for g in good) else "B"}
                       for n, it in enumerate(items, 1)]
                return json.dumps(got), "stop"
            if "most specific candidate" in prompt:
                answers = []
                for n, block in enumerate(prompt.split("\n\n")[1:-1], 1):
                    options = [x.strip() for x in block.splitlines() if x.startswith("   ") and x.strip()[0].isdigit()]
                    pick = None
                    for k, o in enumerate(options, 1):
                        if ("Increased total eosinophil" in o and "stays on the card" in prompt) or \
                                "Muscle weakness" in o:
                            pick = k
                    answers.append({"item": n, "same": pick})
                return json.dumps(answers), "stop"
            return "[]", "stop"

        def most(self, *a):
            return 0.0

        def room(self, *a):
            return 100

    fake = types.SimpleNamespace(READERS={"a": "reader-a", "b": "reader-b"}, JUDGES=(("x", "judge-x"),
                                 ("y", "judge-y")), Router=Router, free_readers=lambda r: r)
    monkeypatch.setitem(sys.modules, "reference_sources", fake)
    monkeypatch.setattr(bench, "CONTEXT_SEEN", tmp_path / "none.txt")
    hp = tmp_path / "hp.obo"
    hp.write_text(STATED_OBO)
    out = tmp_path / "out"
    assert bench.main(["context", "--hpo", str(hp), "--cases", str(tmp_path / "cases.jsonl"), "--controls",
                       str(exam), "--out", str(out), "--budget", "1"]) == 0
    got = json.loads((out / "context.json").read_text())
    assert got["cards"] == 2
    assert got["directives"]["stated"]["won"] == 1              # the absent eosinophilia coded, and right
    assert got["directives"]["risky"]["won"] == 1               # weakness: Muscle weakness, not Asthenia
    assert got["judges_on_the_controls"]["agreed"] >= 1
    assert got["directives"]["stated"]["not_judged"] == 0
    assert got["choices"]["texts"] == 1 and got["choices"]["by_way"]["today"]["none by all"] == 1
    assert (out / "judge_answers.jsonl").exists()


def test_the_interpreters_say_how_to_look_a_finding_up():
    """28 December 2026: a name only searches; the interpreters then choose among HPO's terms as today."""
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
    assert got[0]["code"] == "HP:0001259" and got[0]["how"] == "kind_of_in_context"
    assert "1. Coma (HP:0001259)" in asked[-1]                  # the exact term of a name, first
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


def test_a_statement_says_the_state_of_the_card(tmp_path):
    """28 December 2026: "negative antinuclear antibody", present, coded as a positivity the patient does not have."""
    bench = _bench()
    terms = dp.Terms.from_obo(RISKY_OBO.splitlines())
    item = {"gold": "HP:0001324", "second": "HP:0025406", "gold_is_a": True, "state": "absent",
            "subject": "family_member", "sentence": "No weakness in his father.", "words": "No weakness"}
    prompt = bench.statement_prompt([item], terms, {})
    assert "A: Muscle weakness -- absent in a family member" in prompt
    exam = tmp_path / "exam"
    exam.mkdir()
    rows = ["StringID\tParticipantCount\tText\tTerm\tNegated\tSpans"]
    rows += [f"p{i}\t1\tNEURO {i}: muscle weakness\tHP:0001324\tNA\t{8 + len(str(i - i))}-{23 + len(str(i - i))}"
             for i in range(6)]
    rows += [f"n{i}\t1\tNEURO {i}: no muscle weakness\tHP:0001324\tX\t9-27" for i in range(8)]
    (exam / "train.tsv").write_text("\n".join(rows) + "\n")
    hpo = HpoIndex(terms)
    controls = bench.statement_controls(exam, terms, {}, hpo)
    kinds = {(c["of"], c["state"], c["known"]) for c in controls}
    assert ("wrong state", "present", "neither") in kinds           # a denied finding said present
    assert ("right term, absent", "absent", "gold") in kinds
    for c in controls:
        c["verdicts"] = {"x": c["known"], "y": c["known"]}
    got = bench.on_the_controls(controls, {"x": "", "y": ""})
    assert got["wrong"] == 0 and got["agreed"] == sum(c["of"] not in bench.APART for c in controls)
