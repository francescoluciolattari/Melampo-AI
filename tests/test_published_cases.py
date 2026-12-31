"""The evaluation on published cases (15 December 2026): coverage without models, the criterion fixed before."""

import importlib.util
import json
from pathlib import Path

from melampo.clinical import case_graph as cg

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("published_cases", ROOT / "scripts/published_cases.py")
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)

PRESENTATION = ("A 24-year-old man came with twelve hours of periumbilical pain moving to the right lower quadrant, "
                "nausea and a temperature of 38.1 C; the white cell count was raised and the abdomen tender.")


def test_coverage_counts_the_cases_the_library_can_judge_and_never_reads_a_leaked_answer(tmp_path):
    rows = [{"pmcid": "PMC1", "case_prompt": PRESENTATION, "final_diagnosis": "acute appendicitis"},
            {"pmcid": "PMC2", "case_prompt": PRESENTATION + " Acute appendicitis was suspected.",
             "final_diagnosis": "acute appendicitis"},
            {"pmcid": "PMC3", "case_prompt": PRESENTATION, "final_diagnosis": "Kawasaki disease"}]
    corpus = tmp_path / "cases.jsonl"
    corpus.write_text("".join(json.dumps(r) + "\n" for r in rows))
    profile = cg.Disease("MONDO:0004974", cg.HYPOTHESIZED_DISEASES, "acute appendicitis", "profile",
                         manifestations=[cg.Manifestation("m1", "fever", cg.Concept("HPO", "HP:0001945"))])
    profiles = tmp_path / "profiles.json"
    profiles.write_text(json.dumps({"profiles": [profile.as_dict()]}))
    report = pc.load(corpus, "medcasereasoning")
    got = pc.coverage(report, pc.library_from(str(profiles)))
    assert got["loaded"] == 2 and got["rejected_by_reason"] == {"presentation_contains_the_diagnosis": 1}
    assert got["with_profile"] == 1 and got["by_disease"] == {"MONDO:0004974": 1}


def test_a_run_is_measured_and_compared_with_a_reference_on_the_same_cases():
    def row(case, rank):
        return {"case": case, "status": "evaluated", "case_diagnosis_status": "ok", "rank_case_diagnosis": rank}

    got = pc.summary([row("a", 1), row("b", None), row("c", 4)])
    assert got["top1"]["hits"] == 1 and got["top5"]["hits"] == 2 and "october_comparison" not in got
    now = [row(c, 1) for c in "abcdefgh"] + [row("z", None)]
    before = [row(c, None) for c in "abcdefgh"] + [row("z", 2), row("only-before", 1)]
    cmp = pc.compare(now, before)
    assert cmp == {"paired_cases": 9, "only_now_top5": 8, "only_reference_top5": 1, "mcnemar_p": 0.0391}
    assert pc.wilson(0, 0) == [0.0, 1.0] and pc.mcnemar_exact(0, 0) == 1.0


def test_a_patients_reading_is_never_a_public_corpus():
    from melampo.data.report_reading import ReportReaders

    assert ReportReaders().public_corpus is False
    assert "public_corpus" not in ReportReaders.from_env.__code__.co_names


def test_the_documented_disease_is_found_as_the_paths_candidate_or_by_its_name(tmp_path):
    import hashlib

    profile = cg.Disease("MONDO:0004974", cg.HYPOTHESIZED_DISEASES, "acute appendicitis", "profile",
                         manifestations=[cg.Manifestation("m1", "fever", cg.Concept("HPO", "HP:0001945"))])
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps({"profiles": [profile.as_dict()]}))
    lib = pc.library_from(str(path))
    candidate = "cand:" + hashlib.sha256(b"MONDO:0004974").hexdigest()[:12]
    assert pc.ranking_position([{"disease": "x", "words": "y"}, {"disease": candidate, "words": "z"}],
                               "MONDO:0004974", lib) == 2
    assert pc.ranking_position([{"disease": "named:1", "words": "Acute appendicitis"}], "MONDO:0004974", lib) == 1
    assert pc.ranking_position([{"disease": "x", "words": "y"}], "MONDO:0004974", lib) is None


def test_the_case_is_diagnosed_again_without_the_codes_of_a_step(tmp_path):
    """24 December 2026: the codes given by the choice among candidates are left as words, on what was read."""
    from types import SimpleNamespace

    fever = cg.Disease("MONDO:0000001", cg.HYPOTHESIZED_DISEASES, "fever disease", "profile",
                       manifestations=[cg.Manifestation("m1", "fever", cg.Concept("HPO", "HP:0001945"),
                                                        frequency=0.9)])
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps({"profiles": [fever.as_dict()]}))
    lib = pc.library_from(str(path), keep=True)
    graph = cg.CaseGraph("published-1", documents=[cg.Document("d1", "note")], findings=[
        cg.Finding("d1#1", "d1", "pyrexia", cg.Provenance("d1", "pyrexia"), concept=cg.Concept("HPO", "HP:0001945"),
                   details={"coded_how": "kind_of_in_context"})])
    pipeline = SimpleNamespace(last_case_graph_read=graph.as_dict(), _profile_library=lib, last_proposals=[],
                               _hpo_below=None, _case_base=None)
    got = pc.rank_without(pipeline, "kind_of_in_context", "MONDO:0000001", lib)
    assert got["codes_of_the_step"] == 1 and "without_the_step_failed" not in got
    assert pc.rank_without(pipeline, "hpo_name", "MONDO:0000001", lib) == {"codes_of_the_step": 0,
                                                                            "rank_without_the_step": None}
    rows = [{"status": "evaluated", "codes_of_the_step": 2, "rank_case_diagnosis": 3, "rank_without_the_step": 30},
            {"status": "evaluated", "codes_of_the_step": 1, "rank_case_diagnosis": 9, "rank_without_the_step": 4},
            {"status": "evaluated", "codes_of_the_step": 1, "rank_case_diagnosis": 5, "rank_without_the_step": 5},
            {"status": "evaluated", "codes_of_the_step": 0, "rank_case_diagnosis": 1}]
    effect = pc.step_effect(rows)
    assert (effect["cases_it_changed"], effect["higher_with_it"], effect["lower_with_it"], effect["same"]) == \
        (3, 1, 1, 1)
    assert effect["top10"] == {"only_with_it": 1, "only_without_it": 0}
    assert effect["top20"] == {"only_with_it": 1, "only_without_it": 0}


def test_the_reading_says_how_each_code_was_given():
    from melampo.clinical import case_graph_builder as cgb

    graph = cg.CaseGraph("c")
    cgb.add_cards(graph, "d1", "Pyrexia was noted.", [{"name": "pyrexia", "quote": "Pyrexia was noted.", "category": "manifestation",
                                                        "concept": {"code": "HP:0001945", "how": "kind_of_in_context"}}])
    assert graph.findings[0].details["coded_how"] == "kind_of_in_context"


def test_the_case_is_diagnosed_again_as_the_first_reading_had_left_it():
    """30 December 2026: the effect of the second look on the diagnosis, on what was read, no interpreter asked."""
    def finding(n, **kw):
        kw.setdefault("certainty", "certain")
        return cg.Finding(f"d1#{n}", "d1", "x", cg.Provenance("d1", "x"), concept=cg.Concept("HPO", "HP:0001945"), **kw)

    graph = cg.CaseGraph("c", documents=[cg.Document("d1", "note")], findings=[
        finding(1, polarity=cg.NEGATED, details={"second_look": {"closed": ["state"], "left": []}}),
        finding(2, details={"second_look": {"closed": ["one_interpreter"], "left": []}}),
        finding(3, details={"settled": ["contrast-1"]}),
        finding(4, certainty="uncertain", details={"second_look": {"closed": [], "left": ["side"]}}),
        finding(5)])
    assert pc.as_before_the_second_look(graph) == 3
    one, two, three, four, five = graph.findings
    assert (one.polarity, one.certainty) == (cg.AFFIRMED, "uncertain")
    assert two.concept is None and two.certainty == "uncertain"
    assert "settled" not in three.details and three.certainty == five.certainty == "certain"
    assert four.certainty == "uncertain" and four.concept is not None
    rows = [{"status": "evaluated", "findings_of_the_second_look": 2, "rank_case_diagnosis": 3,
             "rank_before_the_second_look": 30}]
    assert pc.effects(rows)["second_look_effect"]["higher_with_it"] == 1


def test_the_case_is_diagnosed_again_with_a_detail_doubting_the_finding():
    graph = cg.CaseGraph("c", documents=[cg.Document("d1", "note")], findings=[
        cg.Finding(f"d1#{i}", "d1", "x", cg.Provenance("d1", "x"), certainty=certainty, details={"doubts": doubts})
        for i, (certainty, doubts) in enumerate([("certain", ["side"]), ("certain", ["side_given_by_one"]),
                                                 ("uncertain", ["state"]), ("certain", [])])]
        + [cg.Finding("d1#9", "d1", "x", cg.Provenance("d1", "x"), certainty="certain",
                      details={"second_look": {"closed": ["side"], "left": []}})])
    assert pc.as_when_a_detail_doubted_the_finding(graph) == 1
    assert [f.certainty for f in graph.findings] == ["uncertain", "certain", "uncertain", "certain", "certain"]
    pc.as_before_the_second_look(graph)                 # a side it closed had not doubted the finding
    assert graph.findings[-1].certainty == "certain"
