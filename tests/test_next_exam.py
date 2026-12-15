"""The next exam by expected information gain (15 December 2026): the diagnostic loop and when it stops."""

import math

from melampo.clinical import case_graph as cg
from melampo.reasoning import likelihood_ranking as lr
from melampo.reasoning.next_exam import expected_gain, next_exams


def test_a_manifestation_of_one_of_two_even_hypotheses_tells_the_most():
    decisive, _ = expected_gain([0.5, 0.5], [0.99, 0.01])
    shared, _ = expected_gain([0.5, 0.5], [0.5, 0.5])
    assert decisive > 0.9 and shared == 0.0


def test_when_one_hypothesis_dominates_little_is_left_to_learn():
    even, _ = expected_gain([0.5, 0.5], [0.9, 0.1])
    settled, _ = expected_gain([0.999, 0.001], [0.9, 0.1])
    assert settled < even / 10


def _disease(did, words, *ms):
    return cg.Disease(did, cg.HYPOTHESIZED_DISEASES, words, "profile", manifestations=[
        cg.Manifestation(mid, w, cg.Concept("HPO", code, w), typicality=t) for mid, w, code, t in ms])


def _ranked(did, words, posterior, not_assessed):
    r = lr.Ranked(did, words, cg.HYPOTHESIZED_DISEASES, math.log10(posterior), not_assessed=not_assessed)
    r._posterior = posterior
    return r


def test_the_exams_are_ranked_and_the_loop_says_why_it_stops():
    a = _disease("A", "a", ("a1", "fever", "HP:1", "common"), ("a2", "rash", "HP:2", "hallmark"))
    b = _disease("B", "b", ("b1", "fever", "HP:1", "common"))
    diseases = {"A": a, "B": b}
    bg = lr.background([a, b])
    out = next_exams([_ranked("A", "a", 0.5, ["a1", "a2"]), _ranked("B", "b", 0.5, ["b1"])], diseases, bg)
    # fever is common in both: it tells nothing and is not proposed; the rash belongs to A only
    assert [e["manifestation"] for e in out["exams"]] == ["rash"]
    assert out["exams"][0]["in_profiles_of"] == ["a"] and out["stop"] == ""
    only_shared = next_exams([_ranked("A", "a", 0.5, ["a1"]), _ranked("B", "b", 0.5, ["b1"])], diseases, bg)
    assert only_shared["exams"] == [] and only_shared["stop"] == "nothing_left_to_learn"
    assert next_exams([_ranked("A", "a", 0.5, []), _ranked("B", "b", 0.5, [])], diseases, bg)["stop"] == \
        "nothing_left_to_assess"
    assert next_exams([_ranked("A", "a", 1.0, ["a2"])], diseases, bg)["stop"] == "one_hypothesis"


def test_the_rapid_part_starts_from_what_the_reading_found_too():
    """15 December 2026: the findings of the case's graph the diagnosis must account for reach the rapid part."""
    from types import SimpleNamespace

    from melampo.reasoning.clinical_pipeline import _findings_for_candidates

    graph = cg.CaseGraph("c")
    for fid, name, polarity, problem, when in (("f1", "pulmonary nodule", cg.AFFIRMED, "yes", "current"),
                                                ("f2", "pleural effusion", cg.NEGATED, "yes", "current"),
                                                ("f3", "surgical clips", cg.AFFIRMED, "no", "current"),
                                                ("f4", "old fracture", cg.AFFIRMED, "possible", "past")):
        graph.findings.append(cg.Finding(fid, "note", name, cg.Provenance("note", name), polarity=polarity,
                                         problem=problem, temporality=when, details={"name": name}))
    case = SimpleNamespace(provenance={"case_graph": graph.as_dict()})
    assert _findings_for_candidates({"findings": ["cough"]}, case) == ["cough", "pulmonary nodule"]
    assert _findings_for_candidates({}, SimpleNamespace(provenance={})) == []
