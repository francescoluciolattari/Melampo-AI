"""Each observation of the case counts once (16 December 2026): a profile listing a term and its ancestors must not
outrank one listing the term alone on the same finding."""

import json

from melampo.clinical import case_graph as cg
from melampo.memory.profile_library import ProfileLibrary
from melampo.reasoning.case_diagnosis import diagnose

ANCESTORS = {"HP:3": {"HP:2", "HP:1"}, "HP:2": {"HP:1"}}


def below(child: str, parent: str) -> bool:
    return parent in ANCESTORS.get(child, set())


def _profile(did, words, terms):
    return cg.Disease(did, cg.HYPOTHESIZED_DISEASES, words, "profile", manifestations=[
        cg.Manifestation(c, n, cg.Concept("HPO", c, n), frequency=0.5) for c, n in terms]).as_dict()


def test_a_term_and_its_ancestors_weigh_as_one_observation(tmp_path):
    broad = _profile("MONDO:1", "broad", [("HP:3", "focal seizure"), ("HP:2", "seizure"), ("HP:1", "nervous system")])
    exact = _profile("MONDO:2", "exact", [("HP:3", "focal seizure")])
    others = [_profile(f"MONDO:{i + 10}", f"d{i}", [("HP:2", "seizure"), ("HP:1", "nervous system")])
              for i in range(10)]
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"profiles": [broad, exact, *others]}))
    graph = cg.CaseGraph("c")
    graph.documents.append(cg.Document("case", "c"))
    graph.findings.append(cg.Finding("f0", "case", "focal seizure", cg.Provenance("case", "focal seizure"),
                                     concept=cg.Concept("HPO", "HP:3", "focal seizure")))
    out = diagnose(graph, ProfileLibrary.load(path), below=below)
    by = {r["words"]: r for r in out["ranking"]}
    weighed = [c for c in by["broad"]["contributions"] if c["state"] == "present" and c["log10_lr"] != 0]
    assert len(weighed) == 1
    assert sum(1 for c in by["broad"]["contributions"] if c["note"] == "the same observation, already counted") == 2
    assert by["broad"]["log10_odds"] == by["exact"]["log10_odds"]


def test_a_general_term_is_as_common_as_the_terms_below_it():
    """The true-path rule (16 December 2026): "phenotypic abnormality", written literally by one profile, looked
    rare and weighed as strong evidence; every profile with a term below it has it too."""
    from melampo.reasoning import likelihood_ranking as lr

    root = _profile("MONDO:1", "root", [("HP:1", "phenotypic abnormality")])
    specific = [_profile(f"MONDO:{i + 10}", f"d{i}", [("HP:3", "focal seizure")]) for i in range(9)]
    profiles = [cg.Disease.from_dict(p) for p in (root, *specific)]
    plain = lr.background(profiles)
    true_path = lr.background(profiles, ancestors=lambda t: ANCESTORS.get(t, set()))
    assert plain["HP:1"] == 0.05 and true_path["HP:1"] == 0.5 and true_path["HP:2"] == 0.45
    assert true_path["HP:3"] == plain["HP:3"]



def test_an_observation_more_general_than_a_manifestation_is_accounted_for_as_lirical_rule_2():
    """16 December 2026: "seizure" in the patient, "focal seizure" in the profile: the disease has seizures at
    least as often as focal ones (the true-path rule); before, the no-match ratio."""
    from melampo.reasoning import likelihood_ranking as lr

    up = lambda t: ANCESTORS.get(t, set())  # noqa: E731
    focal = cg.Disease.from_dict(_profile("MONDO:1", "focal", [("HP:3", "focal seizure")]))
    others = [cg.Disease.from_dict(_profile(f"MONDO:{i + 5}", "x", [("HP:9", "u")])) for i in range(9)]
    bg = lr.background([focal, *others], ancestors=up)
    seen = {"f0": "seizure"}
    got = lr.score(focal, bg, observed=seen, codes={"f0": "HP:2"}, ancestors=up)
    # frequency 0.5 below "seizure", background of "seizure" 0.05: LR 10
    assert round(got.log10_odds, 6) == 1.0 and got.explains == ["f0"]
    assert lr.score(focal, bg, observed=seen).log10_odds == -2.0
    # the other way round stays the finding below the manifestation, weighed by the state, not here
    assert lr.score(others[0], bg, observed=seen, codes={"f0": "HP:2"}, ancestors=up).log10_odds == -2.0


def test_an_annotation_without_frequency_weighs_at_liricals_default_when_present_only():
    """18 December 2026: LIRICAL takes a missing frequency as 100% for an observed finding; an absence of such an
    annotation weighs nothing (100% would make one absence exclude the disease)."""
    from melampo.clinical import case_graph as cg_
    from melampo.reasoning import likelihood_ranking as lr

    m = cg_.Manifestation("m1", "sign", concept=cg_.Concept("HPO", "HP:5", "sign"))
    present = cg_.ManifestationState("m1", cg_.PRESENT, "stated", ["f0"])
    absent = cg_.ManifestationState("m1", cg_.ABSENT, "stated", ["f1"])
    got = lr._contribution(m, present, {"HP:5": 0.1})
    assert abs(got.log10_lr - 1.0) < 0.01 and "LIRICAL" in got.note  # 100% clipped to 0.99
    assert lr._contribution(m, absent, {"HP:5": 0.1}).log10_lr == 0.0
