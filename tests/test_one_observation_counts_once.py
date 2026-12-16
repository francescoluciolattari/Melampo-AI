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

