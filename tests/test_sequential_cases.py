"""The whole diagnostic path revealed step by step (16 December 2026): presentation, exams asked, gatekeeper."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sequential_cases", ROOT / "scripts/sequential_cases.py")
sq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sq)

UP = {"HP:3": {"HP:2", "HP:1"}, "HP:2": {"HP:1"}}


def up(term):
    return UP.get(term, set())


def feature(code, label, excluded=False, age=None, klass=None):
    f = {"type": {"id": code, "label": label}}
    if excluded:
        f["excluded"] = True
    if age:
        f["onset"] = {"age": {"iso8601duration": age}}
    if klass:
        f["onset"] = {"ontologyClass": {"id": klass}}
    return f


def test_the_presentation_is_the_earliest_onset_and_every_absence_is_hidden():
    p = {"phenotypicFeatures": [feature("HP:7", "late", age="P4Y"), feature("HP:8", "early", age="P2M"),
                                feature("HP:9", "no onset"), feature("HP:5", "absent", excluded=True)]}
    shown, hidden = sq.split(p)
    assert shown == [("HP:8", "early", False)]
    assert ("HP:5", "absent", True) in hidden and len(hidden) == 3


def test_without_onsets_the_first_third_is_shown():
    p = {"phenotypicFeatures": [feature(f"HP:{i}", f"f{i}") for i in range(10, 17)]}
    shown, hidden = sq.split(p)
    assert [s[0] for s in shown] == ["HP:10", "HP:11", "HP:12"] and len(hidden) == 4


def test_the_gatekeeper_answers_only_with_what_the_case_holds():
    hidden = [("HP:3", "focal seizure", False), ("HP:2", "seizure", True)]
    # asked for "seizure": the patient's own, more specific finding
    assert sq.answer("HP:2", hidden, up) == [("HP:3", "focal seizure", False)]
    # an absence of "seizure" answers an exam of "focal seizure", never the other way round
    assert sq.answer("HP:3", [("HP:2", "seizure", True)], up) == [("HP:2", "seizure", True)]
    assert sq.answer("HP:2", [("HP:3", "focal seizure", True)], up) == []
    assert sq.answer("HP:9", hidden, up) == []


def test_the_genetic_result_puts_its_diseases_first_and_removes_nothing():
    ranking = [{"disease": "cand:a"}, {"disease": "cand:b"}, {"disease": "cand:c"}]
    profile_of = {"cand:a": "MONDO:1", "cand:b": "MONDO:2", "cand:c": "MONDO:3"}
    one = lambda d: {d}  # noqa: E731
    assert sq.positions(ranking, "MONDO:3", profile_of, one) == (3, 3)
    assert sq.positions(ranking, "MONDO:3", profile_of, one, first={"MONDO:3"}) == (1, 1)
    assert sq.positions(ranking, "MONDO:1", profile_of, one, first={"MONDO:3"}) == (2, 2)


def test_the_causative_gene_is_read_from_the_interpretation(tmp_path):
    p = {"interpretations": [{"diagnosis": {"genomicInterpretations": [
        {"interpretationStatus": "CAUSATIVE", "variantInterpretation": {
            "variationDescriptor": {"geneContext": {"symbol": "SNUPN"}}}}]}}]}
    assert sq.genes(p) == ["SNUPN"]
    (tmp_path / "g.txt").write_text("ncbi_gene_id\tgene_symbol\tassociation_type\tdisease_id\tsource\n"
                                    "NCBIGene:1\tSNUPN\tMENDELIAN\tOMIM:620793\tx\n")
    assert sq.gene_diseases(tmp_path / "g.txt", {"OMIM:620793": "MONDO:9"}) == {"SNUPN": {"MONDO:9"}}


def test_the_coverage_is_the_share_of_the_observed_features_the_profile_describes():
    from melampo.clinical import case_graph as cg

    profile = cg.Disease("MONDO:1", "candidate_diseases", "d", "x", manifestations=[
        cg.Manifestation("m1", "seizure", concept=cg.Concept("HPO", "HP:2", "seizure"))])
    p = {"phenotypicFeatures": [feature("HP:3", "focal seizure"), feature("HP:1", "abnormality"),
                                feature("HP:9", "other"), feature("HP:8", "absent", excluded=True)]}
    # focal seizure is below the profile's seizure, the abnormality above it, the other is not described
    assert sq.coverage(p, profile, up) == 2 / 3
