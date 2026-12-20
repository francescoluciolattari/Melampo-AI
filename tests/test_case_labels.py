"""A manifestation in words meets the case through the case's own findings (19 December 2026)."""

from melampo.clinical import case_graph as cg
from melampo.memory.profile_library import ProfileLibrary
from melampo.reasoning import case_diagnosis as cd
from melampo.reasoning import likelihood_ranking as lr

OBO = """[Term]
id: HP:0000118
name: Phenotypic abnormality

[Term]
id: HP:0000256
name: Macrocephaly
synonym: "Large head circumference" EXACT []
synonym: "Big head" BROAD layperson []
is_a: HP:0000118

[Term]
id: HP:0001250
name: Seizure
synonym: "Seizures" EXACT []
is_a: HP:0000118
"""


def _below(tmp_path):
    (tmp_path / "hp.obo").write_text(OBO)
    return cd.hpo_below(str(tmp_path / "hp.obo"))


def _library():
    words_only = cg.Disease("MONDO:1", "candidate_diseases", "d1", "test", manifestations=[
        cg.Manifestation("m1", "big heads"), cg.Manifestation("m2", "tongue tremor")])
    coded = cg.Disease("MONDO:2", "candidate_diseases", "d2", "test", manifestations=[
        cg.Manifestation("m3", "Seizure", concept=cg.Concept("HPO", "HP:0001250"))])
    lib = ProfileLibrary()
    lib.add(words_only)
    lib.add(coded)
    return lib


def _graph():
    g = cg.CaseGraph("c1")
    g.findings.append(cg.Finding("f1", "case", "Macrocephaly", cg.Provenance("case", "Macrocephaly"),
                                 concept=cg.Concept("HPO", "HP:0000256")))
    return g


def test_the_labels_are_the_name_and_every_synonym(tmp_path):
    below = _below(tmp_path)
    assert {cd.label_key("Macrocephaly"), cd.label_key("Large head circumference"), cd.label_key("Big head")} <= below.labels(
        "HP:0000256")


def test_a_manifestation_in_words_takes_the_code_of_the_case_finding_it_names(tmp_path, monkeypatch):
    monkeypatch.setattr(cd, "CASE_LABELS", True)
    lib = _library()
    view, changed = cd.coded_by_case(lib, _graph(), _below(tmp_path))
    assert [new.disease_id for _, new in changed] == ["MONDO:1"]
    m1, m2 = view.profiles["MONDO:1"].manifestations
    assert m1.concept.curie == "HP:0000256" and m2.concept is None
    assert lib.profiles["MONDO:1"].manifestations[0].concept is None      # the shared library is untouched
    bg = lr.background(lib.profiles.values())
    assert lr.background_replacing(bg, 2, changed) == lr.background(view.profiles.values())


def test_adopted_and_without_effect_when_switched_off(tmp_path, monkeypatch):
    assert cd.CASE_LABELS
    monkeypatch.setattr(cd, "CASE_LABELS", False)
    lib = _library()
    assert cd.coded_by_case(lib, _graph(), _below(tmp_path)) == (lib, [])


def test_the_bench_counts_wrong_and_false_matches_and_sets_aside_the_seen_corpus(tmp_path):
    import importlib.util
    import json
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("case_label_bench", root / "scripts" / "case_label_bench.py")
    bench = importlib.util.module_from_spec(spec)
    sys.modules["case_label_bench"] = bench
    spec.loader.exec_module(bench)
    (tmp_path / "hp.obo").write_text(OBO)
    (tmp_path / "c" / "GSC").mkdir(parents=True)
    (tmp_path / "c" / "GSC" / "1").write_text("[0::5]\tHP_0000256 | big head\n")
    (tmp_path / "c" / "ID68").mkdir(parents=True)
    (tmp_path / "c" / "ID68" / "a.txt").write_text(
        "d1\t0\t8\tbig heads\tPhenotype\tHP:0000256\n"
        "d1\t9\t17\tseizures\tPhenotype\tHP:0001250\n"
        "d2\t0\t8\tseizure\tPhenotype\tHP:0001250\n")
    assert bench.main(["--hpo", str(tmp_path / "hp.obo"), "--corpora", str(tmp_path / "c"),
                       "--out", str(tmp_path / "out")]) == 0
    s = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert s["corpora"]["GSC"]["seen_before"] and not s["corpora"]["ID68"]["seen_before"]
    assert s["unseen"]["mentions"] == 3 and s["unseen"]["errors"] == 0
    assert s["corpora"]["ID68"]["right_term_present"] == {"correct": 3}
    pools = s["opposite_direction"]
    assert set(pools) == {"100", "500", "2000"} and pools["500"]["errors"] == 0


def test_a_finding_in_words_takes_the_code_of_the_one_manifestation_of_the_first_hypotheses(tmp_path):
    below = _below(tmp_path)
    g = cg.CaseGraph("c2")
    g.findings.append(cg.Finding("f1", "case", "seizures", cg.Provenance("case", "seizures")))
    g.findings.append(cg.Finding("f2", "case", "tongue tremor", cg.Provenance("case", "tongue tremor")))
    lib = _library()
    coded = cd.code_findings(g, [lib.profiles["MONDO:2"]], below)
    assert coded == [{"finding": "f1", "words": "seizures", "code": "HP:0001250"}]
    assert g.findings[0].concept.curie == "HP:0001250" and g.findings[0].words == "seizures"
    assert g.findings[0].details["concept_from"].startswith("case_labels")
    assert g.findings[1].concept is None


def test_diagnose_codes_the_findings_in_words_then_runs_once(tmp_path):
    below = _below(tmp_path)
    g = cg.CaseGraph("c3")
    g.findings.append(cg.Finding("f0", "case", "Macrocephaly", cg.Provenance("case", "Macrocephaly"),
                                 concept=cg.Concept("HPO", "HP:0000256")))
    g.findings.append(cg.Finding("f1", "case", "seizures", cg.Provenance("case", "seizures")))
    lib = ProfileLibrary()
    lib.add(cg.Disease("MONDO:3", "candidate_diseases", "d3", "test", manifestations=[
        cg.Manifestation("m4", "Macrocephaly", concept=cg.Concept("HPO", "HP:0000256")),
        cg.Manifestation("m5", "Seizure", concept=cg.Concept("HPO", "HP:0001250"))]))
    out = cd.diagnose(g, lib, below=below)
    # the coded finding brings the hypothesis; the finding in words takes the code of one of its manifestations
    assert out["coded_findings"] == [{"finding": "f1", "words": "seizures", "code": "HP:0001250"}]
    assert out["ranking"][0]["words"] == "d3"
