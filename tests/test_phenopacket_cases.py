"""The diagnostic path on Phenopacket Store (15 December 2026): coded published cases, no model, no circularity."""

import importlib.util
import json
import zipfile
from pathlib import Path

from melampo.clinical import case_graph as cg

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("phenopacket_cases", ROOT / "scripts/phenopacket_cases.py")
pp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pp)


def packet(pid, disease, *feats, pmid="PMID:1"):
    return {"id": pid, "phenotypicFeatures": [{"type": {"id": c, "label": label}, **({"excluded": True} if ex else {})}
                                              for c, label, ex in feats],
            "interpretations": [{"diagnosis": {"disease": {"id": disease, "label": "x"}}}],
            "metaData": {"externalReferences": [{"id": pmid}]}}


def test_the_case_holds_the_features_and_never_the_diagnosis(tmp_path):
    p = packet("P1", "OMIM:152700", ("HP:0001369", "Arthritis", False), ("HP:0001945", "Fever", True))
    graph = pp.graph_of(p)
    assert [(f.concept.code, f.polarity) for f in graph.findings] == [("HP:0001369", cg.AFFIRMED),
                                                                      ("HP:0001945", cg.NEGATED)]
    assert graph.diseases == [] and "152700" not in json.dumps(graph.as_dict())
    archive = tmp_path / "all.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("0.1/a/P1.json", json.dumps(p))
        z.writestr("0.1/a/P2.json", json.dumps(packet("P2", "OMIM:152700", ("HP:0001369", "Arthritis", False),
                                                      pmid="PMID:2")))
        z.writestr("0.1/b/P3.json", json.dumps(packet("P3", "OMIM:100100", ("HP:0001369", "Arthritis", False))))
    items = pp.packets(archive)
    assert sorted({x for i in items for x in pp.pmids(i)}) == ["PMID:1", "PMID:2"]
    # one phenopacket per disease, the first by its id; the order of the diseases by the fixed seed
    assert sorted(p["id"] for p in pp.sample(items, 0)) == ["P1", "P3"] and len(pp.sample(items, 1)) == 1


def test_an_omim_id_goes_to_the_one_mondo_disease_that_cross_references_it():
    m = pp.to_mondo({"MONDO:1": {"OMIM:152700", "Orphanet:536"}, "MONDO:2": {"OMIM:9"}, "MONDO:3": {"OMIM:9"}})
    assert m == {"OMIM:152700": "MONDO:1", "ORPHA:536": "MONDO:1"}


def test_the_annotations_read_leave_out_the_stores_publications(tmp_path, capsys):
    (tmp_path / "p.txt").write_text("PMID:1\n")
    (tmp_path / "a.hpoa").write_text("#x\ndatabase_id\tn\tq\th\tr\nOMIM:1\tx\t\tHP:1\tPMID:1\n"
                                     "OMIM:1\tx\t\tHP:2\tOMIM:1\nOMIM:2\tx\t\tHP:3\tPMID:7;PMID:1\n")
    assert pp.main(["filter-hpoa", "--cases", str(tmp_path), "--hpoa", str(tmp_path / "a.hpoa"),
                    "--exclude", str(tmp_path / "p.txt"), "--to", str(tmp_path / "f.hpoa")]) == 0
    kept = (tmp_path / "f.hpoa").read_text()
    assert "HP:2" in kept and "HP:1" not in kept and "HP:3" not in kept


def test_the_class_of_a_disease_is_its_omim_phenotypic_series():
    from melampo.memory import disease_profiles as dp

    mondo = dp.Terms.from_obo("""[Term]
id: MONDO:10
name: bardet-biedl syndrome
xref: OMIMPS:209900
[Term]
id: MONDO:11
name: bardet-biedl syndrome 1
is_a: MONDO:10
[Term]
id: MONDO:12
name: bardet-biedl syndrome 4
is_a: MONDO:10
[Term]
id: MONDO:20
name: alstrom syndrome
""".splitlines())
    classes = pp.series(mondo)
    assert classes("MONDO:11") == {"MONDO:10"} and classes("MONDO:20") == {"MONDO:20"}
    profile_of = {"cand:a": "MONDO:20", "cand:b": "MONDO:12", "cand:c": "MONDO:11"}
    ranking = [{"disease": "cand:a"}, {"disease": "cand:b"}, {"disease": "cand:c"}]
    # strict: the documented subtype is third; by its series: the sibling subtype is second
    assert pp.class_position(ranking, "MONDO:11", profile_of, classes) == 2
    assert pp.class_position(ranking, "MONDO:20", profile_of, classes) == 1
