"""The research partition (18 December 2026): what it adds to a bench, and nothing twice."""

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_only_what_a_text_states_beyond_the_curated_layer_joins_the_bench(tmp_path):
    rp = _script("research_profiles")
    hpo = {"source": "HPO annotations", "id": "OMIM:1"}
    text = {"source": "PubMed abstract", "pmid": "9", "licence": "PubMed abstract (publisher's copyright)"}
    review = {"profiles": [
        {"disease_id": "MONDO:1", "words": "d", "manifestations": [
            {"manifestation_id": "HP:1", "words": "a", "concept": {"code": "HP:1"}, "citations": [hpo, text]},
            {"manifestation_id": "HP:2", "words": "b", "concept": {"code": "HP:2"}, "citations": [text]},
            {"manifestation_id": "HP:3", "words": "c", "concept": {"code": "HP:3"}, "citations": [hpo]}]},
        {"disease_id": "MONDO:2", "words": "e", "manifestations": [
            {"manifestation_id": "HP:3", "words": "c", "concept": {"code": "HP:3"}, "citations": [hpo]}]}]}
    (tmp_path / "p.json").write_text(json.dumps(review))
    assert rp.main(["--review", str(tmp_path / "p.json"), "--to", str(tmp_path / "lib" / "research.json")]) == 0
    out = json.loads((tmp_path / "lib" / "research.json").read_text())["profiles"]
    assert [p["disease_id"] for p in out] == ["MONDO:1"]
    assert [m["manifestation_id"] for m in out[0]["manifestations"]] == ["HP:2"]
    assert out[0]["manifestations"][0]["citations"] == [text]
    assert out[0]["partition"] == "research"


def test_the_research_profiles_join_the_curated_ones_of_the_same_disease(tmp_path):
    from melampo.memory.profile_library import ProfileLibrary

    lib = tmp_path / "profiles"
    lib.mkdir()
    (lib / "curated.json").write_text(json.dumps({"profiles": [{"disease_id": "MONDO:1", "words": "d", "branch": "candidate_diseases", "origin": "t",
        "manifestations": [{"manifestation_id": "HP:1", "words": "a", "concept": {"system": "HP", "code": "HP:1"},
                            "citations": [{"source": "HPO annotations"}]}]}]}))
    (lib / "research.json").write_text(json.dumps({"profiles": [{"disease_id": "MONDO:1", "words": "d", "branch": "candidate_diseases", "origin": "t",
        "manifestations": [{"manifestation_id": "HP:2", "words": "b", "concept": {"system": "HP", "code": "HP:2"},
                            "citations": [{"source": "PubMed abstract", "pmid": "9"}]}]}]}))
    profile = ProfileLibrary.load(lib).profiles["MONDO:1"]
    assert sorted(m.concept.code for m in profile.manifestations) == ["HP:1", "HP:2"]


def test_a_text_is_read_for_a_disease_only_when_its_title_names_it():
    from melampo.memory.literature_connectors import title_names

    assert not title_names("Consensus clinical management guidelines for Niemann-Pick disease type C.",
                           ["Niemann-Pick disease type A"])
    assert title_names("Seven novel mutations of the SMPD1 gene in four Chinese patients with Niemann-Pick disease "
                       "type A and prenatal diagnosis", ["Niemann-Pick disease type A"])
    assert title_names("Antenatal diagnosis of Hurler's syndrome.", ["Hurler syndrome"])
    assert title_names("Niemann-Pick disease, type A: a review", ["Niemann-Pick disease type A"])
    assert not title_names("Mucopolysaccharidosis type II", ["mucopolysaccharidosis type I"])
