"""Disease profiles from curated sources only (15 December 2026): the HPO annotations and the Disease Ontology,
reached through MONDO's cross-references; no model."""

import importlib.util
import json
from pathlib import Path

from melampo.memory import disease_profiles as dp
from melampo.memory.profile_library import ProfileLibrary

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("curated_profiles", ROOT / "scripts/curated_profiles.py")
cp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cp)

MONDO = """[Term]
id: MONDO:0007915
name: systemic lupus erythematosus
synonym: "SLE" EXACT []
xref: OMIM:152700
xref: Orphanet:536

[Term]
id: MONDO:0000001
name: disease without annotations
xref: OMIM:999999
""".splitlines()
HPO = """[Term]
id: HP:0001369
name: Arthritis

[Term]
id: HP:0002725
name: Systemic lupus erythematosus rash
""".splitlines()
HPOA = ["#description", "database_id\tdisease_name\tqualifier\thpo_id\treference\tevidence\tonset\tfrequency\tsex\t"
        "modifier\taspect\tbiocuration",
        "OMIM:152700\tSLE\t\tHP:0001369\tOMIM:152700\tTAS\t\t\t\t\tP\tHPO:x",
        "ORPHA:536\tSLE\t\tHP:0001369\tORPHA:536\tTAS\t\tHP:0040282\t\t\tP\tORPHA:x",
        "ORPHA:536\tSLE\t\tHP:0002725\tORPHA:536\tTAS\t\tHP:0040283\t\t\tP\tORPHA:x"]


def test_the_profiles_come_from_the_annotations_through_mondo_and_join_the_reviews(tmp_path):
    profiles, names, counts = cp.build(dp.Terms.from_obo(MONDO), dp.Terms.from_obo(HPO), cp.group_hpoa(HPOA), {},
                                       dp.Terms())
    assert counts["diseases"] == 1 and [p["disease_id"] for p in profiles] == ["MONDO:0007915"]
    by_term = {m["manifestation_id"]: m for m in profiles[0]["manifestations"]}
    # two curated sources state arthritis (OMIM and Orphanet): established; the rash has one: reported
    assert by_term["HP:0001369"]["evidence"] == "established" and by_term["HP:0002725"]["evidence"] == "reported"
    assert names["MONDO:0007915"] == ["systemic lupus erythematosus", "SLE"]
    folder = tmp_path / "profiles"
    folder.mkdir()
    (folder / "curated.json").write_text(json.dumps({"profiles": profiles}))
    (tmp_path / "names.json").write_text(json.dumps(names))
    lib = ProfileLibrary.load(folder, tmp_path / "names.json")
    assert lib.find(words="SLE")[0].disease_id == "MONDO:0007915" and lib.version


def test_an_annotation_from_a_case_report_the_evaluation_reads_is_left_out():
    kept = cp.group_hpoa(HPOA + ["OMIM:152700\tSLE\t\tHP:0002725\tPMID:111\tPCS\t\t\t\t\tP\tHPO:x"], {"PMID:111"})
    assert all("PMID:111" not in line for lines in kept.values() for line in lines)
    assert len(kept["OMIM:152700"]) == 1 and len(kept["ORPHA:536"]) == 2
