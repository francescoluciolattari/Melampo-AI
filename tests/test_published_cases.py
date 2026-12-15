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


def test_the_october_path_goes_only_if_it_is_not_better_on_the_same_cases():
    def row(path, october):
        return {"status": "evaluated", "case_diagnosis_status": "ok", "rank_case_diagnosis": path,
                "rank_october": october}

    even = pc.summary([row(1, None), row(None, 2), row(2, 2)])
    assert even["top1"]["hits"] == 1 and even["october_comparison"]["remove_october_path"] is True
    october_wins = pc.summary([row(None, 1)] * 12 + [row(1, 1)])
    assert october_wins["october_comparison"]["october_path_better"] is True
    assert october_wins["october_comparison"]["remove_october_path"] is False
    assert pc.summary([])["october_comparison"]["remove_october_path"] is False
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
