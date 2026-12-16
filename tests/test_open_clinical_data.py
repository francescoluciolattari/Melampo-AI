import json
from pathlib import Path

from melampo.prototype import run_prototype_case


def test_synthetic_open_clinical_case_runs_through_prototype():
    example_path = Path("examples/open_clinical_case_chest_xray_synthetic.json")
    payload = json.loads(example_path.read_text(encoding="utf-8"))
    assert payload["provenance"]["contains_real_patient_data"] is False

    result = run_prototype_case(payload, runtime_profile="local_research")
    assert result["status"] == "completed"
    assert result["case_id"] == "open-synthetic-cxr-001"
    # 16 December 2026: no profiles on this machine, so no differential -- and the October path's placeholder
    # hypotheses and actions are gone with it
    assert result["top_hypothesis"] == {} and result["exams_to_propose"] == []
    assert result["runtime"]["config"]["runtime_profile"] == "local_research"
