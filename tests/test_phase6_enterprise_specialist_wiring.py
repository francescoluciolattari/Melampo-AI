from melampo.orchestration.specialist_runtime import SpecialistRuntime
from melampo.reasoning.diagnostic_result import (
    DiagnosticResult,
    IntuitionSummary,
    NexusSummary,
)


def test_the_external_critic_is_safe_by_default():
    """15 December 2026: only the external critic is left in the runtime; the specialists' area signals went
    with the four areas."""
    critique = SpecialistRuntime().external_critique({"result_label": "abstain_or_escalate"})
    assert critique["external_critic_is_final_arbiter"] is False
    assert critique["response"]["status"] == "not_called"
    assert critique["hidden_network_call"] is False
    assert not hasattr(SpecialistRuntime(), "radiology_signal")


def test_diagnostic_result_serializes_enterprise_contract():
    result = DiagnosticResult(
        case_id="case-1",
        result_label="abstain_or_escalate",
        top_hypothesis={"label": "none", "score": 0.0},
        differential=[],
        intuition=IntuitionSummary(),
        discordances={"count": 1, "kinds": {"card": 1}},
        support={},
        policy={"abstain": True, "reasons": ["test"]},
        critique={},
        nexus=NexusSummary(),
        model_capability_decision_record={"strategy": "test"},
        audit_trace={},
    ).as_dict()

    assert result["schema_version"] == "diagnostic_result.v3"
    assert result["discordances"]["count"] == 1
    assert "melampo_metrics" not in result
    assert result["audit_trace"]["final_authority"] == "MelampoDiagnosticOrchestrator"
    assert result["audit_trace"]["external_models_are_not_final_arbiters"] is True
    assert "not a validated medical device" in result["audit_trace"]["clinical_warning"]
    assert (
        result["nexus"]["promotion_policy"]["automatic_clinical_promotion_allowed"]
        is False
    )
