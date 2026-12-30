"""ModelRouter: whether a payload is a new case, more data for a pending one, or a confirmation."""

from melampo.orchestration.model_router import ModelRouter
from melampo.training.nexus_candidate_store import NexusCandidateStore


def _router():
    return ModelRouter(candidate_store=NexusCandidateStore())


# --------------------------------------------------------------------------
# pick_pending_case: the same route_payload() check, just callable
# standalone from D1 rather than imported directly
# --------------------------------------------------------------------------


def test_pick_pending_case_recognises_a_brand_new_case():
    decision = _router().pick_pending_case({"case_id": "new-case"})
    assert decision.action == "new_case"


def test_pick_pending_case_finds_a_case_already_pending():
    store = NexusCandidateStore()
    store.create_candidate(
        payload={"case_context": {"case_id": "case-1", "report_text": "initial"}},
        case_id="case-1",
        learning_status="needs_review",
    )
    router = ModelRouter(candidate_store=store)

    decision = router.pick_pending_case(
        {"case_id": "case-1", "report_text": "follow-up"}
    )

    assert decision.action == "merge_and_rerun"
