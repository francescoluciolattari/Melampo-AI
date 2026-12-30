"""What the safety rails accept as the provenance of a piece of evidence; what a retrieval says of its coverage."""

from melampo.memory.retriever import MemoryRetriever
from melampo.safety.rails import ClinicalSafetyRails


def _offset_evidence(record_id: str | None, *, source: str = "clinical_note") -> dict:
    item = {
        "text": "documented fragment",
        "source": source,
        "grounding_score": 0.7,
        "provenance": {"document_id": "note_1", "char_start": 0, "char_end": 40},
    }
    if record_id:
        item["record_id"] = record_id
    return item


def test_a_retrieval_says_what_its_coverage_is_of():
    payload = MemoryRetriever().retrieve("dyspnoea")
    assert payload["retrieval_quality"]["coverage_basis"] in {"topk_ratio", "not_applicable"}


def test_rails_accept_character_offsets_as_provenance():
    rails = ClinicalSafetyRails()
    decision = rails.evaluate_retrieval([_offset_evidence(None)])
    assert "retrieval_provenance_below_threshold" not in decision.reasons
    assert decision.metadata["provenance_fraction"] == 1.0


def test_rails_still_reject_evidence_without_any_trace():
    rails = ClinicalSafetyRails()
    decision = rails.evaluate_retrieval(
        [{"text": "no trace at all", "source": "clinical_note"}]
    )
    assert "retrieval_provenance_below_threshold" in decision.reasons


def test_rails_still_recognise_legacy_record_id_and_page_traces():
    rails = ClinicalSafetyRails()
    legacy = [
        {"text": "a", "source": "note", "record_id": "abc"},
        {"text": "b", "source": "note", "metadata": {"page": 3}},
        {"text": "c", "source": "note", "metadata": {"section": "history"}},
    ]
    decision = rails.evaluate_retrieval(legacy)
    assert decision.metadata["provenance_fraction"] == 1.0


def test_rails_still_flag_synthetic_candidates_used_as_fact():
    rails = ClinicalSafetyRails()
    synthetic = [
        {
            "text": "generated alternative",
            "source": "synthetic_nexus_candidate",
            "record_id": "cand_1",
            "learning_status": "candidate",
            "metadata": {"source_type": "synthetic_nexus_candidate"},
        }
    ]
    decision = rails.evaluate_retrieval(synthetic)
    assert any("synthetic" in reason for reason in decision.reasons)
