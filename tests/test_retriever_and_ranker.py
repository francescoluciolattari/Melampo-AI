from melampo.memory.retriever import MemoryRetriever
from melampo.models.evidence_ranker import EvidenceRanker


def test_an_empty_memory_gives_no_evidence_and_says_so():
    """15 December 2026: the three made-up fallback items are gone -- nothing in the result is invented."""
    result = MemoryRetriever().retrieve("CT shows pulmonary lesion in a smoker")
    assert result["status"] == "no_retrieval_evidence"
    assert result["focus"] == "visual_diagnostic"
    assert result["evidence"] == [] and result["evidence_count"] == 0
    assert result["retrieval_quality"]["memory_backed"] is False
    assert result["retrieval_quality"]["fallback_used"] is False


def test_the_ranker_orders_what_the_memory_holds():
    class Memory:
        def search(self, query, limit, required_status=None, filters=None):
            return [{"text": "a", "score": 0.4}, {"text": "b", "score": 0.9}]

    result = MemoryRetriever(memory_store=Memory()).retrieve("dyspnoea")
    assert result["status"] == "grounded_retrieval_ready" and result["evidence_count"] == 2
    ranked = EvidenceRanker().rank(result["evidence"])
    assert ranked[0]["rank"] == 1 and ranked[0]["weight"] >= ranked[-1]["weight"]
