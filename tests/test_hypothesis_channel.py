"""The channel of the hypotheses: open only when the differential is unclear, and never evidence."""

import pytest

from melampo.training.hypothesis_channel import (
    HYPOTHESIS_ROLE,
    HypothesisChannel,
    HypothesisEnvelope,
    assert_not_evidence,
)


def test_hypothesis_channel_stays_closed_when_the_differential_has_converged():
    channel = HypothesisChannel()
    result = channel.open_for(
        [HypothesisEnvelope(label="atypical_presentation", novelty_score=0.8)],
        unclear=False,
    )
    assert result["channel_open"] is False
    assert result["hypotheses"] == []


def test_hypothesis_channel_opens_under_high_indeterminacy():
    channel = HypothesisChannel(max_hypotheses=2)
    result = channel.open_for(
        [
            HypothesisEnvelope(label="alt_a", novelty_score=0.3),
            HypothesisEnvelope(label="alt_b", novelty_score=0.9),
            HypothesisEnvelope(label="alt_c", novelty_score=0.6),
        ],
        unclear=True,
    )

    assert result["channel_open"] is True
    assert [item["label"] for item in result["hypotheses"]] == ["alt_b", "alt_c"]
    for hypothesis in result["hypotheses"]:
        assert hypothesis["role"] == HYPOTHESIS_ROLE
        assert hypothesis["usable_as_evidence"] is False
        assert hypothesis["learning_status"] == "candidate"


def test_hypotheses_cannot_cross_into_the_evidence_path():
    hypothesis = HypothesisEnvelope(
        label="alt_a", novelty_score=0.5
    ).as_exclusion_hypothesis()
    with pytest.raises(ValueError):
        assert_not_evidence([hypothesis])

    assert_not_evidence([{"record_id": "report_1:0-20", "text": "a passage", "grounding_score": 0.6}])
