from dataclasses import dataclass

from .decision_trace import DecisionTrace
from .pipeline_state import PipelineState
from .policy_stack import PolicyStack


@dataclass
class PipelineCoordinator:
    """The policy of the case and its trace.

    16 December 2026: the differential it ranked (``DifferentialEngine``, the October path) was removed after the
    evaluation on published cases (VALIDATION, 2026-12-16); the diagnosis is ``case_diagnosis``'s ranking.
    """

    policy_stack: PolicyStack

    def run(self, case_id: str, evidence: list, signals: dict | None = None) -> dict:
        state = PipelineState(case_id=case_id, evidence=list(evidence))
        policy = self.policy_stack.evaluate(signals)
        state.abstain = policy["abstain"]
        state.escalate = policy["escalate"]
        state.reasons = list(policy["reasons"])
        state.flags = list(policy["flags"])

        trace = DecisionTrace()
        trace.add_kv("case", case_id)
        trace.add_kv("evidence_count", len(evidence))
        trace.add_kv("policy_band", policy.get("decision_band", "clear"))

        return {
            "state": state,
            "state_summary": state.summary(),
            "policy": policy,
            "trace": trace.dump(),
        }
