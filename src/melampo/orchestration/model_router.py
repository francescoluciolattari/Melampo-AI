"""Whether a payload is a new case, more data for a case already pending, or the confirmation of one.

Until 30 December 2026 it also chose how many "reasoning paths" a case needed (one shot, dual path, dual path with an
extended budget, by its discordances, its declared severity and its number of findings): the second path was a
recursive search inside the documents, by two models of its own, that no configuration ever ran on a patient. What is
in contrast is now read again during the reading, by the two interpreters of every text (``reading.second_look``): a
contrast is a reason to look again wherever it is found, whatever the case's severity or size, so nothing is left to
choose here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..training.nexus_candidate_store import NexusCandidateStore
from ..training.pending_case_router import RoutingDecision, route_payload


@dataclass
class ModelRouter:
    """Whether a payload is a new case, more data for a pending one, or a confirmation."""

    candidate_store: NexusCandidateStore
    graph: Any = None
    password: str | None = None

    def pick_pending_case(self, payload: dict[str, Any]) -> RoutingDecision:
        """Whether this payload is new, more data for a pending case, or a confirmation -- callable early.

        It needs nothing but the payload and the candidate store, so it runs at the very start of
        clinical_pipeline.run(), before anything is read.

        self.graph/self.password, when configured, let route_payload()
        fall back to patient-identifier matching (fiscal code, or
        name+surname+date+diagnostic question together) when case_id is
        absent or matches nothing -- see patient_matching.py. Without
        them, matching stays case_id-only, exactly as before that
        capability existed.
        """
        return route_payload(
            payload, self.candidate_store, graph=self.graph, password=self.password
        )
