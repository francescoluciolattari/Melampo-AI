from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..models.specialist_adapters import ClaudeCritiqueAdapter
from .model_capability_registry import ModelCapabilityRegistry


def _capability(registry: ModelCapabilityRegistry, name: str) -> dict[str, Any]:
    try:
        return registry.get(name).describe()
    except KeyError:
        return {"name": name, "status": "capability_not_registered"}


@dataclass(slots=True)
class SpecialistRuntime:
    """The external critic of the result, disabled by default: never a hidden network call, never final.

    15 December 2026: the specialists' signals to the four areas (Pillar-0 on the volume, Gemma 4 on the text)
    were removed with the areas; the adapters themselves stay in ``models.specialist_adapters``.
    """

    registry: ModelCapabilityRegistry = field(
        default_factory=ModelCapabilityRegistry.build_default
    )
    critic_adapter: ClaudeCritiqueAdapter = field(default_factory=ClaudeCritiqueAdapter)

    def external_critique(
        self,
        diagnostic_result: dict[str, Any],
        literature_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        response = self.critic_adapter.critique(
            diagnostic_result=diagnostic_result,
            literature_context=literature_context,
        )
        return {
            "capability": _capability(self.registry, "Claude Healthcare/Life Sciences"),
            "response": response.as_dict(),
            "external_critic_is_final_arbiter": False,
            "hidden_network_call": False,
            "governance": {
                "external_critic_only": True,
                "final_authority": "MelampoDiagnosticOrchestrator",
                "human_review_before_clinical_use": True,
            },
        }
