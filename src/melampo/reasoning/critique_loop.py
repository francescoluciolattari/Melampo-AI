from dataclasses import dataclass


@dataclass
class CritiqueLoop:
    """Warnings and suggestions on the case: discordances of the reading, a boundary case, an escalation.
    (16 December 2026: the actions and contradiction profiles of the October path's differential were removed
    with it; the exams to propose are case_diagnosis's, by expected information.)"""

    config: object
    logger: object

    def review(self, draft: dict) -> dict:
        discordances = (
            draft.get("discordances", {}) if isinstance(draft, dict) else {}
        )
        nexus = draft.get("nexus", {}) if isinstance(draft, dict) else {}
        coordinated = draft.get("coordinated", {}) if isinstance(draft, dict) else {}
        discordance_count = int((discordances or {}).get("count", 0) or 0)
        escalate = (
            bool(coordinated.get("policy", {}).get("escalate", False))
            if isinstance(coordinated, dict)
            else False
        )

        warnings = []
        if discordance_count:
            warnings.append("discordances_in_the_reading")
        if nexus.get("rehearsal_profile", {}).get("boundary_case_hint", False):
            warnings.append("boundary_case_review")

        suggestions = []
        if "discordances_in_the_reading" in warnings:
            suggestions.append("recheck multimodal consistency")
        if escalate:
            suggestions.append("escalate to expert review")
        if not suggestions:
            suggestions.append("proceed with monitored interpretation")

        return {
            "status": "reviewed",
            "warnings": warnings,
            "suggestions": suggestions,
            "draft": draft,
        }
