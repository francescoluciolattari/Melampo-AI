from melampo.reasoning.critique_loop import CritiqueLoop


class _Logger:
    def info(self, *args, **kwargs):
        return None


def test_critique_loop_flags_the_discordances_of_the_reading():
    loop = CritiqueLoop(config=object(), logger=_Logger())
    result = loop.review(
        {
            "discordances": {"count": 2, "kinds": {"card": 2}},
            "nexus": {"rehearsal_profile": {"boundary_case_hint": True}},
            "coordinated": {
                "policy": {"escalate": True},
            },
        }
    )
    assert result["status"] == "reviewed"
    assert "discordances_in_the_reading" in result["warnings"]
    assert "recheck multimodal consistency" in result["suggestions"]
    assert "escalate to expert review" in result["suggestions"]
    assert "boundary_case_review" in result["warnings"]
    # 16 December 2026: the October path's contradiction profiles and prioritized actions went with it
    assert "prioritized_actions" not in result
