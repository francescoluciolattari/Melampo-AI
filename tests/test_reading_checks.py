

def test_what_the_text_itself_puts_in_doubt():
    """15 December 2026, after the review of the output on reports never seen: a report that says a finding present
    and absent, and a sentence with an invisible character where a word is missing."""
    from melampo.reading.checks import discordances

    no = {"name": "adnexal lesion", "state": "absent", "side": "", "subject": "patient", "temporality": "current",
          "quote": "the right ovary revealed no adnexal lesions", "doubts": []}
    yes = {**no, "state": "present", "quote": "the uterine body is effaced by the adnexal lesion", "doubts": []}
    left = {**yes, "name": "pleural effusion", "side": "left", "doubts": []}
    right = {**no, "name": "pleural effusion", "side": "right", "doubts": []}
    assert discordances([no, yes, left, right]) == 2
    assert "report_contradiction" in no["doubts"] and "report_contradiction" in yes["doubts"] and not left["doubts"]
    broken = {"name": "acute bony injury", "state": "present", "quote": "acute bony injury identified", "doubts": []}
    assert discordances([broken], "​ acute bony injury identified") == 1 and broken["doubts"] == ["text_defect"]
