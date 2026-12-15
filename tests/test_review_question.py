"""The question a person is asked, complete in itself (1 November 2026): its kind, the sentence and the structure,
the closed answers, the system's readings kept for after the answer, what an answer means and how it is stored."""

import pytest

from melampo.memory.review_question import ASIDE, KEEP, OPEN, STATEMENTS, Question, decide, review_record

# 15 December 2026: the questions of a structure were written by the reader before the one procedure, removed with
# it; a question kept in a case folder is still answered and stored the same way


def _question():
    sentence = "Some enlarged nodes are evident along the aortic arch"
    options = [{"code": code, "label_it": v[0], "label_en": v[1], "needs_text": v[4]} for code, v in STATEMENTS.items()]
    return Question(id="q1", kind="reference_or_finding", report="r1", language="en", sentence=sentence,
                    mention="aortic arch", start=sentence.index("aortic arch"), structure="aorta",
                    structure_name="aorta", exam="CT of the chest", section="Findings",
                    question_it="Che cosa dice questa frase della struttura «aorta»?",
                    question_en="What does this sentence say of \"aorta\"?", options=options,
                    system={"verdict": "unsure", "reader": "landmark",
                            "models": {"m": {"linked": "reference", "answer": "no"}}})


def test_the_question_is_complete_in_itself():
    q = _question()
    assert "aorta" in q.question_it and q.exam == "CT of the chest"
    assert q.sentence[q.start:q.start + len(q.mention)] == "aortic arch"
    assert [o["code"] for o in q.options] == list(STATEMENTS)
    assert all(o["label_it"] and o["label_en"] for o in q.options)
    # the system's readings are kept, and not shown before the answer
    assert q.system["reader"] == "landmark" and "system" not in q.for_the_person()


def test_what_an_answer_means():
    q = _question()
    assert decide(q, "involved")["outcome"] == KEEP
    assert decide(q, "history")["statement"] == "history"
    got = decide(q, "reference", "lymph nodes")
    assert got["outcome"] == ASIDE and got["of"] == "lymph nodes"
    assert decide(q, "cannot_say")["outcome"] == OPEN
    with pytest.raises(ValueError):
        decide(q, "reference")                      # of what, then?
    with pytest.raises(ValueError):
        decide(q, "maybe")


def test_the_answer_is_a_review_record_that_can_teach_once_confirmed():
    q = _question()
    record = review_record(q, "reference", "dr-a", "lymph nodes", pseudonymised=True)
    assert record.problems() == [] and record.roles == ["landmark"] and record.site
    assert record.system["answer"] == "reference" and record.system["of"] == "lymph nodes"
    assert not record.confirmed
    record.confirmed_by = "dr-b"
    assert record.confirmed
    other = review_record(q, "other_structure", "dr-a", "subclavian artery", pseudonymised=True)
    assert other.structure == "subclavian artery"
    assert review_record(q, "cannot_say", "dr-a", pseudonymised=True).problems() == []


