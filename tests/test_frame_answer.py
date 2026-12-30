"""Tests for comparing two models' answers by frame slots rather than characters."""

import pytest

from melampo.memory.assertion import POLARITY_AFFIRMED, POLARITY_NEGATED
from melampo.reasoning.frame_answer import (
    FRAME_FINDING,
    FRAME_FREE_TEXT,
    FRAME_MEASUREMENT,
    FRAME_MEDICATION,
    FRAME_SLOTS,
    frame_prompt_instruction,
    normalise_slot_value,
    parse_frame_answer,
)

# --------------------------------------------------------------------------
# The measurement that motivated this module
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# Polarity: Fauconnier's mental spaces, made checkable
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# Unstated slots are gaps, not contradictions
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------


def test_parsing_splits_on_the_separator_in_slot_order():
    parsed = parse_frame_answer(
        FRAME_MEDICATION, f"prednisone | 40 mg | daily | {POLARITY_AFFIRMED}"
    )
    assert parsed.slots["drug"] == "prednisone"
    assert parsed.slots["dose"] == "40 mg"
    assert parsed.slots["frequency"] == "daily"
    assert parsed.slots["polarity"] == POLARITY_AFFIRMED


def test_an_answer_with_too_few_parts_leaves_the_rest_unstated():
    """A model omitting a trailing slot has still answered the ones it
    stated; discarding the whole answer over a formatting slip would throw
    away the information the comparison needs."""
    parsed = parse_frame_answer(FRAME_MEDICATION, "prednisone | 40 mg")
    assert parsed.slots["drug"] == "prednisone"
    assert parsed.slots["frequency"] == ""
    assert parsed.slots["polarity"] == ""


def test_an_answer_with_too_many_parts_drops_the_extras():
    parsed = parse_frame_answer(
        FRAME_FINDING, "embolism | pulmonary | affirmed | extra | more"
    )
    assert set(parsed.slots) == set(FRAME_SLOTS[FRAME_FINDING])


def test_an_empty_answer_parses_to_all_unstated():
    parsed = parse_frame_answer(FRAME_MEDICATION, None)
    assert all(value == "" for value in parsed.slots.values())


def test_normalise_handles_none_and_empty():
    assert normalise_slot_value(None) == ""
    assert normalise_slot_value("   ") == ""


# --------------------------------------------------------------------------
# Free text: the deliberate escape hatch
# --------------------------------------------------------------------------


def test_free_text_frame_keeps_the_whole_answer_in_one_slot():
    """Not every question decomposes into slots; forcing a frame that does
    not fit would get a worse answer, not a better comparison."""
    parsed = parse_frame_answer(
        FRAME_FREE_TEXT, "The family history raises the aortic threshold concern."
    )
    assert (
        parsed.slots["text"]
        == "The family history raises the aortic threshold concern."
    )


# --------------------------------------------------------------------------
# Prompt instructions
# --------------------------------------------------------------------------


def test_the_instruction_names_every_slot_in_order():
    instruction = frame_prompt_instruction(FRAME_MEDICATION)
    for slot in FRAME_SLOTS[FRAME_MEDICATION]:
        assert slot in instruction
    assert (
        instruction.index("drug")
        < instruction.index("dose")
        < instruction.index("frequency")
    )


def test_the_instruction_constrains_polarity_to_the_two_valid_values():
    instruction = frame_prompt_instruction(FRAME_FINDING)
    assert POLARITY_AFFIRMED in instruction
    assert POLARITY_NEGATED in instruction


def test_an_unknown_frame_raises_rather_than_silently_producing_nothing():
    with pytest.raises(ValueError, match="unknown frame"):
        frame_prompt_instruction("not-a-frame")
    with pytest.raises(ValueError, match="unknown frame"):
        parse_frame_answer("not-a-frame", "anything")


# --------------------------------------------------------------------------
# Frame definitions reuse the project's existing vocabulary
# --------------------------------------------------------------------------


def test_polarity_values_come_from_the_assertion_module_not_a_parallel_vocabulary():
    """assertion.py already encodes mental spaces as affirmed/negated;
    defining a second set here would let the two drift apart."""
    from melampo.reasoning.frame_answer import POLARITY_VALUES

    assert POLARITY_VALUES == (POLARITY_AFFIRMED, POLARITY_NEGATED)


def test_every_clinical_frame_carries_a_polarity_slot():
    """A drug named as "not given" is not a near-match for the same drug
    given -- every clinical frame needs the affirmed/negated distinction."""
    for frame in (FRAME_MEDICATION, FRAME_FINDING, FRAME_MEASUREMENT):
        assert "polarity" in FRAME_SLOTS[frame]


def test_the_finding_frame_separates_site_from_finding():
    """The specific fix for the measurement that motivated this module: the
    shared word "pulmonary" must land in its own slot."""
    assert "site" in FRAME_SLOTS[FRAME_FINDING]
    assert "finding" in FRAME_SLOTS[FRAME_FINDING]


# --------------------------------------------------------------------------
# Frame recognition: Fillmore's frame-evoking lexical units
# --------------------------------------------------------------------------


def test_the_two_questions_that_were_falling_through_are_now_recognised():
    """These are the actual FRAME_FREE_TEXT cases from the advanced bench set
    that prompted this analysis -- one extractive, one requiring a link the
    documents never state."""
    from melampo.reasoning.frame_answer import (
        FRAME_ATTRIBUTION,
        FRAME_RELEVANCE,
        recognise_frame,
    )

    assert (
        recognise_frame(
            "What laboratory abnormality supports the imaging impression, and which document reports it?"
        )
        == FRAME_ATTRIBUTION
    )
    assert (
        recognise_frame(
            "Does the family history have any bearing on today's aortic measurement, and why?"
        )
        == FRAME_RELEVANCE
    )


def test_relevance_wins_when_a_question_evokes_both():
    """A question with both an extractive and a relevance half must route to
    relevance: the extraction-answerable half would succeed silently while the
    other failed, which is the worse failure."""
    from melampo.reasoning.frame_answer import FRAME_RELEVANCE, recognise_frame

    assert (
        recognise_frame(
            "Which document reports it, and does it have any bearing on the measurement?"
        )
        == FRAME_RELEVANCE
    )


def test_yes_no_finding_questions_are_recognised_as_the_finding_frame():
    from melampo.reasoning.frame_answer import FRAME_FINDING, recognise_frame

    assert recognise_frame("Is fever present according to the report?") == FRAME_FINDING
    assert (
        recognise_frame("Is a pericardial effusion present, and how does it differ?")
        == FRAME_FINDING
    )


def test_an_unrecognised_question_falls_back_to_free_text_rather_than_guessing():
    """Honest "no frame recognised" rather than forcing an ill-fitting one --
    a missed frame degrades to the old behaviour, while a wrong frame would
    parse an answer into slots it was never asked to fill."""
    from melampo.reasoning.frame_answer import FRAME_FREE_TEXT, recognise_frame

    assert recognise_frame("How long has the dyspnoea been present?") == FRAME_FREE_TEXT
    assert recognise_frame("Summarise the case.") == FRAME_FREE_TEXT


def test_recognition_is_case_and_whitespace_insensitive():
    from melampo.reasoning.frame_answer import FRAME_RELEVANCE, recognise_frame

    assert (
        recognise_frame("  DOES THIS  HAVE ANY BEARING ON that?  ") == FRAME_RELEVANCE
    )


def test_recognition_consults_no_model_and_is_deterministic():
    """Inspectable and unable to hallucinate its own classification -- the
    same question always routes the same way."""
    from melampo.reasoning.frame_answer import recognise_frame

    question = "Does the family history have any bearing on today's aortic measurement?"
    assert (
        recognise_frame(question)
        == recognise_frame(question)
        == recognise_frame(question)
    )


# --------------------------------------------------------------------------
# The relevance frame: a judgment conflict is its own kind of contradiction
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# The attribution frame
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# Instructions match the frame's actual slots
# --------------------------------------------------------------------------


def test_the_relevance_instruction_does_not_mention_polarity_which_it_has_no_slot_for():
    """Telling a model to fill a slot its frame does not contain invites it to
    invent one, or to distrust the rest of the instruction."""
    from melampo.reasoning.frame_answer import FRAME_RELEVANCE

    instruction = frame_prompt_instruction(FRAME_RELEVANCE)
    assert "polarity" not in instruction
    assert "bears_on" in instruction


def test_the_finding_instruction_still_mentions_polarity():
    instruction = frame_prompt_instruction(FRAME_FINDING)
    assert "polarity" in instruction


def test_the_relevance_instruction_asks_for_a_mechanism_not_a_restatement():
    from melampo.reasoning.frame_answer import FRAME_RELEVANCE

    assert "not to restate the question" in frame_prompt_instruction(FRAME_RELEVANCE)


# --------------------------------------------------------------------------
# Excess pipe-separated segments: found by a live vetting-bench run whose
# mechanism slot came back as fragments like "channel" -- the model's own
# free-text mechanism used the pipe character itself, and a purely
# positional split silently discarded everything past the fourth segment.
# --------------------------------------------------------------------------


def test_excess_segments_are_absorbed_by_the_last_slot_not_discarded():
    from melampo.reasoning.frame_answer import FRAME_RELEVANCE

    answer = (
        "chronic kidney disease | renal osteodystrophy | yes | reduced calcitriol synthesis | "
        "elevated pth acting via the calcium-sensing receptor | channel"
    )
    parsed = parse_frame_answer(FRAME_RELEVANCE, answer)

    mechanism = parsed.value("mechanism")
    assert "calcium-sensing receptor" in mechanism, (
        "previously lost past the fourth segment"
    )
    assert "channel" in mechanism, (
        "the trailing fragment must survive too, not just the middle one"
    )


def test_earlier_slots_are_unaffected_by_excess_segments():
    """Only the last declared slot absorbs the overflow -- factor, target and
    bears_on keep their exact positional values, since changing how those
    are extracted risks introducing a different bug for no benefit."""
    from melampo.reasoning.frame_answer import FRAME_RELEVANCE

    answer = "chronic kidney disease | renal osteodystrophy | yes | a | b | c"
    parsed = parse_frame_answer(FRAME_RELEVANCE, answer)

    assert parsed.value("factor") == "chronic kidney disease"
    assert parsed.value("target") == "renal osteodystrophy"
    assert parsed.value("bears_on") == "yes"


def test_a_normal_four_segment_answer_is_completely_unaffected():
    """The common case -- no excess pipes -- must produce exactly what it did
    before this fix; only the overflow path changed."""
    from melampo.reasoning.frame_answer import FRAME_RELEVANCE

    answer = "chronic kidney disease | renal osteodystrophy | yes | secondary hyperparathyroidism"
    parsed = parse_frame_answer(FRAME_RELEVANCE, answer)

    assert parsed.value("mechanism") == "secondary hyperparathyroidism"


def test_the_recovered_mechanism_actually_grounds_where_it_previously_could_not():
    """The concrete, measured impact: a real graph-matching term buried past
    the fourth segment now reaches verify_mechanism instead of being cut off
    before it."""
    from melampo.evaluation.vetting_bench import vetting_graph, vetting_table
    from melampo.reasoning.frame_answer import FRAME_RELEVANCE
    from melampo.reasoning.mechanism_verification import verify_mechanism

    answer = (
        "chronic kidney disease | renal osteodystrophy | yes | reduced calcitriol synthesis | "
        "elevated pth causing secondary hyperparathyroidism | channel"
    )
    parsed = parse_frame_answer(FRAME_RELEVANCE, answer)
    graph, table = vetting_graph(), vetting_table()

    verification = verify_mechanism(
        graph,
        parsed.value("factor"),
        parsed.value("target"),
        parsed.value("mechanism"),
        table=table,
    )

    assert verification.is_grounded is True
    assert verification.matched_concept == "secondary hyperparathyroidism"


def test_excess_segments_with_no_slots_to_overflow_into_are_simply_dropped():
    """A frame with no free-text final slot (FRAME_FREE_TEXT is handled
    separately above) still needs a sane answer when arity is exceeded --
    the fix only changes what happens to the *last declared* slot, which for
    every frame with more than one slot is exactly where free text already
    lives."""
    from melampo.reasoning.frame_answer import FRAME_MEDICATION

    answer = "prednisone | 40 mg | daily | affirmed | extra | more extra"
    parsed = parse_frame_answer(FRAME_MEDICATION, answer)

    assert "extra" in parsed.value("polarity")
    assert parsed.value("drug") == "prednisone"
    assert parsed.value("dose") == "40 mg"
