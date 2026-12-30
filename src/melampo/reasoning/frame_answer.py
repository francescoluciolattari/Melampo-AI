"""An answer as the slots of a named frame, not as characters.

Two clinically opposite findings can share more characters than two wordings of the same answer ("pulmonary embolism"
and "pulmonary oedema" 0.706; "40 mg daily" and "prednisone 40 mg daily" 0.667). Asked to fill the slots of a frame, a
model gives a value in each slot, and a difference is visible whatever words the values share. (The comparison of two
root models built on it was removed on 30 December 2026 with the recursive search.)

**This is the project's own theory applied one level up, not a new idea.**
`memory/assertion.py` already encodes Fauconnier's mental spaces as
POLARITY_AFFIRMED / POLARITY_NEGATED: "pulmonary embolism, excluded" and
"pulmonary embolism, confirmed" name the same finding in different mental
spaces, and a character comparison sees them as nearly identical while a
polarity slot sees them as opposite. `reasoning/illness_script.py` already
structures a diagnosis as a frame with roles rather than as prose. The
frames here reuse those constants directly rather than defining a parallel
vocabulary that could drift from them.

What this does not do: infer a frame from free text. That would be extraction,
which is the sub-model's job and a different problem. These frames are what a
root model is *asked* to produce -- the answer format itself becomes
structured, so no interpretation stands between the two answers and their
comparison.
"""

import re
from dataclasses import dataclass, field
from typing import Any

from ..memory.assertion import POLARITY_AFFIRMED, POLARITY_NEGATED

# Frame names. Each names a kind of question this bench actually asks, and
# carries the slots an answer to that kind of question has to fill.
FRAME_MEDICATION = "medication"
FRAME_FINDING = "finding"
FRAME_MEASUREMENT = "measurement"
FRAME_FREE_TEXT = "free_text"
# Two frames added after analysing the questions that were falling through to
# FRAME_FREE_TEXT. Both are Fillmore frames in the strict sense -- a
# conceptual structure with roles to fill -- but they differ in a way that
# matters operationally, and Mental Spaces theory is what explains the
# difference.
#
# FRAME_ATTRIBUTION covers "What laboratory abnormality supports the imaging
# impression, and which document reports it?" -- two chained frames, Support
# (Support / Supported_claim) and Statement (Source / Message). Every slot is
# *locatable in the text*: this is extraction, and it needs nothing beyond
# careful reading.
#
# FRAME_RELEVANCE covers "Does the family history have any bearing on today's
# aortic measurement, and why?" -- Factor, Target, a relevance judgment, and
# the connecting mechanism. In Fauconnier's terms this question opens a THIRD
# mental space: "Marfan in a sister" and "aortic root 4.8 cm" are both facts
# in the base space (the document), and the question asks whether they map
# onto each other in a space of clinical consequence that the document never
# states. That mapping is not in the text at any level of careful reading --
# it is in the concept graph, or nowhere.
FRAME_ATTRIBUTION = "attribution"
FRAME_RELEVANCE = "relevance"

# Slot definitions per frame, in the order a model is asked to state them.
# Order matters for the prompt (a fixed order is what makes the format
# learnable and checkable) but not for comparison, which is by slot name.
FRAME_SLOTS: dict[str, tuple[str, ...]] = {
    # "farmaco dose posologia" -- drug, dose, frequency -- plus the polarity
    # slot every clinical frame needs: a drug named as "not given" is not a
    # near-match for the same drug given.
    FRAME_MEDICATION: ("drug", "dose", "frequency", "polarity"),
    # The frame that motivated all of this. "site" separates "pulmonary
    # embolism" into finding=embolism, site=pulmonary -- so the shared word
    # that made the character comparison fail lands in its own slot, where
    # sharing it is correctly uninformative.
    FRAME_FINDING: ("finding", "site", "polarity"),
    FRAME_MEASUREMENT: ("quantity", "unit", "direction", "polarity"),
    # Deliberate escape hatch: not every question a bench asks decomposes
    # into slots ("how does the family history bear on today's measurement?").
    # Rather than forcing a frame that does not fit and getting a worse
    # answer, free_text falls back to whole-answer comparison, and says so.
    FRAME_FREE_TEXT: ("text",),
    # Extraction: every slot is locatable in the documents. `source_document`
    # is what makes this distinct from FRAME_FINDING -- the question asks not
    # only what the finding is but which document reports it, which is the
    # Statement frame's Source role.
    FRAME_ATTRIBUTION: ("finding", "supports_claim", "source_document", "polarity"),
    # Relevance: `factor` and `target` are both stated in the documents, but
    # `bears_on` and `mechanism` are not -- they are the claim the question
    # actually asks about. `mechanism` is where a concept-graph path would be
    # named ("Marfan syndrome causes connective tissue weakness causes aortic
    # root dilation"), which is why this frame is the one that routes to
    # verification rather than to extraction.
    FRAME_RELEVANCE: ("factor", "target", "bears_on", "mechanism"),
}

# Slots whose values are yes/no judgments rather than free content. Compared
# as a controlled vocabulary for the same reason polarity is: "yes" and "no"
# are the only meaningful values, and two models differing here are stating
# opposites, not variants.
BEARS_ON_VALUES = ("yes", "no")

# Slots whose values are compared as a controlled vocabulary rather than as
# free strings: only these two values are meaningful, and anything else is
# treated as unstated rather than as a third option.
POLARITY_VALUES = (POLARITY_AFFIRMED, POLARITY_NEGATED)

SLOT_SEPARATOR = "|"
UNSTATED = ""


@dataclass(frozen=True)
class FrameAnswer:
    """One model's answer, decomposed into the slots of a named frame."""

    frame: str
    slots: dict[str, str] = field(default_factory=dict)
    raw: str = ""

    def value(self, slot: str) -> str:
        return normalise_slot_value(self.slots.get(slot, UNSTATED))

    def as_dict(self) -> dict[str, Any]:
        return {"frame": self.frame, "slots": dict(self.slots), "raw": self.raw}


def normalise_slot_value(value: str | None) -> str:
    """Lowercase, collapse whitespace, strip trailing punctuation.

    Minimal, and deliberately so: a slot value is already short and
    structured, so aggressive normalisation would only risk collapsing
    genuinely different values into agreement.
    """
    if not value:
        return UNSTATED
    return " ".join(str(value).lower().split()).strip().rstrip(".,;:!?")


# Frame-evoking lexical units, in Fillmore's sense: the words whose presence
# in a question signals which conceptual structure it invokes. This is not a
# heuristic standing in for Frame Semantics -- it *is* how Frame Semantics
# identifies a frame, and how FrameNet, the computational resource built on
# Fillmore's theory, is organised: by cataloguing which predicates evoke which
# frame. Mental Spaces theory plays a different role and does not appear here:
# it explains why a relevance question needs graph traversal once recognised
# (it links two spaces), but it is not what tells you, looking at the
# sentence, that you are facing one.
#
# Ordered most-specific first. A question asking both "what supports X" and
# "does Y bear on Z" is rare, but if it happens, relevance wins: the
# unanswerable-by-extraction half is the half that would fail silently.
FRAME_EVOKING_UNITS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        FRAME_RELEVANCE,
        (
            "bearing on",
            "bear on",
            "bears on",
            "relevant to",
            "relevance of",
            "correlate with",
            "correlates with",
            "correlation between",
            "have any bearing",
            "does .* affect",
            "implication",
            "implications of",
            "significance of",
            "in light of",
            "given the",
            "account for",
        ),
    ),
    (
        FRAME_ATTRIBUTION,
        (
            "which document",
            "what document",
            "reported by",
            "which source",
            "reports it",
            "supports the",
        ),
    ),
    (
        FRAME_MEDICATION,
        (
            "what dose",
            "which dose",
            "what drug",
            "which drug",
            "prescribed",
            "dosed at",
        ),
    ),
    (
        FRAME_FINDING,
        (
            "what finding",
            "which finding",
            "what diagnosis",
            "which diagnosis",
            # "is X present" / "was X present" -- a yes/no about a finding, which
            # is the finding frame with the answer carried by the polarity slot
            # rather than a separate one.
            "is .* present",
            "was .* present",
            "present according to",
            "described as",
            "confirmed",
        ),
    ),
    (FRAME_MEASUREMENT, ("what value", "how much", "rise or fall", "trend")),
)


def recognise_frame(question: str) -> str:
    """Identify which frame a question evokes, from its lexical units.

    Returns FRAME_FREE_TEXT when nothing matches -- an honest "no frame
    recognised" rather than a guess, since forcing an ill-fitting frame
    produces a worse answer than admitting the question does not decompose.

    Deliberately conservative and deterministic: no model is consulted, so
    the classification is inspectable and cannot itself hallucinate. Its
    limitation is the mirror of that strength -- a relevance question phrased
    in words not on this list falls through to free text, exactly as before.
    That is the safe direction: a missed frame degrades to the old behaviour,
    while a wrong frame would parse an answer into slots it was never asked
    to fill.
    """
    lowered = " ".join(question.lower().split())
    for frame, units in FRAME_EVOKING_UNITS:
        for unit in units:
            if ".*" in unit:
                if re.search(unit, lowered):
                    return frame
            elif unit in lowered:
                return frame
    return FRAME_FREE_TEXT


def frame_prompt_instruction(frame: str) -> str:
    """The instruction to give a root model so its answer fills these slots.

    Returned rather than embedded in a prompt template here, so the caller
    composes it into whatever system prompt it already uses instead of this
    module owning prompt construction it has no other stake in.
    """
    slots = FRAME_SLOTS.get(frame)
    if not slots:
        raise ValueError(
            f"unknown frame {frame!r}; known frames: {sorted(FRAME_SLOTS)}"
        )
    if frame == FRAME_FREE_TEXT:
        return "State your answer as a single short sentence."
    slot_list = f" {SLOT_SEPARATOR} ".join(slots)
    instruction = (
        f"State your answer as {frame} slots in exactly this order, separated by "
        f"'{SLOT_SEPARATOR}': {slot_list}. Write '{UNSTATED or 'unknown'}' for any slot the "
        f"documents do not state."
    )
    # Controlled-vocabulary clauses only for the frames that actually have
    # those slots -- telling a model to fill a 'polarity' slot its frame does
    # not contain invites it to invent one, or to distrust the rest of the
    # instruction.
    if "polarity" in slots:
        instruction += f" For 'polarity' write exactly '{POLARITY_AFFIRMED}' or '{POLARITY_NEGATED}'."
    if "bears_on" in slots:
        instruction += (
            f" For 'bears_on' write exactly '{BEARS_ON_VALUES[0]}' or '{BEARS_ON_VALUES[1]}', and use "
            "'mechanism' to name the connection you are asserting, not to restate the question."
        )
    return instruction


def parse_frame_answer(frame: str, answer: str | None) -> FrameAnswer:
    """Split a pipe-separated answer into the frame's slots.

    Tolerant by design about arity: an answer with fewer parts than the frame
    has slots leaves the rest unstated, and extra parts are dropped. A model
    that omits a trailing slot has still answered the ones it stated, and
    discarding the whole answer over a formatting slip would throw away the
    information the comparison needs.

    Tolerant about *excess* parts too, and this matters more than it first
    looks. A live vetting-bench run surfaced answers whose mechanism slot
    reads "channel" -- a fragment, not an explanation -- because the model's
    own free-text mechanism used the pipe character itself (arrows between
    biochemical steps, alternatives, a chain of clauses), producing more
    segments than the frame declares slots for. A purely positional split
    then took whichever segment happened to land at the mechanism index and
    silently discarded the rest, including the segment that would have
    named the graph's own concept and grounded correctly. The last declared
    slot -- free text by construction in every frame that has one -- absorbs
    every excess segment instead, rejoined with the same separator so the
    reconstruction is faithful to what the model actually wrote rather than
    guessing which fragment was the "real" one.
    """
    slots = FRAME_SLOTS.get(frame)
    if not slots:
        raise ValueError(
            f"unknown frame {frame!r}; known frames: {sorted(FRAME_SLOTS)}"
        )
    raw = answer or ""
    if frame == FRAME_FREE_TEXT:
        return FrameAnswer(frame=frame, slots={"text": raw.strip()}, raw=raw)

    parts = [part.strip() for part in raw.split(SLOT_SEPARATOR)]
    filled: dict[str, str] = {}
    for index, slot in enumerate(slots):
        if index >= len(parts):
            filled[slot] = UNSTATED
        elif index == len(slots) - 1 and len(parts) > len(slots):
            # The last slot absorbs whatever the model wrote past the
            # declared arity, rather than losing it to a positional cutoff.
            filled[slot] = SLOT_SEPARATOR.join(parts[index:]).strip()
        else:
            filled[slot] = parts[index]
    return FrameAnswer(frame=frame, slots=filled, raw=raw)
