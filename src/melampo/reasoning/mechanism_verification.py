"""Verify a claimed mechanism against the concept graph instead of comparing strings.

This closes a loop opened much earlier in this project. `FRAME_RELEVANCE` was
built with a `mechanism` slot on the stated reasoning that a relevance
question — "does the family history bear on today's aortic measurement, and
why?" — opens a third mental space, one of clinical consequence, and that the
mapping it asks about is not in the document at any level of careful reading:
it is in the concept graph or nowhere. But `mechanism` was then compared like
every other slot, string against string, which left two failures the frame
was supposed to prevent.

**Agreement that is not corroboration.** Two models writing the same
plausible, invented mechanism agree perfectly by string comparison. Agreement
measures whether two answers match each other; it says nothing about whether
either is grounded. A shared hallucination is indistinguishable from
independent confirmation when the only evidence considered is the two answers
themselves.

**Disagreement that is not conflict.** "connective tissue weakness" and
"inherited aortopathy" may name the same real mechanism in different words.
String comparison reports a conflict and sends a correct case to review.

This module asks a different question of the claim: not "did the two models
write the same thing" but "does the graph independently support a connection
between the factor and the target, and does the claimed mechanism appear on
it". `mediating_concepts` supplies the answer — it spreads from both ends
under the relation, decay and threshold constraints, weights what it reaches
by Information Content, and reports which concepts were reached from both
sides. Those multiply-sourced concepts are the candidate mechanisms.

**What this module refuses to do.** It does not decide whether a claim is right: it says whether the graph supports
it. (The comparison of two models' claims, four combinations of agreement and grounding, was removed on 30 December
2026 with the recursive search it served.)
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..memory.concept_paths import (
    ConceptGraphView,
    concept_names_match,
    normalise_concept,
    resolve_concept,
)
from ..memory.guided_graph_expansion import guided_expand
from ..memory.information_content import InformationContentTable
from ..memory.spreading_activation import ActivatedConcept, mediating_concepts

# A claimed mechanism counts as appearing on the graph's connection when it
# matches a multiply-sourced concept at or above this weighted activation.
# Not zero: "pulmonary" is reached from both origins in the Marfan fixture
# and would technically match, at weighted activation 0.004 -- which is
# precisely the near-zero-Information-Content case the whole preceding
# investigation was about, and admitting it would undo that work at the last
# step.
MECHANISM_SUPPORT_THRESHOLD = 0.05

GROUNDING_SUPPORTED = "supported"
GROUNDING_SUPPORTED_VIA_GUIDED_EXPANSION = "supported_via_guided_expansion"
GROUNDING_CONNECTION_WITHOUT_THIS_MECHANISM = "connection_without_this_mechanism"
GROUNDING_NO_CONNECTION = "no_connection"
GROUNDING_NOT_CHECKABLE = "not_checkable"


@dataclass
class MechanismVerification:
    """Whether the graph supports a claimed factor-to-target mechanism."""

    factor: str
    target: str
    claimed_mechanism: str
    grounding: str = GROUNDING_NOT_CHECKABLE
    matched_concept: str | None = None
    matched_activation: float = 0.0
    candidate_mechanisms: tuple[str, ...] = ()
    # True only when the deterministic pass found nothing and a model-guided
    # walk (guided_graph_expansion.guided_expand) found the match instead.
    # Kept as its own field rather than folded into `grounding` alone, so a
    # reader checking `is_grounded` gets the right boolean either way while
    # still being able to see, separately, whether the grounding came from
    # the fully deterministic pass or a walk whose specific path depended on
    # which model was calling it.
    via_guided_expansion: bool = False
    # Which normalisation tier resolved the mechanism, when lexical matching
    # alone could not. None means lexical matching sufficed (or nothing
    # resolved it at all) -- kept distinct so a reader can tell a grounding
    # that rested on an exact match from one that rested on an embedding
    # neighbourhood or a model-extracted structure.
    normalisation_tier: str | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def is_grounded(self) -> bool:
        return self.grounding in (
            GROUNDING_SUPPORTED,
            GROUNDING_SUPPORTED_VIA_GUIDED_EXPANSION,
        )

    @property
    def graph_supports_any_connection(self) -> bool:
        """Whether the graph links factor and target at all, by any mechanism.

        Distinct from `is_grounded`: the graph may connect the two concepts
        strongly by a route the model never mentioned, which is a different
        finding from the graph knowing of no connection at all.
        """
        return self.grounding in (
            GROUNDING_SUPPORTED,
            GROUNDING_SUPPORTED_VIA_GUIDED_EXPANSION,
            GROUNDING_CONNECTION_WITHOUT_THIS_MECHANISM,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "factor": self.factor,
            "target": self.target,
            "claimed_mechanism": self.claimed_mechanism,
            "grounding": self.grounding,
            "is_grounded": self.is_grounded,
            "via_guided_expansion": self.via_guided_expansion,
            "normalisation_tier": self.normalisation_tier,
            "graph_supports_any_connection": self.graph_supports_any_connection,
            "matched_concept": self.matched_concept,
            "matched_activation": round(self.matched_activation, 4),
            "candidate_mechanisms": list(self.candidate_mechanisms),
            "notes": list(self.notes),
        }


def _concept_names_match(claimed: str, concept: str) -> bool:
    """Local alias to the shared comparison in concept_paths.

    Kept as a thin wrapper, not removed, so every existing call site in this
    file (and every existing test) keeps working -- the actual rule now
    lives in one place, concept_paths.concept_names_match, reused by
    resolve_concept for factor/target resolution too.
    """
    return concept_names_match(claimed, concept)


def _mechanism_matches(claimed: str, candidate: ActivatedConcept) -> bool:
    """Whether a claimed mechanism names the same concept as a graph node.

    All against a *graph node* rather than against the other model's answer --
    which is what makes the looseness in `_concept_names_match` safe. A rule
    this permissive applied between two free-text answers would reintroduce
    the character-comparison failure this line of work removed; applied
    against a concept the graph independently surfaced, the worst case is
    matching a claim to a real node slightly too eagerly, and the node is
    named in the output for a reader to check.
    """
    return _concept_names_match(claimed, candidate.concept)


def verify_mechanism(
    graph: ConceptGraphView,
    factor: str,
    target: str,
    claimed_mechanism: str,
    *,
    table: InformationContentTable | None = None,
    support_threshold: float = MECHANISM_SUPPORT_THRESHOLD,
    fallback_model: Callable[[str], str] | None = None,
    cascade: Any = None,
    **spread_kwargs: Any,
) -> MechanismVerification:
    """Check a claimed mechanism against what the graph independently supports.

    ``fallback_model``, when given, is tried only when the deterministic pass
    finds no connection at all between ``factor`` and ``target`` -- never when
    it found a connection but not the one claimed, since in that case the
    deterministic pass already has an answer, just not the one asked about.
    A result grounded this way sets ``via_guided_expansion`` and a distinct
    ``grounding`` value, never silently merged into the same state a fully
    deterministic match produces -- see ``guided_graph_expansion`` for why
    that distinction is kept.
    """
    verification = MechanismVerification(
        factor=normalise_concept(factor),
        target=normalise_concept(target),
        claimed_mechanism=normalise_concept(claimed_mechanism),
    )

    if not verification.factor or not verification.target:
        verification.notes.append(
            "factor or target unstated; nothing to check a mechanism between"
        )
        return verification

    # Resolve free text to the graph's own concept names before any traversal
    # starts. mediating_concepts()/spread() require an *exact* graph node as
    # their origin -- graph.edges_from() on a string that is not literally a
    # node returns nothing, silently, regardless of how good the claim is.
    # A live run against Claude Opus 5 and GPT-OSS-120B demonstrated exactly
    # this failure: "chronic kidney disease (ckd)" and "the patient's
    # chronic kidney disease" both failed to match a node named "chronic
    # kidney disease" verbatim, so the verification never had a chance to
    # succeed on grounds unrelated to the claim's actual merit.
    # resolve_concept() already solves this -- reusing mentioned_concepts()
    # as its safe first tier, then concept_names_match's word-set tolerance
    # (the same rule already applied a few lines below to the mechanism
    # itself) as a second tier, so factor/target resolution and mechanism
    # matching now share one comparison philosophy instead of two that
    # happened to agree only on the cases tested so far -- word-reordering
    # ("kidney chronic disease" for "chronic kidney disease") is exactly
    # where the two previously diverged.
    resolved_factor = resolve_concept(factor, graph)
    resolved_target = resolve_concept(target, graph)
    if not resolved_factor or not resolved_target:
        verification.grounding = GROUNDING_NOT_CHECKABLE
        unresolved = "factor" if not resolved_factor else "target"
        verification.notes.append(
            f"could not resolve the stated {unresolved} ({factor if unresolved == 'factor' else target!r}) "
            "to any concept the graph knows -- not the same as the graph finding no connection, since the "
            "graph was never successfully asked"
        )
        return verification
    factor, target = resolved_factor, resolved_target

    result = mediating_concepts(graph, factor, target, table=table, **spread_kwargs)
    supported = [
        item
        for item in result.multiply_sourced()
        if item.weighted_activation >= support_threshold
    ]
    verification.candidate_mechanisms = tuple(item.concept for item in supported)

    if not verification.claimed_mechanism:
        verification.notes.append(
            "no mechanism claimed; reporting what the graph offers instead"
        )
        verification.grounding = (
            GROUNDING_CONNECTION_WITHOUT_THIS_MECHANISM
            if supported
            else GROUNDING_NO_CONNECTION
        )
        return verification

    for candidate in supported:
        if _mechanism_matches(verification.claimed_mechanism, candidate):
            verification.grounding = GROUNDING_SUPPORTED
            verification.matched_concept = candidate.concept
            verification.matched_activation = candidate.weighted_activation
            return verification

    # Lexical matching found nothing. If a normalisation cascade is
    # configured, try the tiers it adds -- embedding similarity, then
    # structural comparison -- against the same supported candidates, never
    # against the whole graph. Restricting the pool matters: these tiers are
    # looser than lexical matching by construction, and letting them roam the
    # full concept set would let a distant concept that happens to embed
    # closely pass as a mechanism the graph never connected to this case.
    if cascade is not None and supported:
        normalisation = cascade.resolve(
            verification.claimed_mechanism, [item.concept for item in supported]
        )
        if normalisation.resolved:
            verification.grounding = GROUNDING_SUPPORTED
            verification.matched_concept = normalisation.concept
            verification.matched_activation = next(
                (
                    item.weighted_activation
                    for item in supported
                    if item.concept == normalisation.concept
                ),
                0.0,
            )
            verification.normalisation_tier = normalisation.tier
            verification.notes.append(
                f"lexical matching found nothing; resolved via the {normalisation.tier} tier "
                f"({normalisation.detail})"
            )
            return verification

    if supported:
        verification.grounding = GROUNDING_CONNECTION_WITHOUT_THIS_MECHANISM
        verification.notes.append(
            "the graph connects these concepts, but not by the mechanism claimed -- "
            f"it offers {', '.join(verification.candidate_mechanisms[:3])}"
        )
    else:
        verification.grounding = GROUNDING_NO_CONNECTION
        verification.notes.append(
            "the graph supports no connection between these concepts above the support threshold; "
            "the claimed mechanism rests on nothing the graph knows"
        )
        if fallback_model is not None:
            walk = guided_expand(
                graph, verification.factor, verification.target, fallback_model
            )
            if walk.found_something and _concept_names_match(
                verification.claimed_mechanism, walk.final_concept
            ):
                verification.grounding = GROUNDING_SUPPORTED_VIA_GUIDED_EXPANSION
                verification.matched_concept = walk.final_concept
                verification.via_guided_expansion = True
                verification.notes.append(
                    f"the deterministic pass found nothing, but a guided walk reached "
                    f"'{walk.final_concept}' in {walk.hops} hop(s); this grounding is model-dependent, "
                    "not reproducible the way the deterministic pass is"
                )
            elif walk.found_something:
                verification.notes.append(
                    f"a guided walk reached '{walk.final_concept}', not the mechanism claimed "
                    f"('{verification.claimed_mechanism}')"
                )
            else:
                verification.notes.append(
                    f"a guided walk was also tried and did not find a connection ({walk.stop_reason})"
                )
    return verification
