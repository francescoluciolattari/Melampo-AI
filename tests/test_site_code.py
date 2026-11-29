"""The structure of a card's site (``reading.site``, 29 November 2026): the anatomy linker's deterministic stages,
the side of the card, never a model."""

import dataclasses

import pytest

from melampo.data.report_reading import build_linker
from melampo.reading.site import deterministic, site_code


@pytest.fixture(scope="module")
def linker():
    return deterministic(build_linker()[0])


@pytest.mark.parametrize("site, sentence, side, code", [
    ("lobo superiore destro", "Nel lobo superiore destro nodulo solido di 12 mm.", "", "lung_upper_lobe_right"),
    ("lobo superiore", "Nel lobo superiore destro nodulo solido di 12 mm.", "right", "lung_upper_lobe_right"),
    ("upper lobe", "A 12 mm nodule in the right upper lobe.", "right", "lung_upper_lobe_right"),
    ("testa omerale", "Lieve irregolarità della testa omerale destra.", "right", "humerus_right"),   # a part
    ("S7", "Lesione ipodensa al segmento S7 del fegato.", "", "liver_segment_7"),    # a level with its evidence
    ("milza", "Milza di 15 cm.", "right", "spleen"),        # one organ: the side is not asked of it
])
def test_the_site_gets_its_class(linker, site, sentence, side, code):
    assert site_code(linker, site, sentence, side)[0] == code


def test_a_class_on_the_other_side_of_the_card_is_no_code(linker):
    assert site_code(linker, "rene destro", "Cisti del rene destro.", "left") == ("", "side_of_the_card_differs")


def test_a_site_not_recognised_keeps_its_words_and_says_why(linker):
    code, why = site_code(linker, "polmone", "nodulo polmonare", "")
    assert code == "" and why.startswith("lexicon:")
    assert site_code(linker, "", "x") == ("", "no_site")


def test_no_model_is_ever_asked():
    def chat(prompt):
        raise AssertionError("a model was asked")

    full = dataclasses.replace(build_linker()[0], chats={"a": chat, "b": chat})
    only = deterministic(full)
    assert only.chats == {} and only.retriever is None
    assert site_code(only, "parola ignota", "parola ignota")[0] == ""
