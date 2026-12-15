"""The reading manual (11 November 2026): given to the interpreters of the one procedure, versioned by its
fingerprint."""

from melampo.memory import reading_memory as rm
from melampo.reading.knowledge import Knowledge


def test_the_manual_is_versioned_and_goes_with_the_one_procedure():
    assert rm.manual_text() and rm.manual_version() and len(rm.manual_version()) == 12
    knowledge = Knowledge.load(None)
    assert knowledge.manual == rm.manual_text()
    assert knowledge.version()["manual"] == rm.manual_version()
