"""The report read as a document (6 November 2026): its sections, its conclusion, the sentence before, as a
radiologist reads them. (15 December 2026: the checks of the reader before the one procedure were removed with it.)"""

from melampo.reading.anatomy import report_context
from melampo.memory.report_sections import (
    FINDINGS,
    IMPRESSION,
    INDICATION,
    TECHNIQUE,
    impression_of,
    kind_of,
    section_at,
    sections,
)

REPORT = ("CT of the abdomen. Referral data: signs of heart failure decompensation. Technique: helical CT. "
          "Findings: The celiac trunk is patent. There is a narrowing at its origin from the aorta. "
          "Liver: normal size. Conclusion: stenosis of the celiac trunk.")


def test_the_kinds_of_section_follow_the_loinc_sections_of_a_report():
    kinds = [s.kind for s in sections(REPORT)]
    assert kinds == [INDICATION, TECHNIQUE, FINDINGS, IMPRESSION]       # "Liver:" is an organ, not a section
    assert section_at(REPORT, REPORT.index("signs of")).kind == INDICATION
    assert section_at(REPORT, REPORT.index("Liver")).kind == FINDINGS
    assert impression_of(REPORT) == "stenosis of the celiac trunk."
    assert kind_of("Clinical data from the referral") == INDICATION and kind_of("Quesito clinico") == INDICATION
    assert kind_of("Findings and assessment") == FINDINGS and kind_of("Bladder") == ""
    assert sections("Ao: 33 mm; LA: 38 mm") == []                          # a table of measures


def test_the_context_gives_the_section_the_conclusion_and_the_sentence_before():
    c = report_context(REPORT, REPORT.index("There is"))
    assert c["section_kind"] == FINDINGS and c["conclusion"] == "stenosis of the celiac trunk."
    assert c["previous"] == "Findings: The celiac trunk is patent."
    assert report_context(REPORT, REPORT.index("stenosis of the"))["conclusion"] == ""   # the conclusion itself


def test_a_section_before_the_findings_is_certain_only_as_far_as_its_heading_reaches():
    # 7 November 2026, PARROT: the referral given in one line with the findings ("Referral data: pain in the liver
    # region. The liver is not enlarged …") was read as reaching the end of the report
    one_line = "US of the abdomen. Referral data: pain in the liver region. The liver is not enlarged."
    assert section_at(one_line, one_line.index("pain")).kind == INDICATION
    assert section_at(one_line, one_line.index("liver is")).kind == ""          # the models read it
    lines = "Data from the referral: Consciousness disturbances. Please rule out infection.\nSigns of atrophy."
    assert section_at(lines, lines.index("Please")).kind == INDICATION         # to its line break
    assert section_at(lines, lines.index("Signs")).kind == ""
    exam = "Data on the referral: altered mental status. Chest X-ray AP, in a lying position: Asymmetry."
    assert section_at(exam, exam.index("Asymmetry")).kind == ""               # a heading of no section kind
    assert section_at(REPORT, REPORT.index("narrowing")).kind == FINDINGS
    assert section_at(REPORT, REPORT.index("stenosis")).kind == IMPRESSION
