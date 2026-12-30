"""The one directive of the interpreters, for every text (25 November 2026).

The description of a finding is asked in the same words for a report and for a publication; only the part that
says what the text states about it changes (``card.STATEMENT``). The interpreters (Nemotron 3 Ultra and Muse Spark
Open, with reasoning) interpret; they give no code: codes come afterwards, to what both agree on.
"""

from __future__ import annotations

from . import card as c

DESCRIBE = (
    "- words: the words of the text;\n"
    "- name: its general name in English, the thing with its interpretation, without the values of one patient "
    "(\"elevated C-reactive protein\", \"right lower quadrant tenderness\", \"appendix wider than 6 mm\");\n"
    "- category: manifestation (what the patient has and an exam shows: a symptom, a sign, a laboratory value beyond "
    "a cut-off, an imaging, endoscopic, intraoperative or histological finding, a complication of the disease itself), "
    "test (an examination as a whole, CT, ultrasound, MRI, endoscopy), score (a clinical score or rule), outcome "
    "(death, a complication of treatment, recurrence), risk_factor (what makes a disease more likely, not what it "
    "shows), form (a subtype, stage or grade of a disease, such as gangrenous appendicitis);\n"
    "- specific: true when it is ONE thing; false when it is a list or a general phrase (\"typical symptoms\");\n"
    "- what: the thing observed, in English, without its interpretation (\"C-reactive protein\", \"abdominal "
    "tenderness\", \"appendix diameter\", \"fever\");\n"
    f"- interpretation: what the observation says of it, one of {', '.join(c.INTERPRETATIONS)} (present when the "
    "thing itself is the finding, such as fever or a mass), or \"\"; it is said of the thing as named, also when the "
    "text denies it (\"no pneumothorax\": pneumothorax, present, and the state says it is absent);\n"
    "- value: the value the text gives for it, with its unit, {\"number\": n, \"unit\": \"...\"}, or null (also when "
    "the text gives no number or no unit: \"measuring up to\", \"15x\");\n"
    "- threshold: the cut-off the text gives, {\"comparator\": \">\", \">=\", \"<\", \"<=\" or \"=\", \"number\": n, "
    "\"unit\": \"...\"}, or null;\n"
    "- site: the body site as written, or \"\"; side: left, right, both, or \"\" -- only as the text writes it for "
    "this finding (left, right, bilateral, both), never deduced from the anatomy (the spleen, the hepatic flexure, "
    "a diffuse or generalized finding have no side unless written) and never a direction (\"convex to the right\", "
    "\"shift to the left\" give no side);\n"
    f"- observed_by: one of {', '.join(c.OBSERVED_BY)};\n"
    "- time: when it is observed or its order, as written (\"before the pain\", \"on the second day\"), or \"\";\n"
    "- part: the part of the document its sentence is in, read on the whole document as its author wrote it, with "
    "or without a heading: in a report or a letter indication (the question asked, the reason for the exam, the "
    "referral, the clinical information), history, comparison (an earlier exam), technique (how the exam was done, "
    "the material or specimen examined), findings (what this exam or visit observes), impression (the conclusion, "
    "the diagnosis); in a publication background, methods, results, discussion; other for anything else;\n")

STATE = {
    "case": (
        "- state: present, absent (the text denies it: \"no fever\", \"not tender\"), or uncertain (\"possible\", "
        "\"likely\", \"probably\", \"suggestive of\", \"cannot be excluded\", \"to be ruled out\"); a word that denies "
        "an abnormality makes the abnormality absent (\"non-distended bowel\": bowel distension, absent; \"without "
        "tendon involvement\": tendon involvement, absent); a normal structure missing or not seen is itself a "
        "finding, present (\"the left pedicle is absent\": absent left pedicle, present; \"non-visualization of the "
        "tendon\": non-visualized tendon, present); what the text explains as an artifact or a normal effect "
        "(\"pulsation artifact\", \"a mass-like appearance caused by flow\") is the artifact, never a lesion;\n"
        "- temporality: current, past (history, a previous episode), or hypothetical (a plan, a risk);\n"
        "- subject: patient, or family_member (\"mother with diabetes\");\n"
        "- problem: is it a problem for this patient, as a diagnostician judges it, in the context of the whole "
        "document (the question asked, the age, the history, the earlier exams, the conclusion): yes (it must be "
        "explained or followed); possible (it may be, or you cannot tell); no (normal, expected for the patient, a "
        "known consequence of a treatment, benign and to be left alone). Judge what it means for the patient, not "
        "what kind of thing it is: a physiological response can be part of a problem, an abnormal thing can be "
        "expected; when in doubt, possible;\n"
        "- problem_why: why, in a few words, and the published criterion when there is one;\n"),
    "publication": (
        "- direction: when the text says, without a number, that having it makes the disease more likely or less "
        "likely: {\"when\": \"present\" or \"absent\", \"effect\": \"more_likely\" or \"less_likely\", \"words\": the "
        "words of strength as written, or \"\"}; null otherwise;\n"
        "- compares: what its measures compare: disease_vs_without, forms_of_the_disease (one form against "
        "another), other;\n"
        "- measures: null when the text gives no measure of it; otherwise ONE object holding every measure, as "
        "written, each field null when absent: with_disease {count, total, percent}, sensitivity, specificity, "
        "lr_positive, lr_negative, comparator (the patients without the disease the specificity was measured in), "
        "setting (emergency department, primary care, hospital, surgical, population, other), patients, design "
        "(meta_analysis, systematic_review, prospective_cohort, retrospective_cohort, cross_sectional, case_control, "
        "case_series, case_report, review, guideline, other), pooled (true for a meta-analysis's pooled value), verbal "
        "(a word of frequency such as \"often\" when there is no number); never a measure outside this object;\n"
        "- nature: pathological, or physiological (a normal response, such as a raised heart rate with fever);\n"),
}

# (29 December 2026) off until measured. One form for the result of a test. The two interpreters understood every
# negative result alike and wrote it in different fields ("negative" and present; "positive" and absent; "negative"
# and absent): the comparison took it for a disagreement and emptied the state, and a finding without a state enters
# the case as affirmed and uncertain. The first wording, read on 11 texts the same day and withdrawn, asked for the
# thing the test looks for, absent: from a negative skin test both interpreters wrote that the patient does not have
# tuberculosis, which the text does not say and a negative test does not prove. The result is what the text states, and
# it is written as the result. No example is given (the owner's rule): the principle, as the manual's section 8 has it.
ONE_FORM = False
FORM = (
    "- one form for the result of a test (an examination that looks for something and answers whether it found it): "
    "it is ONE finding, a manifestation, never two, one for the test and one for its result. What is the test, the "
    "interpretation is the result as the text gives it, the name says both, and the state says whether the text "
    "states that result: a negative result that is stated is negative, and present. A result says what the test "
    "found, not what disease the patient has or does not have: a disease is written only when the text itself speaks "
    "of it. What the text denies of the patient without a test's result stays as above: the thing denied, absent;\n")

TASK = {
    "case": ("You read a document of one patient (a report, a note, a letter, in any language). List every finding "
             "it states about the patient or the family (symptoms, signs, laboratory values, imaging, endoscopic, "
             "intraoperative or histological findings), present, absent or uncertain, and also the exams, scores, "
             "risk factors and diseases it names, each as one object:\n"),
    "publication": ("You read a medical publication about {subject}. List everything it states that a patient with "
                    "{subject} shows or may show (symptoms, signs, laboratory values, imaging, endoscopic, "
                    "intraoperative or histological findings, complications of the disease itself), and also the "
                    "exams, scores, outcomes, risk factors and forms of the disease it measures or names, each as "
                    "one object:\n"),
}


# (30 December 2026) not measured yet, used only by ``scripts/library_reading.py``. A page of a treatise speaks of many
# diseases; asked about one at a time it was read, and paid, once for each. With this subject it is read once, for all of
# them, those it describes without a heading or a title included, and each object says which disease it is of.
EVERY_DISEASE = "*"
TASK_EVERY = (
    "You read a passage of a medical text, which may speak of several diseases. List everything it states that a patient "
    "with a disease shows or may show (symptoms, signs, laboratory values, imaging, endoscopic, intraoperative or "
    "histological findings, complications of the disease itself), and also the exams, scores, outcomes, risk factors and "
    "forms of a disease it measures or names, each as one object, once for each disease it is said of:\n"
    "- disease: the disease the text says it of, by its name in English; the disease itself, not the finding and not a "
    "heading; when the text describes a disease without naming it, or you cannot tell which it is, \"\";\n")


def form_of_the_denied(context: str, one_form: bool | None = None) -> str:
    """``FORM`` for a case when it is asked for (None: as ``ONE_FORM``), otherwise ""."""
    return FORM if context == "case" and (ONE_FORM if one_form is None else one_form) else ""


def fields_directive(context: str, one_form: bool | None = None) -> str:
    """What each field of a card means: the same words wherever a field is asked (the reading, the second look)."""
    return DESCRIBE + STATE[context] + form_of_the_denied(context, one_form)


def reading_prompt(context: str, sections: list[tuple[str, str]], subject: str = "", knowledge: str = "",
                   exam: str = "", one_form: bool | None = None) -> str:
    """The directive for one text: the same description for every context, the context's statement, the one form.
    ``knowledge``: what this interpreter is given besides the text (``reading.knowledge``: the manual, the atlas,
    no examples since 14 December), never a reading of it; ``exam``: the exam, when the caller knows it (context only)."""
    if context not in c.CONTEXTS:
        raise ValueError(f"context {context!r}: one of {c.CONTEXTS}")
    text = "\n\n".join(f"## {t}\n{x}" if t else x for t, x in sections)
    every = context == "publication" and subject == EVERY_DISEASE
    task = TASK_EVERY if every else TASK[context].format(subject=subject or "the disease")
    return (task + fields_directive(context, one_form)
            + "- quote: ONE sentence or ONE table row copied word for word from the text, that states it.\n"
            "Every field takes ONE value from its list (never two joined, never a value of your own). Each object "
            "has exactly these fields, in this form:\n" + (c.example(context).replace("{", '{"disease": "...", ', 1) if every
                                                          else c.example(context)) + "\n"
            "Do not compute anything the text does not state, and give no code. Answer only a JSON list of such "
            "objects, [] when there is none.\n\n"
            + (f"{knowledge.strip()}\n\nWhat follows is the text to read; it prevails over everything above.\n\n"
               if knowledge.strip() else "")
            + (f"Exam (context only): {exam}\n\n" if exam else "") + text)


__all__ = ["fields_directive", "reading_prompt"]
