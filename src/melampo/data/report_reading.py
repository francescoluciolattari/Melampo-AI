"""Reading the case's documents, in the ingestion (30 October 2026; the one procedure since 25 November 2026).

The report router (``report_router``) names the interpreters a document needs; this module runs them on what
``ingestion.prepare_payload`` left in the payload: the physician's note and every attachment's text, and the DICOM
series of the attachments.

* **The one procedure of reading** (``melampo.reading``, ``read_one``): every text of the case is read with the
  same card, the same interpreters and the same comparison as the medical publications; the codes are chosen
  after the agreement, and what the interpreters read differently stays a doubt in the diagnostic path. Since
  15 December 2026 it is the only reader: the reader before it (``finding_owner``, the claims, the Kintsch
  reader as a reader of reports) was removed, measured and replaced (VALIDATION, 2026-12-15).
* **Sites.** The linker (``read_sites``: lexicon, part table, ``AnatomyLinker``) still gives the anatomical sites
  the clinical pipeline asks for, and the code of a card's site (``site_code``).
* **The exam.** The image side is added only to an imaging report's findings, when the exam is paired with that
  report without ambiguity -- exactly one imaging report and exactly one usable volume series among the
  attachments -- and the segmenters are configured. Otherwise the reading says why there is no image
  (``exam_not_paired``, ``segmenters_not_configured``, ``segmenter_unavailable:...``): never a silent gap.

Nothing here changes the diagnosis: the reading travels with the case (``CaseContext.provenance["report_reading"]``)
with the list of what a person must look at. Patient data stay on this machine: the only model the linker may ask
is a local one (``report_router.local_chat`` refuses any other host).

Configuration (environment, read by ``ReportReaders.from_env``):

* ``MELAMPO_NARRATIVE_READER=off`` -- do not read (default: on; the linker is built from ``data/linking``).
* ``MELAMPO_UBERON`` -- path of ``uberon.obo``: the anatomy graph (neighbour check, parent proposals).
* ``MELAMPO_CI_RESOURCES`` -- directory written by ``scripts/build_ci_resources.py``: the Kintsch reader, in
  "review" mode.
* ``MELAMPO_LOCAL_CHAT_ENDPOINT`` and ``MELAMPO_LOCAL_CHAT_MODELS`` (comma-separated) -- the local models of the
  linker's choice stage and the interpreters of the one procedure. The readers chosen by measure (14 November 2026,
  ctrate8 and ctrate9): Nemotron 3 Ultra and Muse Spark Open, both with reasoning, written with the server's
  names and ``+reasoning`` (``nemotron-3-ultra+reasoning,muse-spark-open+reasoning``); Gemma 4 31B is an option.
  ``MELAMPO_LOCAL_CHAT_EXTRA`` (JSON): how this server is asked to reason, when not through the chat template.
* ``MELAMPO_UNCERTAINTY_FROM`` -- whose reading of the uncertainty is kept (default: Muse's; ``all``: every
  model's).
* ``MELAMPO_IMAGING_SEGMENTERS=voxtell`` -- VoxTell and TotalSegmentator (``MELAMPO_IMAGING_DEVICE``: cuda or cpu).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DATA = Path(__file__).resolve().parents[3] / "data" / "linking"
VOLUME_MODALITIES = ("CT", "MR", "PT")
IMAGING_KIND = "imaging_report"
NARRATIVE = "narrative_reader"
ENV = ("MELAMPO_NARRATIVE_READER", "MELAMPO_UBERON", "MELAMPO_CI_RESOURCES", "MELAMPO_LOCAL_CHAT_ENDPOINT",
       "MELAMPO_LOCAL_CHAT_MODELS", "MELAMPO_IMAGING_SEGMENTERS", "MELAMPO_IMAGING_DEVICE",
       "MELAMPO_LOCAL_CHAT_EXTRA", "MELAMPO_HPO_OBO",
       "MELAMPO_THESAURUS", "MELAMPO_DISEASE_PROFILES")
# the one procedure of reading (25 November 2026, the owner's decision): every document of the case is read with the
# same card, the same interpreters and the same comparison as the medical publications (``melampo.reading``);
# confirmed as the project's reading on 15 December 2026, when the reader before it (``finding_owner``, the claims,
# ``MELAMPO_REPORT_READER=anatomy``) was removed
ONE = "one"
_BUILT: dict[tuple[str, ...], "ReportReaders"] = {}


def _language(text: str) -> str:
    from ..memory.mention_finder import language_of

    found = language_of(text)
    return found if found in ("it", "en") else "it"


def _reader_chat(endpoint: str, spec: str):
    """A local reader of the reports: ``<model>`` or ``<model>+reasoning`` (14 November 2026), with the room its
    answer needs. The claims answer was measured with 900 tokens, and with 8000 when the model reasons first
    (scripts/role_probe.make_chats); 300, the router's, cut it short."""
    import json

    from .report_router import local_chat

    model, _, flag = spec.partition("+")
    reasoning = flag == "reasoning"
    extra = os.environ.get("MELAMPO_LOCAL_CHAT_EXTRA", "").strip()
    return local_chat(endpoint, model, timeout=180.0 if reasoning else 60.0,
                      max_tokens=8000 if reasoning else 900, reasoning=reasoning,
                      extra=json.loads(extra) if extra else None)


def build_linker(uberon: str | None = None, ci_resources: str | None = None, chat_endpoint: str | None = None,
                 chat_models: tuple[str, ...] = ()) -> tuple[Any, list[str]]:
    """The deployment linker from the repository's data, with what is configured. Returns (linker, notes)."""
    import json

    from ..memory import anatomy_linker as al
    from ..memory import anatomy_parts as ap

    notes: list[str] = []
    lexicon = al.Lexicon.from_json(json.loads((DATA / "anatomy_lexicon.json").read_text("utf-8")))
    parts = ap.PartTable.from_json(json.loads((DATA / "anatomy_parts.json").read_text("utf-8")), lexicon)
    terms: list = []
    graph = None
    if uberon and Path(uberon).exists():
        from ..memory.anatomy_graph import AnatomyGraph

        with open(uberon, encoding="utf-8") as handle:
            terms = al.load_obo_terms(handle)
        with open(uberon, encoding="utf-8") as handle:
            graph = AnatomyGraph.from_obo(handle)
        notes.append("anatomy_graph:uberon")
    elif uberon:
        notes.append("anatomy_graph:path_not_found")
    pool, equivalent = al.build_pool(lexicon, terms)
    kwargs: dict[str, Any] = {"parts": parts, "graph": graph}
    if ci_resources:
        try:
            from ..memory import chunk_lattice as cl
            from ..memory.ci_reader import load_reader
            from ..memory.longer_names import LongerNames

            lattice = cl.ChunkLattice(cl.BlockMemory.load(cl.DEFAULT_PATH, LongerNames.load().names,
                                                          cl.load_anatomy_names()))
            kwargs.update(chunk_lattice=lattice, ci_reader=load_reader(Path(ci_resources), lattice),
                          ci_reader_mode="review")
            notes.append("kintsch_reader:review")
        except Exception as error:  # noqa: BLE001 -- missing resources: the linker reads without the reader
            notes.append(f"kintsch_reader_unavailable:{type(error).__name__}")
    if chat_endpoint and chat_models:
        try:
            kwargs["chats"] = {m: _reader_chat(chat_endpoint, m) for m in chat_models}
            notes.append("models:" + ",".join(chat_models))
        except ValueError as error:   # not a local host: refused, patient reports never leave the machine
            notes.append(f"models_refused:{error}")
    return al.AnatomyLinker(lexicon, pool, equivalent, **kwargs), notes


def one_procedure_interpreters() -> tuple[dict[str, Any], list[str]]:
    """The interpreters of the one procedure for a patient's documents: the models of
    ``MELAMPO_LOCAL_CHAT_MODELS`` on ``MELAMPO_LOCAL_CHAT_ENDPOINT`` (this machine only), with the room a whole
    document's reading needs, reasoning included."""
    import json

    from .report_router import local_chat

    endpoint = os.environ.get("MELAMPO_LOCAL_CHAT_ENDPOINT", "").strip()
    models = [m.strip() for m in os.environ.get("MELAMPO_LOCAL_CHAT_MODELS", "").split(",") if m.strip()]
    if not endpoint or not models:
        return {}, ["interpreters_not_configured"]
    extra = os.environ.get("MELAMPO_LOCAL_CHAT_EXTRA", "").strip()
    out = {}
    try:
        for spec in models:
            model, _, flag = spec.partition("+")
            reasoning = flag == "reasoning"
            out[model] = local_chat(endpoint, model, timeout=900.0 if reasoning else 300.0,
                                    max_tokens=60000 if reasoning else 16000, reasoning=reasoning,
                                    extra=json.loads(extra) if extra else None)
    except ValueError as error:   # not a local host: refused, patient reports never leave the machine
        return {}, [f"interpreters_refused:{error}"]
    return out, ["interpreters:" + ",".join(out)]


def _hpo_and_thesaurus(notes: list[str]) -> tuple[Any, Any]:
    from ..reading.normalize import HpoIndex
    from ..reading.thesaurus import from_env

    hpo = HpoIndex()
    path = os.environ.get("MELAMPO_HPO_OBO", "").strip()
    if path and Path(path).exists():
        from ..memory.disease_profiles import Terms

        with open(path, encoding="utf-8") as handle:
            hpo = HpoIndex(Terms.from_obo(handle))
        notes.append("hpo:" + Path(path).name)
    else:
        notes.append("hpo_not_configured")
    thesaurus = from_env()
    notes.append(f"thesaurus:{len(thesaurus.concepts)}")
    return hpo, thesaurus


@dataclass
class ReportReaders:
    """The two interpreters. ``linker``: an ``AnatomyLinker`` (None: the narrative is not read).
    ``lesion_segmenter`` / ``organ_segmenter``: VoxTell and TotalSegmentator, or any segmenter with the same
    interface (None: findings on the text only)."""

    linker: Any = None
    lesion_segmenter: Any = None
    organ_segmenter: Any = None
    notes: tuple[str, ...] = ()
    # the one procedure (25 November 2026): the interpreters on this machine, HPO for the codes afterwards, the
    # thesaurus of the knowledge
    interpreters: dict[str, Any] | None = None
    hpo: Any = None
    thesaurus: Any = None
    references: Any = None   # reference_values.ReferenceValues: what a card's measure is compared with
    # the Kintsch reader's knowledge given to the interpreters (the manual; the atlas with MELAMPO_UBERON): the
    # same the benches read with, connected to the patient's reading on 15 December 2026
    knowledge: Any = None
    # a case of a PUBLIC corpus, published de-identified (the evaluation on published cases, 15 December 2026):
    # its text may go to OpenRouter (``read_text(public=True)``). Never set by ``from_env``: a patient's documents
    # are read only by interpreters on this machine
    public_corpus: bool = False

    @classmethod
    def from_env(cls) -> ReportReaders:
        """Built once per configuration: the linker's data take about a second to load."""
        key = tuple(os.environ.get(name, "") for name in ENV)
        if key not in _BUILT:
            _BUILT[key] = cls._from_env()
        return _BUILT[key]

    @classmethod
    def _from_env(cls) -> ReportReaders:
        notes: list[str] = []
        linker = None
        if os.environ.get("MELAMPO_NARRATIVE_READER", "on").lower() not in ("off", "0", "false", "no"):
            try:
                models = tuple(m.strip() for m in os.environ.get("MELAMPO_LOCAL_CHAT_MODELS", "").split(",")
                               if m.strip())
                linker, built = build_linker(os.environ.get("MELAMPO_UBERON"),
                                             os.environ.get("MELAMPO_CI_RESOURCES"),
                                             os.environ.get("MELAMPO_LOCAL_CHAT_ENDPOINT"), models)
                notes += built
            except Exception as error:  # noqa: BLE001 -- the case is still read without the linker
                notes.append(f"linker_unavailable:{type(error).__name__}:{error}"[:200])
        else:
            notes.append("narrative_reader_off")
        lesion = organ = None
        if os.environ.get("MELAMPO_IMAGING_SEGMENTERS", "").lower() == "voxtell":
            from ..imaging.segmenters import TotalSegmentatorSegmenter, VoxTellSegmenter

            device = os.environ.get("MELAMPO_IMAGING_DEVICE", "cuda")
            lesion = VoxTellSegmenter(device=device)
            organ = TotalSegmentatorSegmenter(fast=False, device="gpu" if device == "cuda" else "cpu")
            notes.append(f"segmenters:voxtell+totalsegmentator:{device}")
        interpreters, built = one_procedure_interpreters()
        notes += built
        hpo, thesaurus = _hpo_and_thesaurus(notes)
        notes.append("report_reader:one")
        from ..memory.reference_values import ReferenceValues

        references = None
        try:
            references = ReferenceValues.load()
        except Exception as error:  # noqa: BLE001 -- without the library a measure is only a measure
            notes.append(f"references_unavailable:{type(error).__name__}")
        from ..reading.knowledge import Knowledge

        uberon = os.environ.get("MELAMPO_UBERON", "").strip()
        try:
            knowledge = Knowledge.load(Path(uberon) if uberon and Path(uberon).exists() else None)
            notes.append("knowledge:manual" + ("+atlas" if knowledge.anatomy is not None else ""))
        except Exception as error:  # noqa: BLE001 -- without the atlas the manual is still given
            knowledge = Knowledge.load(None)
            notes.append(f"knowledge:manual;atlas_unavailable:{type(error).__name__}")
        return cls(linker, lesion, organ, tuple(notes), interpreters, hpo, thesaurus, references, knowledge)

    # -- the narrative ---------------------------------------------------------------------------------------
    def read_sites(self, text: str, report_id: str) -> dict[str, Any]:
        """Every known anatomical name of ``text`` linked in its sentence: accepted sites and abstentions."""
        from ..memory.mention_finder import propose_mentions
        from ..memory.anatomy_linker import ACCEPTED
        from ..memory.report_graph import site_row
        from ..memory.report_state import ReportState

        language = _language(text)
        state = ReportState.parse(text)
        sites: list[dict[str, Any]] = []
        abstentions: list[dict[str, Any]] = []
        for m in propose_mentions(text, self.linker.lexicon, self.linker.parts):
            sentence = state.sentence_at(m["start"], m["end"])
            try:
                result = self.linker.link(m["mention"], sentence, report=state, at=m["start"])
            except Exception as error:  # noqa: BLE001 -- one mention must not stop the report
                abstentions.append({**m, "reason": f"linker_error:{type(error).__name__}"})
                continue
            row = site_row(report_id, m["mention"], m["start"], m["end"], result) \
                if result.status == ACCEPTED else None
            if row is not None:
                row["support"] = list(result.support)
                row["conflicts"] = list(result.conflicts)
                _finding_class_as_site(row)
                sites.append(row)
            else:
                abstentions.append({**m, "reason": result.reason, "options": list(result.options)[:5],
                                    "proposal": result.fallback or ""})
        return {"report": report_id, "language": language, "sites": sites, "abstentions": abstentions}

    # -- the one procedure ----------------------------------------------------------------------------------
    def site_code(self, site: str, sentence: str = "", side: str = "") -> tuple[str, str]:
        """The TotalSegmentator class of a card's site and why (``reading.site``): the deterministic stages of the
        anatomy linker, the site in the card's sentence, then with the card's side; never a model."""
        from ..reading.site import deterministic, site_code

        if self.linker is None:
            return "", "no_linker"
        if getattr(self, "_site_linker", None) is None:
            self._site_linker = deterministic(self.linker)
        return site_code(self._site_linker, site, sentence, side)

    def read_one(self, case_key: str, physician_note: str, bundle: Any = None,
                 router_chat: Any = None) -> dict[str, Any]:
        """Every document of the case read with the one procedure (``melampo.reading.read_text``, context
        ``case``): the same card, interpreters and comparison as for the publications; the interpreters only on
        this machine."""
        from ..reading import read_text
        from ..reading.case_sides import (
            check_parts,
            compare_with_references,
            give_the_pathology,
            image_of_cards,
            is_the_question,
            lab_lines,
            mark_read_by_the_laboratory,
        )
        from .report_router import route

        out: dict[str, Any] = {"readers": list(self.notes), "procedure": ONE, "texts": [], "findings": [],
                               "to_a_person": [], "questions": [], "statements": []}
        sources: list[tuple[str, str, dict[str, Any]]] = []
        if physician_note.strip():
            sources.append(("note", physician_note, route(physician_note, router_chat).as_dict()))
        for attachment in getattr(bundle, "attachments", ()) or ():
            if attachment.text.strip():
                sources.append((f"attachment-{attachment.index}", attachment.text, dict(attachment.routing or {})))
        if not self.interpreters:
            out["status"] = "interpreters_not_configured"
            for source_id, _, routing in sources:
                out["texts"].append({"report": source_id, "kinds": routing.get("kinds"), "read": False,
                                     "reason": "interpreters_not_configured"})
                out["to_a_person"].append({"report": source_id, "mention": "", "reason":
                                           "not read: no interpreter on this machine (MELAMPO_LOCAL_CHAT_MODELS)"})
            return out
        pathologies = {f"attachment-{a.index}": dict(getattr(a, "pathology", {}) or {})
                       for a in getattr(bundle, "attachments", ()) or ()}
        imaging_reports = [s for s in sources if IMAGING_KIND in (s[2].get("kinds") or ())]
        paired, why = _pair(imaging_reports, _usable_volumes(bundle))
        labs = {f"attachment-{a.index}": getattr(a, "lab", None) for a in getattr(bundle, "attachments", ()) or ()}
        read: list[tuple[str, str, list[dict[str, Any]]]] = []
        looked = {"findings": 0, "fields": 0, "closed": 0, "found_by_both_now": 0, "left": 0}
        for source_id, text, routing in sources:
            interpreters = routing.get("interpreters") or ()
            if source_id != "note" and _document_to_a_person(source_id, routing, out):
                continue
            if source_id != "note" and not {NARRATIVE, "pathology"} & set(interpreters):
                # what the router sends only to the laboratory extractor (a table of blood tests, a culture) is the
                # extractor's: the interpreters do not read it again
                out["texts"].append({"report": source_id, "kinds": routing.get("kinds"), "read": False,
                                     "reason": "read_by:" + ",".join(interpreters)})
                continue
            try:
                got = read_text([("", text)], "case", self.interpreters, hpo=self.hpo, thesaurus=self.thesaurus,
                                knowledge=self.knowledge, public=self.public_corpus)
            except Exception as error:  # noqa: BLE001 -- one document must not stop the case
                out["texts"].append({"report": source_id, "kinds": routing.get("kinds"), "read": False,
                                     "reason": f"reading_failed:{type(error).__name__}"})
                out["to_a_person"].append({"report": source_id, "mention": "",
                                           "reason": f"not read: {type(error).__name__}"})
                continue
            cards = []
            for card in got["cards"]:
                readings = card.pop("readings", None) or {}   # each interpreter's card: not in the case;
                # of a field read differently, what each read stays with the card: the closed answers a person is
                # asked (the review mask, 27 November 2026)
                fields = {d.removesuffix("_given_by_one") for d in card.get("doubts", ())} & set(readings and
                                                                                                   next(iter(readings.values())))
                if fields:
                    card["alternatives"] = {f: {r: rc.get(f) for r, rc in readings.items()} for f in sorted(fields)}
                card["site_code"], site_why = self.site_code(card.get("site") or "", card.get("quote") or "",
                                                             card.get("side") or "")
                if card.get("site") and not card["site_code"]:
                    card["site_code_reason"] = site_why
                cards.append(card)
            # a row the laboratory extractor read enters the case once, as its measurement; the part of the
            # document each card is in, checked with the headings the report writes (27 November 2026)
            by_lab = mark_read_by_the_laboratory(cards, lab_lines(labs.get(source_id), text)) \
                if "lab_table" in interpreters else 0
            differ = check_parts(cards, text)
            language = _language(text)
            entry = {"report": source_id, "kinds": routing.get("kinds"), "read": True, "procedure": ONE,
                     "language": language, "cards": cards, "format": got["format"],
                     "not_read_by": got["not_read"], "questions": len(got["asked"]), "status": got["status"],
                     "read_by_lab_table": by_lab, "parts_differ_from_headings": differ,
                     "second_look": got.get("second_look") or {}, "told_back": got.get("told_back") or {}}
            # what both, telling back what was understood, found stated and not read, and did not then read alike
            for lost in entry["told_back"].get("missing", []):
                out["to_a_person"].append({"report": source_id, "reason": "told_back:missing", "mention": lost["name"],
                                           "clause": lost["quote"]})
            out["texts"].append(entry)
            read.append((source_id, text, cards))
            for k in looked:
                looked[k] += int(entry["second_look"].get(k, 0) or 0)
            # what the reader before gave its findings, given to the agreed cards (27 November 2026):
            # the reference library, the pathologist's summary, the image
            ask = (lambda name, question: self.interpreters[name](question))
            measured, doubted = compare_with_references(cards, text, self.references, ask, list(self.interpreters),
                                                        report=source_id, asked=got["asked"])
            out["statements"] += measured
            out["to_a_person"] += doubted
            if "pathology" in interpreters:
                from .pathology_report import read_pathology

                summary = pathologies.get(source_id) or read_pathology(text, language).summary()
                entry["pathology"] = give_the_pathology(cards, text, summary)
            volume, reason = None, "not_an_imaging_report"
            if IMAGING_KIND in (routing.get("kinds") or ()):
                reason = why
                if paired is not None and paired[0] == source_id:
                    volume = _load(paired[1])
                    if isinstance(volume, str):
                        reason, volume = volume, None
                if volume is not None and self.lesion_segmenter is None:
                    reason = "segmenters_not_configured"
            entry["image"] = {"looked_for": image_of_cards(cards, volume, self.lesion_segmenter,
                                                           self.organ_segmenter, reason),
                              "why_not": "" if volume is not None and self.lesion_segmenter is not None else reason}
        # what the documents of the case say in contrast, looked at again by the same two interpreters on the
        # documents together (30 December 2026, in place of the recursive search inside the documents)
        out["second_look"] = {**looked, **self._statements_in_contrast(read)}
        for source_id, _, cards in read:
            for card in cards:
                if card.get("read_by"):
                    continue            # the extractor's row: its doubts are the extractor's
                # whether it is a problem, read differently, is "possible": a doubt that stays in the diagnostic
                # path, never a question for a person (the principle of doubt, 14 December 2026)
                doubts = [d for d in card["doubts"] if d != "problem"]
                if doubts:
                    out["to_a_person"].append({"report": source_id, "mention": card.get("words") or card["name"],
                                               "reason": "doubt:" + ",".join(doubts),
                                               "clause": card.get("quote", "")})
                if (card.get("image") or {}).get("review"):
                    out["to_a_person"].append({"report": source_id, "mention": card.get("words") or card["name"],
                                               "reason": ",".join(card["image"]["review"]),
                                               "clause": card.get("quote", "")})
                if is_the_question(card):
                    # what the requester suspects is the clinical question, a hypothesis, not a current finding
                    out["statements"].append({"report": source_id, "statement": "indication",
                                              "mention": card.get("words") or card.get("name", ""),
                                              "clause": card.get("quote", ""), "name": card.get("name", "")})
                    continue
                if card.get("category") == "manifestation":
                    out["findings"].append({"report": source_id, "structure": card["site_code"],
                                            "clause": card.get("quote", ""), "mention": card.get("words", ""),
                                            "name": card.get("name", ""), "state": card.get("state"),
                                            "part": card.get("part", ""),
                                            **{k: card[k] for k in ("reference", "pathology", "image")
                                               if card.get(k)}})
        out["status"] = "read"
        return out

    def _statements_in_contrast(self, read: list[tuple[str, str, list[dict[str, Any]]]]) -> dict[str, Any]:
        """``reading.second_look.compare_statements`` on the documents read; a failure leaves the contrasts as they
        were and says so."""
        from ..reading.second_look import compare_statements

        try:
            got = compare_statements(read, self.interpreters, public=self.public_corpus)
        except Exception as error:  # noqa: BLE001 -- the reading of the case stands
            return {"contrasts": 0, "failed": type(error).__name__}
        return {"contrasts": got["contrasts"], "settled": got["settled"], "contradictions": got["contradictions"],
                "contrasts_left": got["left"], "items": got["items"],
                **({"not_answered": got["not_answered"]} if got.get("not_answered") else {})}

    def read(self, case_key: str, physician_note: str, bundle: Any = None, router_chat: Any = None) -> dict[str, Any]:
        """The reading of the whole case: the physician's note and every attachment, with the one procedure."""
        return self.read_one(case_key, physician_note, bundle, router_chat)


def _document_to_a_person(source_id: str, routing: dict[str, Any], out: dict[str, Any]) -> bool:
    """A document a person must look at before it enters the case (27 November 2026, the owner's rule), the same
    for both readers: its identifiers are another patient's, or the router recognised no kind of medical document
    in it -- it is not read, and its question goes to the review (``patient_check.document_question``); one
    identifier of the patient and one of another -- it is read with its doubt, and the question goes too. Returns
    whether the document is kept out."""
    from .case_attachments import kind_not_recognised, set_aside_of
    from .patient_check import DOUBT, document_question

    why = set_aside_of(routing)
    check = (routing.get("patient") or {}).get("check", "")
    if routing.get("decision") and why != "another_patient":
        # a person decided in the review mask: the question is answered, the decision holds
        if why:
            out["texts"].append({"report": source_id, "kinds": routing.get("kinds"), "read": False, "reason": why})
        return bool(why)
    system = {"identifiers_compared": list((routing.get("patient") or {}).get("compared", [])),
              "kinds": list(routing.get("kinds") or ())}
    if why:
        out["texts"].append({"report": source_id, "kinds": routing.get("kinds"), "read": False, "reason": why})
        out["to_a_person"].append({"report": source_id, "mention": "", "reason": f"document_set_aside:{why}"})
        out["questions"].append(document_question(source_id, "other" if why == "another_patient" else why, system))
        return True
    if check == DOUBT:
        out["to_a_person"].append({"report": source_id, "mention": "", "reason": "document_identity_in_doubt"})
        out["questions"].append(document_question(source_id, DOUBT, system))
    if kind_not_recognised(routing):
        # recognised by no cue and no model was asked: read, and a person says what it is
        out["to_a_person"].append({"report": source_id, "mention": "", "reason": "document_kind_not_recognised"})
        out["questions"].append(document_question(source_id, "kind_not_recognised", system))
    return False


def _usable_volumes(bundle: Any) -> list[Any]:
    if bundle is None:
        return []
    out = []
    for study in bundle.imaging_studies():
        meta = study.metadata or {}
        vol = meta.get("volume") or {}
        if meta.get("source") == "dicom_attachment" and vol.get("usable") and \
                (vol.get("modality") or "") in VOLUME_MODALITIES and study.dicom_instances:
            out.append(study)
    return out


def _pair(reports: list, volumes: list) -> tuple[tuple[str, Any] | None, str]:
    """The one imaging report with the one volume, or why not: a report is never read on another exam."""
    if not volumes:
        return None, "no_volume_in_the_attachments"
    if len(reports) != 1 or len(volumes) != 1:
        return None, f"exam_not_paired:{len(reports)}_imaging_reports,{len(volumes)}_volumes"
    return (reports[0][0], volumes[0]), ""


def _load(study: Any) -> dict[str, Any] | str:
    """The volume (slice, row, column) with its affine (column, row, slice) -> LPS mm, or why it cannot be read."""
    import numpy as np

    from .dicom_volume import assess_series, load_volume_hu

    try:
        assessment = assess_series(study.dicom_instances)
        array = load_volume_hu(study.dicom_instances, assessment)
    except Exception as error:  # noqa: BLE001
        return f"volume_unreadable:{type(error).__name__}"
    if assessment.affine is None:
        return "volume_without_geometry"
    return {"array": np.asarray(array, dtype=np.float32), "affine": np.asarray(assessment.affine, dtype=float),
            "modality": assessment.modality or "", "study": study.study_id,
            "frame_of_reference": assessment.frame_of_reference_uid or "", "contrast": assessment.contrast}


__all__ = ["ReportReaders", "build_linker"]


def _finding_class_as_site(row: dict[str, Any]) -> None:
    """A class of the atlas that is a finding (``class_kinds``: read from UBERON and HPO, the same for every
    class) gives its site to the structure it is of; the class stays with the finding, for the image (11 November
    2026). The mention becomes the words that name the structure, if the mention holds them; else it stays."""
    import os

    from ..memory.class_kinds import as_site

    if os.environ.get("MELAMPO_FINDER", "") == "2026-11-11":
        return      # the samples labelled before 12 November 2026 are drawn as they were
    site = as_site(row["cid"])
    if "finding_class" not in site:
        return
    row.update(cid=site["cid"], finding_class=site["finding_class"], phenotype=site["phenotype"],
               phenotype_name=site["phenotype_name"])
    import json as _json

    from ..memory.class_kinds import LEXICON

    mention = row["mention"]
    c = _json.loads(LEXICON.read_text("utf-8"))["classes"].get(site["cid"], {})
    names = list(c.get("en", [])) + list(c.get("it", []))
    low = mention.lower()
    for n in sorted(names, key=len, reverse=True):
        at = low.find(n.lower())
        if at >= 0:
            row["mention"] = mention[at:at + len(n)]
            row["start"] = int(row["start"]) + at
            row["end"] = row["start"] + len(n)
            break
