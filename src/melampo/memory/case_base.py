"""The confirmed cases, in the database, to compare a new case with them (28 November 2026; ``reasoning.case_analogy``).

**What enters.** A case whose diagnosis is confirmed by a source independent of Melampo's reasoning, the rule of
the learning cycle (``governance.confirmation_registry``): histopathology, the clinical outcome, a reference
standard, or a review blind to Melampo's suggestion. A diagnosis accepted from Melampo's own screen does not enter:
the system would find its own proposals again in every similar case. A case can carry more than one confirmed
diagnosis (two diseases together are what the lateral part looks for). A physician's confirmation is a proposal
until a second person confirms it (``data.case_review``, the mask of the confirmed cases), as every confirmation in
Melampo.

**Where.** In FalkorDB, the graph ``melampo_cases``, written by ``memory.case_graph_store`` as every case graph is,
with the confirmation on the case node and a ``(:Case)-[:CONFIRMED_AS]->(:ConfirmedDiagnosis)`` per diagnosis.
``MELAMPO_CASE_BASE=falkordb`` uses the project's connection (``data/falkordb_config.toml``: FalkorDBLite on this
computer, or a FalkorDB server); a path ending in ``.db`` is a FalkorDBLite file. A server reached over the network
must use TLS (the free FalkorDB Cloud instance has none and keeps nothing: it was set aside for patients' data on
22 November 2026).

**Pseudonymised, not anonymous** (``pseudonymise``). What goes into the database is the case's graph with what
identifies the person taken out, as the EDPB's guidelines on pseudonymisation (01/2025) describe it: the case is
known by a key that is an HMAC of its id with a secret (``DB_PASSWORD``) that stays with the controller; the words
are de-identified (``data.deidentify``: the patient's names, any name after a label, fiscal codes, record numbers,
contacts, addresses, places, an age above 89); every date is moved by a number of days drawn from the same secret,
so the intervals stay exact; the offsets into the original documents, the ids of documents and facts, the image
digests (an image's hash identifies the study), the scanner's frame of reference and the coordinates are left
out; the candidates Melampo proposed are not stored (the system's own output). For whoever keeps the original
case folders the data stay personal data: the EDPB's draft guidelines on anonymisation (02/2026, 7 July 2026)
assess identifiability from each entity's means, the controller included, and a processor (a database host) from
the controller's. So these are health data, pseudonymised, kept under the controller's security; what leaves the
controller goes through the anonymisation procedure (``memory.case_anonymisation``), never as these records.

Each case falls in one part, fixed by its key (``data.review_feedback.part_of``): one in five *measures* and
is never retrieved as a similar case, so that the comparison can be measured on cases it never learned from; the
others are retrieved. Two origins: ``physician`` (a case of the review mask) and ``published_case:<reference>`` (a
case report of the literature, read by the same procedure as any text; its text is not kept).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
import math
import os
import re
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..clinical import case_graph as cg
from ..governance.confirmation_registry import (
    INDEPENDENT_SOURCES,
    REJECT_NOT_INDEPENDENT,
    REJECT_REVIEWER_SAW_SUGGESTION,
    REJECT_UNSPECIFIED_SOURCE,
    SOURCE_INDEPENDENT_REVIEW,
    SOURCE_UNSPECIFIED,
)

ENV = "MELAMPO_CASE_BASE"
SECRET_ENV = "DB_PASSWORD"
GRAPH = "melampo_cases"
PHYSICIAN = "physician"
PUBLISHED = "published_case"
RETRIEVED_PART = "train"
_KEY = re.compile(r"c-[0-9a-f]{16}")
_IMAGE_READ = ("agree", "unchecked", "ambiguous")      # imaging.findings: the statuses whose measures are kept
# what of the image side would identify the study or the person: the scanner's frame (a DICOM UID), where the
# lesion is in the scanner's coordinates, the files
_IMAGE_LEFT_OUT = ("frame_of_reference", "centroid_mm", "bbox_mm", "fragments", "second")
_LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")


# -- the pseudonymisation ----------------------------------------------------------------------------------------
def stored_key(case_id: str, secret: str) -> str:
    """The key a case is stored with: an HMAC-SHA256 of its id with the controller's secret (EDPB 01/2025: a
    pseudonym that cannot be computed again without the secret)."""
    if not secret:
        raise ValueError(f"the case base needs {SECRET_ENV}: the key of a case is an HMAC with that secret")
    return "c-" + hmac.new(secret.encode(), f"melampo-case|{case_id}".encode(), hashlib.sha256).hexdigest()[:16]


def date_shift(case_id: str, secret: str) -> int:
    """The days every date of a case moves: 30 to 364, forward or back, drawn from the secret and the case."""
    n = int(hmac.new(secret.encode(), f"melampo-date-shift|{case_id}".encode(), hashlib.sha256).hexdigest(), 16)
    return (30 + n % 335) * (1 if (n >> 64) % 2 else -1)


def _move(value: str, days: int) -> str:
    try:
        return (dt.date.fromisoformat(str(value)[:10]) + dt.timedelta(days=days)).isoformat() if value else ""
    except ValueError:
        return ""


def pseudonymise(graph: cg.CaseGraph, *, secret: str, names: Iterable[str] = (),
                 key: str = "") -> tuple[cg.CaseGraph, dict[str, int]]:
    """The case's graph as it is stored: pseudonymised (see the module). Returns the graph and how many things of
    each kind were replaced or left out (never what)."""
    from ..data.deidentify import deidentify

    names = [n for n in names if n]
    key = key or stored_key(graph.case_id, secret)
    days = date_shift(graph.case_id, secret)
    kinds: dict[str, int] = {}

    def count(kind: str, n: int = 1) -> None:
        kinds[kind] = kinds.get(kind, 0) + n

    def clean(value: Any) -> Any:
        if isinstance(value, str):
            done = deidentify(value, names, days)
            for k, n in done.kinds.items():
                count(k, n)
            return done.text
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        return value

    def provenance(p: cg.Provenance | None, document: str) -> cg.Provenance | None:
        return None if p is None else cg.Provenance(document=document, words=clean(p.words))

    def concept(c: cg.Concept | None) -> cg.Concept | None:
        # the label of a code may be the words of the report (a card's name): de-identified as they are
        return None if c is None else cg.Concept(c.system, c.code, clean(c.label))

    doc_ids = {d.document_id: f"d{i}" for i, d in enumerate(graph.documents, 1)}
    fact_ids: dict[str, str] = {}
    fact_ids.update({f.finding_id: f"f{i}" for i, f in enumerate(graph.findings, 1)})
    fact_ids.update({m.measurement_id: f"m{i}" for i, m in enumerate(graph.measurements, 1)})
    fact_ids.update({m.medication_id: f"rx{i}" for i, m in enumerate(graph.medications, 1)})
    out = cg.CaseGraph(key, snapshot=cg.KnowledgeSnapshot(dict(graph.snapshot.sources), graph.snapshot.taken))
    for d in graph.documents:
        out.documents.append(cg.Document(doc_ids[d.document_id], d.kind, clean(d.title), _move(d.date, days),
                                         list(d.areas), d.modality))
    for f in graph.findings:
        details = {k: v for k, v in (f.details or {}).items() if k != "image"}
        details = clean(details)
        if isinstance((f.details or {}).get("image"), dict):
            image = {k: v for k, v in f.details["image"].items() if k not in _IMAGE_LEFT_OUT}
            if isinstance(image.get("measures"), dict):
                image["measures"] = {k: v for k, v in image["measures"].items() if k not in _IMAGE_LEFT_OUT}
            count("image_coordinates_and_frame", sum(k in f.details["image"] for k in _IMAGE_LEFT_OUT))
            details["image"] = image
        document = doc_ids.get(f.document, f.document)
        out.findings.append(cg.Finding(fact_ids[f.finding_id], document, clean(f.words), provenance(f.provenance, document),
                                       f.site, clean(f.site_words), f.polarity, f.certainty, f.temporality, concept(f.concept),
                                       _move(f.date, days), details))
    for m in graph.measurements:
        document = doc_ids.get(m.document, m.document)
        out.measurements.append(cg.Measurement(fact_ids[m.measurement_id], document, clean(m.analyte), clean(m.value),
                                               provenance(m.provenance, document), m.unit, clean(m.reference),
                                               m.interpretation, concept(m.code), _move(m.date, days)))
    for m in graph.medications:
        document = doc_ids.get(m.provenance.document, "note")
        out.medications.append(cg.Medication(fact_ids[m.medication_id], clean(m.words), provenance(m.provenance, document),
                                             clean(m.name), m.kind, m.dose, m.unit, m.frequency, m.route,
                                             _move(m.start, days), _move(m.end, days), [concept(c) for c in m.codes]))
    count("image_digest", len(graph.imprints))
    disease_ids = 0
    for d in graph.diseases:
        if d.branch == cg.CANDIDATE_DISEASES:
            count("candidate_of_melampo")
            continue
        disease_ids += 1
        document = doc_ids.get(d.provenance.document, "") if d.provenance is not None else ""
        out.diseases.append(cg.Disease(f"dx{disease_ids}", d.branch, clean(d.words), d.origin,
                                       provenance(d.provenance, document), concept(d.concept), clean(d.status_words),
                                       _move(d.date, days)))
    for p in graph.drug_profiles:
        if p.medication_id in fact_ids:
            out.drug_profiles.append(cg.DrugProfile.from_dict({**p.as_dict(), "medication_id": fact_ids[p.medication_id]}))
    for x in graph.drug_interactions:
        if x.medication in fact_ids and x.other in fact_ids:
            out.drug_interactions.append(cg.DrugInteraction.from_dict(
                {**x.as_dict(), "medication": fact_ids[x.medication], "other": fact_ids[x.other]}))
    for x in graph.drug_effects:
        if x.medication in fact_ids and x.finding in fact_ids:
            out.drug_effects.append(cg.DrugEffect.from_dict(
                {**x.as_dict(), "medication": fact_ids[x.medication], "finding": fact_ids[x.finding]}))
    count("offsets_into_documents", sum(1 for f in graph.findings if f.provenance.start is not None))
    return out, kinds


# -- the abstract the comparison reads -----------------------------------------------------------------------------
def _days(value: str, first: dt.date | None) -> int | None:
    try:
        return (dt.date.fromisoformat(str(value)[:10]) - first).days if value and first else None
    except ValueError:
        return None


def _first_date(graph: cg.CaseGraph) -> dt.date | None:
    dates = []
    for value in [*(x.date for x in [*graph.findings, *graph.measurements, *graph.documents]),
                  *(v for m in graph.medications for v in (m.start, m.end))]:
        try:
            dates.append(dt.date.fromisoformat(str(value)[:10]))
        except ValueError:
            continue
    return min(dates) if dates else None


def _number(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(out) else out


def image_abstract(image: dict[str, Any]) -> dict[str, Any]:
    """What the imaging interpreter measured of one lesion, as the comparison reads it: the shape descriptors and
    the volume, the largest axial diameter, the density bands and its words (composition, relative to the
    surroundings, flags), the margins, the structures involved with their relation, the position in the host."""
    out: dict[str, Any] = {"status": str(image.get("status") or "")}
    if out["status"] not in _IMAGE_READ:
        return out
    m = image.get("measures") or {}
    shape = {k: _number(m.get(k)) for k in ("sphericity", "elongation", "flatness", "volume_mm3")}
    shape = {k: v for k, v in shape.items() if v is not None}
    if shape:
        out["shape"] = shape
    if _number(m.get("longest_axial_diameter_mm")) is not None:
        out["longest_axial_mm"] = round(float(m["longest_axial_diameter_mm"]), 1)
    d = image.get("density") or {}
    if d:
        out["density"] = {k: d[k] for k in ("units", "composition", "relative") if d.get(k)}
        if d.get("bands"):
            out["density"]["bands"] = {k: round(float(v), 4) for k, v in d["bands"].items()}
        if d.get("flags"):
            out["density"]["flags"] = sorted(str(f) for f in d["flags"])
    g = image.get("margins") or {}
    if g.get("contour") or g.get("sharpness"):
        out["margins"] = {k: g[k] for k in ("contour", "sharpness") if g.get(k)}
    s = image.get("spicules") or {}
    if s.get("category"):
        out["spicules"] = {"category": s["category"], "spicules": int(s.get("spicules") or 0),
                           "lobulation": float(s.get("lobulation") or 0.0), "outline": str(s.get("outline") or "")}
    involved = [{"structure": str(i.get("structure")), "relation": str(i.get("relation"))}
                for i in image.get("involvement") or () if i.get("structure") and i.get("relation")]
    if involved:
        out["involvement"] = involved
    p = image.get("position") or {}
    if p.get("host"):
        out["position"] = {"host": p["host"], "zone": p.get("zone", ""), "touches_surface": bool(p.get("touches_surface"))}
    return out


def abstract_of(graph: cg.CaseGraph, *, keep_ids: bool = False) -> dict[str, Any]:
    """The facts of a case's graph as the comparison reads them, dates as days from the first fact.
    ``keep_ids``: the fact ids of the graph beside the numbered ones (to report on the case being compared)."""
    first = _first_date(graph)
    out: dict[str, Any] = {"findings": [], "measurements": [], "medications": [], "present_diseases": []}
    for i, f in enumerate(graph.findings, 1):
        details = f.details or {}
        item = {"id": f"f{i}", "concept": f.concept.curie if f.concept is not None and f.concept.code else "",
                "name": str(details.get("name") or ""), "words": f.words, "site": f.site, "site_words": f.site_words,
                "polarity": f.polarity, "certainty": f.certainty, "temporality": f.temporality,
                "day": _days(f.date, first)}
        for k in ("what", "interpretation", "value", "side"):
            if details.get(k) not in (None, ""):
                item[k] = details[k]
        if isinstance(details.get("image"), dict):
            item["image"] = image_abstract(details["image"])
        if keep_ids:
            item["fact"] = f.finding_id
        out["findings"].append(item)
    for i, m in enumerate(graph.measurements, 1):
        item = {"id": f"m{i}", "analyte": m.analyte, "code": m.code.curie if m.code is not None and m.code.code else "",
                "interpretation": m.interpretation, "value": _number(m.value), "unit": m.unit,
                "day": _days(m.date, first)}
        if keep_ids:
            item["fact"] = m.measurement_id
        out["measurements"].append(item)
    profiles = {p.medication_id: p for p in graph.drug_profiles}
    for i, m in enumerate(graph.medications, 1):
        p = profiles.get(m.medication_id)
        atc = (p.atc if p is not None else "") or next((c.curie for c in m.codes if c.system.upper() == "ATC"), "")
        item = {"id": f"d{i}", "ingredient": (p.inn or p.ingredient) if p is not None else (m.name or m.words),
                "atc": atc, "kind": m.kind, "day_start": _days(m.start, first), "day_end": _days(m.end, first)}
        if keep_ids:
            item["fact"] = m.medication_id
        out["medications"].append(item)
    for i, d in enumerate(graph.branch(cg.PRESENT_DISEASES), 1):
        out["present_diseases"].append({"id": f"p{i}", "words": d.words,
                                        "concept": d.concept.curie if d.concept is not None and d.concept.code else ""})
    return out


# -- the confirmation ------------------------------------------------------------------------------------------
def confirmation_problems(diagnoses: list[dict[str, str]], basis: str, origin: str, blinded: bool | None) -> list[str]:
    """Why a confirmation cannot enter the base (empty: it can): the rule of the learning cycle."""
    out = []
    if not diagnoses or any(not str(d.get("words") or d.get("concept") or "").strip() for d in diagnoses):
        out.append("every confirmed diagnosis has its words or its concept")
    if not basis or basis == SOURCE_UNSPECIFIED:
        out.append(REJECT_UNSPECIFIED_SOURCE)
    elif basis not in INDEPENDENT_SOURCES:
        out.append(REJECT_NOT_INDEPENDENT)
    elif basis == SOURCE_INDEPENDENT_REVIEW and blinded is not True:
        out.append(REJECT_REVIEWER_SAW_SUGGESTION)
    if origin != PHYSICIAN and not (origin.startswith(f"{PUBLISHED}:") and origin[len(PUBLISHED) + 1:]):
        out.append(f"the origin is {PHYSICIAN!r} or {PUBLISHED!r}:<reference>")
    return out


@dataclass
class ConfirmedCase:
    case: str                                       # the stored key (``stored_key``)
    diagnoses: list[dict[str, str]]                 # [{"concept": "MONDO:...", "words": ...}], one or more
    basis: str
    origin: str
    graph: cg.CaseGraph                             # pseudonymised
    blinded: bool | None = None
    by: list[str] = field(default_factory=list)     # pseudonymous keys of who proposed and who confirmed
    part: str = ""
    at: str = ""
    _facts: dict[str, Any] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        from ..data.review_feedback import part_of

        self.part = self.part or part_of(self.case)

    @property
    def retrieved(self) -> bool:
        return self.part == RETRIEVED_PART

    @property
    def facts(self) -> dict[str, Any]:
        if self._facts is None:
            self._facts = abstract_of(self.graph)
        return self._facts

    def header(self) -> dict[str, Any]:
        return {"diagnoses": self.diagnoses, "basis": self.basis, "origin": self.origin, "blinded": self.blinded,
                "by": self.by, "part": self.part, "at": self.at}


class CaseBase:
    """The confirmed cases in a FalkorDB graph (``select_graph`` of a FalkorDB or FalkorDBLite connection)."""

    def __init__(self, graph: Any, secret: str | None = None, where: str = ""):
        self.graph = graph
        self.secret = os.environ.get(SECRET_ENV, "") if secret is None else secret
        self.where = where

    @classmethod
    def from_env(cls) -> CaseBase | None:
        """``MELAMPO_CASE_BASE``: ``falkordb`` (the project's connection) or a FalkorDBLite file (``*.db``)."""
        value = os.environ.get(ENV, "").strip()
        if not value:
            return None
        if value.endswith(".db"):
            from redislite.falkordb_client import FalkorDB

            Path(value).parent.mkdir(parents=True, exist_ok=True)
            return cls(FalkorDB(value).select_graph(GRAPH), where=f"falkordblite:{value}")
        if value == "falkordb":
            from .falkordb_connection import (
                MODE_SERVICE,
                FalkorDBConfig,
                connect,
                service_override,
            )

            config = service_override(FalkorDBConfig.from_file())
            if config.mode == MODE_SERVICE and not config.service_ssl and config.service_host not in _LOCAL_HOSTS:
                raise ValueError("the case base on a FalkorDB server reached over the network needs TLS (ssl = true): "
                                 "the cases are health data")
            where = (f"falkordb:{config.service_host}:{config.service_port}" if config.mode == MODE_SERVICE
                     else f"falkordblite:{config.lite_db_path}")
            return cls(connect(config).select_graph(GRAPH), where=where)
        raise ValueError(f"{ENV} is 'falkordb' or the path of a FalkorDBLite file ending in .db, not {value!r}")

    def key_of(self, case_id: str) -> str:
        return stored_key(case_id, self.secret)

    def add(self, graph: cg.CaseGraph, diagnoses: list[dict[str, str]], basis: str, origin: str = PHYSICIAN, *,
            names: Iterable[str] = (), blinded: bool | None = None, by: Iterable[str] = ()) -> dict[str, Any]:
        """Pseudonymise the case's graph and write it with its confirmation (an earlier version is replaced)."""
        from .case_graph_store import load_case

        clean = [{"concept": str(d.get("concept") or "").strip(), "words": str(d.get("words") or "").strip()}
                 for d in diagnoses]
        problems = confirmation_problems(clean, basis, origin, blinded)
        if not (graph.findings or graph.measurements):
            problems.append("a case without findings or laboratory values cannot be compared")
        if problems:
            raise ValueError("; ".join(problems))
        source_id = graph.case_id if origin == PHYSICIAN else origin
        key = self.key_of(source_id)
        stored, kinds = pseudonymise(graph, secret=self.secret, names=names, key=key)
        record = ConfirmedCase(key, clean, basis, origin, stored, blinded, list(by),
                               at=time.strftime("%Y-%m-%dT%H:%M:%S"))
        load_case(self.graph, stored)
        self.graph.query("MATCH (c:Case {id: $case}) SET c.confirmed = true, c.confirmation = $record",
                         params={"case": key, "record": json.dumps(record.header(), ensure_ascii=False)})
        self.graph.query("UNWIND $rows AS row MATCH (c:Case {id: $case}) CREATE (c)-[:CONFIRMED_AS]->"
                         "(:ConfirmedDiagnosis {case: $case, id: row.id, concept: row.concept, words: row.words})",
                         params={"case": key, "rows": [{"id": f"{key}/{i}", **d} for i, d in enumerate(clean, 1)]})
        return {"case": key, "part": record.part, "replaced": kinds, "findings": len(stored.findings),
                "measurements": len(stored.measurements)}

    def remove(self, key: str) -> None:
        self.graph.query("MATCH (n {case: $case}) DETACH DELETE n", params={"case": key})

    def confirmations(self) -> list[tuple[str, dict[str, Any]]]:
        """The key and the confirmation of every case, without reading the graphs."""
        got = self.graph.query("MATCH (c:Case) WHERE c.confirmed = true RETURN c.id, c.confirmation ORDER BY c.id")
        return [(k, json.loads(h)) for k, h in got.result_set]

    def records(self) -> list[ConfirmedCase]:
        from .case_graph_store import read_case

        out = []
        for key, head in self.confirmations():
            out.append(ConfirmedCase(key, head["diagnoses"], head["basis"], head["origin"], read_case(self.graph, key),
                                     head.get("blinded"), list(head.get("by") or []), head.get("part", ""),
                                     head.get("at", "")))
        return out

    def retrievable(self, *, besides: str = "") -> Iterator[ConfirmedCase]:
        """The cases a new case may be compared with: the part that is retrieved, the case itself left out."""
        for record in self.records():
            if record.retrieved and record.case != besides:
                yield record

    def __len__(self) -> int:
        return len(self.confirmations())


__all__ = ["ENV", "GRAPH", "PHYSICIAN", "PUBLISHED", "SECRET_ENV", "CaseBase", "ConfirmedCase", "abstract_of",
           "confirmation_problems", "date_shift", "image_abstract", "pseudonymise", "stored_key"]
