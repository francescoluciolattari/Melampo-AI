"""The memory of the evidence: what the sources say, what follows from it today, and how it changed (30 December 2026).

A persistent memory in FalkorDB, outside the models and the same for all of them. Every text is read once; what it says
stays here with its sentence and its source; what Melampo concludes is computed from the evidence that stands, and is
computed again when the evidence changes. Five levels::

    (:Study)<-[:OF]-(:Source)<-[:IN]-(:Passage)<-[:FROM]-(:Evidence)-[:ON]->(:Claim)<-[:ABOUT]-(:Conclusion)
    (:Revision)  what changed, when, why, by whom, and who confirmed it

**Nothing is deleted.** Evidence and conclusions have the day they were known and the day they stopped being held
(``known_from``, ``known_to``), beside the year their source was published: the two times of Graphiti's temporal graph
(arXiv 2501.13956), whose design this follows. So the memory can be read as it was on any day, and a diagnosis can be
explained with what was known when it was made.

**What is not Graphiti's.** There a model decides which fact a new one invalidates. Here no model decides anything:

* a new study never erases an old one: it adds its evidence, and the weight is computed again on all that stands
  (``evidence_weight``, one count for each study);
* evidence closes for a fact, never for an opinion: its source was retracted, a new edition of its source says
  otherwise or again, a curated source no longer holds it, or a person closed it with a reason and a second person
  confirmed;
* what depended on it is computed again at once, and only that.

**The state of a conclusion** (after PACMI's validity states, arXiv 2610.05732): ``in_force``; ``to_verify`` (the studies
that stand disagree, or a source was questioned or replaced by an edition that does not speak of it: it is used, and the
doubt is said; a source with an erratum is said beside, in ``notes``, and is no doubt); ``withdrawn`` (nothing it rested on stands). A conclusion that changed is superseded by its
next version and stays readable (``history``). The diagnosis and the models are given only today's version of the first
two (``profiles``, ``dossier``): given old and new together, models mix them (arXiv 2610.30631).

**Weights are never typed.** To change one, evidence is added with its source, or closed with its reason.

In development this is one file of FalkorDBLite that each run downloads, uses and saves; on a server only the address
changes (``falkordb_connection``). Only knowledge is here, never a patient. A memory is ``open`` (its sources may be
published) or ``private`` (books under copyright, sources for research only): an open one refuses the others.
"""

from __future__ import annotations

import datetime
import gzip
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ..clinical import case_graph as cg
from . import disease_profiles as dp
from . import evidence_weight as ew

GRAPH = "melampo_evidence"
FOREVER = "9999-12-31"
KINDS = ("manifestation", "test", "score", "prognosis")     # prognosis: outside the project, set apart, never read
STATES = ("in_force", "to_verify", "withdrawn")
SOURCE_STATES = ("valid", "corrected", "concern", "retracted", "replaced")
CURATED = ("HPO annotations", "Disease Ontology has_symptom")
REGISTERS = "PubMed/Crossref"        # who states a retraction or a new edition; anyone else is a person
BATCH = 2000
METHOD = "2"        # how a conclusion follows from its evidence; when it changes, every conclusion is computed again
# what each kind of node is linked to, and by which of its properties, in the neutral copy (``dump``)
LINKS = {"Source": "MATCH (n:Source)-[:OF]->(t:Study) RETURN n, t.id", "Passage": "MATCH (n:Passage)-[:IN]->(t:Source) "
         "RETURN n, t.id", "Evidence": "MATCH (n:Evidence)-[:FROM]->(t:Passage) RETURN n, t.id"}
PLAIN = ("Memory", "Study", "Alias", "Claim", "Conclusion", "Revision", "Reading")
NUMBERS = ("with_disease", "sensitivity", "specificity", "lr_positive", "lr_negative", "verbal")


class Refused(ValueError):
    """What the memory does not accept, with the reason."""


def _id(*parts: Any) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]


def _dump(x: Any) -> str:
    return json.dumps(x, ensure_ascii=False, sort_keys=True)


def source_id(source: dict[str, Any]) -> str:
    for k in ("pmcid", "pmid", "doi", "id", "title"):
        if str(source.get(k) or "").strip():
            return str(source[k]).strip()
    raise Refused("a source without a name: what it says cannot be checked")


def names_of_source(source: dict[str, Any]) -> list[str]:
    """Every identifier of a source, so that it is found by any of them."""
    return sorted({str(source.get(k) or "").strip().lower() for k in ("pmcid", "pmid", "doi", "id", "reference")} - {""})


def claim_id(disease: str, kind: str, about: str) -> str:
    return f"{disease}|{kind}|{about}"


class EvidenceMemory:
    def __init__(self, graph: Any, *, scope: str = "", today: str = "", db: Any = None):
        self.graph, self.db = graph, db
        self.today = today or datetime.date.today().isoformat()
        for label, key in (("Study", "id"), ("Source", "id"), ("Passage", "id"), ("Evidence", "id"),
                           ("Evidence", "source"), ("Evidence", "claim"), ("Source", "replaced_by"), ("Claim", "id"),
                           ("Claim", "disease"), ("Conclusion", "claim"), ("Alias", "name"), ("Reading", "key")):
            try:
                graph.query(f"CREATE INDEX FOR (n:{label}) ON (n.{key})")
            except Exception:  # noqa: BLE001  it is there already
                pass
        kept = self._rows("MATCH (m:Memory) RETURN m.scope")
        if not kept:
            self._run("CREATE (:Memory {scope: $s, made: $d, method: $m})", s=scope or "open", d=self.today, m=METHOD)
        self.scope = kept[0][0] if kept else (scope or "open")
        if scope and scope != self.scope:
            raise Refused(f"this memory is {self.scope}, not {scope}")

    @classmethod
    def open(cls, path: str | Path = "", *, scope: str = "", today: str = "") -> EvidenceMemory:
        """A file of FalkorDBLite, or (no path) the server of ``data/falkordb_config.toml``."""
        if path:
            from redislite.falkordb_client import FalkorDB

            Path(path).parent.mkdir(parents=True, exist_ok=True)
            db = FalkorDB(str(path))
        else:
            from .falkordb_connection import connect

            db = connect()
        return cls(db.select_graph(GRAPH), scope=scope, today=today, db=db)

    def close(self) -> None:
        if self.db is not None and hasattr(self.db, "close"):
            self.db.close()

    def _run(self, query: str, **params: Any) -> Any:
        return self.graph.query(query, params=params)

    def _rows(self, query: str, **params: Any) -> list[list[Any]]:
        return list(getattr(self._run(query, **params), "result_set", None) or [])

    def _each(self, query: str, rows: list[Any], **params: Any) -> list[list[Any]]:
        """A query on many rows, some thousands at a time."""
        out: list[list[Any]] = []
        for i in range(0, len(rows), BATCH):
            out += self._rows(query, rows=rows[i:i + BATCH], **params)
        return out

    # -- what is learned -----------------------------------------------------------------------------------------

    def learn(self, measures: Iterable[dict[str, Any]], *, diseases: dict[str, str] | None = None,
              by: str = "review") -> dict[str, int]:
        """What the interpreters read and the judges verified (the rows of ``measures.jsonl``): each once, however
        many times it is given. ``diseases``: name -> MONDO id. Returns what was new."""
        diseases = diseases or {}
        rows, refused = [], 0
        for m in measures:
            kind = "prognosis" if m.get("category") == "outcome" else str(m.get("category") or "manifestation")
            source = m.get("source") or {}
            if kind not in KINDS or not self._may_hold(source):
                refused += 1
                continue
            name = str(m.get("disease") or "")
            about = str(m.get("key") or dp.norm(m.get("manifestation", "")))
            record = {k: v for k, v in m.items() if k != "source"}
            rows.append(self._row(diseases.get(name) or name, name, kind, about, str(m.get("manifestation") or ""),
                                  source, str(m.get("quote") or ""), record))
        return {**self._add(rows, by), "refused": refused}

    def learn_curated(self, profiles: Iterable[dict[str, Any]], *, version: str, by: str = "curated sources",
                      ) -> dict[str, int]:
        """The annotations of the curated sources (HPO, Disease Ontology) as they are in this version. What an
        earlier version held for these diseases and this one does not is closed, for that reason."""
        rows, seen = [], set()
        for p in profiles:
            for m in p.get("manifestations") or []:
                concept = m.get("concept") or {}
                about = concept.get("code") or dp.norm(m["words"])
                for c in m.get("citations") or []:
                    if c.get("source") not in CURATED:      # read in a text: it comes with the measures
                        continue
                    source = {"id": c.get("reference") or c.get("id"), "curated_by": c.get("source"),
                              "licence": c.get("licence", ""), "kind": "curated"}
                    record = {"curated": c, "typicality": m.get("typicality", ""), "concept": concept,
                              "manifestation": m["words"]}
                    rows.append(self._row(p["disease_id"], p["words"], "manifestation", about, m["words"], source,
                                          "", record))
                    seen.add(rows[-1]["id"])
        new = self._add(rows, f"{by} {version}")
        held = self._each("UNWIND $rows AS d MATCH (c:Claim {disease: d}) WITH c MATCH (e:Evidence {claim: c.id}) "
                          "WHERE e.curated AND e.known_to = $f RETURN e.id", sorted({r["disease"] for r in rows}), f=FOREVER)
        gone = [i for (i,) in held if i not in seen]
        if gone:
            self._close(gone, f"no longer in the curated sources ({version})", by)
        return {**new, "closed": len(gone)}

    def _may_hold(self, source: dict[str, Any]) -> bool:
        """An open memory is published: nothing for research only, and no file whose licence is not open."""
        if self.scope == "private":
            return True
        return source.get("use") != "research only" and not (
            source.get("file") and not dp.open_for_use(str(source.get("licence") or "")))

    def _row(self, disease: str, disease_words: str, kind: str, about: str, words: str, source: dict[str, Any],
             quote: str, record: dict[str, Any]) -> dict[str, Any]:
        sid = source_id(source)
        where = str(source.get("pages") or source.get("read") or "")
        return {"id": _id(sid, disease, kind, about, quote, record.get("reader"), record.get("readers"),
                          {k: record.get(k) for k in (*NUMBERS, "direction", "absent_of", "curated")}),
                "disease": disease, "disease_words": disease_words, "kind": kind, "about": about, "words": words,
                "claim": claim_id(disease, kind, about), "source": sid, "study": str(source.get("study") or "") or sid,
                "title": str(source.get("title") or ""), "published": str(source.get("year") or ""),
                "source_record": _dump(source), "names": names_of_source(source) or [sid.lower()],
                "passage": _id(sid, quote, where), "quote": quote, "where": where, "record": _dump(record),
                "curated": bool(record.get("curated"))}

    def _add(self, rows: list[dict[str, Any]], by: str) -> dict[str, int]:
        rows = list({r["id"]: r for r in rows}.values())
        known = {i for (i,) in self._each("UNWIND $rows AS i MATCH (e:Evidence {id: i}) RETURN e.id",
                                          [r["id"] for r in rows])}
        rows = [r for r in rows if r["id"] not in known]
        if not rows:
            return {"evidence": 0, "sources": 0, "conclusions": 0}
        # a source known by another of its names is that source
        aliases = {n: s for n, s in self._each("UNWIND $rows AS n MATCH (a:Alias {name: n}) RETURN a.name, a.source",
                                               sorted({n for r in rows for n in r["names"]}))}
        for r in rows:
            r["source"] = next((aliases[n] for n in r["names"] if n in aliases), r["source"])
            for n in r["names"]:
                aliases.setdefault(n, r["source"])
        sources = list({r["source"]: r for r in rows}.values())
        have = {s for (s,) in self._each("UNWIND $rows AS i MATCH (s:Source {id: i}) RETURN s.id",
                                         [r["source"] for r in sources])}
        fresh = [r for r in sources if r["source"] not in have]
        self._each("UNWIND $rows AS r MERGE (t:Study {id: r.study}) CREATE (:Source {id: r.source, title: r.title, "
                   "published: r.published, record: r.source_record, status: 'valid', status_since: $d, status_why: '', "
                   "replaced_by: ''})-[:OF]->(t)", fresh, d=self.today)
        self._each("UNWIND $rows AS r MERGE (a:Alias {name: r.n}) ON CREATE SET a.source = r.s",
                   [{"n": n, "s": s} for n, s in aliases.items()])
        claims = list({r["claim"]: r for r in rows}.values())
        self._each("UNWIND $rows AS r MERGE (c:Claim {id: r.claim}) ON CREATE SET c.disease = r.disease, "
                   "c.disease_words = r.disease_words, c.kind = r.kind, c.about = r.about, c.words = r.words", claims)
        passages = list({r["passage"]: r for r in rows}.values())
        self._each("UNWIND $rows AS r MATCH (s:Source {id: r.source}) MERGE (p:Passage {id: r.passage}) "
                   "ON CREATE SET p.quote = r.quote, p.where = r.where MERGE (p)-[:IN]->(s)", passages)
        self._each("UNWIND $rows AS r MATCH (p:Passage {id: r.passage}), (c:Claim {id: r.claim}) "
                   "CREATE (p)<-[:FROM]-(:Evidence {id: r.id, source: r.source, claim: r.claim, record: r.record, curated: r.curated, known_from: $d, "
                   "known_to: $f, closed_why: ''})-[:ON]->(c)", rows, d=self.today, f=FOREVER)
        self._revision("learned", f"{len(rows)} pieces of evidence from {len(sources)} sources", by=by,
                       what={"sources": [r["source"] for r in sources][:50]})
        # what comes from a retracted source is kept and closed; a new edition closes what the old one said of the same
        retracted = {i for i, status in self._each("UNWIND $rows AS i MATCH (s:Source {id: i}) RETURN s.id, s.status",
                                                   [r["source"] for r in sources]) if status == "retracted"}
        bad = [r["id"] for r in rows if r["source"] in retracted]
        if bad:
            self._shut(bad, "its source is retracted")
        self._shut_replaced([r["source"] for r in sources])
        changed = self._conclude([c["claim"] for c in claims], f"learned from {len(sources)} sources")
        return {"evidence": len(rows), "sources": len(fresh), "conclusions": changed}

    # -- what changes in a source --------------------------------------------------------------------------------

    def find_source(self, name: str) -> str:
        rows = self._rows("MATCH (a:Alias {name: $n}) RETURN a.source", n=str(name).strip().lower())
        return rows[0][0] if rows else ""

    def source_changed(self, name: str, status: str, why: str, *, by: str = REGISTERS, confirmed_by: str = "",
                       day: str = "") -> int:
        """The status its publisher or PubMed gives a source: retracted (its evidence closes), of concern (its evidence
        stands, to verify), corrected (it stands, and the erratum is said), valid again (what the retraction had closed stands again). How many
        conclusions changed."""
        if status not in SOURCE_STATES or status == "replaced":
            raise Refused(f"status {status!r}: valid, corrected, concern or retracted (a new edition: replaced)")
        self._who(by, confirmed_by, why)
        sid = self.find_source(name)
        if not sid:
            return 0
        before = self._rows("MATCH (s:Source {id: $i}) RETURN s.status", i=sid)[0][0]
        if before == status:
            return 0
        self._run("MATCH (s:Source {id: $i}) SET s.status = $s, s.status_since = $d, s.status_why = $w",
                  i=sid, s=status, d=day or self.today, w=why)
        if status == "retracted":
            self._shut(self._of_source(sid), f"its source was retracted: {why}")
        elif before == "retracted":
            self._reopen(sid, why)
        self._revision(status, why, by=by, confirmed_by=confirmed_by, what={"source": sid, "before": before})
        return self._conclude(self._claims_of_source(sid), f"{sid} {status}: {why}")

    def replaced(self, old: str, new: str, why: str, *, by: str = REGISTERS, confirmed_by: str = "") -> int:
        """A new edition (of a guideline, of a review) takes the place of an old one. What the new one says again or
        otherwise closes what the old one said of the same thing; what it does not speak of, or was not read for yet,
        stands and is to verify: silence is not a denial."""
        self._who(by, confirmed_by, why)
        o = self.find_source(old)
        if not o:
            return 0
        n = self.find_source(new) or str(new).strip()
        if o == n:
            raise Refused("a source does not replace itself")
        self._run("MATCH (s:Source {id: $i}) SET s.status = 'replaced', s.status_since = $d, s.status_why = $w, "
                  "s.replaced_by = $n", i=o, d=self.today, w=why, n=n)
        self._shut_replaced([n])
        self._revision("replaced", why, by=by, confirmed_by=confirmed_by, what={"source": o, "by": n})
        return self._conclude(self._claims_of_source(o), f"{o} replaced by {n}: {why}")

    def same_study(self, sources: list[str], study: str, why: str, *, by: str, confirmed_by: str) -> int:
        """Several publications that tell of one study: from now on they count once."""
        self._two_people(by, confirmed_by, why)
        ids = [s for s in map(self.find_source, sources) if s]
        for s in ids:
            self._run("MATCH (s:Source {id: $s})-[r:OF]->() DELETE r", s=s)
            self._run("MATCH (s:Source {id: $s}) MERGE (t:Study {id: $t}) MERGE (s)-[:OF]->(t)", s=s, t=study)
        self._revision("same_study", why, by=by, confirmed_by=confirmed_by, what={"sources": ids, "study": study})
        return self._conclude([c for s in ids for c in self._claims_of_source(s)], f"one study: {study}")

    # -- what a person changes ----------------------------------------------------------------------------------

    def correct(self, evidence: str, why: str, *, by: str, confirmed_by: str, stands: bool = False) -> int:
        """A person closes a piece of evidence (misread, of another disease...), or makes it stand again, with the
        reason; it counts only when a second person confirmed. How many conclusions changed."""
        self._two_people(by, confirmed_by, why)
        rows = self._rows("MATCH (e:Evidence {id: $i}) RETURN e.claim", i=evidence)
        if not rows:
            raise Refused(f"no evidence {evidence}")
        if stands:
            self._run("MATCH (e:Evidence {id: $i}) SET e.known_to = $f, e.closed_why = ''", i=evidence, f=FOREVER)
        else:
            self._shut([evidence], f"{by}, confirmed by {confirmed_by}: {why}")
        self._revision("stands_again" if stands else "corrected_by_people", why, by=by, confirmed_by=confirmed_by,
                       what={"evidence": evidence})
        return self._conclude([rows[0][0]], why)

    def _who(self, by: str, confirmed_by: str, why: str) -> None:
        """What the registers state is a fact; what a person states of a source needs a second person."""
        if by != REGISTERS:
            self._two_people(by, confirmed_by, why)
        elif not why.strip():
            raise Refused("a change without its reason")

    @staticmethod
    def _two_people(by: str, confirmed_by: str, why: str) -> None:
        if not why.strip():
            raise Refused("a change without its reason")
        if not by.strip() or not confirmed_by.strip():
            raise Refused("a person's change counts only when a second person confirms it")
        if dp.norm(by) == dp.norm(confirmed_by):
            raise Refused("the second person is another person")

    # -- closing and opening --------------------------------------------------------------------------------------

    def _of_source(self, sid: str) -> list[str]:
        return [i for (i,) in self._rows("MATCH (e:Evidence {source: $s}) WHERE e.known_to = $f RETURN e.id", s=sid,
                                         f=FOREVER)]

    def _claims_of_source(self, sid: str) -> list[str]:
        return [i for (i,) in self._rows("MATCH (e:Evidence {source: $s}) RETURN DISTINCT e.claim", s=sid)]

    def _shut(self, ids: list[str], why: str) -> None:
        self._each("UNWIND $rows AS i MATCH (e:Evidence {id: i}) WHERE e.known_to = $f SET e.known_to = $d, "
                   "e.closed_why = $w", ids, f=FOREVER, d=self.today, w=why)

    def _close(self, ids: list[str], why: str, by: str) -> int:
        claims = [c for (c,) in self._each("UNWIND $rows AS i MATCH (e:Evidence {id: i}) RETURN DISTINCT e.claim",
                                           ids)]
        self._shut(ids, why)
        self._revision("closed", why, by=by, what={"evidence": len(ids)})
        return self._conclude(claims, why)

    def _reopen(self, sid: str, why: str) -> None:
        """A retraction withdrawn: only what the retraction had closed stands again."""
        self._run("MATCH (e:Evidence {source: $s}) WHERE e.closed_why STARTS WITH "
                  "'its source' SET e.known_to = $f, e.closed_why = ''", s=sid, f=FOREVER)

    def _shut_replaced(self, new: list[str]) -> None:
        for old, n in self._each("UNWIND $rows AS n MATCH (o:Source {replaced_by: n}) WHERE o.status = 'replaced' "
                                 "RETURN o.id, n", sorted(set(new))):
            said = {c for (c,) in self._rows("MATCH (e:Evidence {source: $s}) WHERE e.known_to = $f "
                                             "RETURN DISTINCT e.claim", s=n, f=FOREVER)}
            self._shut([i for i, c in self._rows("MATCH (e:Evidence {source: $s}) WHERE e.known_to = $f "
                                                 "RETURN e.id, e.claim", s=old, f=FOREVER) if c in said],
                       f"replaced by {n}")

    # -- the conclusions -----------------------------------------------------------------------------------------

    def _evidence(self, claims: list[str], day: str = "") -> dict[str, list[dict[str, Any]]]:
        """The evidence of each claim: today's (with what closed), or what stood on a day."""
        rows = self._each(
            "UNWIND $rows AS i MATCH (e:Evidence {claim: i}) WITH e MATCH (e)-[:FROM]->(p) WITH e, p MATCH (p)-[:IN]->(s) "
            "WITH e, p, s MATCH (s)-[:OF]->(t) RETURN e.claim, e.id, e.record, e.known_from, e.known_to, e.closed_why, p.quote, "
            "p.where, s.id, s.record, s.status, s.status_why, s.replaced_by, t.id, s.published ORDER BY e.id",
            sorted(set(claims)))
        out: dict[str, list[dict[str, Any]]] = {}
        for c, i, record, start, end, closed, quote, where, sid, source, status, why, new, study, year in rows:
            stands = end == FOREVER if not day else start <= day < end
            own = json.loads(source)
            out.setdefault(c, []).append({
                "id": i, "record": json.loads(record), "stands": stands, "closed_why": closed, "quote": quote,
                "where": where, "known_from": start, "known_to": end, "source": sid, "status": status,
                "status_why": why, "replaced_by": new, "published": year,
                "citation": {**own, **({"study": study} if study != sid else {})}})
        return out

    def _conclude(self, claims: list[str], why: str) -> int:
        """Compute these conclusions again; the ones that changed get a new version, the old one keeps its days."""
        claims = sorted(set(claims))
        if not claims:
            return 0
        info = {r[0]: r[1:] for r in self._each("UNWIND $rows AS i MATCH (c:Claim {id: i}) RETURN c.id, c.disease_words, "
                                                "c.kind, c.words", claims)}
        now = {r[0]: r[1:] for r in self._each("UNWIND $rows AS i MATCH (k:Conclusion {claim: i, known_to: $f}) "
                                               "RETURN k.claim, k.state, k.record, k.seq", claims, f=FOREVER)}
        evidence = self._evidence(claims)
        changed = []
        for c in claims:
            state, record = conclusion(evidence.get(c, []), kind=info[c][1], disease=info[c][0])
            text = _dump(record)
            before = now.get(c)
            if before is None or (before[0], before[1]) != (state, text):
                changed.append({"claim": c, "state": state, "record": text, "seq": (before[2] if before else 0) + 1})
        self._each("UNWIND $rows AS r MATCH (k:Conclusion {claim: r.claim, known_to: $f}) SET k.known_to = $d",
                   changed, f=FOREVER, d=self.today)
        self._each("UNWIND $rows AS r MATCH (c:Claim {id: r.claim}) CREATE (:Conclusion {claim: r.claim, state: r.state, "
                   "record: r.record, seq: r.seq, known_from: $d, known_to: $f, why: $w})-[:ABOUT]->(c)", changed,
                   d=self.today, f=FOREVER, w=why)
        return len(changed)

    def _revision(self, kind: str, why: str, *, by: str, confirmed_by: str = "", what: dict | None = None) -> None:
        self._run("CREATE (:Revision {day: $d, kind: $k, why: $w, by: $b, confirmed_by: $c, what: $x})", d=self.today,
                  k=kind, w=why, b=by, c=confirmed_by, x=_dump(what or {}))

    def renew(self) -> int:
        """When the method changed since this memory was written, every conclusion computed again by today's: the old
        versions stay, with the reason. How many changed."""
        if (self._rows("MATCH (m:Memory) RETURN m.method") or [[None]])[0][0] == METHOD:
            return 0
        claims = [c for (c,) in self._rows("MATCH (c:Claim) RETURN c.id ORDER BY c.id")]
        changed = sum(self._conclude(claims[i:i + BATCH], f"computed by method {METHOD}")
                      for i in range(0, len(claims), BATCH))
        self._run("MATCH (m:Memory) SET m.method = $m", m=METHOD)
        self._revision("method", f"conclusions computed by method {METHOD}", by="melampo", what={"changed": changed})
        return changed

    # -- the neutral copy ----------------------------------------------------------------------------------------

    def dump(self, path: str | Path) -> int:
        """The whole memory, history included, as lines of JSON that depend on no database (30 December 2026: a file
        written by a newer FalkorDBLite could not be opened by the one the diagnosis uses). It is also how the memory
        goes from the file of the tests to a server. How many lines."""
        n = 0
        with gzip.open(path, "wt", encoding="utf-8") as f:
            for label in PLAIN + tuple(LINKS):
                query, start = LINKS.get(label, f"MATCH (n:{label}) RETURN n, ''"), 0
                while True:
                    rows = self._rows(f"{query} ORDER BY id(n) SKIP $s LIMIT $l", s=start, l=5 * BATCH)
                    for node, to in rows:
                        f.write(json.dumps([label, node.properties, to], ensure_ascii=False) + "\n")
                    n += len(rows)
                    start += len(rows)
                    if len(rows) < 5 * BATCH:
                        break
        return n

    @classmethod
    def restore(cls, copy: str | Path, path: str | Path = "", *, today: str = "") -> EvidenceMemory:
        """A memory made again from its neutral copy, in a new file or on the server: it must be empty."""
        with gzip.open(copy, "rt", encoding="utf-8") as f:
            scope = json.loads(f.readline())[1]["scope"]
        memory = cls.open(path, scope=scope, today=today)
        if memory._rows("MATCH (s:Source) RETURN count(s)")[0][0]:
            raise Refused("this memory is not empty: a copy is restored only into a new one")
        memory._run("MATCH (m:Memory) DELETE m")
        link = {"Source": "MATCH (t:Study {id: r.to}) CREATE (n:Source) SET n = r.p CREATE (n)-[:OF]->(t)",
                "Passage": "MATCH (t:Source {id: r.to}) CREATE (n:Passage) SET n = r.p CREATE (n)-[:IN]->(t)",
                "Evidence": "MATCH (t:Passage {id: r.to}), (c:Claim {id: r.p.claim}) CREATE (n:Evidence) SET n = r.p "
                            "CREATE (n)-[:FROM]->(t) CREATE (n)-[:ON]->(c)",
                "Conclusion": "MATCH (c:Claim {id: r.p.claim}) CREATE (n:Conclusion) SET n = r.p CREATE (n)-[:ABOUT]->(c)"}

        def put(label: str, rows: list[dict]) -> None:
            memory._run("UNWIND $rows AS r " + link.get(label, f"CREATE (n:{label}) SET n = r.p"), rows=rows)

        held: list[dict] = []
        now = ""
        with gzip.open(copy, "rt", encoding="utf-8") as f:
            for line in f:
                label, properties, to = json.loads(line)
                if held and (label != now or len(held) >= BATCH):
                    put(now, held)
                    held = []
                now = label
                held.append({"p": properties, "to": to})
        if held:
            put(now, held)
        return memory

    # -- what is read of it ----------------------------------------------------------------------------------------

    def conclusions(self, disease: str = "", *, day: str = "", states: tuple[str, ...] = ("in_force", "to_verify"),
                    kind: str = "") -> list[dict[str, Any]]:
        """What is held (today, or on a day), only in the states asked: never the old beside the new."""
        where = "k.known_to = $f" if not day else "k.known_from <= $day AND k.known_to > $day"
        rows = self._rows(f"MATCH (c:Claim)<-[:ABOUT]-(k:Conclusion) WHERE {where} AND k.state IN $states "
                          "AND ($disease = '' OR c.disease = $disease OR c.disease_words = $disease) AND ($kind = '' OR "
                          "c.kind = $kind) RETURN c.id, c.disease, c.disease_words, c.kind, c.about, c.words, k.state, "
                          "k.record, k.why, k.known_from ORDER BY c.id",
                          f=FOREVER, day=day, states=list(states), disease=disease, kind=kind)
        keys = ("claim", "disease_id", "disease", "kind", "about", "words", "state", "record", "why", "since")
        return [{**dict(zip(keys, r, strict=True)), "record": json.loads(r[7])} for r in rows]

    def history(self, claim: str) -> list[dict[str, Any]]:
        """Every version of a conclusion, the first first: what was held, from when to when, and why it changed."""
        return [{"state": s, "record": json.loads(r), "from": a, "to": b, "why": w} for s, r, a, b, w in self._rows(
            "MATCH (k:Conclusion {claim: $c}) RETURN k.state, k.record, k.known_from, k.known_to, k.why ORDER BY k.seq",
            c=claim)]

    def evidence(self, claim: str, day: str = "") -> list[dict[str, Any]]:
        return self._evidence([claim], day).get(claim, [])

    def revisions(self, limit: int = 50) -> list[dict[str, Any]]:
        return [{"day": d, "kind": k, "why": w, "by": b, "confirmed_by": c, "what": json.loads(x)} for d, k, w, b, c, x in
                self._rows("MATCH (r:Revision) RETURN r.day, r.kind, r.why, r.by, r.confirmed_by, r.what "
                           "ORDER BY id(r) DESC LIMIT $n", n=limit)]

    def sources(self) -> list[dict[str, Any]]:
        return [{"id": i, "status": s, "title": t, "record": json.loads(r)} for i, s, t, r in self._rows(
            "MATCH (s:Source) RETURN s.id, s.status, s.title, s.record ORDER BY s.id")]

    def profiles(self, day: str = "") -> list[cg.Disease]:
        """The profiles the diagnosis reads: the manifestations held, each with its weight, its state and its
        sources. Prognosis, tests and scores are not manifestations and are not here."""
        out: dict[str, cg.Disease] = {}
        for c in self.conclusions(day=day, kind="manifestation"):
            d = out.setdefault(c["disease_id"], cg.Disease(
                disease_id=c["disease_id"], branch=cg.HYPOTHESIZED_DISEASES, words=c["disease"], origin=cg.PHYSICIAN))
            d.manifestations.append(manifestation(c))
        return list(out.values())

    def dossier(self, disease: str, *, day: str = "") -> str:
        """What a model is given of a disease, in words: only what is held, each with its weight, its doubt and its
        source. What was held before, or was withdrawn, is not here and is not mentioned."""
        lines = []
        for c in self.conclusions(disease, day=day):
            r = c["record"]
            said = [c["words"]]
            if r.get("frequency") is not None:
                said.append(f"in {r['frequency']:.0%} of the patients")
            acc = r.get("accuracy") or {}
            said += [f"{k.replace('_', ' ')} {acc[k]:.2f}" for k in ("sensitivity", "specificity", "lr_positive",
                                                                     "lr_negative") if acc.get(k) is not None]
            said.append(f"{r.get('studies', 0)} independent studies")
            if r.get("doubts"):
                said.append("to verify: " + "; ".join(r["doubts"]))
            where = "; ".join(f"{x.get('title') or x.get('id')}" + (f", p. {x['pages']}" if x.get("pages") else "")
                              + (f" ({x['year']})" if x.get("year") else "") for x in r.get("citations", [])[:3])
            lines.append(f"- [{c['kind']}] " + ", ".join(said) + (f". Sources: {where}" if where else ""))
        return "\n".join(lines)

    def counts(self) -> dict[str, Any]:
        n = lambda q: self._rows(q)[0][0]  # noqa: E731
        return {"scope": self.scope, "studies": n("MATCH (x:Study) RETURN count(x)"),
                "sources": n("MATCH (x:Source) RETURN count(x)"), "evidence": n("MATCH (x:Evidence) RETURN count(x)"),
                "standing": n(f"MATCH (x:Evidence {{known_to: '{FOREVER}'}}) RETURN count(x)"),
                "claims": n("MATCH (x:Claim) RETURN count(x)"), "readings": n("MATCH (x:Reading) RETURN count(x)"),
                "revisions": n("MATCH (x:Revision) RETURN count(x)"),
                "states": {s: k for s, k in self._rows("MATCH (x:Conclusion {known_to: $f}) RETURN x.state, count(x)",
                                                       f=FOREVER)}}

    def verify(self) -> list[str]:
        """Every conclusion computed again from the evidence that stands: the ones that differ from what is kept. An
        empty list is what must come out: the memory holds nothing that does not follow from its evidence."""
        claims = [r for r in self._rows("MATCH (c:Claim) RETURN c.id, c.disease_words, c.kind ORDER BY c.id")]
        kept = {r[0]: (r[1], r[2]) for r in self._rows("MATCH (k:Conclusion {known_to: $f}) RETURN k.claim, k.state, "
                                                       "k.record", f=FOREVER)}
        wrong = []
        for i in range(0, len(claims), BATCH):
            part = claims[i:i + BATCH]
            evidence = self._evidence([c[0] for c in part])
            for c, words, kind in part:
                state, record = conclusion(evidence.get(c, []), kind=kind, disease=words)
                if kept.get(c) != (state, _dump(record)):
                    wrong.append(c)
        return wrong

    # -- what was read, once ----------------------------------------------------------------------------------------

    def reading(self, text: str, reader: str, directive: str) -> str | None:
        """The answer an interpreter gave to a text under a directive, or None: a text is never paid twice."""
        rows = self._rows("MATCH (r:Reading {key: $k}) RETURN r.answer", k=_id(text, reader, directive))
        return rows[0][0] if rows else None

    def keep_reading(self, text: str, reader: str, directive: str, answer: str) -> None:
        self._run("MERGE (r:Reading {key: $k}) ON CREATE SET r.reader = $r, r.day = $d, r.answer = $a",
                  k=_id(text, reader, directive), r=reader, d=self.today, a=answer)


# -- what follows from the evidence --------------------------------------------------------------------------------------

def disagreements(measures: list[dict[str, Any]], directions: list[dict[str, Any]]) -> list[str]:
    """What the studies that stand say against each other: the same quantity, in the same setting, with 95% intervals
    that do not meet; or a direction opposite to another's."""
    out = []
    for what, of in (("frequency", _frequency_pair), ("sensitivity", _accuracy_pair("sensitivity")),
                     ("specificity", _accuracy_pair("specificity"))):
        settings: dict[str, list[tuple[float, float]]] = {}
        for m in measures:
            pair = of(m)
            if pair:
                got = ew.pool([pair])
                if got:
                    settings.setdefault(str(m.get("setting") or ""), []).append(tuple(got["ci"]))
        for intervals in settings.values():
            if len(intervals) > 1 and max(low for low, _ in intervals) > min(high for _, high in intervals):
                out.append(f"the studies disagree on its {what}")
                break
    for when in ("present", "absent"):
        if len({d["effect"] for d in directions if d["when"] == when}) > 1:
            out.append(f"the sources disagree on what it means when {when}")
    return out


def _frequency_pair(m: dict[str, Any]) -> tuple[float, float] | None:
    wd = m.get("with_disease") or {}
    n = wd.get("total")
    if not n:
        return None
    return (wd["count"], n) if "count" in wd else (wd["proportion"] * n, n)


def _accuracy_pair(k: str):
    def of(m: dict[str, Any]) -> tuple[float, float] | None:
        n = m.get("patients")
        return (m[k] * n, n) if k in m and n else None
    return of


def conclusion(evidence: list[dict[str, Any]], *, kind: str, disease: str) -> tuple[str, dict[str, Any]]:
    """The state of a claim and its weight, computed from its evidence alone: the same evidence gives the same
    conclusion, always."""
    standing = [e for e in evidence if e["stands"]]
    if not standing:
        return "withdrawn", {"studies": 0, "closed": sorted({e["closed_why"] for e in evidence})[:10]}
    read = [{**e["record"], "source": e["citation"]} for e in standing if not e["record"].get("curated")]
    curated = [e for e in standing if e["record"].get("curated")]
    measured = [m for m in read if not m.get("absent_of") and any(k in m for k in NUMBERS)]
    measures = ew.one_per_study(ew.for_weights(ew.dedupe(ew.agreed_measures(measured)), [disease]))
    directions, _ = ew.agreed_directions(read)
    out: dict[str, Any] = {}
    frequency = dp.curated_frequency([e["record"]["curated"] for e in curated])
    if frequency is not None:
        out["frequency"], out["frequency_basis"] = round(frequency, 6), "curated"
    w = ew.weigh(measures) if measures else {}
    if "frequency" in w and (w.get("frequency_basis") != "verbal" or "frequency" not in out):
        out.update({k: v for k, v in w.items() if k.startswith("frequency") or k == "verbal_words"})
    if "accuracy" in w:
        out["accuracy"] = w["accuracy"]
    if directions:
        out["direction"] = ew.direction_summary(directions)
    typicality = {e["record"].get("typicality") or "" for e in curated}
    if len(typicality) == 1 and typicality != {""}:
        out["typicality"] = typicality.pop()
    out["studies"] = len({ew.study_of(e["citation"]) or e["source"] for e in standing})
    out["evidence"] = "established" if out["studies"] >= 2 else "reported"
    citations = {}
    for e in standing:
        c = {k: e["citation"].get(k) for k in ("id", "pmid", "pmcid", "doi", "title", "book", "pages", "year", "study",
                                               "curated_by", "licence") if e["citation"].get(k)}
        if e["quote"]:
            c["quote"] = e["quote"]
        citations.setdefault((e["source"], e["quote"]), {**c, "source": e["source"], "evidence": e["id"]})
    out["citations"] = [citations[k] for k in sorted(citations)]
    concept = next((e["record"]["concept"] for e in curated if e["record"].get("concept")), None)
    if concept:
        out["concept"] = concept
    observed = sorted({m.get("observed_by") for m in read if m.get("observed_by")})
    if observed:
        out["observed_by"] = observed
    doubts, notes = disagreements(measures, directions), []
    for e in standing:
        if e["status"] == "concern":
            doubts.append(f"{e['source']} is questioned: {e['status_why']}")
        elif e["status"] == "corrected":        # most errata touch names and tables of authors: said, not a doubt
            notes.append(f"{e['source']} was corrected: {e['status_why']}")
        elif e["status"] == "replaced":
            doubts.append(f"{e['source']} was replaced by {e['replaced_by']}, which has not said it")
    if doubts:
        out["doubts"] = sorted(set(doubts))
    if notes:
        out["notes"] = sorted(set(notes))
    return ("to_verify" if doubts else "in_force"), out


def manifestation(c: dict[str, Any]) -> cg.Manifestation:
    """A conclusion as the diagnosis reads it."""
    r = c["record"]
    concept = r.get("concept") or {}
    if concept:
        concept = cg.Concept(concept.get("system", "HP"), concept.get("code", ""), concept.get("label", ""))
    elif c["about"].startswith("HP:"):
        concept = cg.Concept("HPO", c["about"], c["words"])
    elif c["about"].startswith("MLP:"):
        concept = cg.Concept("MELAMPO", c["about"], c["words"])
    return cg.Manifestation(
        manifestation_id=c["about"], words=c["words"], concept=concept or None, typicality=r.get("typicality", ""),
        frequency=r.get("frequency"), frequency_basis=r.get("frequency_basis", ""), accuracy=r.get("accuracy") or {},
        direction=r.get("direction") or {}, evidence=r.get("evidence", ""),
        verified_by=[{"kind": k} for k in r.get("observed_by", [])],
        citations=[{**x, **({"doubts": r["doubts"]} if r.get("doubts") else {})} for x in r.get("citations", [])])


__all__ = ["EvidenceMemory", "GRAPH", "KINDS", "Refused", "STATES", "claim_id", "conclusion", "disagreements",
           "manifestation", "source_id"]
