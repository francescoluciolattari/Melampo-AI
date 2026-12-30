"""The disease profiles as knowledge the diagnostic path reads (20 November 2026).

A profile is what ``scripts/disease_profiles.py`` writes: a ``clinical.case_graph.Disease`` whose manifestations
each carry the sentence and the citation of the source that states them (HPO annotations, Orphanet, the Disease
Ontology, open publications). This module loads them once and finds the one a disease of the case needs.

* **Knowledge, not training.** The profiles are read from a file and never learnt from patients; the same file
  gives the same profiles. Its version is the hash of its content (``version``): the case's graph records it in
  its snapshot, so a case can be read again with the knowledge it was read with.
* **Several files.** ``MELAMPO_DISEASE_PROFILES`` names one file or a folder of them (``profiles.json`` of each
  run); a disease profiled in two files keeps the manifestations of both, each with its own citation.
* **Finding a profile.** By concept (MONDO id), then by name: the profile's words and the names ``names`` adds
  (MONDO synonyms, the Italian names of an index, as ``{"MONDO:...": ["appendicite acuta", ...]}``), compared
  normalised. Nothing is guessed: no profile, and the disease says so.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..clinical import case_graph as cg

ENV = "MELAMPO_DISEASE_PROFILES"
ENV_NAMES = "MELAMPO_DISEASE_NAMES"


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def _files(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(p for p in path.rglob("*.json") if p.is_file())
    return [path] if path.is_file() else []


@dataclass
class ProfileLibrary:
    profiles: dict[str, cg.Disease] = field(default_factory=dict)       # by disease id (a MONDO id when known)
    by_name: dict[str, set[str]] = field(default_factory=dict)
    version: str = ""
    files: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path, names: str | Path | None = None) -> ProfileLibrary:
        lib, digest = cls(), hashlib.sha256()
        for f in _files(Path(path)):
            raw = f.read_bytes()
            digest.update(raw)
            lib.files.append(f.name)
            data = json.loads(raw)
            for item in data.get("profiles", []) if isinstance(data, dict) else data:
                lib.add(cg.Disease.from_dict(item))
        if names:
            raw = Path(names).read_bytes()
            digest.update(raw)
            lib.add_names(json.loads(raw))
        lib.version = digest.hexdigest()[:16] if lib.files else ""
        return lib

    @classmethod
    def from_graph(cls, graph, version: str = "") -> ProfileLibrary:
        """The profiles of one version in FalkorDB (``memory.disease_knowledge_graph``), the current one when none is
        named; the version is the graph's, the same its knowledge Release records."""
        from . import disease_knowledge_graph as kg

        lib = cls()
        lib.version, diseases, names = kg.read_profiles(graph, version)
        for d in diseases:
            lib.add(d)
        lib.add_names(names)
        lib.files = [f"falkordb:{kg.GRAPH}:{lib.version}"] if lib.version else []
        return lib

    @classmethod
    def from_memory(cls, memory, day: str = "") -> ProfileLibrary:
        """The profiles that follow from the evidence that stands (``memory.evidence_memory``), today or as they were on
        a day. The version is the fingerprint of what is held, so a case says what it was read with."""
        lib = cls()
        diseases = memory.profiles(day)
        for d in diseases:
            lib.add(d)
        digest = hashlib.sha256(json.dumps([d.as_dict() for d in diseases], sort_keys=True).encode())
        lib.version = digest.hexdigest()[:16] if diseases else ""
        lib.files = [f"evidence:{day or memory.today}:{lib.version}"] if diseases else []
        return lib

    @classmethod
    def from_env(cls) -> ProfileLibrary | None:
        """``MELAMPO_DISEASE_PROFILES``: a file or a folder; the ``knowledge.db`` of a knowledge Release; or ``falkordb`` (the current version of the knowledge
        graph, on the server of ``data/falkordb_config.toml`` or ``MELAMPO_FALKORDB_SERVICE``), or
        ``falkordb:<version>`` to read a named version again; the file of the memory of the evidence, or
        ``falkordb:evidence`` (on the server), ``falkordb:evidence:<day>`` as it was on a day."""
        path = os.environ.get(ENV, "").strip()
        if not path:
            return None
        if path.endswith(".db"):
            # a version of a knowledge Release, its graph ready in FalkorDBLite (22 November 2026)
            from redislite.falkordb_client import FalkorDB

            from . import disease_knowledge_graph as kg
            from . import evidence_memory as em

            db = FalkorDB(path)
            if em.GRAPH in db.list_graphs():        # the memory of the evidence (30 December 2026)
                lib = cls.from_memory(em.EvidenceMemory(db.select_graph(em.GRAPH), db=db))
                names = os.environ.get(ENV_NAMES, "").strip()
                if names:
                    lib.add_names(json.loads(Path(names).read_text("utf-8")))
                return lib if lib.profiles else None
            lib = cls.from_graph(db.select_graph(kg.GRAPH))
            return lib if lib.profiles else None
        if path == "falkordb:evidence" or path.startswith("falkordb:evidence:"):
            from .evidence_memory import EvidenceMemory

            lib = cls.from_memory(EvidenceMemory.open(), path.removeprefix("falkordb:evidence").strip(":"))
            return lib if lib.profiles else None
        if path == "falkordb" or path.startswith("falkordb:"):
            from . import disease_knowledge_graph as kg
            from .falkordb_connection import connect

            lib = cls.from_graph(connect().select_graph(kg.GRAPH), path.partition(":")[2])
            return lib if lib.profiles else None
        lib = cls.load(path, os.environ.get(ENV_NAMES, "").strip() or None)
        return lib if lib.profiles else None

    def add(self, disease: cg.Disease) -> None:
        known = self.profiles.get(disease.disease_id)
        if known is None:
            self.profiles[disease.disease_id] = disease
        else:
            seen = {(m.concept.curie if m.concept and m.concept.code else norm(m.words), json.dumps(
                m.citations, sort_keys=True)) for m in known.manifestations}
            for m in disease.manifestations:
                key = (m.concept.curie if m.concept and m.concept.code else norm(m.words),
                       json.dumps(m.citations, sort_keys=True))
                if key not in seen:
                    known.manifestations.append(m)
                    seen.add(key)
        self.by_name.setdefault(norm(disease.words), set()).add(disease.disease_id)

    def add_names(self, names: dict[str, Iterable[str]]) -> None:
        for disease_id, words in names.items():
            if disease_id in self.profiles:
                for w in words:
                    if norm(w):
                        self.by_name.setdefault(norm(w), set()).add(disease_id)

    def find(self, *, concept: cg.Concept | None = None, words: str = "") -> tuple[cg.Disease | None, str]:
        """The profile and how it was found (``concept``, ``name``), or None and why not (``no_profile``,
        ``ambiguous_name``: two profiles have that name, none is chosen)."""
        if concept is not None and concept.code:
            for key in (concept.curie, concept.code):
                if key in self.profiles:
                    return self.profiles[key], "concept"
        ids = self.by_name.get(norm(_without_status(words)), set())
        if len(ids) == 1:
            return self.profiles[next(iter(ids))], "name"
        return None, "ambiguous_name" if ids else "no_profile"


# the words that say how sure the writer is ("sospetta", "suspected", "in esiti di") are not part of the name
_STATUS = re.compile(r"\b(sospett[aoie]|suspected|possibile|possible|probabile|probable|presunt[aoie]|"
                     r"in esiti di|esiti di|pregress[aoie]|history of|ipotesi di|r/o|rule out|da escludere)\b",
                     re.IGNORECASE)


def _without_status(words: str) -> str:
    return _STATUS.sub(" ", words or "")


__all__ = ["ENV", "ENV_NAMES", "ProfileLibrary", "norm"]
