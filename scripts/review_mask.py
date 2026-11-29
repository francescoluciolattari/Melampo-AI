#!/usr/bin/env python
"""The review mask (27 November 2026): a page on this computer to open a case, add its documents, say which of
them are used, read the case, and answer the questions the reading sends to a person.

    python scripts/review_mask.py [--port 8766]      # then open http://localhost:8766

The documents (``data/case_review.py``, the owner's rules):

* a document whose identifiers are another patient's is **discarded**, and no one can change it;
* a document without identifiers, or with the patient's, is part of the patient's file: the mask asks whether to
  use it, with **yes** given;
* a document with one identifier of the patient and one of another: the mask asks whose it is;
* a document of no recognised kind: the mask asks what it is (with **no** given when the local model too
  recognised none).

The doubts of the cards (a field the two interpreters read differently, a finding only one read, a part the heading
contradicts) and the questions of the reading show their closed answers first; what each interpreter read is shown
only after the answer (a suggestion seen first steers the reading). An answer is a proposal until a second person
confirms it, and a third adjudicates it when it is none of the interpreters' readings; only then does it enter the
archive of the confirmations, de-identified (``review_feedback``, ``data/deidentify.py``).

The confirmed diagnosis (28 November 2026): one person writes the diagnosis (one or more) and the source that
confirms it -- histopathology, the clinical outcome, a reference standard, or a review that did not see Melampo's
suggestion; a diagnosis accepted from Melampo's screen is refused. A second person confirms it. Then the case goes,
pseudonymised, into the archive of the confirmed cases in the database (``memory.case_base``,
``MELAMPO_CASE_BASE``, the secret ``DB_PASSWORD``), where the diagnostic path compares new cases with it; it can
be removed from there. The case folders stay on this computer, under ``data/private/cases`` (never committed); the
mask listens on 127.0.0.1 only and needs nothing beyond Python.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))   # mask_common: the masks' one look and one form reader

from mask_common import STYLE, multipart

from melampo.data.case_attachments import DISCARDED, NOT_USED, USE
from melampo.data.case_review import CASES, CHECK_LABEL, CaseFolder

MAX_UPLOAD = 200 * 1024 * 1024
DECISION_LABEL = {USE: "usato", NOT_USED: "non usato", DISCARDED: "scartato"}
COMPARED_LABEL = {"fiscal_code_matches": "codice fiscale uguale", "fiscal_code_differs": "codice fiscale diverso",
                  "birth_date_matches": "data di nascita uguale", "birth_date_differs": "data di nascita diversa",
                  "name_matches": "nome uguale", "name_differs": "nome diverso", "sex_differs": "sesso diverso"}
QUESTION_LABEL = {"use": "Usare questo documento nel caso?", "whose": "Di chi è questo documento?",
                  "what": "Che cosa è questo documento?"}
# the sources of a confirmation (governance.confirmation_registry), in the words of the mask
BASIS_LABEL = {"histopathology": "esame istologico o citologico",
               "clinical_outcome": "esito clinico (decorso, risposta alla terapia)",
               "reference_standard": "standard di riferimento (criteri diagnostici, esame definitivo)",
               "independent_review": "revisione indipendente, senza aver visto il suggerimento di Melampo"}
DIAGNOSES_IN_FORM = 2
e = html.escape


def _head(title: str, message: str = "", bad: bool = False) -> str:
    msg = f'<div class="msg {"bad" if bad else "ok"}">{e(message)}</div>' if message else ""
    return (f'<!doctype html><html lang="it"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>{e(title)}</title><style>{STYLE}</style></head>'
            f'<body><header><h1>{e(title)}</h1><p>Maschera di revisione di Melampo: tutto resta su questo computer.'
            f'</p></header><main>{msg}')


def home(root: Path, message: str = "", bad: bool = False) -> str:
    cases = CaseFolder.all(root)
    rows = "".join(f'<tr><td><a href="/case?id={quote(c.id)}">{e(c.id)}</a></td><td>{len(c.files())}</td>'
                   f'<td>{"letto" if c.reading() else "da leggere"}</td></tr>' for c in cases)
    table = (f"<table><tr><th>Caso</th><th>Documenti</th><th>Lettura</th></tr>{rows}</table>" if cases
             else "<p>Nessun caso.</p>")
    return _head("Casi", message, bad) + table + """
<form class="edit" method="post" action="/new">
<label>Identificativo del caso (lettere, cifre, - _)<input name="id" required pattern="[A-Za-z0-9][A-Za-z0-9_-]{0,63}"></label>
<label>Cognome<input name="patient_surname"></label>
<label>Nome<input name="patient_name"></label>
<label>Codice fiscale<input name="patient_fiscal_code" maxlength="16"></label>
<label>Data di nascita (gg/mm/aaaa)<input name="patient_birth_date"></label>
<div class="wide"><button type="submit">Apri un nuovo caso</button></div>
</form></main></body></html>"""


def _document_row(case: CaseFolder, r) -> str:
    compared = ", ".join(COMPARED_LABEL.get(c, c) for c in r.compared)
    check = f'{e(CHECK_LABEL.get(r.check, r.check))}{f"<br><small>{e(compared)}</small>" if compared else ""}'
    notes = "".join(f"<br><small>{e(n)}</small>" for n in r.notes)
    if r.locked:
        choice = f'<span class="lock">scartato — non modificabile</span>{notes}'
    else:
        # the answer a person finds marked: theirs, or for "use" the decision given (yes)
        marked = r.answer or ({USE: "yes", NOT_USED: "no"}.get(r.given, "") if r.question == "use" else "")
        options = "".join(
            f'<label class="check"><input type="radio" name="answer" value="{e(code)}" required'
            f'{" checked" if code == marked else ""}>{e(label)}</label>' for code, label, _ in r.options)
        who = (f'<small>risposto da {e(r.by)} il {e(r.at)}</small>' if r.by
               else f'<span class="given">dato: {e(DECISION_LABEL[r.given])}</span>')
        choice = (f'<form method="post" action="/decide"><input type="hidden" name="id" value="{e(case.id)}">'
                  f'<input type="hidden" name="doc" value="{e(r.id)}"><b>{e(QUESTION_LABEL[r.question])}</b>'
                  f'{options}<label>Chi risponde<input name="by" required value="{e(r.by)}"></label>'
                  f'<button type="submit">Salva</button> {who}</form>{notes}')
    klass = "lock" if r.decision == DISCARDED else ("doubt" if r.question in ("whose", "what") else "")
    return (f'<tr><td>{e(r.name)}<br><small>{e(", ".join(r.kinds) or "—")}</small></td><td>{check}</td>'
            f'<td class="{klass}">{e(DECISION_LABEL[r.decision])}</td><td>{choice}</td></tr>')


def _question(case: CaseFolder, q: dict, answered: dict | None) -> str:
    sentence = e(q.get("sentence", ""))
    if answered:
        system = e(json.dumps(q.get("system", {}), ensure_ascii=False, indent=1))
        return (f'<details open><summary><b>{e(q.get("question_it", ""))}</b></summary><p>«{sentence}»</p>'
                f'<p>Risposta: <b>{e(answered["answer"])}</b> {e(answered.get("text", ""))} — {e(answered["by"])}, '
                f'{e(answered["at"])}</p><p><small>Che cosa aveva letto il sistema (mostrato solo dopo la risposta):'
                f'</small></p><pre>{system}</pre></details>')
    options = "".join(f'<label class="check"><input type="radio" name="code" value="{e(o["code"])}" required>'
                      f'{e(o.get("label_it", o["code"]))}</label>' for o in q.get("options", []))
    return (f'<details open><summary><b>{e(q.get("question_it", ""))}</b></summary><p>«{sentence}»</p>'
            f'<form method="post" action="/answer"><input type="hidden" name="id" value="{e(case.id)}">'
            f'<input type="hidden" name="q" value="{e(q["id"])}">{options}'
            f'<label>Struttura nominata (solo se la risposta la chiede)<input name="text"></label>'
            f'<label>Chi risponde<input name="by" required></label><button type="submit">Rispondi</button>'
            f'</form></details>')


def _card_question(case: CaseFolder, q: dict, answered: dict | None) -> str:
    """The doubt of a card: its closed answers; once answered, what each interpreter read, and the confirmation
    of a second person (and of a third when the answer is none of the interpreters')."""
    head = (f'<details open><summary><b>{e(q["name"])}</b> — <small>{e(q["doubt"])}, {e(q["report"])}</small>'
            f'</summary><p>«{e(q["sentence"])}»</p>')
    hidden = f'<input type="hidden" name="id" value="{e(case.id)}"><input type="hidden" name="q" value="{e(q["id"])}">'
    if not answered:
        options = "".join(f'<label class="check"><input type="radio" name="code" value="{e(o["code"])}" required>'
                          f'{e(o["label_it"])}</label>' for o in q["options"])
        return (head + f'<form method="post" action="/card-answer">{hidden}{options}'
                f'<label>Se «altro»: la lettura giusta<input name="text"></label>'
                f'<label>Chi risponde<input name="by" required></label><button type="submit">Rispondi</button>'
                f'</form></details>')
    label = next((o["label_it"] for o in q["options"] if o["code"] == answered["answer"]), answered["answer"])
    system = e(json.dumps(q["system"]["alternatives"], ensure_ascii=False, indent=1))
    body = (f'<p>Risposta: <b>{e(label)}</b> {e(answered.get("text", ""))} — {e(answered["by"])}, '
            f'{e(answered["at"])}</p><p><small>Che cosa aveva letto ogni interprete (mostrato solo dopo la '
            f'risposta):</small></p><pre>{system}</pre>')
    if not answered.get("confirmed_by"):
        body += (f'<form method="post" action="/card-confirm">{hidden}<input type="hidden" name="role" '
                 f'value="confirmed"><label>Conferma di una seconda persona<input name="by" required></label>'
                 f'<button type="submit">Confermo</button></form>')
    else:
        body += f'<p>Confermata da {e(answered["confirmed_by"])}</p>'
        if answered.get("needs_adjudication") and not answered.get("adjudicated_by"):
            body += (f'<p class="doubt">La risposta non è quella di nessun interprete: serve una terza persona.</p>'
                     f'<form method="post" action="/card-confirm">{hidden}<input type="hidden" name="role" '
                     f'value="adjudicated"><label>Terza persona<input name="by" required></label>'
                     f'<button type="submit">Confermo</button></form>')
        elif answered.get("adjudicated_by"):
            body += f'<p>Decisa da una terza persona: {e(answered["adjudicated_by"])}</p>'
    return head + body + "</details>"


def _diagnosis_section(case: CaseFolder, base_note: str = "") -> str:
    """The confirmed diagnosis: proposed by one person with its source, confirmed by a second, then into the
    archive of the confirmed cases (pseudonymised), from which it can be removed."""
    hidden = f'<input type="hidden" name="id" value="{e(case.id)}">'
    title = "<h2>Diagnosi confermata</h2>"
    d = case.diagnosis()
    if not d:
        rows = []
        for i in range(DIAGNOSES_IN_FORM):
            label = "Diagnosi" if i == 0 else "Seconda diagnosi, se c'è"
            required = " required" if i == 0 else ""
            rows.append(f'<label>{label}<input name="words{i}"{required}></label>'
                        f'<label>Codice MONDO (facoltativo)<input name="concept{i}" placeholder="MONDO:0005061">'
                        f'</label>')
        basis = "".join(f'<option value="{k}">{e(v)}</option>' for k, v in BASIS_LABEL.items())
        return title + (
            f'<form class="edit" method="post" action="/diagnosis-propose">{hidden}{"".join(rows)}'
            f'<label class="wide">Che cosa la conferma<select name="basis" required>{basis}</select></label>'
            '<label class="check wide"><input type="checkbox" name="blinded" value="1">Chi ha rivisto il caso non '
            'aveva visto il suggerimento di Melampo (necessario per la revisione indipendente)</label>'
            '<label class="wide">Nota (facoltativa)<input name="note"></label>'
            '<label>Chi la scrive<input name="by" required></label>'
            '<div class="wide"><button type="submit">Proponi</button> <small>Una diagnosi accettata dallo schermo '
            "di Melampo non è una conferma e non entra nell'archivio.</small></div></form>")
    items = []
    for x in d["diagnoses"]:
        code = f' <small>{e(x["concept"])}</small>' if x.get("concept") else ""
        items.append(f'<li>{e(x["words"] or x["concept"])}{code}</li>')
    blind = " — revisore cieco al suggerimento" if d.get("blinded") else ""
    note = f' — {e(d["note"])}' if d.get("note") else ""
    body = (f'<ul>{"".join(items)}</ul><p>Conferma: {e(BASIS_LABEL.get(d["basis"], d["basis"]))}{blind}</p>'
            f'<p><small>proposta da {e(d["by"])}, {e(d["at"])}{note}</small></p>')
    if not d.get("confirmed_by"):
        body += (f'<form method="post" action="/diagnosis-confirm">{hidden}<label>Conferma di una seconda persona'
                 '<input name="by" required></label><button type="submit">Confermo</button></form>')
    elif not d.get("archived"):
        body += (f'<p>Confermata da {e(d["confirmed_by"])}, {e(d["confirmed_at"])}</p>'
                 f'<form method="post" action="/diagnosis-archive">{hidden}<button type="submit">Metti il caso '
                 "nell'archivio dei casi confermati</button> <small>pseudonimizzato: senza nomi, identificativi, "
                 f"date vere, coordinate dello scanner. {e(base_note)}</small></form>")
    else:
        a = d["archived"]
        part = ("misura: non viene mai proposto come caso simile" if a["part"] == "measure"
                else "viene confrontato con i casi nuovi")
        body += (f'<p>Confermata da {e(d["confirmed_by"])}. <b>Nell\'archivio dei casi confermati</b> con la '
                 f'chiave {e(a["case"])} ({part}), {e(a.get("where", ""))}, {e(a["at"])}</p>'
                 f'<form method="post" action="/diagnosis-remove">{hidden}<button type="submit">'
                 "Togli dall'archivio</button></form>")
    return title + body


def _detail(doubt: dict) -> str:
    """What the image contradicts of the report's words (29 November 2026): the doctor sees which word and what the
    image read, beside the sentence."""
    lines = []
    for d in doubt.get("detail") or ():
        words, _, seen = str(d).partition("~")
        lines.append(f"il referto dice «{words.split(':', 1)[-1]}», l'immagine legge {seen.partition(':')[2]}")
    return "".join(f"<br><small>{e(x)}</small>" for x in lines)


def case_page(case: CaseFolder, message: str = "", bad: bool = False, base_note: str = "") -> str:
    rows = case.rows()
    used = sum(r.decision == USE for r in rows)
    table = ("<table><tr><th>Documento</th><th>Identificativi</th><th>Nel caso</th><th>Revisione</th></tr>"
             + "".join(_document_row(case, r) for r in rows) + "</table>") if rows else "<p>Nessun documento.</p>"
    reading = case.reading()
    if reading is None:
        read = "<p>Il caso non è ancora stato letto.</p>"
    else:
        answers = case.review()["answers"]
        questions = "".join(_question(case, q, answers.get(q["id"])) for q in case.questions())
        cards = case.card_questions()
        answered = case.review().get("cards", {})
        card_part = "".join(_card_question(case, q, answered.get(q["id"])) for q in cards)
        doubts = "".join(f'<tr><td>{e(d.get("report", ""))}</td><td>{e(d.get("mention", ""))}</td>'
                         f'<td>{e(d.get("reason", ""))}{_detail(d)}</td>'
                         f'<td><small>{e(d.get("clause", ""))}</small></td></tr>'
                         for d in case.doubts())
        read = (f"<h2>Dubbi delle schede ({len(cards)})</h2>{card_part or '<p>Nessuno.</p>'}"
                f"<h2>Domande della lettura ({len(case.questions())})</h2>{questions or '<p>Nessuna.</p>'}"
                f"<h2>Altro da rivedere ({len(case.doubts())})</h2>"
                + (f"<table><tr><th>Documento</th><th>Parole</th><th>Motivo</th><th>Frase</th></tr>{doubts}</table>"
                   if doubts else "<p>Nulla.</p>"))
    return _head(f"Caso {case.id}", message, bad) + f"""
<p><a href="/">tutti i casi</a> · {len(rows)} documenti, {used} usati nel caso</p>
<h2>Documenti</h2>{table}
<form class="edit" method="post" action="/upload?id={quote(case.id)}" enctype="multipart/form-data">
<label class="wide">Aggiungi un documento (PDF, immagine, DICOM)<input type="file" name="file" required></label>
<div class="wide"><button type="submit">Aggiungi</button></div></form>
<form class="edit" method="post" action="/read"><input type="hidden" name="id" value="{e(case.id)}">
<label class="wide">Nota del medico (facoltativa)<textarea name="report_text"></textarea></label>
<div class="wide"><button type="submit">Leggi il caso con i documenti usati</button>
<small>con i lettori locali configurati su questo computer</small></div></form>
{read}{_diagnosis_section(case, base_note)}</main></body></html>"""


def read_case(case: CaseFolder, report_text: str) -> str:
    """The case read with the decisions of the review, the reading kept in the case's folder."""
    from melampo.data.ingestion import ClinicalIngestionPipeline

    context = ClinicalIngestionPipeline().from_payload(case.payload(report_text))
    reading = dict((context.provenance or {}).get("report_reading") or {})
    case.save_reading(reading)
    case.save_graph((context.provenance or {}).get("case_graph"))
    return f"letto: {len(reading.get('texts', []))} testi, {len(case.questions())} domande, {len(case.doubts())} dubbi"


class Handler(BaseHTTPRequestHandler):
    root: Path = CASES
    _base: object = None
    _base_note: str = ""
    _library: object = None

    @classmethod
    def case_base(cls):
        """The archive of the confirmed cases (``MELAMPO_CASE_BASE``), opened once; None and why when it is not."""
        if cls._base is None and not cls._base_note:
            from melampo.memory.case_base import SECRET_ENV, CaseBase

            try:
                cls._base = CaseBase.from_env()
                if cls._base is None:
                    cls._base_note = "Archivio non configurato: MELAMPO_CASE_BASE (falkordb, o un file .db)."
                elif not cls._base.secret:
                    cls._base, cls._base_note = None, f"Archivio non utilizzabile: manca {SECRET_ENV}."
                else:
                    cls._base_note = f"Archivio: {cls._base.where}."
            except Exception as error:  # noqa: BLE001 -- shown in the mask
                cls._base_note = f"Archivio non raggiungibile: {error}"
        return cls._base

    @classmethod
    def concept_of(cls, words: str) -> str:
        """The disease's concept from its name in the knowledge (``MELAMPO_DISEASE_PROFILES``), when one profile
        has that name; "" otherwise (the code stays the person's to write)."""
        if cls._library is None:
            try:
                from melampo.memory.profile_library import ProfileLibrary

                cls._library = ProfileLibrary.from_env() or False
            except Exception:  # noqa: BLE001 -- no knowledge: no code proposed
                cls._library = False
        if not cls._library or not words:
            return ""
        profile, _ = cls._library.find(words=words)
        return profile.concept.curie if profile is not None and profile.concept is not None else ""

    def _send(self, body: str, code: int = 200) -> None:
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _form(self) -> dict[str, str]:
        n = int(self.headers.get("Content-Length") or 0)
        q = parse_qs(self.rfile.read(n).decode("utf-8"), keep_blank_values=True)
        return {k: v[0].strip() for k, v in q.items()}

    def _case(self, case_id: str) -> CaseFolder | None:
        return next((c for c in CaseFolder.all(self.root) if c.id == case_id), None)

    def do_GET(self) -> None:
        u = urlparse(self.path)
        if u.path == "/":
            self._send(home(self.root))
            return
        case = self._case((parse_qs(u.query).get("id") or [""])[0]) if u.path == "/case" else None
        if case is None:
            self._send("non trovato", 404)
            return
        self.case_base()
        self._send(case_page(case, base_note=self._base_note))

    def do_POST(self) -> None:
        u = urlparse(self.path)
        if u.path == "/upload":
            case = self._case((parse_qs(u.query).get("id") or [""])[0])
            n = int(self.headers.get("Content-Length") or 0)
            if case is None or n > MAX_UPLOAD:
                self._send("caso sconosciuto o file oltre 200 MB", 400)
                return
            _, data, filename = multipart(self.headers.get("Content-Type", ""), self.rfile.read(n))
            try:
                case.add(filename, data)
                self._send(case_page(case, f"aggiunto: {filename}"))
            except ValueError as error:
                self._send(case_page(case, f"non aggiunto: {error}", True), 400)
            return
        f = self._form()
        if u.path == "/new":
            try:
                case = CaseFolder.create(f.get("id", ""), f, self.root)
                self._send(case_page(case, "caso aperto"))
            except ValueError as error:
                self._send(home(self.root, f"non aperto: {error}", True), 400)
            return
        case = self._case(f.get("id", ""))
        if case is None:
            self._send("caso sconosciuto", 404)
            return
        try:
            if u.path == "/decide":
                row = case.decide(f.get("doc", ""), f.get("answer", ""), f.get("by", ""))
                self._send(case_page(case, f"{row.name}: {DECISION_LABEL[row.decision]}"))
            elif u.path == "/answer":
                case.answer(f.get("q", ""), f.get("code", ""), f.get("by", ""), f.get("text", ""))
                self._send(case_page(case, "risposta salvata"))
            elif u.path == "/card-answer":
                case.answer_card(f.get("q", ""), f.get("code", ""), f.get("by", ""), f.get("text", ""))
                self._send(case_page(case, "risposta salvata: serve la conferma di una seconda persona"))
            elif u.path == "/card-confirm":
                case.confirm_card(f.get("q", ""), f.get("by", ""), f.get("role", "confirmed"))
                self._send(case_page(case, "conferma salvata"))
            elif u.path == "/read":
                self._send(case_page(case, read_case(case, f.get("report_text", ""))))
            elif u.path == "/diagnosis-propose":
                diagnoses = []
                for i in range(DIAGNOSES_IN_FORM):
                    words = f.get(f"words{i}", "")
                    if words or f.get(f"concept{i}"):
                        diagnoses.append({"words": words, "concept": f.get(f"concept{i}", "") or self.concept_of(words)})
                case.propose_diagnosis(diagnoses, f.get("basis", ""), f.get("by", ""),
                                       blinded=True if f.get("blinded") else None, note=f.get("note", ""))
                self._send(case_page(case, "diagnosi proposta: serve la conferma di una seconda persona"))
            elif u.path == "/diagnosis-confirm":
                case.confirm_diagnosis(f.get("by", ""))
                self._send(case_page(case, "diagnosi confermata", base_note=self._base_note))
            elif u.path == "/diagnosis-archive":
                done = case.archive_diagnosis(self.case_base())
                self._send(case_page(case, f"nell'archivio dei casi confermati: {done['case']}",
                                     base_note=self._base_note))
            elif u.path == "/diagnosis-remove":
                case.unarchive_diagnosis(self.case_base())
                self._send(case_page(case, "tolto dall'archivio dei casi confermati", base_note=self._base_note))
            else:
                self._send("non trovato", 404)
        except PermissionError as error:
            self._send(case_page(case, str(error), True), 403)
        except (ValueError, RuntimeError) as error:
            self._send(case_page(case, f"non salvato: {error}", True), 400)

    def log_message(self, *args) -> None:  # quiet
        return


def serve(port: int, root: Path) -> None:
    Handler.root = root
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"maschera di revisione: http://localhost:{port}  (Ctrl+C per chiudere)")
    server.serve_forever()


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--cases", default=str(CASES))
    args = ap.parse_args(argv)
    serve(args.port, Path(args.cases))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
