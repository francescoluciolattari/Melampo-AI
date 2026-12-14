#!/usr/bin/env python
"""The mask of Melampo's output (9 December 2026): two people confirm, report by report, every card Melampo's
reading wrote, and say whether a finding is missing.

    python scripts/output_mask.py readings.jsonl test_span.json [--hpo hp-full.obo] [--port 8767]
    # then open http://localhost:8767
    python scripts/output_mask.py readings.jsonl test_span.json --summary     # the bench's numbers

``readings.jsonl`` is the output of the run (``sample_reading.py``, workflow "Sample reading"), downloaded by hand;
``test_span.json`` is RaTE-NER's Radiopaedia test file on this computer. One report at a time, in the order of the
draw: its sentences, then every card -- the words, the finding, its state, when, whose, where, its value, its
category, its code, whether it is a problem for the patient and why, and the fields the two interpreters did not
agree on -- each answered right, wrong for the patient, minor (wrong in what changes nothing for the patient) or
doubt, and at the end whether a problem the report states has no card (14 December 2026). The report is put
to the first person, then to the second, who does not see the first's answers. The outcome is shown when both have
answered; a report decided leaves everyone's list (``evaluation.output_review``: two equal answers confirm, a third
person decides; the hidden checks against automation bias).

The answers file (``data/gold/<set>/output_review.json``) holds ids, names and answers; what a person writes in words
(the correction, what is missing) goes to ``data/private/output_review_notes.json``, never committed. The report's
text is read from its file on this computer and written nowhere else. A mask apart from the review mask because it
serves a bench (``tests/test_flow_separation.py``); the same look (``mask_common.py``), 127.0.0.1 only, nothing
beyond Python. All the masks: ``docs/en/ARCHITECTURE.md``, "The masks".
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
sys.path.insert(0, str(ROOT / "scripts"))   # mask_common: the masks' one look; rate_sample: the reference's file

from mask_common import STYLE
from rate_sample import read

from melampo.evaluation import output_review as orv
from melampo.evaluation import reference_review as rr

e = html.escape
NOTES = ROOT / "data" / "private" / "output_review_notes.json"
STATE = {"present": "presente", "absent": "assente", "uncertain": "incerto"}
INTERPRETATION = {"increased": "aumentato", "decreased": "diminuito", "normal": "normale", "abnormal": "anomalo",
                  "positive": "positivo", "negative": "negativo"}
TIME = {"current": "attuale", "past": "nel passato", "hypothetical": "ipotetico"}
SUBJECT = {"patient": "il paziente", "family_member": "un familiare"}
CATEGORY = {"manifestation": "reperto o sintomo", "test": "esame", "score": "punteggio", "outcome": "esito",
            "risk_factor": "fattore di rischio", "form": "forma della malattia"}
SIDE = {"left": "sinistra", "right": "destra", "both": "entrambi i lati"}
FIELD = {"problem": "problema inventato o detto innocuo", "state": "certezza capovolta (certo, negato, possibile)",
         "site": "organo o lato", "change": "cambiamento nel tempo", "cause": "causa proposta dal referto persa",
         "subject": "di chi", "name": "nome", "value": "valore", "code": "codice", "other": "altro"}
CARD_FIELD = {"name": "reperto", "what": "che cosa", "category": "categoria", "specific": "uno solo o un elenco",
              "interpretation": "stato", "state": "stato", "value": "valore", "threshold": "soglia", "site": "sede",
              "side": "lato", "observed_by": "come è osservato", "problem": "è un problema per il paziente?",
              "problem_why": "perché", "part": "parte del referto",
              "temporality": "quando", "subject": "di chi", "time": "momento"}
PROBLEM = {"yes": "sì", "possible": "possibile", "no": "no"}
ANSWER = {"right": "giusto", "wrong": "sbagliato, cambia qualcosa per il paziente",
          "minor": "sbagliato, ma non cambia niente per il paziente", "doubt": "dubbio"}
OUTCOME = {"right": "confermato giusto", "wrong": "confermato sbagliato", "minor": "errore minore confermato",
           "doubt": "dubbio confermato",
           rr.PENDING: "serve un'altra persona", rr.DISPUTED: "risposte diverse: serve una terza persona",
           orv.THIRD: "il controllo nascosto non torna: serve una terza persona",
           "none": "non manca nessun problema", "some": "manca un problema"}


class Sample:
    """The reports of the run, their sentences and the first labeller's labels."""

    def __init__(self, readings: Path, reference: Path, name: str = "rate_radiopaedia", gold: Path = rr.GOLD,
                 hpo_names: dict[str, str] | None = None):
        self.name, self.gold, self.hpo_names = name, gold, hpo_names or {}
        lines = [json.loads(x) for x in readings.read_text("utf-8").splitlines() if x.strip()]
        self.reports = {}
        for r in lines:            # a later line of the same report (a resumed run) replaces an earlier one
            if r.get("status") == "read":
                self.reports[str(r["note_id"])] = r
        self.order = list(self.reports)
        self.rows = read(reference)
        self.tokens = {i: r["sentences"][0] for i, r in enumerate(self.rows)}
        self.labels = rr.read_labels(name, gold)
        self.store = orv.Store(name, gold)

    def report(self, note: str) -> dict:
        r = self.reports[note]
        others = [c for n, o in self.reports.items() if n != note for c in o["cards"]]
        text = " ".join(" ".join(self.tokens[i]) for i in r["lines"])
        return {"note": note, "lines": r["lines"], "cards": r["cards"], "rows": orv.rows(note, r["cards"], others, text),
                "checks": orv.hidden_checks(r["cards"], orv.labelled(r["lines"], self.labels, self.tokens))}

    def outcome(self, note: str) -> dict:
        rep = self.report(note)
        return orv.outcome(rep["rows"], self.store.given(note, rep["cards"]), rep["checks"])

    def decided(self, note: str) -> bool:
        o = self.outcome(note)
        return o["missing"] in ("none", "some") and all(s in orv.ANSWERS for s in o["cards"].values())

    def to_answer(self, people: list[str]) -> list[tuple[str, list[str]]]:
        out = []
        for note in self.order:
            if self.decided(note):
                continue
            done = {w.casefold() for w in self.store.given(note, self.reports[note]["cards"])}
            missing = [p for p in people if p.casefold() not in done]
            if missing:
                out.append((note, missing))
        return out


def _names(*names: str) -> list[str]:
    out = []
    for n in names:
        n = " ".join(n.split())
        if n and n.casefold() not in {o.casefold() for o in out}:
            out.append(n)
    return out


def _head(message: str, bad: bool) -> str:
    msg = f'<div class="msg {"bad" if bad else "ok"}">{message}</div>' if message else ""
    return (f'<!doctype html><html lang="it"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>Conferma della lettura</title><style>{STYLE}'
            f'form.review{{display:grid;gap:12px;min-width:0}}.card{{border:1px solid var(--line);border-radius:8px;'
            f'padding:10px;display:grid;gap:6px;min-width:0;overflow-wrap:anywhere;background:var(--card)}}'
            f'.card dl{{display:grid;grid-template-columns:6.5em 1fr;gap:2px 10px;margin:0}}'
            f'.card dt{{color:var(--muted)}}.card dd{{margin:0}}.opts{{display:flex;gap:6px 14px;flex-wrap:wrap}}'
            f'.opts label{{display:flex;gap:4px;align-items:center;color:var(--fg)}}.doubt{{color:var(--warn)}}'
            f'</style></head><body><header>'
            f'<h1>Conferma della lettura di Melampo</h1><p>Maschera di Melampo: tutto resta su questo computer.</p>'
            f'</header><main>{msg}')


def doubt_words(doubt: str) -> str:
    """A doubt of the reading in words: a field the two interpreters read differently, or one reading alone."""
    if doubt == "one_interpreter":
        return "l'ha scritta un solo lettore"
    if doubt == "not_stated_for_the_other":
        return "per l'altro lettore la frase non lo afferma"
    if doubt.endswith("_given_by_one"):
        field = doubt.removesuffix("_given_by_one")
        return f"{CARD_FIELD.get(field, field)} dato da un solo lettore"
    return CARD_FIELD.get(doubt, doubt)


def describe(card: dict, hpo_names: dict[str, str]) -> list[tuple[str, str]]:
    state = STATE.get(card.get("state", ""), card.get("state") or "—")
    if card.get("interpretation") and card["interpretation"] != "present":
        state += ", " + INTERPRETATION.get(card["interpretation"], card["interpretation"])
    site = " ".join(x for x in (card.get("site", ""), SIDE.get(card.get("side", ""), "")) if x) or "—"
    value = card.get("value") or {}
    value = f'{value.get("number", "")} {value.get("unit", "")}'.strip() if value else "—"
    concept = card.get("concept") or {}
    code = concept.get("code", "")
    code = f"{code} {hpo_names.get(code, '')}".strip() if code else "nessuno"
    out = [("parole", card.get("words", "")), ("reperto", card.get("name", "")), ("stato", state),
           ("quando", TIME.get(card.get("temporality", ""), card.get("temporality") or "—")),
           ("di chi", SUBJECT.get(card.get("subject", ""), card.get("subject") or "—")), ("sede", site),
           ("valore", value), ("categoria", CATEGORY.get(card.get("category", ""), card.get("category") or "—")),
           ("codice", code)]
    if card.get("problem"):
        why = card.get("problem_why") or {}
        why = "; ".join(why.values()) if isinstance(why, dict) else str(why)
        out.append(("è un problema per il paziente?", PROBLEM.get(card["problem"], card["problem"])
                    + (f" ({why})" if why else "")))
    return out


def page(sample: Sample, people: list[str] | None = None, message: str = "", bad: bool = False,
         after: str = "") -> str:
    people = people or []
    out = [_head(message, bad)]
    if not people:
        out.append('<p>Per ogni referto: leggerlo tutto, poi dire di ogni scheda scritta da Melampo se è giusta, '
                   'sbagliata in modo che cambia qualcosa per il paziente, sbagliata in un dettaglio che non cambia niente, o in dubbio, e alla fine se manca un problema che il referto dice. '
                   'Ogni referto viene posto alle due persone, una dopo l\'altra: la seconda non vede le risposte '
                   'della prima. Conta quando le due risposte sono uguali; se sono diverse decide una terza '
                   'persona.</p><form class="edit" method="get" action="/"><label>Prima persona<input name="by" '
                   'required></label><label>Seconda persona<input name="by2"></label><div><button type="submit">'
                   'Inizia</button></div></form>')
        return "".join(out) + "</main></body></html>"
    todo = sample.to_answer(people)
    decided = sum(sample.decided(n) for n in sample.order)
    out.append(f'<p>{e(" e ".join(people))}: restano {len(todo)} referti. Decisi {decided} su '
               f'{len(sample.order)}. <a href="/">Cambia nomi</a></p>')
    if not todo:
        out.append("<p>Avete risposto a tutti i referti che vi spettano.</p>")
        return "".join(out) + "</main></body></html>"
    notes = [n for n, _ in todo]
    note, missing = todo[(notes.index(after) + 1) % len(notes) if after in notes else 0]
    rep = sample.report(note)
    text = "<br>".join(e(" ".join(sample.tokens[i])) for i in rep["lines"])
    hidden = "".join(f'<input type="hidden" name="{k}" value="{e(n)}">' for k, n in zip(("by", "by2"), people))
    cards = []
    for n, r in enumerate(rep["rows"], 1):
        k = r["key"]
        facts = "".join(f"<dt>{e(a)}</dt><dd>{e(b)}</dd>" for a, b in describe(r["card"], sample.hpo_names))
        doubts = [d for d in r["card"].get("doubts", []) if d]
        if doubts:
            facts += f'</dl><small class="doubt">i due lettori non concordano su: {e(", ".join(doubt_words(d) for d in doubts))}</small><dl>'
        radios = "".join(f'<label><input type="radio" name="a_{k}" value="{v}" required>{e(t)}</label>'
                         for v, t in ANSWER.items())
        fields = "".join(f'<label><input type="checkbox" name="f_{k}" value="{f}">{e(t)}</label>'
                         for f, t in FIELD.items())
        cards.append(f'<div class="card"><b>Scheda {n}</b><dl>{facts}</dl><div class="opts">{radios}</div>'
                     f'<div class="opts"><small>se sbagliata, che cosa:</small>{fields}</div></div>')
    skip = f' <a href="/?by={quote(people[0])}' + (f'&by2={quote(people[1])}' if len(people) > 1 else "") + \
        f'&after={quote(note)}">Salta per ora</a>' if len(todo) > 1 else ""
    out.append(f'<form class="review" method="post" action="/answer"><div class="card"><b>Referto {e(note)}</b>'
               f'<div>{text}</div></div><div>Risponde: <b>{e(missing[0])}</b></div>{"".join(cards)}'
               f'<div class="card"><b>Manca un problema (o un problema possibile) che il referto dice?</b><div class="opts">'
               f'<label><input type="radio" name="missing" value="none" required>no, non manca nessun problema</label>'
               f'<label><input type="radio" name="missing" value="some">sì, manca un problema</label></div>'
               f'<label>Che cosa manca, o la correzione delle schede sbagliate (resta su questo computer)'
               f'<textarea name="note"></textarea></label></div>'
               f'<input type="hidden" name="note_id" value="{e(note)}"><input type="hidden" name="turn" '
               f'value="{e(missing[0])}">{hidden}<div><button type="submit">Rispondi</button>{skip}</div></form>')
    return "".join(out) + "</main></body></html>"


def after_both(sample: Sample, note: str) -> str:
    """What two people see once both have answered a report: each card's outcome and the errors put in."""
    rep, o = sample.report(note), sample.outcome(note)
    given = sample.store.given(note, rep["cards"])
    parts = []
    for n, r in enumerate(rep["rows"], 1):
        if r["seeded"]:
            caught = [w for w, a in given.items() if a["rows"].get(r["key"], {}).get("answer") != "right"]
            missed = [w for w in given if w not in caught]
            parts.append(f"scheda {n}: errore inserito apposta (un reperto di un altro referto)" +
                         (f"; non trovato da {', '.join(missed)}: le sue risposte su questo referto non contano"
                          if missed else "; trovato"))
        else:
            parts.append(f"scheda {n}: {OUTCOME.get(o['cards'][r['key']], o['cards'][r['key']])}")
    parts.append(f"reperti mancanti: {OUTCOME.get(o['missing'], o['missing'])}")
    return f"Referto {e(note)}: " + "; ".join(e(p) for p in parts) + "."


def save_note(note: str, who: str, text: str, path: Path = NOTES) -> None:
    if not text.strip():
        return
    data = json.loads(path.read_text("utf-8")) if path.exists() else {}
    data.setdefault(note, {})[who] = text.strip()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", "utf-8")


class Handler(BaseHTTPRequestHandler):
    sample: Sample
    notes: Path = NOTES

    def _send(self, body: str, code: int = 200) -> None:
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        u = urlparse(self.path)
        if u.path != "/":
            self._send("non trovato", 404)
            return
        q = {k: v[0].strip() for k, v in parse_qs(u.query).items()}
        self._send(page(self.sample, _names(q.get("by", ""), q.get("by2", "")), after=q.get("after", "")))

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/answer":
            self._send("non trovato", 404)
            return
        n = int(self.headers.get("Content-Length") or 0)
        form = parse_qs(self.rfile.read(n).decode("utf-8"), keep_blank_values=True)
        f = {k: v[0].strip() for k, v in form.items()}
        people, note, who = _names(f.get("by", ""), f.get("by2", "")), f.get("note_id", ""), f.get("turn", "")
        try:
            if note not in self.sample.reports:
                raise ValueError(f"il referto {note} non è nella lettura")
            rep = self.sample.report(note)
            answers = {r["key"]: {"answer": f.get(f"a_{r['key']}", ""), "fields": form.get(f"f_{r['key']}", [])}
                       for r in rep["rows"]}
            self.sample.store.answer(note, who, rep["cards"], rep["rows"], answers, f.get("missing", ""))
        except ValueError as error:
            self._send(page(self.sample, people, f"non salvata: {e(str(error))}", True), 400)
            return
        save_note(note, " ".join(who.split()), f.get("note", ""), self.notes)
        left = dict(self.sample.to_answer(people))
        done = {w.casefold() for w in self.sample.store.given(note, rep["cards"])}
        if note in left and any(p.casefold() not in done for p in people):
            message = e(f"risposte di {who} salvate. Ora risponde {left[note][0]}, senza guardare.")
        else:
            message = after_both(self.sample, note)
        self._send(page(self.sample, people, message))

    def log_message(self, *args) -> None:  # quiet
        return


def summary(sample: Sample) -> dict:
    outcomes = [sample.outcome(n) for n in sample.order]
    numbers = orv.criteria(outcomes)
    seeded = caught = 0
    for note in sample.order:
        rep = sample.report(note)
        for r in rep["rows"]:
            if r["seeded"]:
                for a in sample.store.given(note, rep["cards"]).values():
                    seeded += 1
                    caught += a["rows"].get(r["key"], {}).get("answer") != "right"
    return {**numbers, "seeded_answered": seeded, "seeded_caught": caught,
            "void_answers": sum(len(o["void"]) for o in outcomes)}


def hpo_names(path: Path | None) -> dict[str, str]:
    if not path:
        return {}
    names, term = {}, ""
    for line in path.read_text("utf-8", errors="replace").splitlines():
        if line.startswith("id: "):
            term = line[4:].strip()
        elif line.startswith("name: ") and term:
            names[term] = line[6:].strip()
    return names


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("readings", type=Path, help="readings.jsonl: the output of the run")
    ap.add_argument("reference", type=Path, help="RaTE-NER's Radiopaedia test_span.json on this computer")
    ap.add_argument("--set", default="rate_radiopaedia", help="the labels in data/gold/<set>")
    ap.add_argument("--hpo", type=Path, help="hp-full.obo: the names of the codes")
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--summary", action="store_true", help="the bench's numbers, and stop")
    args = ap.parse_args(argv)
    sample = Sample(args.readings, args.reference, args.set, hpo_names=hpo_names(args.hpo))
    if args.summary:
        print(json.dumps(summary(sample), indent=1))
        return 0
    Handler.sample = sample
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"conferma della lettura: http://localhost:{args.port}  (Ctrl+C per chiudere)")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
