#!/usr/bin/env python
"""The mask of a reference's errors (8 December 2026): a page on this computer where people say whether a public
reference reads a sentence right, where the first labeller's label of a sample
disagrees with it (Claude's label, written before any reading of Melampo: Melampo itself has not read these items).

    python scripts/reference_mask.py test_span.json [--set rate_radiopaedia] [--port 8767]
    # then open http://localhost:8767

For each proposal (``data/gold/<set>/labels.txt``, the items not marked ``agree``) a person sees the sentence, the
marked words and the type the reference gives them (RaTE-NER, Radiopaedia part), and answers with a closed answer:
the reference reads them right, it is manifestly wrong, or it is a doubt. The first labeller's label is shown only after the
answer (a suggestion seen first steers it), and the others' answers are never shown. Since 9 December 2026 it
asks one question at a time: the next one this person has not answered, with how many are left; an item decided
(two equal answers, or a third person's) leaves everyone's list. Two people
giving the same answer confirm it, a third decides between two (``evaluation.reference_review``); a confirmed
reference error leaves the criteria of the bench and is reported apart.

The reference's text is read from its file on this computer (downloaded by hand) and is written nowhere: the
answers file holds ids, names and answers. It is a mask apart from the review mask because it serves a bench, and
the diagnostic flow does not import the measures (``tests/test_flow_separation.py``); the look is the same
(``mask_common.py``), it listens on 127.0.0.1 only and needs nothing beyond Python. All the masks:
``docs/en/ARCHITECTURE.md``, "The masks".
"""

from __future__ import annotations

import argparse
import html
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))   # mask_common: the masks' one look; rate_sample: the reference's file

from mask_common import STYLE
from rate_sample import read, reference

from melampo.evaluation import reference_review as rr

e = html.escape
REFERENCE_TYPE = {"Anatomy": "anatomia (una struttura del corpo)", "Abnormality": "anomalia presente",
                  "Non-Abnormality": "nessuna anomalia (assente o normale)", "Disease": "malattia presente",
                  "Non-Disease": "malattia assente"}
ANSWER_LABEL = {"reference_right": "il riferimento legge bene le parole segnate",
                "reference_wrong": "il riferimento è palesemente sbagliato",
                "doubt": "dubbio: non è palese"}
STATUS_LABEL = {rr.PENDING: "serve la risposta di due persone",
                rr.DISPUTED: "due risposte diverse: serve una terza persona",
                **{k: f"confermato: {v}" for k, v in ANSWER_LABEL.items()}}
STATE_LABEL = {"present": "presente", "absent": "assente", "normal": "normale", "uncertain": "incerto",
               "uncertain_high": "probabile", "history": "nella storia del paziente",
               "not_a_finding": "non è un reperto"}


def _head(name: str, message: str, bad: bool) -> str:
    msg = f'<div class="msg {"bad" if bad else "ok"}">{e(message)}</div>' if message else ""
    return (f'<!doctype html><html lang="it"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>Errori del riferimento</title><style>{STYLE}'
            f'</style></head><body><header><h1>Errori del riferimento: {e(name)}</h1><p>Maschera di Melampo: tutto '
            f'resta su questo computer.</p></header><main>{msg}')


def still_to_answer(name: str, by: str, gold: Path = rr.GOLD) -> list[dict[str, str]]:
    """The proposals this person has still to answer: not yet decided (two equal answers, or a third person's) and
    not yet answered by them. A decided one leaves everyone's list."""
    answers, me = rr.load_answers(name, gold), " ".join(by.split()).casefold()
    out = []
    for p in rr.proposals(name, gold):
        given = answers.get(p["item"], [])
        if rr.status(given) in (rr.PENDING, rr.DISPUTED) and me not in {g["reviewer"].casefold() for g in given}:
            out.append(p)
    return out


def page(name: str, rows: list[dict], gold: Path = rr.GOLD, by: str = "", message: str = "", bad: bool = False,
         after: str = "") -> str:
    """One question at a time (9 December 2026: scrolling the whole list to find the next was unworkable): the
    next proposal this person has still to answer, with how many are left; a decided one is shown to no one."""
    out = [_head(name, message, bad)]
    if not by:
        out.append('<p>Per ogni frase: le parole segnate e il tipo che il riferimento dà loro; rispondere se il '
                   'riferimento le legge bene. Conta solo quando una seconda persona dà la stessa risposta; con due '
                   'risposte diverse decide una terza.</p><form class="edit" method="get" action="/"><label>Chi '
                   'risponde<input name="by" required></label><div><button type="submit">Inizia</button></div>'
                   '</form>')
        return "".join(out) + "</main></body></html>"
    todo = still_to_answer(name, by, gold)
    counts = rr.summary(name, gold)
    decided = sum(n for k, n in counts.items() if k in ANSWER_LABEL)
    total = sum(counts.values())
    out.append(f'<p><b>{e(by)}</b>: ti restano {len(todo)} voci. Decise {decided} su {total}; le altre aspettano '
               f'una seconda persona (o una terza, se due hanno risposto in modo diverso). '
               f'<a href="/">Cambia nome</a></p>')
    if not todo:
        out.append("<p>Hai risposto a tutte le voci che ti spettano.</p>")
        return "".join(out) + "</main></body></html>"
    items = [p["item"] for p in todo]
    start = (items.index(after) + 1) % len(items) if after in items else 0
    p = todo[start]
    ref = reference(rows, p["item"])
    t, a, b = ref["tokens"], ref["start"], ref["end"]
    sentence = " ".join([e(w) for w in t[:a]] + ["<mark>" + e(" ".join(t[a:b + 1])) + "</mark>"]
                        + [e(w) for w in t[b + 1:]])
    radios = "".join(f'<label class="check"><input type="radio" name="answer" value="{k}" required>{e(v)}</label>'
                     for k, v in ANSWER_LABEL.items())
    skip = (f' <a href="/?by={quote(by)}&after={quote(p["item"])}">Salta per ora</a>' if len(todo) > 1 else "")
    out.append(f'<form class="edit" method="post" action="/answer"><div class="wide"><b>{e(p["item"])}</b> — '
               f'{sentence}<br>il riferimento: <b>{e(REFERENCE_TYPE.get(ref["type"], ref["type"]))}</b></div>'
               f'<input type="hidden" name="item" value="{e(p["item"])}"><input type="hidden" name="by" '
               f'value="{e(by)}"><fieldset class="wide">{radios}</fieldset><div><button type="submit">Rispondi'
               f'</button>{skip}</div></form>')
    return "".join(out) + "</main></body></html>"


class Handler(BaseHTTPRequestHandler):
    gold: Path = rr.GOLD
    name: str = "rate_radiopaedia"
    rows: list[dict] = []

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
        self._send(page(self.name, self.rows, self.gold, by=" ".join(q.get("by", "").split()),
                        after=q.get("after", "")))

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/answer":
            self._send("non trovato", 404)
            return
        n = int(self.headers.get("Content-Length") or 0)
        f = {k: v[0].strip() for k, v in parse_qs(self.rfile.read(n).decode("utf-8"), keep_blank_values=True).items()}
        try:
            done = rr.answer(self.name, f.get("item", ""), f.get("by", ""), f.get("answer", ""), self.gold)
        except ValueError as error:
            self._send(page(self.name, self.rows, self.gold, " ".join(f.get("by", "").split()),
                            f"non salvata: {error}", True), 400)
            return
        ours = next(p for p in rr.proposals(self.name, self.gold) if p["item"] == done["item"])
        note = (f"risposta salvata ({done['item']}): {STATUS_LABEL.get(done['status'], done['status'])}. "
                f"L'etichetta del primo etichettatore (Claude, scritta prima di ogni lettura di Melampo) era: {STATE_LABEL.get(ours['ours'], ours['ours'])}.")
        self._send(page(self.name, self.rows, self.gold, " ".join(f["by"].split()), note))

    def log_message(self, *args) -> None:  # quiet
        return


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("reference", type=Path, help="the reference's file on this computer (RaTE-NER test_span.json)")
    ap.add_argument("--set", default="rate_radiopaedia", help="the labels in data/gold/<set>")
    ap.add_argument("--port", type=int, default=8767)
    args = ap.parse_args(argv)
    Handler.name, Handler.rows = args.set, read(args.reference)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"errori del riferimento: http://localhost:{args.port}  (Ctrl+C per chiudere)")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
