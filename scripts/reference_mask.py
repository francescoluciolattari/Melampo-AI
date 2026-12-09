#!/usr/bin/env python
"""The mask of the meaning of a public sample's sentences (8 December 2026; the question changed on 9 December): a
page on this computer where two people say what a sentence states of the marked words, where the first labeller's
label (Claude's, written before any reading of Melampo: Melampo has not read these items) disagrees with the
reference's type.

    python scripts/reference_mask.py test_span.json [--set rate_radiopaedia] [--port 8767]
    # then open http://localhost:8767
    python scripts/reference_mask.py test_span.json --check      # the earlier answers against the new ones

For each proposal (``data/gold/<set>/labels.txt``, the items not marked ``agree``) the page shows the whole sentence
with the marked words, and asks what the sentence states of them, read in its context: present, probable,
uncertain, absent, normal, in the history, or not a finding (a position, a part of the body, a technique of the
exam). Neither the reference's type nor the first labeller's label is shown before both have answered (a suggestion
seen first steers the answer). One question at a time, answered by both people in turn: the second does not see the
first's answer. Two equal answers confirm the meaning and the item leaves everyone's list; two different answers
leave it for a third person, whose answer decides (``evaluation.reference_review``). With one name only, the person
answers alone and the second answers later. The bench of the one reading procedure must reach 100% on the confirmed
meanings.

Until 9 December 2026 the page asked whether the reference's type was right; that question was in part about the
reference's labelling rules (is "lumbar region" Anatomy or Abnormality?), which Melampo is not measured on. The
answers given to it stay in ``reference_review.json`` and ``--check`` compares them with the same person's meaning.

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
KIND = "meaning"
REFERENCE_TYPE = {"Anatomy": "anatomia", "Abnormality": "anomalia presente",
                  "Non-Abnormality": "nessuna anomalia (assente o normale)", "Disease": "malattia presente",
                  "Non-Disease": "malattia assente"}
# the answers, in the order a reader goes through them
MEANING_LABEL = {"present": "presente: la frase dice che c'è",
                 "uncertain_high": "probabile: la frase dice che è probabile (likely, consistent with…)",
                 "uncertain": "incerto: la frase lo suggerisce o non lo esclude (suggestive of, possible…)",
                 "absent": "assente: la frase dice che non c'è o non c'è più (no, without, resolved…)",
                 "normal": "normale: la frase dice che è normale (normal, clear, patent…)",
                 "history": "nel passato: un dato della storia del paziente, non di questo esame",
                 "not_a_finding": "non è un reperto: una posizione, una parte del corpo, la tecnica dell'esame"}
STATE_LABEL = {k: v.split(":")[0] for k, v in MEANING_LABEL.items()}
STATUS_LABEL = {rr.PENDING: "serve la risposta di due persone",
                rr.DISPUTED: "due risposte diverse: serve una terza persona",
                **{k: f"confermato: {v}" for k, v in STATE_LABEL.items()}}


def _head(name: str, message: str, bad: bool) -> str:
    msg = f'<div class="msg {"bad" if bad else "ok"}">{e(message)}</div>' if message else ""
    return (f'<!doctype html><html lang="it"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>Significato delle frasi</title><style>{STYLE}'
            f'</style></head><body><header><h1>Significato delle frasi: {e(name)}</h1><p>Maschera di Melampo: tutto '
            f'resta su questo computer.</p></header><main>{msg}')


def _names(*names: str) -> list[str]:
    out = []
    for n in names:
        n = " ".join(n.split())
        if n and n.casefold() not in {o.casefold() for o in out}:
            out.append(n)
    return out


def still_to_answer(name: str, people: list[str], gold: Path = rr.GOLD) -> list[tuple[dict[str, str], list[str]]]:
    """The proposals not yet decided (two equal answers, or a third person's) that one of these people has still to
    answer, each with who of them has still to answer it. A decided one leaves everyone's list."""
    answers = rr.load_answers(name, gold, KIND)
    out = []
    for p in rr.proposals(name, gold):
        given = answers.get(p["item"], [])
        done = {g["reviewer"].casefold() for g in given}
        missing = [n for n in people if n.casefold() not in done]
        if rr.status(given) in (rr.PENDING, rr.DISPUTED) and missing:
            out.append((p, missing))
    return out


def _query(people: list[str], **more: str) -> str:
    return "&".join([f"{k}={quote(n)}" for k, n in zip(("by", "by2"), people)]
                    + [f"{k}={quote(v)}" for k, v in more.items()])


def _sentence(rows: list[dict], item: str) -> tuple[str, str]:
    ref = reference(rows, item)
    t, a, b = ref["tokens"], ref["start"], ref["end"]
    return (" ".join([e(w) for w in t[:a]] + ["<mark>" + e(" ".join(t[a:b + 1])) + "</mark>"]
                     + [e(w) for w in t[b + 1:]]), ref["type"])


def page(name: str, rows: list[dict], gold: Path = rr.GOLD, people: list[str] | None = None, message: str = "",
         bad: bool = False, after: str = "") -> str:
    """One question at a time, answered by both people in turn: the first answers, then the same question is shown
    to the second, who does not see the first's answer."""
    people = people or []
    out = [_head(name, message, bad)]
    if not people:
        out.append('<p>Per ogni frase: leggerla tutta e dire che cosa afferma delle parole segnate in giallo, nel suo '
                   'contesto. Ogni domanda viene posta alle due persone, una dopo l\'altra: la seconda non vede la '
                   'risposta della prima. Conta quando le due risposte sono uguali; se sono diverse decide una terza '
                   'persona.</p><form class="edit" method="get" action="/"><label>Prima persona<input name="by" '
                   'required></label><label>Seconda persona<input name="by2"></label><div><button type="submit">'
                   'Inizia</button></div></form>')
        return "".join(out) + "</main></body></html>"
    todo = still_to_answer(name, people, gold)
    counts = rr.summary(name, gold, KIND)
    decided = sum(n for k, n in counts.items() if k in MEANING_LABEL)
    out.append(f'<p>{e(" e ".join(people))}: restano {len(todo)} domande. Decise {decided} su '
               f'{sum(counts.values())}. <a href="/">Cambia nomi</a></p>')
    if not todo:
        out.append("<p>Avete risposto a tutte le domande che vi spettano.</p>")
        return "".join(out) + "</main></body></html>"
    items = [p["item"] for p, _ in todo]
    p, missing = todo[(items.index(after) + 1) % len(items) if after in items else 0]
    sentence, _ = _sentence(rows, p["item"])
    radios = "".join(f'<label class="check"><input type="radio" name="answer" value="{k}" required>{e(v)}</label>'
                     for k, v in MEANING_LABEL.items())
    hidden = "".join(f'<input type="hidden" name="{k}" value="{e(n)}">' for k, n in zip(("by", "by2"), people))
    skip = f' <a href="/?{_query(people, after=p["item"])}">Salta per ora</a>' if len(todo) > 1 else ""
    out.append(f'<form class="edit" method="post" action="/answer"><div class="wide"><b>{e(p["item"])}</b> — '
               f'{sentence}</div><div class="wide">Che cosa dice la frase delle parole in giallo? Risponde: '
               f'<b>{e(missing[0])}</b></div><input type="hidden" name="item" value="{e(p["item"])}">'
               f'<input type="hidden" name="turn" value="{e(missing[0])}">{hidden}<fieldset class="wide">{radios}'
               f'</fieldset><div><button type="submit">Rispondi</button>{skip}</div></form>')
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
        self._send(page(self.name, self.rows, self.gold, _names(q.get("by", ""), q.get("by2", "")),
                        after=q.get("after", "")))

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/answer":
            self._send("non trovato", 404)
            return
        n = int(self.headers.get("Content-Length") or 0)
        f = {k: v[0].strip() for k, v in parse_qs(self.rfile.read(n).decode("utf-8"), keep_blank_values=True).items()}
        people = _names(f.get("by", ""), f.get("by2", ""))
        try:
            done = rr.answer(self.name, f.get("item", ""), f.get("turn", ""), f.get("answer", ""), self.gold, KIND)
        except ValueError as error:
            self._send(page(self.name, self.rows, self.gold, people, f"non salvata: {error}", True), 400)
            return
        left = {p["item"]: m for p, m in still_to_answer(self.name, people, self.gold)}
        if done["item"] in left:   # the other person answers the same question, without seeing this answer
            note = f"risposta di {f['turn']} salvata. Ora risponde {left[done['item']][0]}, senza guardare."
        else:
            ours = next(p for p in rr.proposals(self.name, self.gold) if p["item"] == done["item"])
            _, kind = _sentence(self.rows, done["item"])
            note = (f"{done['item']}: {STATUS_LABEL.get(done['status'], done['status'])}. Il primo etichettatore "
                    f"(Claude, prima di ogni lettura di Melampo) aveva scritto: "
                    f"{STATE_LABEL.get(ours['ours'], ours['ours'])}; il riferimento: "
                    f"{REFERENCE_TYPE.get(kind, kind)}.")
        self._send(page(self.name, self.rows, self.gold, people, note))

    def log_message(self, *args) -> None:  # quiet
        return


def check(name: str, rows: list[dict], gold: Path = rr.GOLD) -> list[str]:
    """The earlier answers on the reference's type that contradict the same person's meaning, in words."""
    types = {p["item"]: reference(rows, p["item"])["type"] for p in rr.proposals(name, gold)}
    return [f'{c["item"]} {c["reviewer"]}: sul tipo "{c["on_the_type"]}", significato "{c["meaning"]}" '
            f'(riferimento: {REFERENCE_TYPE.get(types[c["item"]], types[c["item"]])})'
            for c in rr.inconsistent(name, types, gold)]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("reference", type=Path, help="the reference's file on this computer (RaTE-NER test_span.json)")
    ap.add_argument("--set", default="rate_radiopaedia", help="the labels in data/gold/<set>")
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--check", action="store_true", help="compare the earlier answers with the meanings, and stop")
    args = ap.parse_args(argv)
    rows = read(args.reference)
    if args.check:
        found = check(args.set, rows)
        print("\n".join(found) or "nessuna risposta incoerente")
        return 1 if found else 0
    Handler.name, Handler.rows = args.set, rows
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"significato delle frasi: http://localhost:{args.port}  (Ctrl+C per chiudere)")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
