"""One procedure of reading for every text (25 November 2026): read, compare, code afterwards.

``read_text`` is called with the same functions and the same interpreters for a patient's document and for a
publication. The context changes only what the text states about a finding (``card.STATEMENT``) and where the
models are: a patient's text goes only to the interpreters on this machine (``report_router.local_chat``, marked
``local_only``); a publication, and a case of a public corpus (``public``), may go to OpenRouter.

1. every interpreter reads the text with the one directive (``prompt.reading_prompt``); what comes in another form
   is not read and is counted (``format``);
2. their cards are compared on the sentence and on the description (``agreement.agree``), never on a code;
3. in a case, what is in contrast is read again by both, on the whole document (``second_look.look_again``, 30
   December 2026): a publication's is not -- its statements are checked afterwards by the two judges;
4. the agreed cards are coded afterwards (``normalize.normalize``): HPO, the thesaurus, or none.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from . import card as c
from .agreement import agree
from .normalize import HpoIndex, normalize_all
from .prompt import reading_prompt
from .second_look import look_again
from .thesaurus import Thesaurus


def objects(answer: str) -> list[dict] | None:
    """The JSON list of an answer, or None when there is none."""
    text = re.sub(r"<think>.*?</think>", "", answer or "", flags=re.DOTALL)
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if not m:
        return None
    try:
        got = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return [x for x in got if isinstance(x, dict)] if isinstance(got, list) else None


def read_text(sections: list[tuple[str, str]], context: str, chats: dict[str, Callable[[str], str]], *,
              subject: str = "", hpo: HpoIndex | None = None, thesaurus: Thesaurus | None = None,
              evidence: dict | None = None, answers: dict[str, str] | None = None,
              public: bool = False, knowledge: Any = None, exam: str = "",
              one_form: bool | None = None, second_look: bool | None = None) -> dict[str, Any]:
    """The reading of one text. ``chats``: interpreter name -> chat (prompt -> answer); for a patient's text every
    chat must be ``local_only``. ``public``: the text is a case of a public corpus, published de-identified for
    research (CT-RATE, Radiopaedia; 9 December 2026), read as a case and allowed to OpenRouter -- never a patient
    of this practice. ``answers``: the interpreters' answers to the reading already given (a cache: the
    same text is not asked again). ``knowledge``: a ``reading.knowledge.Knowledge`` -- what each interpreter is
    given besides the text, knowledge that holds whatever the text says: the manual and the atlas (12 December
    2026; no examples since 14 December). After the agreement, for every text, the reader's checks (``reading.checks``) empty, with a doubt, what it
    knows for certain is not in the text. ``one_form``: what is denied written in one form (None: as
    ``prompt.ONE_FORM``). ``second_look``: what the two read differently is read again (None: in a case). Returns the agreed cards, each with its concept, and what was asked."""
    if context not in c.CONTEXTS:
        raise ValueError(f"context {context!r}")
    if context == "case" and not public:
        far = [name for name, chat in chats.items() if not getattr(chat, "local_only", False)]
        if far:
            raise ValueError(f"a patient's text is read only on this machine: {', '.join(far)} is not local")
    hpo = hpo or HpoIndex()
    thesaurus = thesaurus if thesaurus is not None else Thesaurus()
    full = "\n".join(x for _, x in sections)
    given = knowledge.block(full, list(chats)) if knowledge is not None else {}
    prompts = {name: reading_prompt(context, sections, subject, given.get(name, ""), exam, one_form)
               for name in chats}
    readings: dict[str, list[dict]] = {}
    out: dict[str, Any] = {"context": context, "format": {}, "not_read": {}, "asked": [], "cards": []}
    if knowledge is not None:
        out["knowledge"] = knowledge.version()
    for name, chat in chats.items():
        answer = (answers or {}).get(name)
        if answer is None:
            answer = chat(prompts[name])
        out.setdefault("answers", {})[name] = answer
        got = objects(answer)
        if got is None:
            out["not_read"][name] = "no_json_list"
            continue
        fmt = out["format"].setdefault(name, {"objects": len(got)})
        cards = []
        for raw in got:
            for problem in c.problems(raw, context):
                fmt[problem] = fmt.get(problem, 0) + 1
            card = c.read(raw, context)
            if not card["quote"] or _plain(card["quote"]) not in _plain(full):
                fmt["quote_not_in_text"] = fmt.get("quote_not_in_text", 0) + 1
                continue
            cards.append(card)
        readings[name] = cards
    if len(readings) < len(chats):
        out["status"] = "not_every_interpreter_answered"

    def ask(name: str, question: str) -> str:
        return chats[name](question)

    agreed, asked = agree(readings, context, ask, expected=list(chats), one_form=one_form)
    out["asked"] += asked
    if (context == "case" if second_look is None else second_look) and len(readings) == len(chats):
        looked = look_again(agreed, context, sections, chats, given, one_form)
        out["second_look"] = looked
        if looked["findings"]:
            out["asked"] += [{"reader": name, "items": looked["findings"], "second_look": True} for name in chats]
    from .checks import check, discordances

    out["checked"] = check(agreed, full)
    out["discordances"] = discordances(agreed, full)
    readers = list(chats)
    coded = [card for card in agreed if "one_interpreter" not in card["doubts"] and card.get("specific", True)]
    concepts = normalize_all(coded, context, hpo, thesaurus, ask, readers, evidence, out["asked"],
                             manual=getattr(knowledge, "manual", ""))
    by_id = {id(card): concept for card, concept in zip(coded, concepts)}
    for card in agreed:
        card["concept"] = by_id.get(id(card)) or {"concept": "", "code": "", "how": "not_coded:" + (
            "one_interpreter" if "one_interpreter" in card["doubts"] else "not_specific")}
        out["cards"].append(card)
    out.setdefault("status", "read")
    return out


def _plain(text: str) -> str:
    return re.sub(r"[^\w]+", "", str(text).lower())


__all__ = ["objects", "read_text"]
