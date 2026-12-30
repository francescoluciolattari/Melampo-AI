"""The memory of the evidence, from the command line and in the workflows (30 December 2026): no model, no cost.

    python3 scripts/evidence_memory.py trial                                   invented cases, each with what must come out
    python3 scripts/evidence_memory.py learn  --db memory.db --knowledge current [--curated curated.json --curated-version 2026-12]
    python3 scripts/evidence_memory.py check  --db memory.db                   retractions, corrections, new editions
    python3 scripts/evidence_memory.py verify --db memory.db                   every conclusion follows from its evidence
    python3 scripts/evidence_memory.py show   --db memory.db --disease "acute appendicitis" [--day 2026-12-01]
    python3 scripts/evidence_memory.py standing --db memory.db --knowledge current   leaves in measures.jsonl what stands
    python3 scripts/evidence_memory.py waiting --db memory.db --knowledge current    what was published since, and its cost
    python3 scripts/evidence_memory.py dump   --db memory.db --copy memory.jsonl.gz  the neutral copy, of no database
    python3 scripts/evidence_memory.py restore --db new.db --copy memory.jsonl.gz    from it (no --db: into the server)
    python3 scripts/evidence_memory.py close  --db memory.db --evidence ID --why "..." --by NAME --confirmed-by NAME
    python3 scripts/evidence_memory.py replaced --db memory.db --old PMID --new PMID --why "..." --by NAME --confirmed-by NAME

``memory.evidence_memory`` says how it works. ``--private``: the memory of the private library (books), never published.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from melampo.memory import evidence_memory as em  # noqa: E402
from melampo.memory import source_status as ss  # noqa: E402

TEXT_USD = 0.14         # a text read by the two interpreters and judged (sources_check.TEXT_USD)


# -- the trial: invented cases -------------------------------------------------------------------------------------------

DISEASE = "invented disease"


def said(source: str, finding: str, count: int = 0, total: int = 0, *, year: str = "2020", study: str = "",
         effect: str = "", category: str = "manifestation", **more) -> list[dict]:
    """What two interpreters read alike in one invented publication."""
    row = {"manifestation": finding, "key": finding, "category": category, "disease": DISEASE, "setting": "hospital",
           "comparator": "", "design": "prospective_cohort", "pooled": False, "patients": None,
           "quote": f"{finding}: {count} of {total} patients, {effect} ({source}).",
           "source": {"id": source, "title": f"Study {source}", "year": year, "licence": "cc by",
                      **({"study": study} if study else {}), **more}}
    if total:
        row["with_disease"] = {"count": count, "total": total}
    if effect:
        row["direction"] = {"when": "present", "effect": effect, "words": ""}
    return [{**row, "reader": r} for r in ("one", "two")]


def trial(new: Callable[[str], em.EvidenceMemory]) -> list[tuple[str, bool, str]]:
    """Each invented case: its name, whether what came out is what must, and what came out. ``new(day)`` opens a
    memory with that day as today; the same memory every time."""
    out: list[tuple[str, bool, str]] = []

    def held(m: em.EvidenceMemory, finding: str, day: str = "") -> dict:
        return next((c for c in m.conclusions(DISEASE, day=day) if c["about"] == finding), {})

    def case(name: str, right: bool, got: object) -> None:
        out.append((name, bool(right), str(got)))

    def refused(what: Callable[[], object]) -> str:
        try:
            what()
        except em.Refused as error:
            return str(error)
        return ""

    m = new("2026-01-01")
    m.learn(said("A", "fever", 40, 100))
    one = held(m, "fever")
    case("one study: held, reported by one", one["state"] == "in_force" and one["record"]["evidence"] == "reported"
         and one["record"]["frequency"] == 0.4, one["record"]["frequency"])
    case("the same text again adds nothing", m.learn(said("A", "fever", 40, 100))["evidence"] == 0, "0 new")

    m = new("2026-02-01")
    m.learn(said("B", "fever", 46, 100, year="2022"))
    two = held(m, "fever")
    case("confirmation: a second study makes it established, on 200 patients", two["state"] == "in_force"
         and two["record"]["evidence"] == "established" and two["record"]["frequency_patients"] == 200
         and 0.4 < two["record"]["frequency"] < 0.46, two["record"]["frequency"])

    m = new("2026-02-15")
    m.learn(said("A2", "fever", 41, 102, year="2023", study="A"))
    m.same_study(["A", "A2"], "TRIAL-1", "the same patients, told twice", by="Anna", confirmed_by="Bruno")
    same = held(m, "fever")
    case("two publications of one study count once", same["record"]["studies"] == 2
         and same["record"]["frequency_patients"] == 202, f"{same['record']['studies']} studies, "
         f"{same['record']['frequency_patients']} patients")

    m = new("2026-03-01")
    m.learn(said("C", "fever", 90, 100, year="2026"))
    three = held(m, "fever")
    case("contradiction: the weight moves, the doubt is said", three["state"] == "to_verify"
         and three["record"]["frequency"] > same["record"]["frequency"] and three["record"]["doubts"],
         (three["record"]["frequency"], three["record"]["doubts"]))
    case("the most recent study does not win by itself", three["record"]["frequency"] < 0.8, three["record"]["frequency"])

    m = new("2026-04-01")
    m.source_changed("C", "retracted", "fabricated data")
    after = held(m, "fever")
    case("retraction: what depended on it is computed again", after["state"] == "in_force"
         and after["record"] == same["record"], after["record"]["frequency"])
    case("the memory as it was the day before is still readable", held(m, "fever", "2026-03-31")["record"]
         == three["record"], held(m, "fever", "2026-03-31")["record"]["frequency"])
    case("what a retracted source says is never held", m.learn(said("C", "cough", 80, 100, year="2026"))["evidence"] == 2
         and not held(m, "cough"), held(m, "cough") or "not held")

    m = new("2026-04-10")
    m.learn(said("D", "rash", 30, 60))
    m = new("2026-04-20")
    m.source_changed("D", "retracted", "duplicate publication")
    case("the only source retracted: withdrawn, not given to the diagnosis nor to a model", not held(m, "rash")
         and "rash" not in m.dossier(DISEASE) and all(x.words != "rash" for d in m.profiles() for x in d.manifestations),
         [h["state"] for h in m.history(em.claim_id(DISEASE, "manifestation", "rash"))])
    m = new("2026-04-25")
    m.source_changed("D", "valid", "the retraction was an error of the publisher")
    case("a retraction withdrawn: it stands again", held(m, "rash").get("state") == "in_force", held(m, "rash").get("state"))

    m = new("2026-05-01")
    m.learn(said("G2018", "stiffness", effect="more_likely", year="2018") + said("G2018", "pallor", effect="more_likely",
                                                                                    year="2018"))
    m = new("2026-06-01")
    m.replaced("G2018", "G2026", "new edition of the guideline")
    waiting = held(m, "stiffness")
    case("a new edition not read yet: the old one stands, to verify", waiting["state"] == "to_verify",
         waiting["record"].get("doubts"))
    m = new("2026-06-10")
    m.learn(said("G2026", "stiffness", effect="less_likely", year="2026"))
    changed = held(m, "stiffness")
    case("the guideline changed its mind: only the new edition is held", changed["state"] == "in_force"
         and changed["record"]["direction"]["present"]["effect"] == "less_likely"
         and [c["id"] for c in changed["record"]["citations"]] == ["G2026"], changed["record"]["direction"])
    case("what the new edition does not speak of is not denied by its silence", held(m, "pallor")["state"] == "to_verify",
         held(m, "pallor")["record"]["doubts"])
    case("a model is never given the old beside the new", "G2018" not in "".join(
        x for x in m.dossier(DISEASE).splitlines() if "stiffness" in x), "only G2026")

    m = new("2026-07-01")
    m.learn(said("E", "itch", 20, 50))
    e = m.evidence(em.claim_id(DISEASE, "manifestation", "itch"))[0]["id"]
    alone = refused(lambda: m.correct(e, "of another disease", by="Anna", confirmed_by=""))
    twice = refused(lambda: m.correct(e, "of another disease", by="Anna", confirmed_by="anna"))
    case("a person's correction does not count without a second person", bool(alone and twice)
         and held(m, "itch")["record"]["frequency"] == 0.4, alone)
    m = new("2026-07-02")
    for x in m.evidence(em.claim_id(DISEASE, "manifestation", "itch")):
        m.correct(x["id"], "of another disease", by="Anna", confirmed_by="Bruno")
    case("confirmed by a second person, it counts, with its reason", not held(m, "itch") and any(
        r["confirmed_by"] == "Bruno" and r["why"] == "of another disease" for r in m.revisions()), "withdrawn")

    m.learn(said("F", "death within a year", 5, 100, category="outcome"))
    case("prognosis, outside the project, does not enter the diagnosis", len(m.conclusions(DISEASE, kind="prognosis")) == 1
         and all(x.words != "death within a year" for d in m.profiles() for x in d.manifestations), "kept apart")
    case("an open memory refuses what may not be published", m.learn(said(
        "BOOK", "tremor", 10, 20, use="research only", file="book.pdf"))["refused"] == 2 and not held(m, "tremor"), "refused")
    m.keep_reading("a page", "one", "directive 1", "[...]")
    case("a text read once is not read again", m.reading("a page", "one", "directive 1") == "[...]"
         and m.reading("a page", "one", "directive 2") is None, "kept")
    before = (m.dossier(DISEASE), m.counts())
    m = new("2026-07-03")
    case("saved, closed, opened again: the same memory", (m.dossier(DISEASE), m.counts()) == before, m.counts()["evidence"])
    case("every conclusion follows from its evidence", m.verify() == [], "0 differences")
    m.close()
    return out


def run_trial() -> int:
    with tempfile.TemporaryDirectory() as folder:
        opened: list[em.EvidenceMemory] = []

        def new(day: str) -> em.EvidenceMemory:
            if opened:
                opened.pop().close()
            opened.append(em.EvidenceMemory.open(Path(folder) / "trial.db", today=day))
            return opened[-1]

        rows = trial(new)
    right = sum(ok for _, ok, _ in rows)
    print(f"# The memory on invented cases: {right} of {len(rows)} right\n\n| Case | | What came out |\n|---|---|---|")
    for name, ok, got in rows:
        print(f"| {name} | {'right' if ok else '**WRONG**'} | {got.replace('|', '/')[:160]} |")
    return 0 if right == len(rows) else 1


# -- the commands ------------------------------------------------------------------------------------------------------------

def _lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()] if path.exists() else []


def learn(memory: em.EvidenceMemory, knowledge: Path | None, curated: Path | None, version: str) -> dict:
    out = {}
    if knowledge and (knowledge / "measures.jsonl").exists():
        profiles = json.loads((knowledge / "profiles.json").read_text("utf-8"))["profiles"]
        out["read"] = memory.learn(_lines(knowledge / "measures.jsonl"),
                                   diseases={p["words"]: p["disease_id"] for p in profiles})
    if curated:
        out["curated"] = memory.learn_curated(json.loads(curated.read_text("utf-8"))["profiles"], version=version)
    return out


def standing(memory: em.EvidenceMemory, knowledge: Path) -> dict:
    """Leaves in ``measures.jsonl`` only what no retraction, new edition or person has closed, so that the next review
    computes its weights on what stands. What was closed stays in the memory, with its reason."""
    path = knowledge / "measures.jsonl"
    rows = _lines(path)
    ids = {p["words"]: p["disease_id"] for p in json.loads((knowledge / "profiles.json").read_text("utf-8"))["profiles"]}
    kept, closed = [], {}
    for m in rows:
        kind = "prognosis" if m.get("category") == "outcome" else m.get("category") or "manifestation"
        claim = em.claim_id(ids.get(m["disease"]) or m["disease"], kind, str(m.get("key") or em.dp.norm(m["manifestation"])))
        if claim not in closed:
            closed[claim] = {(e["source"], e["quote"]) for e in memory.evidence(claim) if not e["stands"]}
        if (memory.find_source(em.source_id(m["source"])), m["quote"]) not in closed[claim]:
            kept.append(m)
    path.write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in kept), "utf-8")
    return {"measures": len(rows), "standing": len(kept)}


def waiting(knowledge: Path, get: Callable[[str, str], str]) -> list[dict]:
    """What was published on each reviewed disease since its last review, and what reading it would cost at most: asked
    of Europe PMC, nothing is read."""
    import importlib.util
    import urllib.parse

    spec = importlib.util.spec_from_file_location("disease_review", HERE / "disease_review.py")
    dr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dr)
    out = []
    reviews = json.loads((knowledge / "reviews.json").read_text("utf-8")) if (knowledge / "reviews.json").exists() else {}
    for name, r in sorted(reviews.items()):
        hits = 0
        for layer, _ in dr.LAYERS:
            q = {"query": dr.layer_query([name], layer, r.get("date", "")), "format": "json", "resultType": "idlist",
                 "pageSize": 1}
            text = get("https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(q),
                       "application/json")
            try:
                hits += int(json.loads(text).get("hitCount") or 0)
            except (json.JSONDecodeError, AttributeError):
                hits = -1
                break
        out.append({"disease": name, "since": r.get("date", ""), "published": hits if hits >= 0 else "no answer",
                    "usd_at_most": round(hits * TEXT_USD, 2) if hits >= 0 else None})
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=("trial", "learn", "check", "verify", "show", "standing", "waiting", "close",
                                         "replaced", "same-study", "dump", "restore"))
    ap.add_argument("--db", default="")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--knowledge", type=Path)
    ap.add_argument("--curated", type=Path)
    ap.add_argument("--copy", type=Path, help="the neutral copy (memory.jsonl.gz)")
    ap.add_argument("--curated-version", default=datetime.date.today().isoformat())
    for name in ("disease", "day", "evidence", "why", "by", "confirmed-by", "old", "new", "sources", "study"):
        ap.add_argument(f"--{name}", default="")
    args = ap.parse_args(argv)
    if args.command == "trial":
        return run_trial()
    from melampo.memory.literature_connectors import fetch

    if args.command == "waiting":
        rows = waiting(args.knowledge, fetch)
        print("| Disease | Since | Published | To read them all, USD at most |\n|---|---|---|---|")
        for r in rows:
            print(f"| {r['disease']} | {r['since']} | {r['published']} | {r['usd_at_most']} |")
        return 0
    if args.command == "restore":
        memory = em.EvidenceMemory.restore(args.copy, args.db)
        print(json.dumps(memory.counts()))
        memory.close()
        return 0
    memory = em.EvidenceMemory.open(args.db, scope="private" if args.private else "")
    try:
        if args.command == "learn":
            renewed = memory.renew()
            print(json.dumps({"computed_again": renewed, **learn(memory, args.knowledge, args.curated, args.curated_version), **memory.counts()}))
        elif args.command == "check":
            found = ss.check(memory.sources(), fetch)
            done = ss.apply(memory, found)
            print(json.dumps({"control": found.control, "asked": found.asked, "no_identifier": found.no_identifier,
                              "not_answered": len(found.not_answered), "changed": done}))
            for r in memory.revisions(200):
                if r["by"] == em.REGISTERS and r["day"] == memory.today:
                    print(f"- {r['kind']}: {r['what'].get('source')} ({r['why']})")
            if found.control not in ("seen", "not asked"):
                print("the registers did not show an article known to be retracted: this check proves nothing")
                return 1
        elif args.command == "verify":
            wrong = memory.verify()
            print(json.dumps({"conclusions_that_do_not_follow": len(wrong), "which": wrong[:20]}))
            return 1 if wrong else 0
        elif args.command == "show":
            print(memory.dossier(args.disease, day=args.day) or "nothing is held on it")
        elif args.command == "dump":
            print(memory.dump(args.copy), "lines")
        elif args.command == "standing":
            print(json.dumps(standing(memory, args.knowledge)))
        elif args.command == "close":
            print(memory.correct(args.evidence, args.why, by=args.by, confirmed_by=args.confirmed_by), "conclusions changed")
        elif args.command == "same-study":
            print(memory.same_study(args.sources.split(","), args.study, args.why, by=args.by,
                                    confirmed_by=args.confirmed_by), "conclusions changed")
        else:
            print(memory.replaced(args.old, args.new, args.why, by=args.by, confirmed_by=args.confirmed_by), "conclusions changed")
    except em.Refused as error:
        print(f"refused: {error}", file=sys.stderr)
        return 1
    finally:
        memory.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
