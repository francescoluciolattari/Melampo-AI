# Compliance and risk

*English · [Italiano](../it/COMPLIANCE_RISK.md) · as of 25 November 2026*

Melampo is research software today, but it is built as if it will become a medical device: MDR class IIa,
IEC 62304 class C, a high-risk AI system under the AI Act. Twenty of the twenty-one recorded hazards have a
control verified by tests; one is open.

## 1. Classification

| Framework | Class | Why |
|---|---|---|
| MDR (EU 2017/745), rule 11 | **IIa** at least | software that gives information used to take diagnostic decisions; IIb if a wrong output could cause a serious deterioration of health |
| IEC 62304 | **C**, provisional | a wrong or missed finding can contribute to serious injury. Class B would need the physician's review to be a risk control external to the software, documented and verified; until the review mask (built on 27 November 2026) is validated, the project takes the stricter class |
| AI Act (EU 2024/1689) | **high-risk**, through Annex I (medical devices of class IIa and above) | the obligations for AI in medical devices apply from 2 August 2028 after Regulation (EU) 2026/1744, according to a secondary source: to verify on EUR-Lex |
| GDPR, art. 9 | health data | pseudonymisation at source, local processing, encrypted stores (ARCHITECTURE §5) |

What class C asks beyond B, and how the project meets it: detailed design of each software unit (module
docstrings and ARCHITECTURE), unit verification (pytest, ~200 files), and acceptance criteria for each unit
written before the measure (VALIDATION §1).

## 2. Hazards, controls, evidence

The register is [`docs/registers/risks.yml`](../registers/risks.yml); `scripts/docs_check.py check` fails when a
control names a test that does not exist. Severity and probability are first estimates (1–5), to be reviewed
with a physician.

| Id | Hazard | Control | Status |
|---|---|---|---|
| R01 | finding attached to the wrong structure | the interpreters of the one procedure must agree for a certain finding, its site included; otherwise a doubt kept in the path with every reading; a person only on a discordance of the document; the atlas gives only the organ of a named part | partial: output review of 15 December 2026, development consolidation (188 cards, 3 wrong, none a reading error of Melampo); the second independent person is to come |
| R02 | right finding removed | no interpreter alone sets a finding aside; "no problem" only when every interpreter says it | partial: output review of 15 December 2026, development consolidation |
| R03 | model states what the sentence does not say | the reader's checks empty what the text does not write (a value, a side); a number not written is never compared | controlled |
| R04 | absent or negated finding read as present | each card says present or absent, read by both; read differently, a doubt; absent and not assessed kept apart | controlled |
| R05 | past fact read as current | each card says its time and whose it is, read by both; read differently, a doubt | controlled |
| R06 | patient's report sent outside the hospital | router refuses external models; the one procedure of reading reads a patient's text only with interpreters on this machine; probes need public corpora; a case reaches an external endpoint only declared as a case of a public corpus (`read_text(public=True)`) | controlled |
| R07 | text not pseudonymised enters review or training | review records refuse it | controlled |
| R08 | learning from unconfirmed labels | clinical basis required; second person confirms reviews | controlled |
| R09 | another patient's records merged | exact identifiers; unrelated records never swept in | controlled |
| R10 | hypothesis promoted without confirmation | minimum confirmations; promotion asks a person | controlled |
| R11 | memory retriever reports evidence from an empty memory | an empty memory gives no evidence and says so; the made-up fallback items removed (15 December 2026) | controlled |
| R12 | exam and sentence name different sides | a side only as written for the finding; the same finding stated present and absent on one side is a discordance for a person | partial: the side of the exam against the sentence is no longer checked (reader before removed, 15 December 2026) |
| R13 | figures measured on tuned data | frozen splits, fresh samples, criteria of the output review fixed before the run | controlled |
| R14 | model does not answer | a lost answer is no reading: nothing agreed, nothing coded, the text says it was not read | controlled |
| R15 | a normal or physiological state read as a finding | every card asked whether it is or may be a problem for the patient; "no" only when every interpreter says it | partial: output review of 15 December 2026, development consolidation |
| R16 | a measure judged against a remembered value | only a row of the library, chosen by every interpreter, recomputed by the reader | partial: 21 of 29 rows verified; measured with stand-in interpreters only |
| R17 | the referral's question read as a current finding | each card says the part of the document; the headings check it; the requester's suspicion is the question, never a current finding | partial: output review of 15 December 2026, development consolidation |
| R18 | the one procedure reads the patient's documents before it is measured | a card not agreed is a finding stated with uncertainty; readings paired only in one sentence and by every interpreter; the Kintsch reader's knowledge given and its checks applied (12 December 2026) | partial: first run on 60 Radiopaedia reports, development: no finding invented, 3 shared errors, duplicates in 20 reports; corrections declared; the review of two people on reports never seen is to run |
| R19 | a code given before the readings are compared | no code on the card; only the agreed reading is coded, by the choice of every interpreter | controlled |
| R20 | a patient's sentence enters the shared knowledge | only publications write the thesaurus; a patient's text only on this machine | controlled |
| R21 | a weight of a profile from a misread number | one value per measure; weighs only when both interpreters read it; the judges verify numbers and direction | controlled |
| R22 | a document of another patient, or no medical document, in the case | the identifiers each document writes compared with the patient's, on this machine; another patient's document kept out and its question to a person; a document of no recognised kind to a person | partial: a document without identifiers cannot be checked (it is used unless a person says no in the review mask); the mask is not validated |
| R23 | a result decided, withheld or promoted on a measure never validated | the coherence between areas and its metrics removed (28 November 2026); the escalation rests on the case's discordances, each with its sentence, which escalate and never withhold a result; the intuition's rapid part is rank_differential's ranking; the nexus chain promotes nothing; the hand-weighted risk and uncertainty and their gates (0.35, 0.65, 0.75) removed: explicit rules (discordances, a document not read, a severity declared high escalate; no evidence, no provenance are flags on the result) | partial: the nexus chain keeps its own unmeasured numbers, closed |
| R24 | a lateral proposal of the intuition engine taken for a diagnosis, or a second diagnosis where there is one | a proposal enters only as a hypothesis to exclude, with what proposed it; better than no disease of the catalogue and not dominated; a pair better than each disease alone and than the best single, after the prior of a second diagnosis; deterministic waves | partial: not measured; December 2026, published multilocus benchmarks with single-diagnosis controls |
| R25 | a similar confirmed case that steers the diagnosis wrongly, or identifies its patient | only confirmations independent of Melampo enter the archive of the confirmed cases, written by one person and confirmed by a second; one case in five measures and is never retrieved; the diagnoses of the similar cases go through the same energy and guard, weighed nothing for their similarity; of a lesion only the attributes whose agreement with experts is measured count in the similarity (`data/imaging/attribute_measures.json`; today none); the cases are pseudonymised in FalkorDB (HMAC key with the controller's secret, words de-identified, dates moved, identifying image data left out; TLS for a server over the network); what leaves the controller goes only through the anonymisation procedure (classes of at least 12, EMA threshold 0.09; the three criteria of the EDPB draft guidelines) | partial: not measured; December 2026 on the part that measures; for the controller the cases stay personal data; anonymity for a recipient is assessed and documented for each one |
| R26 | the two interpreters make the same error and the agreement passes it | the reader's checks that cannot be wrong (a value and a side not written emptied with a doubt); knowledge that holds whatever the text says, examples different for each interpreter, never a reading of the text; the errors found named in the directive | partial: the checks caught 1 of the 3 shared errors of the first run; the rest to measure on the next run |
| R27 | the same finding enters the case twice | parts paired one by one; the same words read once by each are one finding; a descriptor more or less is the same finding | partial: duplicates in 20 of 60 reports before the control; to measure on the next run |
| R28 | a person confirms an output without reading it (automation bias) | two people in turn, the second blind; a card of another report put in, one report in three, voids the answers of whoever calls it right; the labels written before the reading send contradictions and missed findings to a third person | partial: the review of two people is to run |
| R29 | a problem judged no problem leaves the diagnosis (since 14 December 2026 only problems are findings to explain) | "no" only when every interpreter says it, otherwise "possible", a doubt in the path; the reason in the card; the output review counts a problem called harmless as wrong for the patient and a missing problem as a failure | partial: the review of two people is to run |
| R30 | the diagnosis rests on knowledge medicine no longer holds: a retracted study, a replaced guideline, a refuted finding | the memory of the evidence asks PubMed and Crossref about every source, closes what was retracted, computes again what depended on it, marks to verify what is in doubt, gives the diagnosis only what is held today; a person's change needs a second person | partial: right on invented cases (22 of 22); known changes on real texts to be tried |
| R31 | the two interpreters, reading again what they had read differently, agree on the wrong reading, and a doubt becomes a statement | one look only, on the whole document; each told which fields differ, never what either had answered; a field closes only when both agree and one of the first readings had said so; what both had read alike is never touched; both first readings kept; a contradiction, or two explanations, go to a person | partial: in use, not measured; criteria fixed in VALIDATION (30 December 2026) |
| R32 | the two interpreters make the same error, agree on it, and nothing puts it in doubt | what was understood, set out by the program as a form that copies the card, set by each against the whole document after it has explained the sentence in its own words, the meanings of the abbreviations from a published inventory; a difference is read again or is a doubt, and corrects nothing; the comparison of the readings and the codes asked on the whole document, a code given by a name alone included | partial: both built, off until measured; criteria fixed in VALIDATION (31 December 2026) |

## 3. Software of unknown provenance and external models

- **Python packages:** [`docs/registers/soup.md`](../registers/soup.md), generated from `uv.lock` (41 direct
  dependencies, 207 packages in the lock). The CI fails when it is not current.
- **Models, ontologies, corpora:** [`melampo-assets.yaml`](../../melampo-assets.yaml), with licence, pinned
  revision and status (`blocked_licence` where use is not allowed).
- **Licences that constrain use:** PARROT and VoxTell weights are CC BY-NC-SA 4.0 (non-commercial, share-alike);
  VL-JEPA is not used (decision `imaging-vector-model`, 28 November 2026: explicit vectors); NVIDIA models are bench-only until a licence review; the
  Gemma terms for this medical use are to verify; Muse Spark Open asks for the notice "Built with Muse Spark Open"
  and its terms reach the models derived from it (LoRA adapters included), and its user must not be a minor
  (ARCHITECTURE, "Local readers"). A commercial version would need each of these replaced.
- **Melampo's own licence:** GNU AGPLv3 with attribution terms under section 7(b) (see `LICENSE` and the root
  README). A decision record of 2 October 2026 recorded CC BY-NC 4.0 and the legal points of that change; which
  licence holds is for the legal review (open item).

## 4. Where each requirement is met

| Requirement | Document |
|---|---|
| Intended use, users, contraindications (MDR Annex II §1) | [README](README.md) |
| Design, architecture, data flow, human oversight (MDR Annex II §3; AI Act Annex IV §2–3) | [ARCHITECTURE](ARCHITECTURE.md) |
| Training, validation and test data; metrics; verification (MDR Annex II §6; AI Act Annex IV §2) | [VALIDATION](VALIDATION.md) |
| Risk management (ISO 14971); SOUP (IEC 62304 §5.3, §7.1) | this file, the registers |
| Change control, problem resolution, configuration (IEC 62304 §6, §8, §9; AI Act Annex IV §7) | [CONTRIBUTING](CONTRIBUTING.md) |
| Vulnerability reporting (MDR Annex I §17.2, §17.4) | [SECURITY](../SECURITY.md) |
| Post-market surveillance; clinical evaluation | not started: belongs to the certification phase |

## 5. Plan of predetermined changes

Declared on 27 November 2026 (the owner's decision), so that a model trained again is a change foreseen and assessed
with the device, not a new device (AI Act Art. 43(4); MDCG 2025-6, section on substantial modification; the
proposal COM(2025) 1023 would give such plans a basis in the MDR). Nothing has been trained yet.

**What may change.** (a) The reading skill of each interpreter of the one procedure, through an adapter (LoRA) of
that model; (b) the weights and the calibration of the ranking of the diagnoses. The knowledge (synonyms,
equivalences, the concepts the interpreters agreed on) is not trained: it stays in the thesaurus, for every model.

**From which data.** (a) The reading confirmations (`review_feedback.ReadingConfirmation`): the doubt of a card
answered in the review mask with a closed answer, confirmed by a second person, and adjudicated by a third when the
answer is none of the interpreters' readings; the sentence kept as written and de-identified (`data/deidentify.py`:
names, codes, contacts, addresses, places, dates moved by one fixed number of days per case, ages above 89), and
admitted to training only when both interpreters read the de-identified sentence to the confirmed card. (b) The
confirmed diagnoses admitted by `governance/confirmation_registry.py`: a confirmation from a source other than the
system (histology, outcome, independent review); a diagnosis missed because a term was misread goes to (a), a weight
that was wrong to (b).

**How.** One archive, one procedure, one adapter per model: the same rows (the question on one finding in its
de-identified sentence, as the comparison of the two interpreters asks it, the confirmed card as answer) train every
model with the same recipe (`data/reading/training.yml`), on a computer of the hospital
(`scripts/reader_training.py`, 29 December 2026); the adapter never leaves it. Methods that move an adapter from one model to another (Trans-LoRA,
Cross-LoRA, CAST, PorTAL) may only start a training: today they are shown between similar architectures, not
between a hybrid Mamba MoE and a dense transformer, nor on clinical tasks, and they keep 85-95% of an adapter
trained on the model at best. **To check again by March 2027: PorTAL (portable task adaptation, July 2026) and
CAST (activation manifold projection), the closest to one training for every model.** The diagnoses are updated by
recalibration first; refitting only when recalibration does not reach the same performance.

**Validation before use.** One case in five (fixed by its key) only measures and never trains. An adapter or a
recalibration is accepted only when, on that part, the errors stay under 2% with no new error against the version
in use, the doubts are counted, and (for an adapter) the model does not return the sentences it was trained on
(memorisation test). Each accepted version is recorded with the fingerprints of its data, its base model and its
recipe; a version that fails is not used, and the version in use stays.

## 6. Open items

1. Fix R11 (the memory retriever abstains explicitly).
2. Measure the one procedure of reading on the benches of the reports (R18), with criteria fixed before the run.
3. The radiologists' gold set: labels, review of the one-labeller labels.
4. Validate the review mask (built on 27 November 2026), which turns the physician's review into a verified external risk control.
5. Legal review of Melampo's licence and of the attribution terms.
6. Verify the AI Act dates on EUR-Lex; decide when a quality management system (ISO 13485) starts.
7. By March 2027: check again the methods that move an adapter between models (PorTAL, CAST), section 5.
8. Done 16 December 2026: after the evaluation on Phenopacket Store (VALIDATION), the October diagnostic path
   (`DifferentialEngine`, support/contradiction, `discriminating_tests`, its differential in the critique) was
   removed with every reference and file; the nexus chain stays, closed.
9. December 2026: measure the lateral part of the intuition engine on the published multilocus benchmarks ("Finding
   One, Missing Another", NeurIPS 2026) and on single-diagnosis controls, criteria fixed before the run (R24).
10. When the EDPB adopts its guidelines on anonymisation (draft 02/2026, consultation closed 30 October 2026):
    check the anonymisation procedure of the confirmed cases again (R25), and the wording: the draft asks not to
    call "de-identified" what is still identifiable, as the sentences of the reading confirmations are for the
    controller (pseudonymised).
11. The review of two people of the one procedure's whole output (R18, R26-R28): on reports never seen by a
    correction, with the criteria of 9 December 2026; the output mask is built and not validated.
12. Verify the licences of RaTE-NER (CC BY-NC 4.0) and of Radiopaedia's cases (CC BY-NC-SA 3.0) for their use on
    OpenRouter as a public corpus, and of UBERON (CC BY 3.0); decide whether to pin the UBERON release the
    workflows download (today the latest), so that a run can be repeated.
