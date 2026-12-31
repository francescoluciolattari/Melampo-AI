# Architecture and data model

*English · [Italiano](../it/ARCHITECTURE.md) · verified on the code of `main`, 13 December 2026*

Melampo turns the documents of a clinical case into a case graph and a ranked differential. Every text -- a
document of the patient or a medical publication -- is read by one procedure (`melampo.reading`, 25 November
2026): two interpreters each fill one card per finding (what is observed, where, by which method, with which
interpretation), the cards are compared on the sentence and field by field, a field read differently stays a
doubt, and codes are given only afterwards, to what both agree on. Patients' texts are read only by models on
this machine. Until 25 November 2026 the reports were read by a deterministic reader (anatomy, grammar,
ontologies) and the models together; that reader was removed on 15 December 2026, once the one procedure was
confirmed as the project's reading (VALIDATION, 2026-12-15).

## 1. Context

```mermaid
flowchart LR
  physician["Physician<br/>(case input, review)"] --> melampo
  hospital[("Hospital documents<br/>pseudonymised at source")] --> melampo
  subgraph melampo["Melampo (one installation, in the hospital)"]
    core["Ingestion, readers,<br/>graph, differential"]
    local["Local language models<br/>(Nemotron 3 Ultra, Muse Spark Open;<br/>Gemma 4 as an option)"]
    graph[("FalkorDB<br/>concept graph")]
    stores[("Encrypted stores<br/>cases, confirmations")]
  end
  ontologies[("HPO, UBERON, PATO, MONDO,<br/>LOINC, CIPI / ICD-9-CM<br/>(pinned with DVC)")] --> melampo
  melampo -->|"research probes on PUBLIC corpora only"| openrouter["OpenRouter<br/>(PARROT, IU X-ray, MedMentions)"]
  melampo --> result["Structured differential<br/>+ questions for a person"]
```

## 2. From documents to a differential

```mermaid
flowchart TD
  payload["Payload: note, attachments (PDF, DOCX, images, DICOM),<br/>confirmed diagnosis, identifiers"] --> prep["prepare_payload<br/>text extracted (Nemotron-Parse if configured)"]
  prep --> router["report_router: the model says only the KIND;<br/>deterministic cues decide with it"]
  router --> lab["laboratory tables, LOINC,<br/>out-of-range values → HPO"]
  router --> path["pathology reports<br/>(TNM, grading, margins)"]
  path -->|"the diagnosis with its items"| rr
  router --> one["one procedure of reading (melampo.reading):<br/>one card per finding, two interpreters on this machine,<br/>compared field by field; a doubt stays a doubt"]
  one --> codes["codes afterwards: the thesaurus, HPO's exact name,<br/>or the candidate both interpreters choose"]
  codes --> rr["report reading: agreed cards with their concept,<br/>doubts, questions for a person"]
  rr --> cg["graph of the case → manifestation states<br/>→ diagnostic path (case_diagnosis)"]
  know[("versioned knowledge: profiles, thesaurus<br/>(GitHub Release, FalkorDBLite)")] --> cg
  prep --> d1["case router: new case, merge, or confirmation"]
  d1 -->|confirm_and_train| conf["case confirmation:<br/>compare with the earlier proposal"]
  d1 -->|new / merge| ingest["CaseContext → FHIR bundle → areas<br/>→ discordances of the reading"]
  lab --> ingest
  rr --> ingest
  ingest --> rapid["intuition engine, rapid part:<br/>rank_differential's candidates"]
  rapid -->|proposals| cg
  cg <-->|"lateral part: salience, waves,<br/>energy, hypotheses to exclude"| lateral["intuition engine,<br/>lateral part"]
  base[("confirmed cases, pseudonymised<br/>(FalkorDB, melampo_cases)")] -->|"MAC/FAC: similar cases,<br/>what to look for"| lateral
  ingest --> nexus["nexus branch: graph candidates, mechanisms,<br/>counterfactuals (closed: promotes nothing)"]
  cg -->|"the result (28 November 2026)"| res["DiagnosticResult"]
  graphnode[("concept graph")] --> nexus
```

Solid lines run on `main` today. The one procedure has had its development consolidation on 50 reports (VALIDATION,
2026-12-15); the review of a second independent person is still to come. One part is built but never
run: training (DPO, LoRA: no GPU, no confirmed labels).

## 3. Components and their state

| Component | Module | State |
|---|---|---|
| Document extraction | `data/document_processing.py` | working; without a parser it says `no_text_extracted` |
| One procedure of reading | `reading/card.py`, `reading/prompt.py`, `reading/knowledge.py`, `reading/agreement.py`, `reading/checks.py`, `reading/reader.py` | working; **first run as development** (60 Radiopaedia reports, 10-12 December 2026), not yet measured by people: the default for the reports (`MELAMPO_REPORT_READER=one`) and the reader of the systematic review; the interpreters are given the Kintsch reader's knowledge and the reader checks the agreed cards; see "One procedure of reading" below |
| Codes after agreement | `reading/normalize.py` | working: the thesaurus, HPO's own name or exact synonym, or the candidate every interpreter chooses in the sentence among HPO's phenotypic abnormalities (a case's finding: the most specific term it is a kind of, 13 Dec 2026); off until measured (29 Dec 2026): the state of the patient decided with the term, and a finding without a code looked up under other names; off until measured (31 Dec 2026, `reader.IN_DOCUMENT`): the whole document in the question, and a code given by a name asked too; the site from the lexicon when its name is exactly one class |
| Thesaurus | `reading/thesaurus.py` | working: written only from publications, versioned in the knowledge Release and graph |
| Systematic review per disease | `scripts/disease_review.py`, workflows `disease-review`, `disease-review-update` | working, first runs: PRISMA layers, saturation as a parameter, judges that verify only, weights from measured accuracy, pooled frequency, direction |
| Versioned knowledge | `scripts/knowledge_release.py`, `memory/disease_knowledge_graph.py` | working: a GitHub pre-release only when the content changes; FalkorDBLite file and FalkorDB graph |
| Memory of the evidence | `memory/evidence_memory.py`, `memory/evidence_weight.py`, `memory/source_status.py`, `scripts/evidence_memory.py`, workflow `evidence-memory` | working on invented cases (22 of 22) and on the knowledge of today (269,822 pieces of evidence); the registers asked for real on 30 December 2026: 22,473 sources, 392 with an erratum, none retracted; no real change of medicine tried yet |
| A book read once for every disease | `scripts/library_reading.py`, `reading/prompt.py` (`EVERY_DISEASE`) | built, **not measured**: its directive was never given to the interpreters |
| Report router | `data/report_router.py` | working: the deterministic cues and the reader's local model together (on when the local server is configured; the router probe: 1.1% and 0.4% of the texts with an interpreter missed, against 20.4% with the cues alone); an external model is refused for patients' texts. The one procedure follows its choice (27 November 2026): a document only for the laboratory extractor is not read again by the interpreters, a row of a letter the extractor read enters the case once, and an attachment of no recognised kind goes to a person (put in by mistake, of another patient, not medical or not pertinent) and is not read into the case. Before it, each document's identifiers are compared with the patient's (`data/patient_check.py`, R22): another patient's document is kept out of the text, the laboratory rows, the images and both readers, with its question for a person |
| Anatomical linker | `memory/anatomy_linker.py`, `memory/chunk_lattice.py` | working; abstains when unsure. In the one procedure it gives the site of a card afterwards, with its deterministic stages and the card's side (`reading/site.py`, 29 November 2026: on the linking sets 157/189, 70/87, 62/79 and 23/37 structures, none wrong, as the linker itself; before, 69%, 64%, 67% and 4%); it also gives the sites the clinical pipeline asks for (`read_sites`) |
| Linking bench | `evaluation/linking_bench.py`, `scripts/run_linking_bench.py`, workflow `linking-bench`, `data/linking/` | working (29 November 2026), offline, no billed call: the deterministic linker and the site code of the one procedure (as written, and with the side in its own field) on the linking sets, four outcomes and the 95% upper bound of the error; 34 near misses (side, adjacent or similar name, liver segment, vertebral level), none failing. The embedding modes and the half with the October models are removed |
| What the image says against the report | `imaging/findings.py`, `imaging/density.py`, `imaging/size_tolerance.py` | working (8 December 2026, the owner's rule: Melampo does not judge the report, it finds its errors if there are any): only a manifest error goes to a person, where what the report says is physically impossible beyond the error of the measure (a size outside the limits of agreement between two radiologists; "calcified" with no calcium; "hypodense" clearly denser; "subpleural" well below the surface; a structure said to be involved lying apart by more than one voxel of each border). What the image cannot settle is a doubt (`doubts`), kept in the diagnostic path, sent to no one: the lesion not found by the segmenter, several comparable regions (of which the one in the named structure, then the one of the size written, is chosen when it is the only one), a region outside the named structure, a composition word (radiologists agree on solid or subsolid with kappa 0.62-0.67). Margins as words (spiculated, lobulated, sharp, angular) are not read on the image: radiologists disagree on them (LIDC 0.16-0.22), so the report's words stay in the graph as the report's. The composition and the density bands are read on the interior, without the two outer voxels of partial volume |
| Measures of a lesion's attributes | `imaging/attribute_measures.py`, `data/imaging/attribute_measures.json` | working (29 November 2026; rule made stricter on 8 December 2026, before any measure qualified): each attribute the imaging interpreter measures, the measures made of it with their sources, what would qualify it. It counts in the comparison of cases only with two measures that meet the rule: against experts (at least two experts, lesions the rule was not chosen on, at least 90% read as a fifth reader, within each category the readers give, no known issue in the reference, and on the lesions where every expert agrees errors below 2% at the 95% bound, about 150 such lesions without an error), and on the same lesion scanned twice (RIDER Lung CT, Lin's concordance correlation coefficient or the share read the same at least 0.90). Margins as words (spicules, lobulation, sharpness, angles) are not in the registry: they are not read on the image (`not_read_on_the_image`, with the sources). **Today none qualifies** |
| Lesion comparison bench | `evaluation/lesion_comparison_bench.py`, `scripts/run_lesion_comparison_bench.py`, `scripts/lidc_probe.py`, `data/imaging/lidc_ratings.json` | built (29 November 2026), not run: each attribute against the four LIDC-IDRI readers as a fifth reader (their ratings read as our categories, or the same attribute read on each reader's contour), with the lesions where every reader agrees counted apart (8 December 2026), retrieval by diagnosis with the comparison of cases itself (ties against the target, the chance level beside it), and on the same lesion scanned again (RIDER Lung CT) re-identification, triplets and repeatability (Bland & Altman; Lin's concordance as a measure of the registry, 8 December 2026). First run on LIDC-IDRI 'misura' on 7-8 December 2026 (73 of 80 nodules: see VALIDATION). Public data, Kaggle, no model call. Replaces the text-encoder bench (`encoder-bench`, removed: its encoders do not measure this comparison) |
| Shared pieces | `models/openrouter.py`, `utils/bounds.py`, `memory/mention_finder.py` | working (29 November 2026): one OpenRouter client for the scripts (it stops at no credit, 401/402), one copy of the bounds (Clopper-Pearson, Wilson), the language of a text and the mentions of anatomy out of the gold set. The flow imports no measure: `melampo.evaluation` holds only measures (`tests/test_flow_separation.py`) |
| Kintsch reader | `memory/ci_reader.py`, `memory/spatial_relation.py` | working; second stage reads the landmark role |
| Reference library | `memory/reference_values.py`, `data/reference/` | working: reference values with their sources; only rows whose words were found on their page (`verified`) are given to the models, a row whose words do not say what it says is `doubt`; the reader recomputes the comparison of the cited row, and the measure enters the graph of the case as a value with its row (`add_measures`), so that "spleen 15 cm" makes Splenomegaly present (20 November 2026). In the one procedure (27 November 2026, `reading/case_sides.py`): a card with a structure and a value the sentence writes is shown with the verified rows of its structure, exam and unit to every interpreter, one question per document; the row counts only when every interpreter chooses it, the comparison is made with the sentence's number, and interpreters that choose differently leave the measure without a row, with the doubt for a person |
| Pathology diagnosis to its finding | `data/pathology_findings.py` | working in both readers (the one procedure since 27 November 2026, `reading/case_sides.py`, `place_items`: the same rule): the diagnosis with its TNM, grade, margins, nodes and markers on its card. In the one procedure the pathology report has no rule of its own: what a card of the clinical information is (the question, a symptom) is said by the card, as in every text |
| Index of the sources | `memory/sources_index.py`, `data/reference/sources.yml`, `scripts/sources_mask.py` | working: the literature, textbooks and documentation Melampo reads, how each is reached and under which licence; a mask on this computer to add, edit and remove sources, switch them on for the disease profiles, add whole books and documents, sites and publishers, and try them at no cost (29 December 2026); a weekly search adds candidate documents; the reference rows are verified by their words found on their pages |
| Sections of the report | `memory/report_sections.py` | working: indication, history, comparison, technique, findings, impression (the LOINC report sections). In the one procedure (27 November 2026) the interpreters read the part of each sentence on the whole document, as a radiologist does, with or without a heading (`part`, a field of the one card, required, compared like the others); the headings the report writes check it, and a part they contradict is a doubt kept in the path. A suspicion of the question asked is a hypothesized disease of the requester, never a current finding; a card of the question, the history, the comparison or the technique is not looked for in the image |
| Image interpreter | `imaging/segmenters.py`, `imaging/findings.py`, `reading/case_sides.py` | working when a volume and the segmenters are configured; in the one procedure (27 November 2026) each card of the imaging report paired with its one volume is looked for with its sentence (VoxTell) in its structure (TotalSegmentator), with the same checks; otherwise each card says why there is no image |
| Finding → HPO term | `memory/hpo_candidates.py`, `scripts/hpo_probe.py` | probes only (90% safe, threshold 95%); replaced by the codes after agreement |
| Concept graph | `memory/falkordb_graph.py`, `memory/concept_paths.py` | working, 636,733 verified edges |
| Memory retriever | `memory/retriever.py` | **defect**: invents evidence when the memory is empty |
| Functional areas | `areas/*` | count dictionary keys, not content: to redo |
| Discordances of the case | `reasoning/case_discordances.py` | working (28 November 2026): what the reading sends to a person, counted by kind (card, contradiction, reference, image, document, unread, term). Since 30 December 2026 what is counted has already been read again by the two interpreters (`reading/second_look.py`): it is what the second look left. They escalate in the result gate and the rails; they never withhold a result |
| Signals of the case | `reasoning/case_signals.py`, `reasoning/policy_stack.py` | working (28 November 2026): explicit rules, no weights. Escalate to a person: discordances in the reading, a document read by no interpreter, a severity declared `high`. Flags on the result: no evidence in the memory, no provenance. Nothing withholds a result; a placeholder position (`candidate_N`) is never the result (`no_candidate_found`). They replace the hand-weighted risk and uncertainty and the gates at 0.35, 0.65 and 0.75 |
| Intuition engine, rapid part | `reasoning/intuition_engine.py` | working (28 November 2026): the candidates of `rank_differential` (information content of the shared findings), in its order, to the differential and to `case_diagnosis` as proposals; the lateral part is `reasoning/lateral_intuition.py` (below, "The intuition engine") |
| Confirmed cases, analogy | `memory/case_base.py`, `memory/case_anonymisation.py`, `reasoning/case_analogy.py`, `scripts/case_base.py` | working (28 November 2026), **not yet measured**: the graph of each case whose diagnosis a source independent of Melampo confirmed (proposed in the review mask, confirmed by a second person), pseudonymised, in FalkorDB (graph `melampo_cases`); what leaves the controller goes only through the anonymisation procedure; MAC/FAC on the explicit facts (concepts, sites, laboratory directions, drugs, what the imaging interpreter measured of a lesion); the diagnoses of the similar cases go to the lateral part's guard, the rest is reported (what to look for, differences) |
| Nexus branch | `training/nexus_*` | working; the nexus chain is closed: it proposes and promotes nothing until the lateral part has criteria measured on published cases |
| Removed: coherence between areas | was `reasoning/area_coherence.py`, `reasoning/neuro_dynamics.py`, `models/quantum_belief_layer.py`, `evaluation/quantum_gate.py`, `models/quantum_research.py` | removed on 28 November 2026 with their tests: a lexical overlap between the areas' summaries and twenty metrics with hand-set weights, never measured, without a bibliographic basis for their formulas; they decided the router, the result gate (pi_score < 0.35, mismatch > 0.7), the rails, the three modes of the intuition engine and the nexus promotion. The concrete signals replace them |
| Graph of the case | `clinical/case_graph.py`, `clinical/case_graph_builder.py`, `clinical/manifestation_state.py` | working: built in the ingestion of every case; four states of a manifestation |
| Drug branch | `clinical/drug_branch.py`, `scripts/drug_sources.py` | working when the local cache is configured (`MELAMPO_DRUG_CACHE`) |
| Disease profiles | `memory/disease_profiles.py`, `memory/profile_library.py`, `scripts/disease_profiles.py`, `scripts/disease_names.py` | working: certain sources only, no person confirms; filled by the systematic review, read from the versioned knowledge (file, folder, `knowledge.db` or `falkordb[:version]`) |
| Diagnostic path on the graph | `reasoning/case_diagnosis.py`, `reasoning/likelihood_ranking.py` | working when the profiles are configured (`MELAMPO_DISEASE_PROFILES`); **the result comes from it since 28 November 2026** (`diagnostic_orchestrator.from_case_diagnosis`): its ranking is the differential, with doubts, exams to propose and unexplained findings. Without it the result is `no_candidate_found` with the reason, and nothing falls back. The October path (`DifferentialEngine` and what fed it) was removed on 16 December 2026; the whole library is ranked, as LIRICAL does. The diagnostic loop: the next exam by expected information (`reasoning/next_exam.py`, 15 December 2026) |
| Case confirmation and merge | `training/case_confirmation.py`, `training/patient_matching.py` | working |
| Confirmed-case store | `training/confirmed_case_store.py` | encrypted, anonymised (HMAC-SHA256) |
| Review feedback | `data/review_feedback.py`, `data/deidentify.py`, `scripts/reading_confirmations.py` | built (27 November 2026), not used yet: the doubt of a card answered in the review mask with a closed answer is a proposal; a second person confirms it, a third adjudicates it when it is none of the interpreters' readings; the sentence is kept as written and de-identified, and trains only when both interpreters read it to the confirmed card; one case in five only measures. The archive stays on this computer |
| Training of the interpreters | `scripts/reader_training.py`, `data/reading/training.yml` | built (29 December 2026), never run: one LoRA adapter for each interpreter from the confirmed readings, on a computer of the hospital; accepted only with errors under 2%, fewer than without it, none new, no sentence memorised (COMPLIANCE_RISK §5) |
| Training | `training/dpo_config.py` | never run; declared in the plan of predetermined changes ([COMPLIANCE_RISK](COMPLIANCE_RISK.md) §5): one archive of confirmations, one procedure, one adapter per model; the LoRA of the word roles (`lora_roles.py`, `model_profiles.py`) removed on 27 November 2026 |
| Input and review mask | `scripts/review_mask.py`, `data/case_review.py`, `scripts/mask_common.py` | built, not validated (27 November 2026): a page on this computer to open a case, add its documents, say which are used, read the case and answer its questions. Another patient's document is discarded and cannot be changed; a document without identifiers is part of the patient's file, used unless a person says no; a document in doubt or of no recognised kind is asked. What the system read is shown only after the answer. The cards' doubts have closed answers, a second person's confirmation and a third's adjudication; the confirmed diagnosis goes, pseudonymised, into the archive of the confirmed cases (28 November 2026). All the masks: section 6 |

### Local readers of the reports

The claims are read by two local models, chosen by measure on samples labelled before any reading
([VALIDATION](VALIDATION.md), ctrate8 and ctrate9):

| Readers | ctrate9, 293 items | Hardware (order of magnitude) |
|---|---|---|
| **Nemotron 3 Ultra + Muse Spark Open, both with reasoning** (default) | 0 errors, 3 doubts (1.0%); uncertainty from Muse: 0 lost, 0 given | Nemotron 3 Ultra about 8 GPUs; Muse Spark Open about 1 TB of memory |
| Gemma 4 31B + Muse Spark Open with reasoning (option) | 0 errors, 10 doubts (3.4%) | Gemma 4 31B one 80 GB GPU; Muse as above |
| Gemma 4 31B + Nemotron 3 Ultra with reasoning | 3 errors, 11 doubts (3.8%): not chosen | |

A doubt stays in the diagnostic path with its doubt; only a discordance goes to a person. Configuration:
`MELAMPO_LOCAL_CHAT_ENDPOINT` (this machine only), `MELAMPO_LOCAL_CHAT_MODELS` with the server's names and
`+reasoning` (for example `nemotron-3-ultra+reasoning,muse-spark-open+reasoning`), `MELAMPO_UNCERTAINTY_FROM`
(default Muse). A reader with reasoning gets 8000 tokens and is asked to reason through the chat template
(`MELAMPO_LOCAL_CHAT_EXTRA` for a server that asks it otherwise).

**No other pair of models reads the case.** Until 30 December 2026 a recursive search inside the documents, off, had a
pair of its own (Nemotron with Gemma 4: Muse, measured on 25 cases on 14 November, understood the question and wrote
its answer as prose instead of as the action the engine expected). The search is removed; what it was for, looking
again at what is in contrast, is a second look by the same two readers (below, "One procedure of reading").

**Muse Spark Open terms** (as read by the project owner on 14 November 2026; to confirm in the legal review):
the notice "Built with Muse Spark Open" is mandatory wherever Melampo is distributed or shown with it; a model
derived from it (a fine-tuning, LoRA adapters included) is a derivative under the same terms and notice; the
clause on minors concerns the user of the model: a person using Melampo must not be a minor.

### One procedure of reading (25 November 2026)

Every text Melampo reads -- a document of the patient or a medical publication -- is read by one procedure,
`melampo.reading.read_text`, with the same functions and the same interpreters (Nemotron 3 Ultra and Muse Spark
Open, with reasoning). A report and a publication speak the same language: what is observed, where, by which
method, with which interpretation; the name is a label.

1. **One card.** Each finding is described by the same fields (`reading.card`): words, name, category, what is
   observed, its interpretation (present, increased, decreased, normal, abnormal, positive, negative), value,
   threshold, site, side, method (`observed_by`), time, and the sentence. Only what the text states about
   it changes with the context: for a patient, the state (present, absent, uncertain), when (current, past,
   hypothetical), whose (the patient, a family member) and **whether it is a problem for the patient** (yes,
   possible, no, with why: 14 December 2026, the owner's decision); for a publication, the measures in a population,
   the direction without a number, what the measures compare and the nature (pathological, physiological). "Is it a
   problem" is the diagnostician's question, judged in the context of the whole document; "pathological or
   physiological" describes the thing in general (a raised heart rate with fever is physiological and part of the
   problem; sutures after a bypass are neither, and no problem unless the text says something of them). Two
   readings that differ give "possible", a doubt: "no" only when every interpreter says it, so that no problem is
   lost. In the graph of the case only what is or may be a problem is a finding to explain (the unexplained
   findings, the lateral cycle); what is no problem stays as the case's context (`case_graph.to_explain`). Before,
   every affirmed card was a finding to explain: 1008 of 4106 CT-RATE cards of 13-14 December were normal or
   physiological ("trachea patent"). The patient's reading is given the same knowledge as the benches (the manual,
   the atlas with `MELAMPO_UBERON`: 15 December 2026), and after the agreement the reader's side marks what the text
   itself puts in doubt: a finding stated present and absent by the same report, a sentence with an invisible
   character (`reading.checks.discordances`). The directive is one (`reading.prompt`), the form is
   one, and what comes in another form is not read and is counted for its model.
2. **Comparison before any code.** The two interpreters' cards are compared as two reviewers compare the data
   they extracted on one form (Cochrane MECIR C45-C46): only cards of the same sentence; the same name and thing
   pair directly; then, once per text, each interpreter is shown what only the other named (its name and
   sentence, never its fields) and answers: the same as one of its own, its own card for it, or not stated; a
   pair by "the same" only when both say it of each other, a card given for the other's finding a second,
   independent reading (25 November 2026, after the sixth run: one question per pair of cards cost 722 questions
   for 13 texts and left three readings in four to one interpreter); then field by field, what both give alike is agreed and what they give differently is a doubt (`reading.agreement`). Coding
   first would make disagreements the text does not have: two independent coders gave the same SNOMED CT code to
   three diagnoses in four (Del-Pinto et al., 2023), and codes that differ often mean the same thing.
   **The second look** (`reading.second_look`, 30 December 2026, the owner's decision; in use, not measured yet): in a
   case, what the two read differently is read again, once, by the same two on the whole document. Each is told which
   fields differ, never what either had answered: shown the other's answer a reader follows it or defends its own. A
   field closes only when both now read it alike and one of the first readings had said so (three readings of four); a
   finding one alone had written is agreed when both now give its card; anything else stays the doubt it was, and what
   both had read alike is never touched. Both first readings are kept on the card. When the case has been read, the
   same finding stated present and absent, in one document or in two, or on the right in one and on the left in
   another, is looked at by both on the documents together: a contradiction, or another time, place or thing. The same
   explanation from both settles it, and the two statements no longer stand against each other in the diagnosis
   (`clinical.manifestation_state`); otherwise a person gets one question with every sentence. No statement is ever
   changed or dropped. It matters because a finding in doubt weighs nothing in the ranking. A publication is not read
   again: its statements have their two judges.
   **The reading told back** (`reading.told_back`, 31 December 2026, the owner's idea; built, OFF until measured): the
   second look starts from a disagreement, and an error both make alike has none. When it is on, after the codes, each
   agreed finding of a case is set out by the program as a form, one line for each filled field of its card and the term
   it is filed under, copied as they are (no sentence is composed; no model writes it, so none adds an error or mends
   one; every combination of the fields is written and read back in a test). Each interpreter first writes what the sentence
   means in its own words, every abbreviation in full, and only then says whether the statement is the same: a sentence
   copied would hide the error ("severe MI" given back as "severe MI"). The meanings of an abbreviation come from a
   published inventory (`data/reference/clinical_abbreviations.tsv.gz`: 15,791 forms, American English), are chosen on
   the rest of the document, and any other may be written. What the document states and no statement says is asked too.
   A difference corrects nothing: a field is read again once by both, and closes only when both give again what was
   there; a different thing, term or abbreviation is the doubt `told_back`; a missing finding enters only when both give
   its card, otherwise it goes to a person. What it cannot see: an error both make again on the whole document.
3. **Codes afterwards.** Only the agreed reading is coded (`reading.normalize`): its label in the thesaurus; HPO's
   own name or exact synonym; otherwise the candidates sharing content words are shown to every interpreter with
   the sentence, in one question for the whole text, and the reading is the candidate every one chooses; otherwise, from a publication, a new concept
   of the thesaurus, from a patient's document no concept (the finding keeps its words). The site of a patient's
   finding is the lexicon's class when its name is exactly one.
4. **The thesaurus is knowledge, not training** (`reading.thesaurus`): the concepts the interpreters agreed on,
   each label with its description, its sentence, its source and the answers; any model reads it the same way,
   as candidates. It is versioned with the knowledge (`thesaurus.jsonl` in each Release, part of the version's
   hash; `KConcept` and `KLabel` in the knowledge graph). Only publications write it; a patient's reading uses it
   and never adds to it.

A patient's text goes only to the interpreters on this machine (`report_router.local_chat`, marked
`local_only`; `read_text` refuses any other); a publication may go to OpenRouter. The same concept meets in the
graph of the case and in the profile: a finding and a manifestation with the same concept of the thesaurus match
as two with the same HPO code. A card the interpreters did not agree on enters the graph of the case as a
finding stated with uncertainty (doubtful, never decided). **A doubt holds for what is in doubt** (31 December 2026,
the owner's decision, `clinical.case_graph_builder.DETAIL_DOUBTS`): when both read that the patient has the finding, and
differ on its side, on how it was observed, on its value, on the part of the report or on whether it is a problem, that
detail stays empty and in doubt and goes to a person, and the finding counts for what both read alike; before, it
weighed nothing. A doubt on whether the patient has it, on when, on whose it is, on its interpretation, a finding read
by one alone, a contradiction, a heading that contradicts both: the finding is in doubt, as before. When an interpreter gives no reading (an answer cut
off is not a reading: it is not kept, and the summary says so), nothing of that text is agreed or coded, and
only labels that name at least two interpreters enter a thesaurus (25 November 2026, after the fifth run). A
field every card must give (category, specific, method, part; a publication's nature) that one reading does not give and the other does
is the other's, with the doubt `<field>_given_by_one`: not given is not read otherwise (26 November 2026, after
the seventh run: 270 second readings without a category had been dropped as a disagreement).

After the first review of the whole output (11 December 2026: 60 Radiopaedia reports, 310 cards, analysed by
Claude as development, VALIDATION) four corrections, declared, each universal: **parts** -- in the look at the
other's findings an interpreter may answer that one finding of the other is several of its own together ("radius
and ulna fracture" is "radius fracture" and "ulna fracture"), and when the other says each of them is that
finding, each part is a pair: before, the whole and its parts stayed three findings (duplicates in 20 reports of
60); a descriptor more or less (size, shape, margin, density, extent) is the same finding; **the same words** of
the same sentence, read once by each interpreter and by no one else, are one finding (two cards of one
interpreter each had the same words and two names); **the uncertainty as measured** -- when the readings differ
on whether a finding is uncertain, the reading chosen by measure on 14 November 2026 is kept (Muse's,
`reading.agreement.UNCERTAINTY_FROM`; `state_from` says whose), where before nine hedged findings stayed
empty; **the directive** -- a side only as written (never from the anatomy, never a direction: "convex to the
right" had become the right side), a word denying an abnormality makes it absent and a normal structure missing is
a present finding (the two readings wrote them in opposite ways), what the text explains as an artifact is the
artifact and never a lesion, and a dimension cut off ("15x") is no value. A case of a public corpus, published
de-identified (CT-RATE, Radiopaedia), may be read on OpenRouter (`read_text(public=True)`); a patient's never.

**The Kintsch reader's knowledge, given to the interpreters (12 December 2026, the owner's decision: "the reader as
knowledge that brings no error and does not make them err in the same way").** The claims reading the one procedure
replaced on 25 November was given, with every sentence, the manual, the verified examples and the atlas, and checked
by the reader: 0 errors on 293 items of ctrate9. The one procedure was given the directive and the text only.
`reading.knowledge` gives each interpreter, besides the text, only what holds whatever the text says: **the manual**
(`data/reading/manual.md`, what the sources say of how a sentence states what it states); **the atlas** -- for each
structure the text names by an exact UBERON name with one sense in the context, and that is not the modifier of
another structure's name, the organ it is a part of (reached through `part_of`, never a class of organs, never a
side). **No verified examples since 14 December 2026** (the owner's decision): the reading must be contextual and
semantic on any report, not by likeness to reports already read; the examples given from 12 to 13 December were
chosen for the whole report and led both interpreters the same way ("evaluated in favor of" read as stated twice).
The manual says instead, with its sources, that an interpretation the writer offers as their own is uncertain,
whatever its words. A section 8 of the manual, on what is denied (29 December 2026), is given only with the directive
`ONE_FORM`, off until measured. Never given: a reading of this
text (the reader's answers given to the models brought no gain and were repeated: role probe, 13 October). After the
agreement **the reader's checks** (`reading.checks`) empty, with a doubt `checked:<field>`, what the text does not
write: a value whose number and unit are not in its sentence, a side whose word is not written for the finding (nor
the only side its sentence names) or is a direction. Two more checks were tried on the 310 cards of the first run and left out because they can be wrong
(the assertion detector's scope, 3 of 3 false; the site in the text, 29 of 29 false).

The reports were moved to the one procedure at once, by the owner's decision of 25 November 2026
and on 15 December 2026 the reader before it (the lexicon as a reader of reports, the finding owner, the claims,
the imaging interpreter of the sites) was removed: the error rates of that reader in the tables of VALIDATION are
history, not the one procedure's. What the reader before gave its
findings is given to the agreed cards since 27 November 2026 (`reading/case_sides.py`), without reading the text
again: the row of the reference library a measure is compared with (chosen by every interpreter, compared here),
the pathologist's summary (TNM, grade, margins to the card of the diagnosis) and the image side (VoxTell and
TotalSegmentator, when the report is paired with its one volume). Each card also says the part of the document its
sentence is in, read on the whole document (the question asked, history, findings, conclusion; for a publication
background, methods, results, discussion): the question's suspicion is a hypothesis, not a finding (claims4), and
the report's headings check the part. Measured with stand-in interpreters only; the bench of December 2026
measures them with the real ones.

## 4. Data model and interoperability

| Data | Standard | Where |
|---|---|---|
| Case | HL7 FHIR resources in a bundle (`ClinicalNormalizer`) | `data/normalization.py`, `clinical/schemas.py` |
| Images | DICOM; volume + affine in patient millimetres | `data/dicom_volume.py` |
| Anatomy | TotalSegmentator classes anchored to UBERON (`part_of`, `is_a`) | `data/linking/anatomy_lexicon.json` |
| Phenotypes | HPO with PATO qualities in their logical definitions | `data/hp.obo.dvc` |
| Diseases | MONDO, DOID, HPO annotations | `data/*.dvc` |
| Laboratory | LOINC | `data/` |
| Italian procedures and diagnoses | CIPI, ICD-9-CM (weekly update) | `data/classifications_it/` |
| Finding | report, clause, mention, structure, statement, qualifiers (certainty, polarity, time), sizes, image side | `imaging/findings.py` |
| Result | `DiagnosticResult`: differential, support and contradictions, abstention, audit trace | `reasoning/diagnostic_result.py` |
| Graph of the case | branches (drugs, exams, present / hypothesized / candidate diseases); facts, knowledge and inference kept apart; four states of a manifestation (present, absent, not assessed, doubtful); exchanged as GA4GH Phenopacket v2; stored in FalkorDB | `clinical/case_graph.py`, `clinical/phenopacket.py`, `memory/case_graph_store.py` |

### The graph of the case (14 November 2026)

Ingestion builds the graph of every case from what is already read (`clinical/case_graph_builder.from_ingestion`):
the findings of the reports with their words and offsets, the laboratory rows with their printed line and LOINC
code, the declared drugs and diseases. The candidate branch is empty when the case enters: only the diagnostic
path adds to it (`CaseGraph.add_candidate`), each candidate with what proposed it. `clinical/manifestation_state`
gives each manifestation of a disease its state in the patient: absent when stated, measured within range, or
silent in an exam that studies its region; not assessed otherwise. `reasoning/likelihood_ranking` weighs present
and absent manifestations as likelihood ratios (LIRICAL's method), absences included: each observation counts once
(16 December 2026), the true-path rule in the background and the absences, LIRICAL's rule 2 (an observation more
general than a manifestation is accounted for), and an annotation without a frequency weighs at LIRICAL's default of
100% when its finding is present (18 December). A manifestation a text states only in words takes the code of a
finding of this case when its words are the name or a synonym of exactly one of the case's coded findings
(`case_diagnosis.coded_by_case`, 19 December: 1 wrong in 866 codes on corpora not seen; VALIDATION, "The case's own
labels"); the other way, a finding of the case in words only takes the code of the one manifestation of the first
20 hypotheses it names, and the path runs once more (20 December). The result carries only the counts
(`case_graph`); the graph stays with the case.

### The drug branch and the disease profiles (15 November 2026)

`clinical/drug_branch` resolves each drug of the case through a local cache built from open sources only
(`scripts/drug_sources.py`, workflow `drug-sources`): AIFA's lists (Italian name or AIC -> ingredient, ATC; CC BY
4.0), ATC -> international name (Wikidata CC0, EMA medicines table), the US label (openFDA, CC0). It finds the
sentences of a label that name another drug of the patient (`DrugInteraction`) or a finding of the patient among
the drug's effects, with the timing against the drug's start (`DrugEffect`). The patient's list of drugs never
leaves the machine. DDInter (CC BY-NC-SA) and StatPearls (CC BY-NC-ND) are non-commercial and are not used in
production. `memory/disease_profiles` builds the profile of a disease from curated sources (HPO annotations, which carry
Orphanet's, and the Disease Ontology) and from publications open for a commercial product (CC0, CC BY, CC BY-SA:
NC and ND left out): the reading pair lists the manifestations with their sentence, an invented sentence is
refused, and the judges decide what the words do not. Wikipedia is only an index: its candidates enter with a
sentence of a publication it cites, never with its own text. Each manifestation carries its level of evidence
(established by two independent sources, reported by one), and the reading is measured against curated profiles
of rare diseases instead of by a person (workflow `disease-profiles`, with a budget).

**The sources of the profiles (18 November 2026).** The pilot read at most two reviews per disease, and 211 of its
212 manifestations had one source. The profiles now read every source the index marks for them
(`data/reference/sources.yml`, `profiles: true`), each through its connector (`memory/literature_connectors.py`):
open reviews and guidelines of Europe PMC (as many as `max_documents`), documents added by their link (PMID, PMCID,
DOI, address), PDFs of a folder; PubMed abstracts, StatPearls and the personal PDFs only in a research run
(`--research`). A source is switched on or off, added, removed, or given a PDF in the mask
(`scripts/sources_mask.py`); a new kind of source is one class in the connectors' module. A closed PDF stays on the
computer that has it (`data/private/`, never committed). The readers are the report readers (Nemotron 3 Ultra and
Muse Spark Open, with reasoning; uncapped since 20 November 2026) and the judges are independent of them (Claude Sonnet 5, Gemma 4). The HPO term is
chosen in the same reading (each reader proposes one, it must exist in HPO, the judges confirm it in the question
they already answer) and is added beside the source's words, which never disappear; what the readers call a risk
factor, a subtype or a mechanism is not a manifestation; the same finding in other words is one manifestation.

### The knowledge of the common diseases: every source usable (29 December 2026)

**What is missing.** The curated sources (HPO annotations, Disease Ontology) describe 11,071 diseases, almost all rare.
Of the 141 common diseases of `data/common_diseases_reference.tsv`, 76 have no manifestation at all (heart failure,
pulmonary embolism, acute cholecystitis, tuberculosis, breast cancer...) and 16 have at least one with a weight. A
disease without a profile cannot be ranked, whatever is read of the patient. It is the literature that describes them.

**What was wrong with the sources.** A PDF was read only when its title named the disease: a textbook, one file on
hundreds of diseases, gave nothing. PDFs were read "as laid out", which writes two columns side by side and breaks
their sentences. A scanned page gave nothing, in silence. The review dropped a document whose title did not name the
disease in English, even when the index said it was about it.

**What can be used now.** Every source is switched on, added and configured in the index (`data/reference/sources.yml`)
or its mask, with no code to write:

| Source | How it is configured | Used in |
|---|---|---|
| Books, treatises, documents, publications in files: PDF (scans too), EPUB, Word, HTML, Markdown, text | the file, in a folder of the library; a whole book is one file (`memory/library_files.py`) | open licence: product; any other: research |
| A single publication | its PMID, PMCID, DOI or address | by its licence |
| Any web site | its address with `{disease}` or `{slug}`, and the links to follow | by its licence; research when not open |
| Europe PMC (guidelines, reviews, series, case reports), PubMed, StatPearls, GeneReviews | on or off, documents per disease | Europe PMC's open texts: product; the others: research |
| MedlinePlus health topics | on | product (public domain) |
| Springer Nature, open access | a free key, `SPRINGER_API_KEY` | by the licence of each article |
| Elsevier | a key and a subscriber's rights, `ELSEVIER_API_KEY`, `ELSEVIER_INSTTOKEN` | research only |

**Every word of a book is read (30 December 2026).** A disease was looked for in titles and headings only; but a treatise
also speaks of it in the differential diagnosis of another disease, in the chapter of a symptom, in a table. Each file is
now read once, whole, and kept passage by passage, with the headings it stands under and its pages, in **the memory of
the library** (`memory/library_memory.py`: one SQLite file with a full-text index, `data/private/library_memory.sqlite`).
A disease is found wherever one of its names is written, in English or Italian (MONDO, Wikidata). Of a book the
interpreters read first the part under the disease's heading (the PDF's bookmarks, the size and weight of its characters,
the styles of a document), then the other passages that name it, those that name it most first, up to the length of one
text (24,000 characters); the citation says the book and the pages. An index and a list of references are not read.

The memory is outside the models, on purpose. It lasts, it is the same for every interpreter and for the ones that will
replace them, and each sentence keeps its book and its page. A model trained on the books would keep none of this, could
write their sentences from memory, and would have to be trained again at every change of model. What the interpreters
understand of the passages, verified by the judges, goes into the diseases' profiles: that is the second memory, the one
Melampo reasons with. A passage already read is not paid again (`--resume`). A file that cannot be read says why (a
password, DRM, no text).

**StatPearls and GeneReviews from the official archive (corrected on 30 December 2026).** Their chapters were taken from
the pages of NCBI Bookshelf, which does not allow it to programs. They are now read from the archive the National Library
of Medicine offers for this (`scripts/open_library.py`), which holds the other open-access books too.

**Trying a source costs nothing.** `scripts/sources_check.py` (workflow `sources-check`, the button of the mask) says
what every source gives for a disease, or why it gives nothing, with no model; with `--common`, for the common diseases,
the queue of their review and its cost.

**What each source allows** was read on its own pages on 30 December 2026 and is written in the index, source by source:
Cochrane, BMJ Best Practice, DynaMed, MSD Manual and NICE need a licence or a permission; UpToDate and Mayo Clinic forbid
this use; Radiopaedia is not to be read automatically without its permission; the encyclopedia of MedlinePlus is A.D.A.M.'s; OpenEvidence is itself an artificial intelligence, not a
source. The terms of Medscape, WebMD, Healthline and Verywell Health were not verified: nothing is read from them. This is
a reading of the terms, not legal advice.

**Books under copyright never enter this repository**, which is public: not even encrypted (18 November 2026's choice,
changed), nor do the results of reading them, since anyone can download a public repository's artifacts. They live in a
private repository of the user (`scripts/private_library.sh`), whose own workflow
(`data/reference/private_library/libreria.yml`) reads them with this public code. What is read there is for research
only, sends the passages on the disease to the interpreters on OpenRouter, and is subject to the terms of each book: to
be verified with a lawyer before the product.

**Limits.** The connectors of Springer Nature, Elsevier and MedlinePlus and the NHS site were tested on answers built by
hand, not yet on the live services. The book reader was tested on books built by hand and on eight real files (a scanned
book among them), none of them a medical textbook: `sources-check` or the trial of the private library says, for each
book, how many headings it found, and what reading all of it would cost. A passage that describes a disease without naming it
is not found by its name: only an interpreter reading the whole book finds it. The archive of the National Library of
Medicine was not downloaded yet: its reader was tested on chapters built by hand. For a book with neither bookmarks nor
recognisable headings the pages of each disease are written in its `.yml` (`parts: {acute cholecystitis: 120-131}`). A
scanned book takes about three seconds a page on one processor: 486 pages, 12 minutes on two.

### The memory of the evidence (30 December 2026)

The owner's request: a persistent memory in FalkorDB, used by the readers and by the diagnosis, in which every text is read
once and whose weights and conclusions can be revised when new studies change them, as happens in medicine.

**Five levels** (`memory/evidence_memory.py`): the source and its study; the passage, never changed; the evidence (what the
passage says, its numbers, its patients, from when to when it is held); the conclusion, computed from the evidence that
stands; the revision (what changed, when, why, by whom, who confirmed it). Nothing is deleted: evidence is closed, with its
day and its reason, and the memory can be read as it was on any day.

**The logic of Graphiti, with one difference.** From Graphiti (arXiv 2501.13956) come the two times (when a fact was
published, when Melampo held it), the link of every fact to the episode it comes from, and closing instead of erasing. In
Graphiti a model decides which fact a new one invalidates; here no model decides. A new study adds its evidence and the
weight is computed again (`memory/evidence_weight.py`); evidence closes only for a fact: a retraction, a new edition that
speaks of the same thing, a curated source that no longer holds it, a person's reason confirmed by a second person.

| What happens | What the memory does |
|---|---|
| A new study confirms | the weight is computed on all the patients; two independent studies make it established |
| A new study contradicts | the weight moves; when the 95% intervals do not meet, the conclusion is to verify, and says why |
| Two publications of one study | they count once |
| A source is retracted | its evidence closes and what depended on it is computed again; if nothing is left, it is withdrawn |
| A new edition of a guideline | what it says closes what the old one said of the same; what it does not speak of is to verify |
| A person corrects | only with a reason and a second person; a weight is never typed |

**Who reads it.** The diagnosis (`MELAMPO_DISEASE_PROFILES=memory.db`, or `falkordb:evidence` on a server), and a model that
is asked about a disease (`dossier`), are given only what is held today: given the old beside the new, models mix them
(arXiv 2610.30631). The interpreters of a patient's report are not given it: they would read what they expect.

**Where it is.** In development, one file of FalkorDBLite: each run of the workflow `evidence-memory` (free, every Monday)
downloads it, learns, asks PubMed and Crossref (Retraction Watch) what became of its sources, checks that every conclusion
follows from its evidence, and saves it in the pre-release `evidence-memory`. The books have a memory of their own, private,
in the private library's repository; an open memory refuses them. In deployment, a FalkorDB server of the controller with
persistence, TLS and a replica: only the address changes. Never a patient.

**What the first real run showed** (30 December 2026). The file it saved could not be opened by the diagnosis: the workflow had
installed a newer FalkorDBLite (1.0.0) than the locked one (0.10.0), and the two write different formats. So the memory now
has a **neutral copy** (`memory.jsonl.gz`, lines of JSON, history included): each run makes the database again from it, and
the same copy takes the memory to a server. The version is the locked one everywhere, and a test holds it. The 392 errata had
put 5,586 conclusions "to verify", most of them for an author's name: an erratum is now said beside the conclusion and is no
doubt. No retraction was found; so that this is not a failure to look, an article known to be retracted is asked every time,
and the run fails when it does not come out.

**Corrected with it.** Several annotations of one manifestation gave the highest frequency ("1 of 1" and "0 of 7": 100%);
now the patients are added up (2,956 of 249,557 manifestations changed; on the 61 published cases of the diseases it touches, right diagnosis in the first ten 27 before, 30 after, none lost). Two publications of one study were two
confirmations. The paid update reads its measures through the memory, without what was closed.

**Prognosis is not part of the project** (the owner, 30 December 2026). The interpreters still tell an outcome ("5 of 100 died
within a year") from a manifestation, so that it is never taken for one; it is set apart (`prognosis`), no text is searched
for it, and nothing reads it.

**Who reads, and what it costs** (30 December 2026). `data/reference/models.yml` names the choices of models, and the
workflows that read publications take one of them: the adopted ones, all paid, or the same with Nemotron and Gemma from their
free hosts. The interpreters stay Nemotron 3 Ultra and Muse Spark Open, as for every other text of Melampo; Gemma 4 stays a
judge: as a reader it was measured and not chosen (ctrate9; 20 November 2026). A judge is never of the family of an
interpreter, and a new choice of models does not write the knowledge until it is measured. A free host may keep what it is sent: only public texts go there, never
the private library's books. When it stops answering, the run stops and is resumed; no answer is never a "no". Reading
starts only by hand: no schedule spends.

**Limits.** The cases tried are invented. The readings made before 24 November 2026 do not say which interpreter read which
number: their 15 weights are kept as sentences and do not weigh until they are read again. PubMed marks a retraction and an
update, but not every new edition of a guideline: the others are declared by two people. Two publications of one study are
recognised when they say it or two people do. A conclusion without a study that measured the finding in patients who do not
have the disease stays without a likelihood ratio.

### The research partition of the knowledge (18 December 2026)

The owner's decision: every source available, publications, research, PubMed, books, but apart from the product.
Melampo will be a product, and what enters its knowledge must be usable in it; many sources allow research only.

| Source | Research partition | Product |
|---|---|---|
| Europe PMC, CC0 / CC BY / CC BY-SA full texts | yes | yes |
| Europe PMC, CC BY-NC / -NC-SA / -NC-ND full texts (PMC's non-commercial collection, BMJ's default CC BY-NC) | yes, marked research only | no |
| PubMed abstracts (the publishers' copyright) | yes, marked research only | no |
| StatPearls (CC BY-NC-ND) and GeneReviews (University of Washington: noncommercial research only, no modifications) from the archive of the National Library of Medicine | yes, marked research only | no, without the publisher's licence |
| Textbooks (Harrison's, Kumar & Clark, Smith's, radiology) and subscription journals | only from PDFs the owner holds lawfully (``data/private/``, never committed, or the user's private repository, ``scripts/private_library.sh``), marked research only | only with the publisher's licence |

How it works: ``disease_review.py --research`` reads the research-only sources of the index (``data/reference/
sources.yml``: ``pubmed``, ``ncbi-bookshelf``, ``genereviews``, ``private-pdfs``) and Europe PMC's non-commercial
full texts (``reference_sources.text_of(research=True)``, ``disease_profiles.open_for_research``); every citation
says research only. The workflow ``research-knowledge`` reviews the diseases of the Phenopacket bench this way,
without circularity: the store's publications are never read (``--exclude-references``) and for each disease only
the texts published before its case (``--published-before``). Its results are never a knowledge Release: they join
a bench's library only (``scripts/research_profiles.py``, the input ``research_run`` of ``sequential-cases``), to
measure how much the knowledge counts. Before anything learnt from research-only sources reaches the product, a
legal opinion and, where needed, the publishers' licences (a fact is not protected as a text, but terms of use
can bind).

### The readers of the literature and the diagnostic path (20 November 2026)

**Readers.** The literature is read as the reports are: Nemotron 3 Ultra and Muse Spark Open, both with their own
reasoning, uncapped, and room enough to finish (60,000 tokens). The reader bench (`scripts/literature_reader_bench.py`,
workflow `literature-reader-bench`) read the same 14 texts with three configurations; the sentences not found in the
text were 5 for Nemotron + Gemma without reasoning, 1 for Nemotron + Muse with full reasoning, 20 with the reasoning
capped at 4,000 tokens (Nemotron rewrote sentences instead of copying them). The judges of the bench did not run
(no credit left): the owner chose the configuration of the reports. A quote that differs from the text only in an
apostrophe, a dash or a list bullet is the text's quote (declared correction after the run). The profiles script
stops at once when OpenRouter has no credit and writes its file after every diagnosis.

**Knowledge.** The profiles are knowledge, never learnt from patients: `memory/profile_library` loads them from
`MELAMPO_DISEASE_PROFILES` (a `profiles.json` of the workflow, or a folder of them), versioned by the hash of their
content, which the case's graph records in its snapshot. A disease is found by its MONDO concept or by its name:
the names in Italian and English come from MONDO and Wikidata (`scripts/disease_names.py`, a step of
`disease-profiles`; `MELAMPO_DISEASE_NAMES`), so "sospetta appendicite acuta" finds "acute appendicitis"; a name
shared by two diseases chooses neither.

**The diagnostic path on the graph** (`reasoning/case_diagnosis`, run by the pipeline and returned as
`case_diagnosis`; since 28 November 2026 it is the pipeline's diagnosis; the October path was removed on 16 December 2026): the present and hypothesized diseases take
their profile; candidates enter only from the path, from the differential the pipeline computes from the findings
and from the profiles that account for findings nothing else explains (at least two of their manifestations
present); every manifestation takes its state; hypothesized and candidate diseases are ranked together by
likelihood ratios, the background taken from the whole library. The result gives each disease's contributions, the
doubts, the exams to propose, the findings still unexplained and the version of the knowledge. Since 15 December
2026 the exams to propose are the not-assessed manifestations of every ranked disease by the **expected information
gain** of observing them (`reasoning/next_exam.py`): what separates the hypotheses comes first, what every hypothesis
shows equally is not proposed; the result gives the entropy of the posterior and why the loop stops
(`nothing_left_to_learn`, `nothing_left_to_assess`, `one_hypothesis`) -- the loop goes on when the exam's result
arrives and the case is read again (`merge_and_rerun`). The same day the findings the reading puts in the graph reach
the rapid part of the intuition engine (`_findings_for_candidates`), the empty memory stopped inventing evidence
(R11), and the four areas, the specialists' signals and the visual imprints built from them were removed. The
evaluation on published cases has its workflow (`published-cases`, criterion in VALIDATION). Not yet done: the drugs
as causes of a candidate. Known
limit: a manifestation with neither a frequency nor a typicality is recorded but does not weigh; findings without
an HPO concept are compared by their words only (the finding → HPO term step is not connected).

**Weights measured (21 November 2026).** `scripts/disease_frequencies.py` (workflow `disease-frequencies`) reads,
for every disease of a profiles run, the studies of diagnostic accuracy (sensitivity, specificity, likelihood
ratios, with their setting and the patients without the disease they were measured in) and the descriptive
studies (how many patients with the disease have each manifestation); a meta-analysis's pooled values are taken
as they are, single studies are pooled by a random-effects model on the logit scale, settings are kept apart; a
word of frequency ("often") is used only when there is no number, mapped to HPO's frequency classes and weighing
half. The ranking uses a measured likelihood ratio before any frequency, its background being the patients the
study measured.

**A systematic review of every disease (22 November 2026).** `scripts/disease_review.py` (workflow
`disease-review`) takes the place of `disease-profiles` and `disease-frequencies`: for each disease, the method of a
systematic review (PRISMA) with Melampo's readers and judges. Its names (MONDO, synonyms; Europe PMC expands MeSH);
the curated layer (HPO annotations with Orphanet, Disease Ontology); every source in layers, each read to its end
page after page: the sources of the index switched on in the mask, then Europe PMC's guidelines, the Rational
Clinical Examination, systematic reviews of diagnosis, studies of diagnostic accuracy, descriptive series,
reviews, case reports; titles on another cause or form, prognosis, treatment, risk factors or epidemiology left
out; each abstract screened (Gemma 4) before the text is read; the two interpreters (Nemotron and Muse, full reasoning) interpret: the words of
the text, the general name, what it is (manifestation, test, score, outcome, risk factor, form of the disease),
one thing or a list, where it is found, pathological or physiological, the HPO term by name (a code only when it
is HPO's own name or exact synonym), which known manifestation it is; what they read differently stays a doubt;
the sentence and its numbers in the text; the two judges only verify that the sentence states it; each curated manifestation no text stated searched by itself; the weights by the order of
`disease_frequencies`. Exams and scores go to `tests.json` and `scores.json`.

**Corrections of 23 November 2026, after the second run.** (A) A sign, a laboratory value beyond a cut-off, an
imaging finding is a manifestation, with its accuracy; a test is an examination as a whole (CT, ultrasound, MRI),
used for the next exam. (B) A statement of direction without a number ("makes the disease more likely", "less
likely", with its words of strength) is recorded on the manifestation and weighs by a provisional likelihood ratio
(2 or 0.5, squared when stated strongly), to be calibrated on published cases at step 9; sources that disagree
weigh nothing. (C) A measure comparing two forms of the disease does not weigh the diagnosis. (D) A result stated
more than once in one article, with the same numbers, counts once when studies are pooled; every sentence stays a
citation.

**Corrections of 24 November 2026, after the third run** (appendicitis, 34 texts, 3 USD: 79 manifestations, 6
with a measured accuracy). (E) One format for every model (the owner's rule: the models are
interchangeable, with one directive): the prompt gives the exact form of an object, the measures inside one
"measures" object or null; what comes in another form is not read and is counted for the model that sent it
(`format` in the summary). Nemotron had put its measures inside "measures" for 189 of its 549 items, Muse outside:
the questionnaire, now `r4`, is read again. (F) A measure is one value the text states as one value: "up to 98 %
sensitive", "from 30 to 80 %", "79 % accurate" are not a sensitivity or a frequency (the manifestation stays,
without the measure, the reason kept as a doubt). (G) Each interpreter's reading is its own record: a measure
weighs only when both interpreters read it in the same source with the same numbers, a statement of direction only
when both read it in the same source; a link to an HPO term or to a known manifestation read by one interpreter
alone is not made (one interpreter alone had joined the peak systolic velocity to the colour Doppler flow, and
vomiting before pain to vomiting); a source whose agreed results for one manifestation differ weighs nothing for it.
(H) At the end of a disease's review, the two interpreters, each on its own, group the names of the profile that
are the same manifestation ("psoas sign" and "positive psoas sign") and join an absence to the thing ("absence of
fever" to fever, with its direction for "absent"); only what both group together is joined, a group with two HPO
codes is not. (I) A statement of direction is verified by the judges as a claim of its own ("vomiting before pain,
when present, makes appendicitis less likely"). (J) A page of Europe PMC that does not answer is tried again four
times; the hits of every layer are written, and a layer that cannot be read ends the review as
`sources_unreachable`, not as saturated (in the third run four layers, among them the accuracy studies and the
series of patients, gave no text, without a trace of why); a saturated layer is not paged to its end. Measures of
earlier knowledge versions, read before (G), carry no interpreter and weigh nothing until read again.

**After the fourth run (24 November 2026).** Every page asked of a server (Europe PMC, PubMed, the sources of the
index) is asked again when the server does not answer (a timeout, a connection broken, 429, a 5xx); a page given
up is counted in `pages_not_read` of the summary, and what the sources of the index gave, source by source, is in
`index` (in the fourth run the index gave no text, without a trace). Out of the budget, 10 % (at most 0.50 USD) is
kept for the grouping of the names at the end of each review, so that a review stopped by its budget is still
grouped; a review stopped because OpenRouter has no credit left is written without the grouping, and says so.


**25 November 2026: the one procedure of reading.** The review reads every text with `melampo.reading` (questionnaire
`r5`), the same procedure as a patient's documents (see "One procedure of reading"). It replaces the reader's own
prompt, the joining of the two interpreters by identical names and the grouping of the names at the end of each
review (H): two interpreters' readings of one finding are paired in the sentence, and the names of one finding
across texts meet in the thesaurus (an agreed label, or a candidate both interpreters choose).


**The budget is never passed (25 November 2026, the owner's rule: not over 5 USD).** Before each call to OpenRouter
the router holds the most the call can cost -- the prompt at the model's input price, a token for every three
characters, and every token it may write at the output price, from OpenRouter's own price list (1 USD for a
model with no known price) -- and refuses the call when what is spent, plus what the calls already running hold,
plus this one's most, would pass the budget. The review stops a little before the budget, never after it.

**When a review stops: the saturation is a parameter** (the owner's rule, 22 November 2026). `--saturation N`:
each layer of sources of a disease's review stops when N texts in a row, read and judged, add no manifestation, and the review goes on to the next layer (counted layer by layer since the first run: counted on the whole review, five guideline abstracts stopped it before the accuracy studies and the series of patients, where the weights are). The least is 5 (a
smaller value is raised to 5); `0` means no limit: every text of every layer is read, to the end of the sources.
No other limit is set beforehand; only the budget stops a run, and the next run resumes from it (`resume_run`).
The curve of texts read and manifestations added is written for every disease (`curves.json`).

**The knowledge, versioned, and the living review (22 November 2026).** Each version of the disease knowledge is
a GitHub Release, never a commit: a pre-release tagged `knowledge-<date>-<version>` (not taken for a release of the
software), made by `scripts/knowledge_release.sh` only from the two workflows of the knowledge, and only when the
content changed (its hash): a push or a merge of code makes none. It holds `knowledge.db` (the graph, ready, in
FalkorDBLite), the files it is built from (profiles, names, exams, scores, curves, the measures the weights are
computed from, the day of each review, the logs of readings and verdicts; the texts read are not published: an
abstract or a full text belongs to its authors), `changes.md` (what changed, disease by disease) and
`version.json`. `disease-review-update`, **started only by hand for now** (note below), downloads the latest Release, reviews each disease again on
what was published from the day of its last review, by the same method, with no saturation (every new text is
read), computes the weights again on every measure, old and new, and makes a new Release if anything changed. It
takes the place of the daily literature refresh on `main`, switched off the same day (it can still be run by hand).

**⚠ To be reactivated: the periodic update of the knowledge (31 December 2026).** By the owner's decision
`disease-review-update` starts only by hand, for the moment: the credit on OpenRouter is short, and what spends is
started by a person. It ran every Monday until 26 November 2026, then every quarter. **While it is off the knowledge of
the diseases does not renew itself.** What does go on, free, every Monday: `evidence-memory` checks what was retracted or
replaced and counts what was published since each disease's last review. Nothing is lost by waiting: each review starts
from the day the last one ended, but the longer the wait, the more there is to read and to pay.
**What to do when there is credit**: put the check back, every month or every quarter, by removing the "#" from
`schedule` and from the chosen `cron` in `.github/workflows/disease-review-update.yml` (both are written there), and take
this notice away here and where that file says. By hand, meanwhile: "Run workflow", or
`gh workflow run disease-review-update.yml -f budget=...`.

**The knowledge graph (22 November 2026).** The diagnosis reads the knowledge as a graph
(`memory/disease_knowledge_graph.py`): `(:KVersion)<-[:IN]-(:KDisease)-[:SHOWS {frequency, sensitivity,
specificity, LR+, LR-}]->(:KManifestation)` and `(:KDisease)-[:DETECTED_BY]->(:KTest)`, with the version id every
case records, so that the diseases showing some manifestations are one query. `MELAMPO_DISEASE_PROFILES` names
the `knowledge.db` of a Release (opened with FalkorDBLite, nothing rebuilt), or a JSON file or folder, or
`falkordb[:<version>]` for a FalkorDB server (`data/falkordb_config.toml`, `MELAMPO_FALKORDB_SERVICE`,
`MELAMPO_FALKORDB_USERNAME`, `MELAMPO_FALKORDB_PASSWORD`), which `scripts/knowledge_graph.py` loads. Only public
knowledge goes there, never a patient's case.

### The intuition engine (28 November 2026)

Two parts, after the owner's design ("Rete di Salienza e DMN"). The **rapid part** (`reasoning/intuition_engine.py`)
passes the candidates of `rank_differential` to the diagnostic path. The **lateral part**
(`reasoning/lateral_intuition.py`) runs inside the diagnostic path, where the case graph and the profiles are, and
replaces the profiles added for having two manifestations present and one unexplained (numbers chosen by hand):

1. *Salience.* The observations (findings affirmed, laboratory values beyond their range) against the best
   explanation the case has: salient is what it leaves unexplained, what is in doubt, what contradicts it. A drug
   of the patient whose label names an observation it preceded, or a present disease, explains it beforehand.
2. *Generation.* Every profile that accounts for an observation, all of them. When the best single leaves
   observations unexplained the case is unclear and pairs are generated: the complement of each good explanation,
   and waves of activation (deterministic oscillators, a phase per observation, a frequency from the golden ratio)
   that bind a part of the observations and inhibit the rest, joining the best explanation of each part.
3. *Evaluation.* The energy of a hypothesis, `-log10` of its odds over the whole case
   (`likelihood_ranking.score_set`): profiles from certain sources, absences, LIRICAL's no-match ratio (1/100) for
   each observation it does not account for, the noisy-OR of the frequencies of a shared manifestation, a second
   disease at `SECOND_DIAGNOSIS` (0.05, from the 2-7.5% of diagnosed patients with more than one diagnosis in rare
   disease; to be calibrated), the absences a drug can hide not weighed. The energy drop against the best
   explanation before is the "aha" (Bayesian model reduction, Friston et al. 2017); the entropy of the posterior,
   before and after, is reported with it.
4. *The guard.* A proposal enters only as a hypothesis to exclude: better than no disease of the catalogue,
   accounting for a salient observation the best explanation leaves, not dominated by another proposal; a pair
   better than each of its diseases alone and than the best single.

5. *The confirmed cases.* The case is compared with the cases whose diagnosis a source independent of Melampo
   confirmed (histopathology, outcome, reference standard, a review blind to the suggestion), proposed in the
   review mask by one person and confirmed by a second. They are in FalkorDB (`memory/case_base.py`, graph
   `melampo_cases`, `MELAMPO_CASE_BASE`), written as every case graph is, **pseudonymised**: the key is an HMAC of
   the case id with the controller's secret (`DB_PASSWORD`; EDPB Guidelines 01/2025), the words de-identified, the
   dates moved by days drawn from the same secret, the offsets, ids, image digests, the scanner's frame and the
   coordinates left out, Melampo's own candidates not stored; a server over the network needs TLS. For the
   controller they stay personal data (EDPB draft Guidelines 02/2026 on anonymisation: identifiability is assessed
   from each entity's means, the controller included); what leaves the controller goes only through the
   anonymisation procedure (`memory/case_anonymisation.py`: generalisation, classes of at least 12 cases on the
   diseases and drugs, the re-identification threshold 0.09 of EMA Policy 0070, and the report of the three
   criteria). One case in five measures and is never retrieved. The comparison is MAC/FAC
   (`reasoning/case_analogy.py`; Forbus, Gentner & Law 1995): a content vector of the facts, cosine, the best and
   those within 10%; then the structural match, one to one (the same concept or one below it in HPO, the same
   polarity, a compatible site; the same analyte in the same direction; the same drug), each correspondence
   counted, with what the imaging interpreter measured of the lesion (composition, density relative to the
   surroundings, zone, host, flags, structures involved; the overlap of the density bands, the
   difference of the shape descriptors, the ratio of the volumes) and normalised by the self-scores; again the
   best and those within 10%. Of a lesion only the attributes whose agreement with experts is measured count, in
   the content vector and in the match alike (29 November 2026, `imaging/attribute_measures.py`): an attribute not
   measured adds noise (the contour from the mask agreed with the expert contour in 5 of 30 MSD cases; margins are no longer
   read on the image since 8 December 2026). Today none qualifies:
   two cases are compared on their findings, sites, laboratory values, drugs and diseases, and what the image
   reads alike or differently is shown beside each correspondence (`recorded`), not counted. The measures come
   from the lesion comparison bench (LIDC-IDRI, RIDER). The diagnoses of the cases chosen are hypotheses like the others, through the same
   energy and guard; one without a profile is reported. What those cases had that this one neither affirms nor
   denies is reported as what to look for, and what this case denies as a difference. No learned latent space,
   JEPA or other (decision `imaging-vector-model`, closed 28 November 2026 in `melampo-assets.yaml`).

The ranking of the diagnostic path weighs the case the same way: since 28 November 2026 each observation a disease
does not account for weighs as LIRICAL's no match, which the ranking had ignored. Not yet built, with the data each
needs: the image descriptors in the cards of the publications (to compare a lesion with the descriptions of a
profile, not only with the confirmed cases); the relations between manifestations (from validated clinical scores
and from opposite qualities in HPO's logical definitions), the evolution in time (the onset of each manifestation),
and what a drug can hide, read from its label by the interpreters (`DrugProfile.masks`, weighed when present). To
measure in December: the published multilocus benchmarks ("Finding One, Missing Another", NeurIPS 2026) with
single-diagnosis controls, and the comparison with the confirmed cases on the part that measures.

## 5. Data boundaries

| Data | May go to | Never goes to | Enforced by |
|---|---|---|---|
| Patients' reports and notes | local models (`report_router.local_chat`, marked `local_only`) | any external service; the thesaurus and any published knowledge | the router refuses an external endpoint, `read_text` refuses a chat that is not local for a patient's text, only publications write the thesaurus; tests `test_an_external_model_is_refused`, `test_a_patients_text_is_read_only_on_this_machine`, `test_the_same_procedure_codes_afterwards_and_a_patient_never_writes_the_thesaurus` |
| Publications read for the disease profiles | OpenRouter (the interpreters and judges); the Release: readings, verdicts and the short sentences cited with their source | the Release: the texts read (they belong to their authors and publishers) | `knowledge_publish.LOGS` without `texts.jsonl` |
| Public corpora (PARROT, IU X-ray, MedMentions, E3C, CT-RATE, RaTE-NER Radiopaedia) | OpenRouter, in probes, with `--public-data`; the one procedure only with `read_text(public=True)` (9 December 2026) | the repository (texts are not committed: labels, ids and answers only) | `check_endpoint`, `read_text`; tests `test_an_external_endpoint_needs_public_texts`, `test_a_case_goes_to_openrouter_only_as_a_public_corpus` |
| Confirmed cases | encrypted store, anonymised with HMAC-SHA256 | training without a declared clinical basis | `ConfirmedCaseStore`, `case_confirmation` |
| The confirmed cases (their graphs, pseudonymised) | FalkorDB under the controller (`MELAMPO_CASE_BASE`: FalkorDBLite on this computer, or a server with TLS) | the repository, the Release, any recipient outside the controller except through the anonymisation procedure | `CaseBase.from_env` refuses a server without TLS over the network; `pseudonymise`; `confirmation_problems` refuses a dependent confirmation; `case_anonymisation.anonymise`; tests in `test_case_analogy.py` |
| Review answers | review feedback | training before a second person confirms | `review_feedback`; test `test_text_that_is_not_pseudonymised_is_refused` |
| Secrets (`DB_PASSWORD`, `OPENROUTER_API_KEY`, `HF_TOKEN`) | environment and GitHub secrets | code, logs, documents | review; never in a commit |

No component makes a network call that is not configured explicitly.

## 6. Human oversight

A person decides wherever the readers do not agree; nothing is removed or promoted silently.

- **Reading a sentence:** the reader alone, or the models alone, never set a finding aside. Two models count as
  one stream and must agree with each other first.
- **Questions for a person:** complete in themselves (sentence, structure, closed answers); the system's
  readings are shown only after the answer, so they do not steer it.
- **Hypotheses from the nexus branch:** `PromotionPolicy` gives `needs_review`, never an automatic promotion.
- **Training data:** only confirmed cases with a clinical basis, and review answers confirmed by a second person
  (by a third when no interpreter was right), de-identified and read again to the same card.
- **Confirmed diagnoses:** written by one person with the source that confirms them, confirmed by a second,
  before the case enters the archive of the confirmed cases.

#### Reconnected, and the lateral branch by analogy of family (17 December 2026)

**Reconnected as designed.** Since the whole library is ranked (16 December), the lateral part ran too early: its
best explanation was the rapid part's, its singles were already ranked, its pairs entered only as separate diseases,
and it weighed with an older background. Now `case_diagnosis` ranks first and the lateral part receives the ranking
(the loop of 16 December): salient is what the **first hypothesis** leaves; the singles are the ranked ones, none
weighed twice; one background and one set of rules for the ranking and for the "aha" (the true-path rule, LIRICAL's
rule 2); a pair the guard lets through is **one hypothesis of the ranking** (`a+b`), and the next exam reads what
each of its diseases has left to assess (the noisy-OR for what both show). Similar confirmed cases that point to a
hypothesis already ranked support it (`supported_by_similar_cases`).

**The lateral branch by analogy of mechanism** (the owner's decision of 16-17 December: a generator of hypotheses,
parallel and apart, for what no hypothesis of the differential explains; `claude/ramo_laterale_analogia_di_
meccanismo_2026-12-17.md` in the project). Its first form, **by family**, was built and measured, and **not
adopted**: for what the first hypothesis leaves unexplained it proposed the families of an OMIM phenotypic series
whose illness script (the members' manifestations, at their frequency in the family) accounted for it. On the
step-by-step bench (57 cases, 44 of them in a family) the documented disease's family was proposed at all in 2 cases
(ranks 4 and 9): what the first hypothesis leaves is what the case's own publication described first, and the
siblings lack it too. The family is already reached through the ranking (the class of the disease, within the
first 10 in 19 of those 57 cases). The next form is by orthologue in model organisms (new sources: MGI, ZFIN,
uPheno), measured the same way. It was built and measured too (17 December), and **removed**: for what the first
hypothesis leaves, the diseases whose gene's mouse shows it (MGI genotypes of one gene; MGI's and uPheno's MP-HPO
mappings, 46% of the mouse annotations mapped by their own term). On the step-by-step bench it proposed the
documented disease in 7 of 84 cases, never before rank 215, and added nothing to the first 10 hypotheses: what the
first hypothesis leaves is not what the gene's mouse shows either.

### The masks

Every place where a person acts on Melampo is a mask: a page on this computer (127.0.0.1 only), in Italian, with
nothing to install beyond Python and one look (`scripts/mask_common.py`). The system's own reading is shown only
after a person has answered, and an answer that teaches Melampo becomes a confirmation only when a second person
confirms it.

| Mask | Start | What a person does there | Where it writes |
|---|---|---|---|
| Sources index (8 November 2026) | `python scripts/sources_mask.py` → `http://localhost:8765` | sees the sources Melampo reads (literature, textbooks, guidelines, terminologies) with how each is reached and its licence; adds, edits or removes a source; switches a source on or off for the disease profiles, with its connector and documents per disease; adds a document by its link (PMID, PMCID, DOI, address) for the diseases it names; adds a book or a document (PDF, EPUB, Word, HTML, text); tries every source on a disease at no cost; accepts or rejects the documents the periodic search found | `data/reference/sources.yml` (through the checks of `memory/sources_index.py`); open PDFs in `data/reference/documents` (versioned), any other PDF in `data/private/pdfs` (never committed) |
| Review (27 November 2026), page of the cases | `python scripts/review_mask.py` → `http://localhost:8766` | lists the cases and whether each is read; opens a case with its identifiers (surname, name, fiscal code, date of birth) | `data/private/cases/<case>/patient.json` |
| Review, documents of a case | the case's page | adds a document (PDF, image, DICOM); sees the identifier check of each; says whether a document is used (yes given when it has no identifiers or the patient's), whose it is (identifiers in contrast) or what it is (no recognised kind); another patient's document is discarded and locked | `documents/`, `review.json` |
| Review, reading | the case's page | reads the case with the documents used and an optional note of the physician | `reading.json`, `graph.json` |
| Review, doubts of the cards | the case's page | answers the doubt of a card (two interpreters read a field differently, only one read the finding, the heading contradicts the part) with a closed answer; then sees what each interpreter read; a second person confirms, a third adjudicates an answer that is none of the interpreters' | `review.json`; the confirmed answers go, de-identified, to the archive of the reading confirmations (`scripts/reading_confirmations.py collect`, `data/private`) |
| Review, questions of the reading | the case's page | answers the questions the reading sends (a term, a structure), with closed answers | `review.json` |
| Review, confirmed diagnosis (28 November 2026) | the case's page | writes the diagnosis (one or two, with the MONDO code when known, proposed from the knowledge by its name) and what confirms it (histopathology, outcome, reference standard, a review blind to Melampo's suggestion; an accepted suggestion is refused); a second person confirms; puts the case into the archive of the confirmed cases, or takes it out | `review.json`; the case's graph, pseudonymised, into FalkorDB (`memory/case_base.py`) |
| Melampo's output on a public sample (9 December 2026) | `python scripts/output_mask.py readings.jsonl test_span.json [--hpo hp.obo]` → `http://localhost:8767` (`--summary`: the bench's numbers) | one report at a time, put to the two people in turn (the second does not see the first's answers): the report's sentences, then every card Melampo's one procedure wrote (`sample_reading.py`, workflow `sample-reading`) -- words, finding, state, when, whose, site, value, category, code, the fields the two interpreters did not agree on -- each answered right, wrong (which fields) or doubt, and whether a finding the report states has no card. Two equal answers confirm and the report leaves everyone's list; a third person decides between two. Against automation bias two hidden checks: in one report in three a card of another report is put in (whoever calls it right has not read the report: their answers on it do not count), and the first labeller's labels written before the reading send to a third person a confirmed card they contradict and a report called complete where a labelled finding has no card. A mask apart from the review mask because it serves a bench (the flow does not import the measures); the reports' text is read from its file on this computer and written nowhere | `data/gold/<set>/output_review.json` (ids, names, answers, the fields named wrong); what a person writes in words in `data/private/output_review_notes.json`; `evaluation/output_review.py` |

The command line does the same for whoever has no browser: `scripts/case_base.py` (archive of the confirmed
cases: add, list, similar, remove, anonymised export), `scripts/reading_confirmations.py` (archive of the reading
confirmations), `scripts/sources_index.py` (sources).

## 7. Decisions

Short form; the full records are in the tag `docs-archive-2026-11`.

| Date | Decision | Still valid |
|---|---|---|
| 2026-09-26 | Imaging: each abnormal region isolated and described by size, shape, density; report↔image discrepancy out of scope | yes |
| 2026-10-02 | Vector and concept store is FalkorDB, not Weaviate | yes |
| 2026-10-02 | Imaging chain: VoxTell → geometry → pairing → graph nodes | yes |
| (RLM record) | Retrieval is recursive navigation over the governed memory, with named primitives and no code execution, depth 1 | no: never run on a case, removed on 30 December 2026 |
| 2026-12-30 | What is in contrast is read again by the two interpreters of every text; no other pair of models, no search of its own | yes |
| (diagnostic engine record) | The model ranks diagnoses; the graph says what each rests on; a deterministic calibrator decides whether a result may leave | yes |
| (hypothesis stream record) | Hypotheses are found in the graph, not written by a model; isolated from the evidence path | yes |
| 2026-10-12 | Deterministic only where the vocabulary has the exact match; otherwise the reader and a model read | yes |
| 2026-10-14 | Option b: several roles may be true together; reader and model must agree on what changes the outcome; a person on contradiction | yes |
| 2026-10-30 | Narrative reader and image interpreter run in ingestion | yes |
| 2026-10-31 | The landmark role; the finding owner decided by reader and models together | yes |
| 2026-11-02 | No label chosen from an ordered list: claims with copied words; the reader checks with ontologies and grammar, never with word lists made for cases | yes |
| 2026-11-04 | A measure is compared with a reference value from a cited source, never with what a model remembers; paragraphs, not chapters, of the sources; for research open literature and Radiopaedia | yes |
| 2026-11-07 | Selective recall: a word is read first in the context of the report (its structure, its section, its conclusion); a sense of another species is never recalled; where a name has a sense of the body formed and one of the embryo, the embryo's is recalled only in a report about development (9 November 2026). One finding may hold several places, and several findings one place | yes |
| 2026-11-07 | The principle of doubt: what is not certain stays in the diagnostic path as a finding in doubt, with every reading beside it, closed by the conclusion, the reader's unambiguous knowledge (HPO, PATO), other reports, the history or a new exam; certain when two sources of different mechanism hold it; a person only for a discordance of the document; every error share under 2% | yes |
| 2026-11-08 | The pathologist's diagnosis is given to its finding with its TNM, grade, margins, nodes and markers; the clinical information of a pathology report is the question, the material where the sample comes from; an item is given only where it certainly belongs (its line of the diagnosis, or the one structure the diagnosis names), otherwise it stays with the report and says why | yes |
| 2026-11-08 | A reference value holds because its source says it: a row is verified when the words it cites are found on its page, word for word; no status rests on a person's memory, a radiologist's included; the sources are indexed with how each is reached, updated every week by the project's search and by hand through a mask | yes |
| 2026-11-09 | The structures of the embryo are not excluded beforehand: a name with one sense keeps it ("trophoblast"); a name with a sense of the body formed and one of the embryo ("aortic arch") recalls the embryo's only in an obstetric, fetal or pregnancy report | yes |
