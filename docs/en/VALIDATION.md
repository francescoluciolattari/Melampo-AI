# Validation and data lineage

*English · [Italiano](../it/VALIDATION.md) · as of 13 December 2026*

What Melampo claims is what its probes measured, on samples nobody tuned the system on, against criteria
written before the run. Today nothing is certified: the gold set of the radiologists is not yet labelled, and
the labels used so far are written by one labeller (Claude) and wait for a radiologist's review.

## 1. Method

1. **A fresh sample for every measure that counts.** Reports already seen during development never count again:
   each sample is drawn with its own seed and excludes every report of the earlier samples
   (`scripts/owner_probe.py sample --seed …`).
2. **Labels before any reading.** The labeller sees the sentence, the marked words, the linked class and the
   exam, never the readers' answers. Doubtful labels end with "?" and go to a radiologist.
3. **Criteria before the run**, in this file or in the pull request that adds the probe.
4. **A change that fails its criterion is switched off**, and the result is written here. A run that loses more
   than 5% of the model answers (`lost_answers`) does not count.
5. **No tuning toward the reference.** A sample used to find an error becomes development data; the fix is
   measured on the next fresh sample.
6. **Two readers that must agree.** A deterministic reader and the language models; two models count as one
   stream; a person decides on contradiction. Agreement is measured on what changes the outcome.
   In the one procedure of reading (25 November 2026) the two interpreters fill one card each, and the cards
   are compared field by field, as two reviewers compare their extraction: a field read differently is a doubt.

## 2. Data lineage

Texts of public corpora are never committed: only labels, seeds and the scripts that draw the samples. The
licence and status of every external asset (ontologies, corpora, model weights) are in
[`melampo-assets.yaml`](../../melampo-assets.yaml); Python packages are in [`uv.lock`](../../uv.lock) and in the
generated [SOUP list](../registers/soup.md).

| Source | Used for | In the repository |
|---|---|---|
| PARROT v1.0 (radiology reports in several languages, with English translations; CC BY-NC-SA 4.0) | finding owner, statement and claim samples; HPO samples | labels in `data/gold/*_2026-1*` |
| E3C (Italian and English clinical cases) | silver gold set, role probe | labels in `data/gold/silver_2026-10-12` |
| IU X-ray and Rad-SpRL (spatial roles, CC BY 4.0) | role probe, landmark role | labels in `data/gold/rad_sprl_2026-10-12` |
| CRAFT, MedMentions | external check of the linker | the MedMentions test split is frozen: `data/linking/frozen_test_split.json` |
| MSD Task06 Lung, LIDC-IDRI | imaging probes on Kaggle | notebooks in `notebooks/` |
| CT-RATE (chest CT reports, CC BY-NC-SA 4.0, gated on Hugging Face) | the ctrate samples of the readers and the second labeller; the sentences of the verified examples the interpreters were given from 12 to 13 December | labels in `data/gold/ctrate*`; the texts drawn in the run (`scripts/ctrate_samples.sh`) |
| RaTE-NER, Radiopaedia test set (sentences of radiology reports of every body part and modality; CC BY-NC 4.0, the cases Radiopaedia's CC BY-NC-SA) | the public sample of the one procedure's whole output (8-12 December 2026) | labels and answers in `data/gold/rate_radiopaedia`; the file downloaded in the run, its sha256 checked |
| HPO, MONDO, DOID, LOINC, CIPI, ICD-9-CM; UBERON, PATO | reading, linking, graph | DVC pins in `data/*.dvc`; UBERON and PATO downloaded by the workflows at their latest release |

**Samples of the finding-owner question** (all English PARROT items, 200 each unless said):

| Sample | Seed | Excludes | Labels | Status |
|---|---|---|---|---|
| HPO development | default | — | `data/gold/hpo_silver_2026-10-31` | seen |
| HPO held out | 2026103102 | HPO development | `data/gold/hpo_heldout_2026-10-31` | seen |
| owner (209 items, 9 Italian) | 20261101 | both HPO | `data/gold/finding_owner_2026-11-01` | seen |
| statement | 20261102 | the above | `data/gold/statement_2026-11-01` | seen |
| claims | 20261103 | the above | `data/gold/claims_2026-11-02` | seen |
| claims2 | 20261104 | the above | `data/gold/claims_2026-11-02b` | seen |
| claims3 (174 items) | 20261105 | the above | `data/gold/claims_2026-11-03` | seen |
| claims4 (121 items, up to 16 per structure) | 20261106 | the above | `data/gold/claims_2026-11-04` | seen |
| ctrate (200 items, CT-RATE chest CT) | 20261107 | — (another corpus) | `data/gold/ctrate` | **fresh, labelled with the convention, not yet run** |

## 3. The gold set of the radiologists

The certificate the project aims at: "error ≤ 1% on accepted links, 95% confidence" (Clopper-Pearson: 299
accepted links with 0 errors, 628 with ≤ 2, 1,049 with ≤ 5, 1,941 with ≤ 12). Target: 2,000–2,300 mentions from
real pseudonymised reports, one mention per report, two radiologists labelling blind and alone, a third deciding
the disagreements, the set frozen once labelled. How to label is in the
[radiologists' guide](RADIOLOGIST_GUIDE.md); the commands are `scripts/gold_set.py sample | check | agree | merge
| evaluate`. After go-live, a blind 2–5% sample of accepted links keeps the bound up to date.

### The labelling convention (6 November 2026)

Until the radiologists label, the samples are labelled by one labeller (Claude). Doubtful cases are decided by
written rules, each with its source, not by the labeller's judgement of the moment; the rules are fixed before a
sample is labelled and never corrected by looking at the models' answers.

| Case | Rule | Source |
|---|---|---|
| a variant (accessory spleen, Riedel's lobe) | a variant HPO holds as a phenotype of a structure is a finding of that structure | HPO (e.g. HP:0001747) |
| mesentery, parietal pleura, lobar bronchus | a structure is part of another only if UBERON says so (`part_of`) | UBERON |
| what the referral or the clinical question says | an indication, never a current finding | the report's sections (LOINC 18785-6) |
| an embolization, a resection | a procedure: history | — |
| an implanted valve, a tube, a stent | a device, even when "its shadow is seen" | — |
| "at the level of", "in the projection of" | they place, unless the sentence says the structure is touched | Rad-SpRL spatial indicators |
| "may", "cannot be excluded", a differential (7 November 2026) | the doubt of the report: the finding with the claim `uncertain` (`finding+uncertain`), kept in the diagnostic path | the principle of doubt |
| "consistent with", "compatible with" (11 November 2026, until then read as certain) | an uncertainty of level high, more than 90%: `finding+uncertain_high`; any lower level ("probably", "suspicious for", "possibly", "?", "in favor of", "may") is `uncertain` | Panicek and Hricak, AJR 2016;207:2-3 |
| "nonspecific", "cannot be characterized", "as far as can be observed", "in favor of the heart", "slight" (11 November 2026) | not an uncertainty: what is seen is stated, its nature is open (undetermined), the exam's limit, an attribution, a degree | the sentence states what is seen |
| alternatives joined by "or", a condition ("if there is"), "to be evaluated for", "considered" (11 November 2026) | an uncertainty, below high | BioScope (Vincze et al. 2008): "or" a speculation cue, "cannot be excluded" a speculation, not a negation; ConText (Harkema et al. 2009): hypothetical |
| an approximator ("approximately", "about", "-like", "slight"), a source ("according to", "when evaluated together with US, it was understood that"), a change in time ("stable", "new", "decreased") (11 November 2026) | not an uncertainty: approximators change what is said, not the commitment to it; a source says where the knowledge comes from; time is apart | Prince, Frader and Bosk 1982 (approximators: adaptors, rounders; shields: plausibility, attribution); Hyland 1996 (attribute and reliability hedges); FactBank (Saurí and Pustejovsky: factuality is a source's commitment); ConText (temporality) |

A label that the rules still leave open is marked "?". **The criteria are computed on the items without "?"**
(`by_set.<sample>.criteria.without_doubt`); the "?" items are reported apart, with their outcome
(`criteria.all`, `claims_kinds.for_a_radiologist`).

### The principle of doubt (7 November 2026)

What is not certain is not a question for a person, who knows no more than the report says: it stays in the
diagnostic path as a **finding in doubt** (verdict `doubt`), with every reading beside it, never set aside. Other
reports, the history or a new exam may close it later; within the report, the conclusion or the reader's
unambiguous knowledge (HPO, PATO) may close a doubt of reading. A finding is certain when two sources of different
mechanism hold it: the two models agreeing (one stream) and the reader not contradicting them, or one model's
reading confirmed by the conclusion or the reader. A person sees only a **discordance of the document**: the
context and the sentence (a finding read in the referral), the sentence and the conclusion, "its" pointing to
another organ, a measure and its cited reference. The doubt the report itself states is kept with the finding
(`clinical`); our reading never closes it.

The kinds of doubt: `reading` (the models read differently), `state` (a model cannot tell it from the usual),
`site` (a reading gives it to another structure: it stays where the linker put it), `one_reading` (one answer
only), `reader` (the reader reads it otherwise than the models), `clinical`.

## 4. Results

Newest first. Detail of each run: the document named in the last column, in the tag `docs-archive-2026-11`
(path `docs/linker/…`) or in the pull request.

| Date | Question | Result | Decision | Detail |
|---|---|---|---|---|
| 2026-12-25 | The judges on coding-bench's discordances, blind, with 300 hidden controls (criterion fixed before: agreed wrong verdicts on the controls under 2%) | Controls: 1 wrong in 298 agreed (bound 1.6%); discordances 33 Melampo, 7 gold, 11 doubt; codes 18 wrong in 1,017 (bound 2.6%): exact names 1.6%, choice among candidates 7.2% | **Judges count**; the coding does not pass 2%: the choice among candidates measured on the diagnosis next | `scripts/coding_bench.py` judge |
| 2026-12-24 | The interpreters choose the term (`PROPOSE_TERMS`), coding-bench on ID-68 and GeneReviews (criterion fixed before: wrong codes under 2%, more correct than without) | 1,218 mentions, 3.61 USD: with 983 correct, 55 wrong (bound 6.6%); without 966, 51 (6.3%); the 21 named terms 17 correct, 4 wrong | **Not adopted**, code removed (patch in the notes); the coding in place does not pass 2% against this gold either: discordances to a person's review | `scripts/coding_bench.py` |
| 2026-12-20 | The opposite direction of the case's labels, on corpora not seen (criterion fixed before: 500 codes, under 2%) | 500 codes: 2 wrong or false in 826 codes, bound 0.76%; coverage 66% | **Adopted** (`CASE_LABELS_FINDINGS`) | `reasoning/case_diagnosis.py`, `scripts/case_label_bench.py` |
| 2026-12-20 | published-cases: coverage, without circularity | 837 cases, 60 rejected (the presentation states the diagnosis), 191 with a profile; the 837 articles' PubMed ids cited by no HPO annotation (0 lines removed) | Estimate before any paid run | `scripts/published_cases.py` |
| 2026-12-19 | The case's own labels on corpora not seen (criterion fixed before: wrong and false matches under 2%, 95% bound) | ID-68 (866 mentions, 68 notes) and GeneReviews (352 mentions, 10 chapters): 1 wrong in 866 codes (a gold error: developmental dysplasia of the hip annotated as global developmental delay), no false match, bound 0.55%; coverage with the right term present 65%. GSC+ (seen) 0 in 1,350 | **Adopted** (`CASE_LABELS`). No bench changes: every manifestation of the curated library has a code; it acts on what texts add | `reasoning/case_diagnosis.py`, `scripts/case_label_bench.py` |
| 2026-12-19 | The HPO linker without a model, on GSC+ (criterion fixed before: each stage under 2%) | exact 968 links, 25 wrong (3.6%, mostly older terms chosen by the curators); variant 364, 9 wrong (4.3%, the plural changes the meaning); contained 133, 64 wrong (55.6%) | **Not adopted**, code removed (kept as a patch in the notes) | `claude/linker_hpo_non_adottato_2026-12-19` |
| 2026-12-19 | The research partition, first run (3 missed cases with 5 competitors each, index sources only) | 4.75 USD for 5 diseases, 34 texts, about 0.14 USD a text; four reviews of Niemann-Pick type C read for type A (Europe PMC drops the one-letter word): corrected for every review, a text is read for a disease only when its title names it; 32 of 168 text-only manifestations with an HPO code; the competitors gain too | Spending stopped: the fair measure on 40 cases would need about 250 USD | `scripts/disease_review.py`, `scripts/research_profiles.py` |
| 2026-12-18 | The candidate from LIRICAL on every disease of the store (388 cases, runner, paired with a run of the code before) | An annotation without a frequency weighs at 100% when its finding is present. Strict: first place 47 to 54 (17 gained, 10 lost, p 0.25), first 5 69 to 81 (17/5, **p 0.017**), first 10 95 to 100 (13/8, p 0.38), first 20 124 to 135 (16/5, **p 0.027**). By class: first place 118 to 136 (41/23, **p 0.033**), first 3 158 to 177 (34/15, **p 0.009**), first 5 175 to 201 (35/9, **p 0.0001**), first 10 226 to 241 (25/10, **p 0.017**) | **Adopted** (the criterion of 16 December: the first 5, paired, significant). A disease known mostly from OMIM, whose annotations give no frequency, now gains from the findings its profile names | `reasoning/likelihood_ranking.py` |
| 2026-12-18 | Why not 100% within the first 10: where each case is lost, and three measures | 40 cases with the knowledge present: 8 within the first 10 after the exams; 8 lost on the subtype (the series within the first 10: only the gene tells them apart); 13 on information not gathered (with every feature of the case they would be within the first 10; the presentation had a median of 1 feature); 11 on the ranking even with every feature (few common features, or the disease's annotations without a frequency weighing nothing). Step 5, second run (69 cases read by both interpreters, 1.93 USD in all): first 10 18 and 20, first place 4 and 3, first 5 14 and 12 -- no gain. Exams by organ system (the gatekeeper reveals every recorded finding of the system of the sign asked, HPO's systems): 61 cases, no gain | Step 5 and the exams by organ system **not adopted** (step 5's code removed on 20 December 2026, kept as a patch in the notes). A candidate: an annotation without a frequency weighs at LIRICAL's default (100%) when the finding is present (never when absent; the background too). With every feature, 84 cases: first place 5 to 9, first 10 19 to 21, class first place 16 to 22, class first 10 39 to 45 (7 gained, 1 lost, p 0.07) -- every rank the same direction, none significant yet: measured next on every disease of the store (free), adopted only if significant | `reasoning/likelihood_ranking.py` |
| 2026-12-17 | Step 5, first run (40 cases, 0.81 USD) | Top 10: path 8, fused 11 (3 gained, 0 lost, p 0.25); top 5 5 to 7; top 3 2 to 4; top 1 1 and 1; top 20 13 and 13. Criterion not met: not significant. But Nemotron gave no usable order in 21 of the 40 cases (Muse in none), so in half the cases the fusion had one interpreter; and 40 cases cannot show a gain of fewer than 6 cases without a loss | Before deciding, declared before the next run: each call records why it ended; the free interpreter gets twice the room (it costs nothing); a case read with an interpreter that failed is read again; the bench extends to every disease of the store (`limit=0`), the same criterion on all the cases with the knowledge present, and the cases read by both interpreters reported apart | `scripts/differential_reading.py` |
| 2026-12-17 | Step 5, the differential read as the best diagnostician reads it (criterion fixed before the first paid run) | On the cases with the knowledge present, after the exams, the first 20 hypotheses go with the whole case to the two interpreters (Nemotron free, Muse paid; a public corpus): each orders them all, weighing how the findings fit together, the onset, the sex, the absences, citing facts by id, adding no hypothesis and no fact; Nemotron as devil's advocate against the leading one; reciprocal rank fusion (k 60) of the path's order, the two orders and the advocate's alternative. Workflow `differential-reading`: `mode=estimate` prices every prompt and asks no model; `run` within 5 USD a run and 33 USD for the whole step | Criterion: the documented disease within the first 10 of the fused order more often than of the path's (paired, McNemar p < 0.05), the first place not worse. Else not adopted | `scripts/differential_reading.py` |
| 2026-12-17 | The cases with the knowledge present (defined before reading the ranks) | The coverage of a case: the share of its observed features that its disease's leak-free profile describes (the same term, one below or one above). Over one half: knowledge present -- 40 of the 84 cases. Read on the last runner run (unchanged ranking): **knowledge present**, before the genetic test strict top 10 8 of 40, class 16; at the end top 10 **40 of 40**, top 1 29. **Knowledge missing** (44): before the genetic test strict top 10 0 of 44, class 14; at the end top 10 42 | Every result of `sequential-cases` reports the two strata (`knowledge_present`, `knowledge_missing`). The reasoning before the genetic test is measured on the first; on the second no reasoning can reach a disease known only from the case's own report | `scripts/sequential_cases.py` |
| 2026-12-17 | The patient in context: the age at onset | The patient's onset class (the disease's onset as the case records it, else the earliest onset of its features; an age by HPO's definitions of the classes) weighed as one more ratio, P(onset class \| disease) from the leak-free HPO onset annotations (4,063 diseases) over its mean in the library. Step-by-step bench, 84 cases, 61 with an onset: after the exams strict top 10 8 and 8 (3 gained, 3 lost), class top 1 11 to 7, top 10 30 to 32; final top 1 49 to 46, top 10 82 to 81. No gain, not significant either way | **Not adopted**, code removed (kept as a patch in the project's notes). A disease whose onset annotations came from the case's own publication has none here, while its rivals have theirs: the context weighs against the missing knowledge | -- |
| 2026-12-17 | The intuition engine on two diseases in one patient (`scripts/dual_cases.py`, fixed before the run) | 42 cases, each two phenopackets of the draw joined. Both diseases within the first 20: 0 with the pairs, 0 without; a pair of the intuition engine in the ranking in 1 case. Salience corrected first: an observation the first hypothesis "explains" with a ratio <= 1 (a general term, or a sign no more frequent in it than in another disease) is explained in name only and is salient (`Ranked.support`) | The bench is kept: it measures the pairs where they matter. Here, too, each disease's leak-free profile lacks what its case shows, so neither disease is near the top and the pairs have nothing to join | `reasoning/likelihood_ranking.py`, `reasoning/lateral_intuition.py`, `scripts/dual_cases.py` |
| 2026-12-17 | The branch by orthologue, last try: result | uPheno's and MGI's mappings: 3,107 MP terms, 106,051 of 231,739 mouse annotations mapped by their own term (46%), 8,004 diseases with a mouse. After the exams: first 10 hypotheses or first 10 proposals 8, the hypotheses alone 8 (no gain); the branch proposed the documented disease in the same 7 cases, never before rank 215 | **Removed** (the code is kept as a patch in the project's notes). The translation was not the cause: what the first hypothesis leaves is not what the gene's mouse shows either. The lateral branch by analogy of mechanism, by family and by orthologue, measured and not adopted | -- |
| 2026-12-17 | The branch by orthologue, first run and last try | First run (84 cases; 16,639 mouse genes, 7,903 diseases with a mouse, 79 of the 84 documented): after the exams, first 10 hypotheses or first 10 proposals 8, the hypotheses alone 8; the branch proposed the documented disease in 7 cases, never before rank 209. The hand-curated mappings cover 1,004 MP terms: most mouse phenotypes reached HPO only through general terms, so nearly every mouse "explained" something | Last try, same criterion: the mappings of MGI (hand-curated and lexical) and of uPheno (logical, cross-species: directly or through the same species-neutral term), 2,836 MP terms here before MGI's lexical set; the run reports how many mouse annotations map by their own term. If it fails, the branch is removed | `reasoning/ortholog_analogy.py` |
| 2026-12-17 | The lateral branch by analogy, second form: by orthologue (criterion fixed before the run) | For what the first hypothesis leaves unexplained, the diseases whose gene's mouse (MGI, genotypes of that one gene) shows it, through MGI's hand-curated MP-HPO mappings (exact, close, broad; an unmapped MP term takes its nearest mapped terms above it), by the information content of what it accounts for. Built and tested here; the mouse data are read on the runner (workflow `sequential-cases`, input `branch=mouse`) | Criterion: on the step-by-step bench, after the exams, the documented disease reached by the first 10 hypotheses or the first 10 proposals of the branch more often than by the first 10 hypotheses alone, paired (McNemar, p < 0.05); else not adopted. Reported: the branch alone, the cases with mouse data, the counts of what was read | `reasoning/ortholog_analogy.py`, `scripts/sequential_cases.py` |
| 2026-12-17 | The lateral branch by analogy, first form: by family (the owner's decision: a generator of hypotheses, parallel and apart) | For what the first hypothesis leaves unexplained, the families of an OMIM phenotypic series whose illness script accounts for it. First script (each term at the highest frequency of any member): a family of a hundred members explained everything. Second (the members' mixture): on the step-by-step bench, 57 cases, 44 in a family, the documented disease's family proposed at all in 2 (ranks 4, 9) | Not adopted, code removed (kept as a patch in the project's notes): what the first hypothesis leaves is what the case's publication described first, and the siblings lack it too; the family is already reached through the ranking (class within the first 10 in 19 of the 57). Next form: by orthologue in model organisms (MGI, ZFIN, uPheno) | -- |
| 2026-12-17 | The intuition engine reconnected as designed (Frank's "Rete di Salienza e DMN", 28 November; the loop of 16 December) | It ran before the whole library was ranked, so its "best explanation" was the rapid part's, its singles were already ranked, its pairs entered only as separate diseases, and it weighed with an older background | It receives the ranking: salient is what the first hypothesis leaves, the singles are the ranked ones (none scored twice), it weighs with the ranking's background and rules, and an accepted pair enters the ranking as one hypothesis. Step-by-step bench, 84 cases, here: the same ranks as before the reconnection in 60 of 61 cases compared (Mendelian cases: pairs rarely apply); with rule 2, after the exams class top 10 30, top 20 41; final top 1 49 (class 68), top 10 82, top 20 83. Exams chosen among the 95% credible set only: measured on 53 cases, no gain (1 better, 3 worse), not adopted | `reasoning/lateral_intuition.py`, `reasoning/case_diagnosis.py`, `reasoning/next_exam.py` |
| 2026-12-16 | Where to start before the genetic test: three measures | (1) of the 863 features observed in the 84 cases, the documented disease's leak-free profile accounts for 347; of the 476 left, 333 are in its full profile, i.e. known only from the case's own publication; 40 were more general than a manifestation of the profile and weighed the no-match ratio; (2) the lateral part of the intuition engine changes no rank in 84 of 84 cases (since every profile sharing a feature is ranked, its singles are already there; its 28 pairs are not ranked as pairs) and takes most of the time of a case; (3) with every feature known the class is within the first 10 in 41 cases, after the exams asked in 29 | LIRICAL's rule 2 adopted (an observation more general than a manifestation: max f below it over its background): top 3/5 strict 7/8 to 13/15, by class 21/23 to 27/32 (paired top 5: strict 8 gained 1 lost, p 0.039; class 10/1, p 0.012); class top 10 41 to 39 (4/6, p 0.75). The intuition engine to be rebuilt on what it adds | `reasoning/likelihood_ranking.py`, `reasoning/case_diagnosis.py` |
| 2026-12-16 | The correction run (each observation once), read case by case | Top 1/3/5 4/7/8 of 84, the class of the disease 14/21/23; the first-ranked diseases left 0.5 observations unexplained on average, the documented 5: profiles with a general term ("Phenotypic abnormality", written literally by a few) explained every observation, and the term looked rare; "no focal seizure" was read as the absence of every term above it | The true-path rule of the ontology in the background and in the absences (as LIRICAL and HPO's excluded terms); LIRICAL's rule 4 (common ancestor) measured and NOT adopted (class top 1 from 4 to 1 on the first 30 cases). Reproduced on this machine identically to the runner before the change (39/39 cases): top unchanged, the documented disease higher in 37 cases and lower in 17 (class 42/18) | `reasoning/likelihood_ranking.py`, `clinical/manifestation_state.py`, `reasoning/case_diagnosis.py` |
| 2026-12-16 | The whole library ranked: worse at the top | Top 5 from 17 to 9 of 84 (p 0.02): one finding counted once for each manifestation it made present (a term and its ancestors) | Each observation counts once, its strongest contribution (as LIRICAL); the rows say what the odds rest on | `reasoning/likelihood_ranking.py`, `scripts/phenopacket_cases.py` |
| 2026-12-16 | The October path against the diagnostic path on Phenopacket Store | 84 published cases with a profile: paired top 5, 7 found only by case_diagnosis, 0 only by the October path (p 0.016); the diagnosis missing from the candidates in 66 of 84 | The October path removed with every file and reference; every profile with a manifestation of the case ranked (`add_library`); the next exams computed in one pass (from minutes to seconds on 10,600 profiles) | `reasoning/case_diagnosis.py`, `reasoning/next_exam.py`, `scripts/phenopacket_cases.py` |
| 2026-12-15 | What was invented or counted only keys, and the diagnostic loop | The empty memory returned three made-up items of evidence (fixed grounding 0.58/0.46/0.5) that the fast part ranked as candidate_1..3; the four "areas" counted dictionary keys; the exams to propose were the not-assessed manifestations of the first three diseases (a number chosen by hand) | Made-up evidence removed (R11 controlled): an empty memory says so; areas, specialists' signals and visual imprints removed; the next exams by expected information gain over the ranked hypotheses, the loop says why it stops; the read findings reach the rapid part; the evaluation on published cases has its workflow and its criterion (§5) | `memory/retriever.py`, `reasoning/next_exam.py`, `scripts/published_cases.py` |
| 2026-12-15 | The output review on 50 Radiopaedia reports never seen by a correction (start=60, 30 reports, and start=90, 20, as the criterion of 150 cards asked; 2.34 USD) | 188 cards: 174 right, 3 wrong, 1 minor, 7 doubts, 3 pending; no problem missing; the 26 cards put in on purpose all caught. **Not two independent people**: A and B gave the same answer on all 186 cards of the reports, and many answers followed Claude's explanations -- a development consolidation by one person, guided. The three "wrong", read again with both interpreters' answers: "without particular lobar predominance" read as a lobar predominance absent (right); the name of the exam, "CT angiography head-neck", as an exam (right); "no adnexal lesions" and "effaced by the adnexal lesion" in the same report, both read right (the report contradicts itself). Found: a sentence with an invisible character where a word is missing (RaTE-NER), duplicates, a direction ("deviated to left") kept out of the side as designed | the owner confirms the one procedure as the project's reading (15 December 2026); the patient's reading now gets the knowledge the benches read with (the manual, the atlas with MELAMPO_UBERON); a report that states a finding present and absent, and a sentence with an invisible character, are doubts for a person (on 260 reports: 3, all true contradictions); whether it is a problem, read differently, stays in the path. The measure with a second, independent person is still to do; the same day the reader before the one procedure was removed (the finding owner, the claims, the owner and HPO probes, the readers' adapters): its rows above are history | `reading/checks.py`, `data/report_reading.py`, `reading/anatomy.py` |
| 2026-12-14 | The question "is it a problem for the patient" on the 60 Radiopaedia reports of development (start=0; Nemotron free, 3.35 USD for Muse) | 321 cards: 213 yes, 53 possible, 55 no. Every agreed "no" is normal, a variant, an artifact or a benign incidental finding (Nabothian cysts, fetal lobulation, a CSF pulsation artifact); the 39 disagreements (12%) are real clinical splits (incidental spina bifida occulta, degenerative change, borderline heart size) and became "possible" as declared. The CSF flow artifact read as a lesion by both on the 11th is now a card of one interpreter (a doubt); no code of a sign given to what it points to | development: the review of two people on 30 reports never seen (start=60) is next; the estimate counts the question (+43%) | `sample-reading` |
| 2026-12-14 | What counts in a reading (the owner's decision, after the 35 reports read without examples: "a problem for the patient, not a box") | on the CT-RATE cards of 13-14 December, 1008 of 4106 affirmed cards were normal or physiological, and every affirmed card entered the case as a finding to explain (the unexplained findings, the lateral cycle): noise for the diagnosis. The bench `one-bench` counted the boxes of the reader before (device, aside, whose a structure is), not what changes something for the patient | a case's card says whether it is a problem for the patient (yes, possible, no; two readings that differ give possible), in place of pathological/physiological; only problems and possible problems are findings to explain; the output review counts only what changes something for the patient (GREEN, Ostmeier et al., Findings of EMNLP 2024: only clinically significant errors), minor errors apart; criteria: no card wrong for the patient, no problem missing, at least 150 cards, 95% bound under 2%. `one-bench` archived; the review of two people on 30 reports never seen is the bench | `reading/card.py`, `clinical/case_graph.py`, `evaluation/output_review.py` |
| 2026-12-14 | The first 40 of the 90 reports of ctrate10 not yet seen (77 items without a label's doubt; Nemotron free, 4.85 USD for Muse) | asides attached 4 of 6: three were cards read right counted wrong by the bench's rule (lymph nodes placed at the carina, the spinal canal at T7-T8; an abscess placed "adjacent to" the stomach in the card's words, its site without them), corrected before the rest is read; findings set aside 1, uncertainty lost 2, given 3, to be read one by one with their sentences; "evaluated in favor of" read as stated again | no verified examples given to the interpreters any more (the owner's decision: the reading must be contextual and semantic on any report; the examples were chosen for the whole report and led both the same way); the manual says, with its sources, that an interpretation the writer offers as their own is uncertain whatever its words. The bench's rule is fixed from now on; the remaining 50 reports are read after | `scripts/one_bench.py`, `data/reading/manual.md` |
| 2026-12-13 | Does the one procedure read CT-RATE as the reader before did (ctrate10, 300 items labelled on 8 December before any reading)? Criteria of ctrate9, fixed before: every error share under 2% with its 95% bound, at most 2% of the items lost; which cards are about an item declared in `scripts/one_bench.py` before the run | running (workflow `one-bench`). 65 reports read on 13 December (about 15 USD) are development: 2 reading errors (a site folded into another finding; "interpreted in favor of" read as certain by both); the first corrected in the agreement, the second left to the measure (a word list in the directive, with an example from these reports, would teach the answer, not the reading); 6 errors of the counting rule, corrected. The measure is the other 90 reports (about 163 items, read after the corrections; none wrong gives a bound of 1.8%), with Nemotron by its free variant and no question of the codes (about 8 USD, Muse only) | if every criterion passes, the reader before (`finding_owner`'s reader, the claims) is removed and what the procedure uses of it (the atlas, the uncertainty chosen by measure) is kept; if not, each error is read one by one and the reader before is run on the same sample | `scripts/one_bench.py` |
| 2026-12-12 | The Kintsch reader as knowledge of the two interpreters (the owner's decision): the manual, the atlas, verified examples (each interpreter its own), the reader's checks after the agreement | to run: the same 60 reports, read again (`sample-reading`, `start=0`, `knowledge=true`), analysed as development card by card against the first run | what is given is knowledge that holds whatever the text says, never a reading of it; the checks were tried on the 310 cards of the first run before any new reading: 1 side wrongly agreed emptied ("convex to the right"), 3 sides "both" read from a plural emptied (doubts: "ribs" are many on one side, so a plural does not write the sides), 0 values (the "15x" is now no value by the card's own rule); two checks that can be wrong left out (the assertion detector's scope 3/3 false, the site in the text 29/29 false). The atlas on the 60 reports gives 32 facts in 21 reports (26 distinct), each the organ of a named part as UBERON has it (caudate lobe: liver; uterine fundus: uterus); three follow UBERON where a radiologist may not ("large bowel" is UBERON's colon, so a part of the large intestine; the costophrenic angle a part of the diaphragm; the meniscus of a joint), listed for the owner to check | `reading/knowledge.py`, `reading/checks.py`, `scripts/ctrate_samples.sh` |
| 2026-12-11 | The first run of the whole output (workflow `sample-reading`, the first 60 reports of the RaTE-NER Radiopaedia draw, 310 cards), reviewed by two people on 2 reports and analysed by Claude on all 60 **as development**: a model judging models shares their blind spots and Claude's labels are the hidden check, so it is not the bench of the row of 9 December | no finding invented (0 of 310 cards without words of the text), hardly any omitted; wrong and confirmed: 3 ("convex to the right" read as the right side; "15x" read as a value of 15 "x"; a mass-like appearance the text explains as CSF flow read as a lesion); duplicates in 20 reports (one interpreter's whole and the other's parts both kept); 17 states left empty, 9 of them hedged findings Nemotron read as stated; 6 normal structures missing written in opposite ways; 58 sides deduced from the anatomy left as doubts; 33 cards of 310 with a code | corrections declared after the run, universal (ARCHITECTURE, "One procedure of reading"): parts and a descriptor more or less in the look at the other's findings, the same words read once by each, the uncertainty as measured on 14 November 2026, and the directive (sides as written, absence, artifacts, a dimension cut off). Next: the same 60 read again, analysed as development; then the review of two people with the criteria of 9 December on **reports never seen by a correction** (from the 61st of the draw, `start=60`). The codes: to be understood from the questions of the run | `reading/agreement.py`, `reading/prompt.py`, `reading/card.py`, `scripts/sample_reading.py` |
| 2026-12-09 | Melampo's whole output on reports of every body part and modality, confirmed by two people: the one procedure of reading (`reading.read_text`, interpreters Nemotron 3 Ultra and Muse Spark Open with reasoning) on 60 reports of the RaTE-NER Radiopaedia draw (about 130 sentences: the sentences the test set keeps of each case; since 11 December the reports never seen by a correction, from the 61st), workflow `sample-reading` (budget 5 USD, estimate about 4 USD from the cost per call measured on ctrate9) | to run | **Criteria, fixed before the run:** in the output mask (`scripts/output_mask.py`) two people confirm every card and say whether a finding is missing; on the cards confirmed, **every card right (100%)**, **no report confirmed incomplete**, at least 150 cards decided and the 95% upper bound of the share wrong (wrong cards plus incomplete reports) under 2%. Doubts confirmed by two people are reported, not counted. A card's answers count only from people who did not call right the card of another report put in (one report in three); a confirmed card the labels written before the reading contradict, and a report called complete where a labelled finding has no card, are decided by a third person. If the criteria are not met the reading stays as it is and each error is a correction to make, said | `scripts/sample_reading.py`, `evaluation/output_review.py`, `data/gold/rate_radiopaedia/output_review.json` |
| 2026-12-09 | Why the question changed: from "is the reference's type of these words right?" to two people confirming Melampo's whole output (the owner's decision) | -- | a label on a few words judges in part the reference's own labelling rules (is "lumbar region" Anatomy or Abnormality?), which Melampo is not measured on, and measures one field of one finding; the whole output is what goes into the graph. Confirming an output already written invites automation bias (Goddard et al., JAMIA 2012; Lyell and Coiera, JAMIA 2017), above all on omissions: hence the two hidden checks. The answers given on 8-9 December on the reference's type are kept (`reference_review.json`) | `evaluation/reference_review.py` |
| 2026-12-08 | A second public reference beside CT-RATE, of every body part and modality, while PhysioNet's credentialing is redone (rejected on 8 December): the human-labelled test set of RaTE-NER, Radiopaedia part (CC BY-NC 4.0) | sample drawn and labelled, no reader run yet: 150 sentences from 150 reports (`scripts/rate_sample.py`, seed 20261208), 270 items labelled before any reading. Our label agrees with the reference's type on 232; on 38 the reference looks manifestly wrong (21 types contradicting the sentence, such as a present mass marked Non-Abnormality; 16 findings marked as Anatomy; 1 phase of the exam marked as Anatomy); 9 labels doubtful | the 38 were proposals, answered on 8-9 December on whether the reference's type was right; since 9 December the labels are a hidden check of the review of the whole output (row above). The criteria of the bench are those of the row of 9 December (superseded here) | `data/gold/rate_radiopaedia/labels.txt`, `melampo/evaluation/reference_review.py` |
| 2026-12-08 | The first run of LIDC-IDRI 'misura' outside the pilot release, and the rule of what the image may say against a report | 73 of 80 nodules read (Kaggle's 12-hour limit). As a fifth reader: host and calcium 63/63, zone 61/63, composition 59/63, involvement 59/63, density bands 76%, shape and volume 62%, spicules 32/61 (smooth nodules read spiculated: 27 of 45), the contour from the mask 21/45, the sharpness 7/32; VoxTell without the nodule in 10 of 73 (asked "nodulo polmonare" alone). Decided: margins as words are no longer read on the image (radiologists disagree on them), only a manifest error goes to a person, the composition is read on the interior, VoxTell is asked with the report's words (term, kind, size, lobe). Registry rule made stricter before any measure qualifies: errors below 2% (95% bound) on the lesions where every expert agrees, and Lin's concordance at least 0.90 on RIDER | 'misura' chooses, it does not qualify; the 'verifica' group (77 nodules) and RIDER are still to run | `data/lidc/selection_contour_2026-12-07.json`, `contorno_primo_run_misura_2026-12-08`, report 'Caratteristiche delle lesioni: quali usare e quali scartare' |
| 2026-11-29 | How the contour of a lesion will be measured (fixed before the run) | not run yet. **Superseded on 8 December 2026**: margins are no longer read on the image (see the row of that day); the selection outside the pilot release is kept for the measures. Reference: the spiculation and lobulation ratings of the four LIDC-IDRI readers on patients outside the pilot release of 399 cases (TCIA: inconsistent scales in about 100 of them, not corrected), one nodule per patient, strata by the readers' median spiculation and diameter, 'misura' and 'verifica' apart. The reading: `imaging/spicules.py`, its thresholds chosen on 'misura'. The rule: at least 90% as a fifth reader on 'verifica' within each category the readers give, at least two categories (a reading always answering 'smooth' cannot pass) | until it passes, a contour word of the report the image does not recognise stays a doubt in the case and goes to no one | `contorno_problema_e_soluzioni_2026-11-29` |
| 2026-11-29 | Which attributes of a lesion may count in the comparison of cases (rule fixed before any run that could qualify one) | **no attribute qualifies today.** The rule was made stricter on 8 December 2026 (concordant lesions, RIDER repeatability). The rule: against at least two experts, on lesions the rule was not chosen on, at least 90% read as a fifth reader (the criterion of 29 October 2026 for the diameter), no known issue in the reference. The 30 MSD cases of 19 October are against one contour (host 29/30, sharpness 29/30, zone 24/30, contour 5/30); the LIDC-IDRI diameter (25/33 as a radiologist) is on the group the level rule was chosen on; the LIDC spiculation and lobulation ratings carry an issue TCIA has not corrected (inconsistent scales in about 100 of the first 399 cases) | the comparison of cases counts no attribute of a lesion and shows them beside each correspondence; the lesion comparison bench is built, to run on the LIDC-IDRI 'verifica' group and on RIDER | `data/imaging/attribute_measures.json`, `banchi_encoder_e_linking_valutazione_2026-11-29` |
| 2026-11-29 | The site code of the one procedure on the linking sets (offline, deterministic, UBERON 2025-05-28) | before: coverage 69% (dev_it), 64% (heldout_it), 67% (heldout_en), 4% (heldout2), 0 wrong. After (the linker's deterministic stages and the card's side): 157/189, 70/87, 62/79, 23/37 and 23/37 correct, 0 wrong, as the linker itself (95% upper bound of the error 1.9%, 4.2%, 4.7%, 12.2%); with the side in its own field the same; 34 near misses, 0 failures. Synthetic sentences; the rules were written on dev_it | the site code in use; the linking bench keeps only the deterministic linker | `banchi_encoder_e_linking_valutazione_2026-11-29` |
| 2026-11-25 | One procedure of reading for every text (`melampo.reading`): the documents of the case and the publications | **not measured yet.** Moved at once by the owner's decision: the reports are read with it by default (`MELAMPO_REPORT_READER=one`), the reader before it is kept to measure the change (`anatomy`). Verified by tests only: a card not agreed is a finding stated with uncertainty; readings paired only in one sentence and by every interpreter; codes only after agreement; a patient's text only on this machine; the thesaurus written only from publications | the bench of the one procedure on the reports, on a fresh CT-RATE sample labelled before any reading, with the criteria of `ctrate9` fixed before the run (§5); until then the figures of `ctrate9` belong to the reader before | `procedura_unica_di_lettura_2026-11-25` |
| 2026-11-24 | Systematic review of acute appendicitis, fourth run (resumed; one format for every model) | stopped by OpenRouter (no credit left) at 1.67 USD after 22 texts. The one format held: Nemotron 1 departure in 279 items, Muse 0 in 227. 0 measures agreed: the two interpreters read the same numbers in the same source under different names ("elevated CRP", "elevated C-reactive protein"), and the joining at the end did not run | the comparison moves before any code: readings paired in the sentence, the code afterwards (the one procedure, 25 November); pages asked again; what each source of the index gives is written | `terzo_run_revisione_e_correzioni_EJ_2026-11-24` |
| 2026-11-23 | Systematic review of acute appendicitis, third run | 34 texts, 3.00 USD: 79 manifestations, 6 with a measured accuracy, 24 with a direction only. Defects: Nemotron's measures nested in another field and lost (189 of 549 items); "up to 98 % sensitive" read as 98 %, "30 to 80 %" as 30 %; 75% of the accepted items read by one interpreter alone, one of which joined the peak systolic velocity to the colour Doppler flow; four layers gave no text without a trace | corrections E–J: one format for every model, one value per measure, a measure weighs only when both interpreters read it, a direction verified as a claim of its own, pages tried again | `terzo_run_revisione_e_correzioni_EJ_2026-11-24` |
| 2026-11-22 | Systematic review of acute appendicitis, second run | 65 texts: 77 manifestations, 1 weighted. Laboratory values classified as tests, comparisons between forms of the disease and repeated results counted as measures, directions without a number lost | corrections A–D (a value, sign or finding is a manifestation; the direction a provisional weight; comparisons between forms apart; one count per result) | `revisione_sistematica_per_malattia_2026-11-22` |
| 2026-11-20 | Readers of the literature, the same 14 texts in three configurations | quotations not in the text: A (Nemotron + Gemma, no reasoning) 5; B (Nemotron + Muse, full reasoning) 1; C (reasoning cut at 4,000 tokens) 20, rewriting the sentences. Judges not run (credit ran out) | B, as for the reports (the owner's choice) | `profili_e_righe_riviste_2026-11-21` |
| 2026-11-14 | Claim by claim, sample `ctrate9` (293 items labelled first) | Nemotron 3 Ultra + Muse Spark Open, both with reasoning: 0 errors, 3 doubts (1.0%); the uncertainty read by Muse: 0 lost, 0 given | the readers of the claims reading, on in ingestion (the reader before the one procedure) | `ctrate9_risultato_definitivo_2026-11-14` |
| 2026-11-11 | Claim by claim, sample `ctrate5` (300 items, labelled first; owner-probe_20) | valid. On the 293 items without doubt: (1) 0; (2) 0; (3) 0%; (4) 0.72% (2: "in the old thorax CT … were observed" and "a patient with gallbladder carcinoma" read as findings of now); (6) 0% without the right reading, 0 of 2 closed doubts wrong; (7) 0.68% (2: a mention cut by the linker, "left kidney (cyst"; "suspicious density consistent with" read as high); (8) 5.8% as labelled, 4.8% (14) after 3 labels were corrected (the labeller had read one clause cut, without its "(metastasis?)", and missed that a pathological fracture is among lesions "consistent with metastasis"). By reading: one model 1 (0.34%: a source, "it was understood that", read as a level), the other 13 (4.4%: "nonspecific", "cannot be characterized", "as far as can be observed" put both in their own place and in the uncertainty, 10; "stable" read as probable, 2; "ground-glass-like", 1); the union 14, and it kept no uncertainty either model alone lost | the question tells the uncertainty apart as the literature on hedging does: only shields (plausibility), not approximators, sources, time, the nature open or the exam's limit; a word in one place only, and in the code words an answer puts as undetermined or limits are not its uncertainty (non-contradiction). The reading of the uncertainty (each model, or their union: `MELAMPO_UNCERTAINTY_FROM`) is chosen on `ctrate6` by a rule fixed before; the claims reading stays off | `ctrate5_risultati_2026-11-11` |
| 2026-11-11 | Claim by claim, sample `ctrate4` (300 items, labelled first; owner-probe_18) | valid. On the 293 items without doubt: (1) 0; (2) 0; (3) 1.37% to a person (4: 3 discordances of the report with the reference value, as the principle wants, 1 mention broken by the sampler); (4) 0.37%; (6) 0.34% without the right reading, 1 of 4 closed doubts wrong (43 mm read as a finding: the sentence gives only the measure, the reference puts it above normal); (7) the uncertainty lost in 1 item (0.34%; 11 on ctrate3). Outside the criteria: the uncertainty given to 62 of the 250 findings the report states (24.8%; 40 by both models): "nonspecific", "cannot be characterized" (31), "consistent with", "compatible with" (16), the limits of the exam (4), "in favor of the heart" (4), a degree or quality (7). What is not uncertainty had no place of its own, and "when in doubt, it is uncertain" pushed it there | every uncertainty with its level on the scale of Panicek and Hricak; what is seen but not identified (undetermined) and the limits of the exam in places of their own; attribution and degree stay in what is seen; "when in doubt" removed. "Consistent with" is an uncertainty of level high (decided 11 November 2026). Criterion (8): the uncertainty given where the report states, under 2%. Measured on `ctrate5`; the claims reading stays off | `ctrate4_risultati_2026-11-11` |
| 2026-11-10 | Claim by claim, sample `ctrate3` (300 items, labelled first; owner-probe_16) | valid (0 of 600 answers lost). On the 287 items without doubt: (1) 0 asides attached as certain (95% bound 1.04%); (2) 0 findings set aside; (3) 0% to a person (bound 1.04%); (4) 0% of the certain readings attached otherwise (bound 1.12%); (6) 7.7% in doubt, no doubt without the label's reading, 0 of 3 closed doubts wrong. The owner question on the same items: 11 findings to a person, 1 aside missed. Outside the criteria: the uncertainty of the report lost in 11 of the 43 items labelled uncertain (3.8% of the items): "a hypodense lesion (cyst?)" says a lesion that is stated and a cyst that is a hypothesis; the question asked whether "what is observed" is only probable (it is not), one hypothesis fitted neither of the two lists, and a list was kept only if every model filled it. In 5 the two models read the doubt in different lists, in 4 one model read it, in 2 none (the interpretation copied into what is seen); once a hypothesis became a fact ("Hydatid cyst … ?") | the uncertainty is one category, every entry with the words it is about; what is seen is apart from what the sentence says it is; what any model reads as uncertain stays uncertain; also what is said of another person and what the patient reports. Criterion (7): the uncertainty of the report lost under 2% of the items. Measured on `ctrate4`; the claims reading stays off until then | `ctrate3_risultati_2026-11-09` |
| 2026-11-09 | Router probe with the models (router-probe_2; 270 texts labelled first) | an interpreter missed: cues alone 20.4%; Gemma 4 1.1% (95% bound 2.9%), Nemotron 3 Ultra 0.4% (bound 1.7%); no unusable answer. The misses are EEG and sleep-study reports, which the labels call clinical notes and the models imaging reports (the table reader not run, with nothing to read) or, once, other (the narrative reader not run). 16-17% of the decisions record that the model and the cues differ (a note in the routing, not a question to a person) | both pass: the router's local model **on** whenever the reader's local server is configured (`MELAMPO_REPORT_ROUTER=cues` turns it off). Then (same day, replayed from the run's answers): a text called "other" by a model is still read as narrative, and the models are asked together with their kinds joined: Nemotron alone 0 misses (95% bound 1.1%), the two joined 1 (the table reader on an EEG impression, with nothing to read), Gemma alone 3. Without `MELAMPO_ROUTER_MODEL` every local model is asked | this pull request |
| 2026-11-09 | Claim by claim with the principle of doubt, sample `ctrate2` (300 items, labelled first; owner-probe_13) | valid (0 of 600 answers lost). On the 294 items without doubt: (1) 2 asides attached as certain (fails: 0); (2) 0 findings set aside; (3) 1.7% to a person (95% bound 3.5%); (4) 0% of the certain readings attached otherwise (bound 1.1%); (5) 0 answers lost; (6) 4.4% in doubt, no doubt without the label's reading, 1 of 7 closed doubts wrong (fails: under 2%). The wrong closure and one of the two asides were the same item: the conclusion closed a doubt of whose the finding is (a pleural effusion read at the level of a lobe). Two of the five sent to a person were a model's errors on a measure, not discordances | the conclusion closes a doubt of whether there is a finding, never of whose it is; a model's error on a measure (a row not given, a lesion's size against the organ's) is a doubt; only the sentence's own judgement against its cited reference is a discordance. Replayed on the stored answers: 1 aside attached as certain (both models reading air in the subcutaneous fat before the sternum as the sternum's), 0.7% to a person, 0% attached otherwise, 6.8% in doubt, 0 of 2 closed doubts wrong. The place rule given to the models: of the 14 asides, 11 kept in doubt with the right reading, 1 set aside. Seen now: a third CT-RATE sample measures these | this pull request |
| 2026-11-08 | Router probe, the cues alone (labels written first, 270 texts) | 20.4% of the texts with an interpreter missed (95% upper bound 24.8%): the table reader for 46 clinical notes the cues read as imaging reports only (they quote an MRI or an x-ray), the pathology reader for 9 of the 11 pathology texts; 14% with an interpreter added | the baseline the local model is measured against; the run with the models follows | this pull request |
| 2026-11-08 | Why asides are attached as certain, and why the reading that leads a doubt is often wrong (runs already seen) | Of the 11 asides attached as certain on claims2/3/4 (with the "?" ones): 4 are accessory spleens, findings of the spleen by the convention of 6 November, labelled before it (not relabelled: the samples are seen); 7 are placed by words of place ("at the level of", "at the base of", "in the topography of", "projected on") or said of another subject ("its origin from the aorta" of the celiac trunk): the convention that places them was given to the labeller, not to the models. Of the doubts, the PARROT answers were made with the questions before "differs" and the measure apart (normal states and measures listed as observed); on CT-RATE, with the current questions, the leading reading is right in 5 of 6; in the doubts of the reader its reading was often the right one. The label's reading is among those a doubt keeps in all but 1 of 448 items (0.2%) | the models are given the convention's rule of place and of variants (`CLAIM_STEPS`, measured on `ctrate2`); a piece only of a measure is a measure; the reader's reading is kept in the doubt and none leads; criterion 6 counts a doubt without the label's reading as an error (under 2%) | this pull request |
| 2026-11-07 | The principle of doubt, on runs already seen (the decisions made again on the stored answers) | CT-RATE (199 items): 0 to a person (95% upper bound 1.5%), 1.0% of the certain readings attached otherwise (bound 3.2%), 0 asides attached as certain, 0 findings set aside, 3.0% in doubt, 24 doubts of the report kept with their finding. PARROT claims2/3/4: to a person 1.1%, 0.6%, 4.6% (was 17.5%, 29.5%, 26.7%), certain readings attached otherwise 1.9%, 1.6%, 2.1%, asides attached as certain 2, 2, 2 (both models agreeing wrongly; on claims4 two had gone to a person only because the referral was read as reaching the end of the report), in doubt 9.9%, 17.6%, 4.6%, the leading reading of a doubt wrong in 13 of 18, 21 of 28, 5 of 5. Not one criterion is shown under 2% with 95% confidence on these samples | the principle of doubt **on** in the claims reading (itself still off in ingestion); a section before the findings is certain only to its line or first sentence. Sample `ctrate2` (300 items) with the criteria under 2% | this pull request |
| 2026-11-07 | Claim by claim, sample `ctrate` (chest CT, CT-RATE) | valid (0 of 400 answers lost); all five criteria met for the first time: 0 of 1 attributed silently, 0 findings set aside, 16 of 198 to a person (8.1%), 1.1% attached otherwise. Of the 16: 7 model disagreements, 5 of them nested (one model reads a piece the other leaves out); 9 from reader checks that recalled a sense outside the report (the amphibian septomaxilla for "corpus", the embryonic arch arteries for "aortic arch") or read two parallel places as one | context-dependent senses: the reader recalls no sense of another species and the embryo's only in a report about development (corrected 9 November 2026: it had excluded every embryonic structure), the conclusion and "its" count only when they name another organ, "its" only with a pronoun, parallel places each keep their finding; the reader as third reader of the piece nested readings differ on (**proposed**, it changes "the models must agree"). On the same, already seen run: 5 of 198 to a person (2.5%), nothing else changed. (Corrected the same day: the claims readings of claims2/3/4 cannot be replayed from the cache, their prompts having changed since; they are replayed from the stored answers in the next row.) To be measured on a second CT-RATE sample | this pull request |
| 2026-11-05 | Claim by claim, sample `claims4` | valid (0 answers lost). 3 of 7 attributed silently, all accessory spleens that HPO holds as a phenotype of the spleen (HP:0001747): most likely my labels; 0 of 74 findings set aside; 15 of 114 to a person (13.2%); 7.1% attached otherwise, 4 of them sentences of the referral read as current findings. 38 measures compared with a cited reference, 4 sent to a person by the reader's recomputation, all rightly | **off**; the report read as a document (sections, conclusion, sentence before), indication and procedure as claims, devices as devices, the size of a lesion never compared with the organ's reference, ambiguous placing words read by the models only; the labelling convention, criteria on the items without "?" | this pull request |
| 2026-11-04 | Claim by claim, sample `claims3` | valid (0 answers lost). 4 of 17 attributed silently (criterion 1 failed), 0 of 110 findings set aside, 33 of 157 to a person (21%, criterion 3 failed), 2.4% attached otherwise, none a normal state (claims2: 4 of 5). To a person: 13 measures and tables, compared by the models with values they remember; 2 rib fractures read as absences (the negation was read on the last word); 1 from extending the reader's check; 5 "?" labels; the rest older reader readings and model disagreements | **off**; negation read on the head of the observation; the reference library: a measure is compared only with a cited reference value, recomputed by the reader | this pull request |
| 2026-11-03 | Claim by claim, sample `claims2` | valid (0 answers lost). 5 of 17 attributed silently (criterion 1 failed), 0 of 134 findings set aside, 13 of 182 to a person (7.1%), 3.0% attached otherwise. Of the 5: two where the model said "its own" while its own words only placed the finding ("beneath", "in the topography of"); two where the question told the models that "at the level of" reaches the vertebra; one "?" label ("lucency at the base of the heart - pneumothorax?") | **off**; corrections: a model whose own words only place what it calls the structure's own contradicts itself and goes to a person, "beneath", "underneath" and "in the topography of" read as placing, the question no longer says that a level reaches the structure. On the same, already seen run: 3 of 17 silently, 0 removed, 13 to a person. Sample `claims3` | this pull request |
| 2026-11-02 | Claim by claim, sample `claims` | run not valid: credit ran out (Nemotron lost 47 of 200 answers). On the 153 items with both answers: 2 of 5 attributed silently, 0 right findings removed, 21% to a person, 4.3% attached otherwise | **off**; corrections (parts read with UBERON, question on the marked words); sample `claims2` | `affermazione_per_affermazione_2026-11-02` |
| 2026-11-02 | Role probe after the landmark fix | "site or not": 0 items with reader and model agreeing on a wrong outcome; Gemma fine roles 86.0% (simple) and 87.6% (method), was 89.4% and 91.5% | kept; the Rad-SpRL stratum must be relabelled | `che_cosa_dice_la_frase_della_struttura_2026-11-01` |
| 2026-11-02 | Statement types, sample `statement` | 3 of 15 attributed silently, 0 removed, 20% to a person; when accepted the type was always right (0 of 137) | **off** | `che_cosa_dice_la_frase_della_struttura_2026-11-01` |
| 2026-11-01 | Finding owner v1, fresh sample | 1 of 24 attributed silently (was 11 of 26 on seen cases), 0 of 184 right findings removed, 19 to a person (10.3%, criterion 10%) | kept on in ingestion; criteria 1 and 3 missed by one case each | `di_che_cosa_parla_la_frase_2026-10-31` |
| 2026-10-31 | Finding → HPO term, held-out sample | integrated arm 90.1% safe in English, 90% in Italian; threshold 95% | not in the graph | `dal_reperto_al_termine_hpo_2026-10-31` |
| 2026-10-30 | Measurement tolerance | taken from the variability between radiologists (LIDC), replacing max(2 mm, 10%) | in use | `tolleranza_dai_radiologi_2026-10-30` |
| 2026-10-16 | Imaging on Kaggle (VoxTell + TotalSegmentator, MSD lung, 5 cases) | first end-to-end run; second reading of the images | basis for the image interpreter | `primo_probe_kaggle_e_seconda_lettura_2026-10-16` |
| 2026-10-14 | Disagreements in English (role probe) | 10% (Nemotron 3 Ultra) and 13% (Gemma 4) of 484 items to a person | option b: agreement on what changes the outcome | `disaccordi_inglesi_2026-10-14` |
| 2026-10-13 | Role probe, complete run | 963 items, five strata, three models | method kept | `role_probe_run_completo_2026-10-13` |
| 2026-10-08 | External check of the linker | CRAFT 1,352 judged, 13 errors (99.04%); MedMentions 768 judged, 51 errors | error analysis | `analisi_errori_controllo_esterno_2026-10-08` |

## 5. Next measure: a chest CT sample from CT-RATE, and PhysioNet

PARROT has no varied sample left (62 items from 42 reports, mostly brain and aorta). The next measures:

- **The one procedure of reading on the reports** (next, before any other measure of the reports): a fresh
  CT-RATE sample drawn by seed, excluding every earlier sample, labelled before any reading; the cards of the one
  procedure compared with the labels with the criteria of `ctrate9`, each under 2% with its 95% bound, fixed before
  the run; the reader before (`anatomy`) run on the same sample, so the change is measured on the same items.
  CT-RATE is public: the interpreters may run on OpenRouter for this bench (`--public-data`). Since 9 December 2026
  the one procedure's whole output is also reviewed on RaTE-NER's Radiopaedia reports (every body part): the first
  run, analysed as development, gave the corrections of 11-12 December; the review of two people, with the
  criteria of 9 December, is on reports never seen by a correction (section 4, rows of 9-12 December).

- **CT-RATE** (chest CT, CC BY-NC-SA 4.0, public, usable with OpenRouter for research): a sample drawn by seed and
  labelled with the convention before any reading, with the same five criteria computed on the items without "?".
  It covers the chest only: it measures the corrections, not the whole system.

  The sample (7 November 2026): 200 items from 101 reports, 182 with a finding, 17 to keep without one, 1 to set
  aside, 1 doubtful. Criteria, fixed before the run, on the 199 items without doubt: (1) the item to set aside is
  not attached silently; (2) none of the findings is set aside, at most two stated; (3) at most 10% of the items to
  keep go to a person; (4) at most 5% of the accepted items are attached otherwise than the label; (5) at most 5%
  of the answers lost. With one item to set aside, criterion 1 says almost nothing here: the sample measures
  above all what the reading does to real findings (2, 3, 4).
- **CT-RATE, second sample** (`ctrate2`, 7 November 2026): 300 items, seed 20261108, from reports the first
  sample did not use, at most 24 per structure, labelled with the convention (the doubt of the report included)
  before any reading. Criteria, fixed before labelling, on the items without "?", every error share under **2%**,
  the rate of clinically significant errors of radiology reports themselves (dictation 2.3%, speech recognition
  6–9.6% in du Toit et al., BMC Medical Imaging 2015), each with its one-sided 95% upper bound (Clopper-Pearson):
  (1) no item to set aside attached as certain; (2) no finding set aside; (3) at most 2% of the items to a person,
  each a discordance of the document; (4) at most 2% of the certain readings attached otherwise than the label,
  closed doubts included; (5) at most 2% of the answers lost; (6) at most 10% of the items in doubt (a bound of
  usefulness, not of error), a doubt that does not keep the label's reading among its readings counted as an
  error (under 2% of the items), the closed doubts wrong under 2% of the closed ones. With 300 items, 0 errors bound the share at 1.0%, 2 errors at 2.1%.
- **CT-RATE, third sample** (`ctrate3`, 9 November 2026): 300 items, seed 20261109, from reports neither of the
  first two used, labelled with the convention before any reading. Read twice on the same items: the claims
  reading (off) and the owner question (on today), so that the two are compared with the same criteria. Proposed
  before the run: (1) items attached as certain to the wrong structure at most 1% (the gravest error: ours adds
  to the report's own); the other error shares at most 2%; every share with its 95% upper bound; the
  discordances of the report caught reported apart. Frank decides on the results and on the kinds of error.
- **CT-RATE, fourth sample** (`ctrate4`, 10 November 2026): 300 items, seed 20261110, from reports none of the
  first three used, labelled with the convention before any reading. Criteria fixed before: (1) at most 1%; (2)
  to (6) as for `ctrate2`, every error share under 2% with its 95% upper bound; (7) the uncertainty of the report
  lost (an item labelled uncertain whose claims carry no uncertainty) under 2% of the items, reported also as a
  share of the items labelled uncertain. If they pass, the claims reading becomes the question of ingestion.
- **CT-RATE, fifth sample** (`ctrate5`, 11 November 2026): 300 items, seed 20261111, from reports none of the
  first four used, labelled before any reading with the convention of 11 November ("consistent with" an
  uncertainty of level high). Criteria fixed before: (1) at most 1%; (2) to (7) as for `ctrate4`; (8) the
  uncertainty given where the report states (no uncertainty in the label, or "consistent with" read lower than
  high) under 2% of the items, with its 95% upper bound.
- **Against errors of labelling, the manual, the memory and the adapters** (11 November 2026).
  - Labels: written from the whole sentence, never cut (`data/reading/labelling_convention.md`); a second,
    independent labeller (a model that is none of the readers, by default Mistral Large) labels the same sample
    before any reading, from the sentence alone (since 12 November 2026 it is given no convention, no manual, no
    examples, no list of words: only what each label means, in plain words) (`scripts/second_labeller.py`, workflow input `second_labeller`); its labels are opened
    only after the first labeller's are committed; the agreement (Cohen's kappa) is reported and every
    disagreement is re-read on the whole sentence and decided by the sources, a change written with its reason,
    before the readers run (double annotation with adjudication, as BioScope was made). A label corrected after
    a run carries its reason, and the result is reported both as labelled and as corrected.
  - The manual (`data/reading/manual.md`): what the sources say of reading a sentence, given with every
    question, versioned by its fingerprint (recorded in the probe's report).
  - The memory (`data/reading/memory.jsonl`, `scripts/reading_memory.py`): verified examples, the most similar
    given with every question. An example enters only when the label (no doubt, the convention in force) and
    every model's reading agree on what the sentence states and on its uncertainty; it holds no text of a
    closed corpus; an example can be removed with its reason (`data/reading/removed.jsonl`). A sample being
    measured never gives examples to itself.
  - The adapters (`scripts/reader_training.py`, every two or three months, reminded by the workflow
    `reader-training-due`): trained on the local GPUs on the memory only; the rule, fixed before any adapter
    exists: on a new sample, the probe runs without and with the adapter, with the same manual and memory; the
    adapter enters if every criterion passes with it and its errors (as counts) are fewer; otherwise it stays
    out, and the reason is written in `data/reading/training_log.yml`.
  - Of these, the memory and the adapters served the reader before the one procedure and were removed with it on 15
    December 2026 (no verified example is given to the interpreters since 14 December); the workflow
    `reader-training-due` too. The training of the interpreters of the one procedure is a new script with the same
    name since 29 December 2026: "The training of the interpreters" below.
- **What a class of the atlas is, and the samples drawn as they were** (11 November 2026). A class of the
  atlas is a structure if it is anchored to UBERON; one with no UBERON anchor whose name, without its side, is a
  phenotypic abnormality of HPO is a finding, whose site is the structure HPO says the abnormality is of
  (`src/melampo/memory/class_kinds.py`: the same reading for every class, no list; today the renal cysts of
  TotalSegmentator, of the kidney on their side; the segments of the liver stay structures). The finder of
  names no longer crosses a parenthesis or a semicolon ("left kidney (cyst?)"). The samples labelled before 12
  November 2026 are drawn with the finder of that day (`MELAMPO_FINDER=2026-11-11` in the workflows that draw
  them): on PARROT's `claims` sample the new finder would change 3 of 260 items. Every labelled item of the
  CT-RATE samples has its fingerprint (`data/gold/<sample>/fingerprints.txt`): an item drawn again that does not
  match is left out of the criteria and of the memory, and said. From `ctrate6` on, samples are drawn with the
  new finder.
- **CT-RATE, sixth sample** (`ctrate6`, 11 November 2026): 300 items, seed 20261112, from reports none of the
  first five used, labelled before any reading with the convention of 11 November (the uncertainty as the
  literature on hedging tells it apart), the clause never read cut. Criteria fixed before: (1) at most 1%; (2) to
  (8) every error share under 2% with its 95% upper bound. The reading of the uncertainty is chosen by a rule
  fixed before: each model alone and their union are measured on the same run (criteria 7 and 8 by reading);
  the reading used is the one with the fewest errors of 7 and 8 together, if both stay under 2%; on a tie, the
  one that loses less. If none passes, the claims reading stays off.
- **CT-RATE, seventh sample** (`ctrate7`, 13 November 2026): 300 items, seed 20261113, from reports none of the
  first six used, labelled before any reading with the convention made more precise on 13 November (an
  uncertainty goes to the structure only if it bears on what is said of it, an aside carries none; "at the level
  of" a part of the same structure is in it; "considered to be compatible with" is of level high). The question:
  every qualifying word with what it does before it is placed; a measure says whether it is of the structure or of
  what is seen in it; a part is the structure's only if UBERON gives it that part. Readers: Gemma 4 31B, Nemotron
  3 Ultra without and with reasoning, Muse Spark Open with reasoning, on one run. Rule fixed before (Frank, 13 November
  2026: the best pair of the three models, any two of them): every pair of two different models (Gemma with
  Nemotron, with Nemotron reasoning, with Muse; Nemotron, without or with reasoning, with Muse) is measured by
  replaying the run's own answers with that pair only (`owner_probe.py --replay`, in the same workflow run); for
  each pair the reading of the uncertainty is chosen as on `ctrate6` (each of its models, or their union); the pair
  used is the one that passes every criterion (1 at most 1%, 2 to 8 under 2%) with the fewest errors of 1 to 8
  together; on a tie, fewer of criterion 1, then the lower cost. Every error is read for its cause, by category, before the
  choice is written. If no pair passes, the claims reading stays off.
- **CT-RATE, eighth sample** (`ctrate8`, 13 November 2026): 300 items, seed 20261114, from CT-RATE's training
  reports (ids `ctrate-train-N`; the validation reports left by the first seven hold only 8 structures), labelled
  before any reading with the convention of 13 November. Since `ctrate7` (owner-probe_29, where Gemma with Muse
  had 0 errors and 24 doubts, Nemotron with reasoning and Muse 0 real errors and 10 doubts): a negation is a
  function of its own among the qualifying words; the reader reads the normal words a model gives where they
  stand in the sentence ("tumoral wall thickening" copied out of "no significant tumoral wall thickening" is under
  its negation). Readers: Gemma 4 31B, Nemotron 3 Ultra with reasoning, Muse Spark Open with reasoning, on one
  run; every pair measured on the same answers (`--replay`). Rule fixed before (Frank, 13 November 2026: the
  doubts are weighed too): a pair counts only if it passes every criterion (1 at most 1%, 2 to 8 under 2%); among
  those, the fewest errors of 1 to 8, an aside with nothing attached to it not counted as an error of criterion
  1; then the fewest doubts; then the lower cost. The uncertainty of each pair is read as on `ctrate6`.
- **CT-RATE, ninth sample** (`ctrate9`, 13 November 2026): 300 items, seed 20261115, from the training reports
  `ctrate8` did not use, labelled before any reading. Since `ctrate8` (owner-probe_31: Nemotron with reasoning and
  Muse the only pair passing, 2 errors of criterion 1 and 15 doubts, 11 of them not grounded in the report), eight
  universal corrections: the reader reads HPO for the structure a phenotype is of (an accessory spleen "anterior
  to the spleen" is the spleen's), reads a new phrase after a coordinator as its own conjunct, and agrees with the
  models when its own reading of the relation places the structure they give the finding to; the models say when
  a structure only places something else (`places`); readings that say nothing of a structure, with the reader
  reading another owner, set it aside; a measure the model says is the structure's is not taken for the finding's;
  a model whose words are not in the sentence is asked once more; a measure the sentence judges ("above normal")
  and a variant of the usual plan are observed. Readers, pairs and rule as for `ctrate8`.
- **Router probe** (`scripts/router_probe.py`, workflow `router-probe`, 8 November 2026): does the local model
  help the report router say the kinds of a text? Public texts of known kinds: MTSamples (6 per specialty,
  English) and PARROT (20 Italian, 10 other languages), seed 20261108, labelled (`data/gold/router/labels.txt`)
  before any reading. Each model alone against the cues alone. Criteria, fixed before the labels: with the model,
  at most 2% of the texts with an interpreter missed (a kind of the label whose interpreters are not run), with
  its 95% upper bound; at most 2% of the model's answers unusable. Then `MELAMPO_REPORT_ROUTER=model` may be
  turned on; otherwise it stays off. Interpreters added that no kind needs are reported (a cost, not an error).
- **PhysioNet** (on hold since 13 December 2026, the owner's decision: CT-RATE and RaTE-NER stand in for it): RadGraph-XL, radiologists' labels on chest X-ray, chest CT,
  abdomen-pelvis CT and brain MR; MIMIC-IV-Note for variety; RadGraph for the agreement between two radiologists;
  RadCoref for references across sentences. Run only inside a protected environment with models of our own or a
  service verified with PhysioNet, never on GitHub runners, never with OpenRouter until PhysioNet agrees; only
  aggregate numbers come back to the repository.

### The evaluation on published cases: the criterion, fixed before the first run (15 December 2026)

Workflow `published-cases` (`scripts/published_cases.py`), MedCaseReasoning's test split (Wu et al. 2025, 897 cases
from open-access case reports, MIT licence). Each presentation is read by the one procedure as a public corpus and
the whole pipeline runs on it; the documented diagnosis is kept apart, and a case whose presentation states it is
rejected (`evaluation/case_corpus.py`).

- **No circularity (20 December 2026)**: the HPO annotations citing a case's own article (its PMCID turned into a
  PubMed id through Europe PMC's search, asked again when told to wait: on 21 December NCBI's ID converter
  answered 429 and the run stopped; `published_cases.py pmids`) are left out of the curated profiles and of the
  concept graph, as on Phenopacket Store.
- **Coverage and estimate (20 December 2026)**: 837 cases, 60 rejected (the presentation states the diagnosis), 191
  with a profile; the estimate for 15 cases is at most 2.46 USD (about 0.16 USD a case: the 191 would need about 31
  USD). The 646 without a profile are mostly common diseases the curated knowledge does not hold as such (multiple
  sclerosis, tuberculosis, Crohn disease, Hodgkin lymphoma, Guillain-Barré syndrome, syphilis: HPO annotates rare
  diseases and the subtypes of these, not the common disease). A name written without its apostrophe
  ("whipples disease", as MedCaseReasoning writes possessives) finds no profile: a static correction of the words
  was proposed and refused (Frank, 20 December 2026: directives, not static corrections); such cases count as
  without a profile.
- **The first run that read (22 December 2026)**: 9 cases read, then the free Nemotron answered 404 ("function not
  found") and three cases in a row not read stopped the run; 1.95 USD. None of the 9 in the first five: the documented
  disease ranked 13, 49, 62, 132, 441, 805, 893, 1,004, and once not ranked (7 candidates). Nothing in the output said
  why: each case now writes what the reading gave (words, code, polarity, certainty, problem), which manifestations
  of the documented disease's profile a coded finding meets, and the first ten hypotheses (`case_detail`); the
  summary adds the first 10 and 20.
- **The first run (20 December 2026) read nothing**: the free Nemotron answered 400 to every reading (asked for
  60,000 tokens), 0 USD spent, and the 30 cases were counted as evaluated with no candidate (0 hits). Corrected:
  a case whose presentation was not read is `not_read`, not evaluated, and is read again on resume; each
  interpreter answers one short question before any case, else the run stops and says why; three cases in a row
  not read stop the run; a call asks no more than the model takes (OpenRouter's list: context and most tokens
  written, `Router.room`); OpenRouter's own words on a refused call are printed.
- **What is evaluated**: only the cases whose documented diagnosis has a profile in the knowledge Release used;
  `coverage` counts them with no model and no cost. The others measure the library, not the path.
- **The measure**: the position of the documented diagnosis in `case_diagnosis`'s ranking -- top 1, 3 and 5, each
  with its 95% interval (Wilson); a case without a ranking says why.
- **The October path**: removed, with every reference and file, when on the same cases it does not find the
  documented diagnosis in its first five more often than `case_diagnosis` (paired, exact McNemar, two-sided, 0.05).
- **No absolute level is fixed before a first run**: no published figure measures a library of disease profiles in
  this setting; the first run is the baseline, and the level for the next is fixed on it before that run.
- Budget: never over 5 USD a run, the estimate before reading.
- **Two tiers, to stay under 5 EUR (the owner's limit, 15 December 2026)**: reading 191 MedCaseReasoning cases
  would cost about 40-60 USD. (1) The **diagnostic path** is evaluated on **Phenopacket Store** (Danis et al., HGG
  Advances 2025, CC BY 4.0): published case reports of Mendelian diseases already coded in HPO, no text read, no
  model, no cost (`phenopacket-cases`, `scripts/phenopacket_cases.py`); one phenopacket per disease, in the order
  of a draw with seed 20261215; the curated profiles built **without the HPO annotations that cite a publication
  of the store** (no case judged by a profile made from its own report). This tier decides the October path, by the
  criterion above. (2) **End to end**, the reading and the path, on the first 15 MedCaseReasoning cases with a
  profile, in the corpus's order, within 5 USD: reported with its intervals, it decides nothing on its own.
- **The second run (16 December 2026), the whole library ranked**, against the first case by case: the documented
  diagnosis is now among the candidates in 66 of 84 cases (18 before), but lower: top 1 4/84, top 3 6/84, top 5
  9/84 (17 before; paired top 5: 1 gained, 9 lost, p 0.02) -- worse, by the criterion. The cause, found by hand and
  fixed before any new run: one finding made several manifestations of a profile present (a term and its
  ancestors) and **each was weighed as its own evidence**, so a profile listing "focal seizure", "seizure" and
  "abnormality of the nervous system" outranked one listing "focal seizure" alone on the same patient. Now, as in
  LIRICAL (one likelihood ratio per observed term), each observation counts once: the strongest contribution
  resting on a fact counts, the others are recorded at zero ("the same observation, already counted"). Each row of
  the next run also says what the first-ranked and the documented diseases' odds rest on (`why_first`,
  `why_documented`).
- **The class of a disease, beside the strict rank (16 December 2026)**, fixed before the next run: many diseases
  of the store are genetic subtypes no clinician tells apart from the phenotype alone (Bardet-Biedl syndrome 1..26).
  Each row gives `rank_class`, the rank of the first disease of the same OMIM phenotypic series (the MONDO grouping
  above it that cross-references `OMIMPS:`; a disease in no series is its own class), and the summary
  `class_top1/3/5` beside `top1/3/5`. The strict rank stays the criterion.
- **The whole path, revealed step by step (criterion fixed 16 December 2026, before the first run;
  `scripts/sequential_cases.py`, workflow `sequential-cases`)**. Melampo sees the presentation (the features of the
  earliest onset; without onsets the first third), asks the exams one at a time by expected information gain, a
  gatekeeper answers only with what the case holds (as SDBench, Nori et al. 2025), the budget is the case's own
  hidden features, and at the end the genetic test gives the causative gene (ACMG: exome or genome sequencing for
  suspected Mendelian disease), whose diseases come first. Criterion: the documented disease within the first 10 in
  at least 90% of the cases and within the first 20 in all of them, at the end of the whole path; reported beside it
  the presentation and the path before the genetic test, strict and by class, and where each case was lost.
  **First run (16 December 2026, on this machine with the runner's sources; 84 cases)**: at the end of the whole
  path the documented disease is within the first 10 in 82 (97.6%, interval 91.7-99.3%), within the first 20 in
  83 -- the first criterion met, the second not: the one case out of reach has a gene (MAPK8IP3) the public
  associations link to no disease of the library. First place 45 (strict), 64 by class. Before the genetic test the
  path is weak: within the first 10 at the presentation 5 (class 26), after the exams 9 (class 29). The exams asked
  were 16.4 per case and the case held the answer to 166 of 1,379 (80 present, 86 absent): a published case records
  what its physicians examined, so this bench can judge the exams only where they coincide.
- **The third run (16 December 2026)**, each observation once: top 1/3/5 4/7/8 of 84 (no change paired), the class
  of the disease 14/21/23 (17%, 25%, 27%). 60 of the 84 diseases are in an OMIM series. Read case by case, the
  first-ranked diseases left on average 0.5 of the ~10 observations unexplained, the documented one 5 (each costing
  the no-match ratio 0.01): the leak-free profiles lack much of what the case shows, and profiles carrying a general
  term explained everything. Two errors of logic were corrected, both the ontology's true-path rule: the background
  counts a term wherever a term below it is (a general term is not rare), and an absence holds downward, never
  upward. Measured on this machine with the same sources as the runner (the run before the change reproduced
  identically, 39 of 39 cases): top unchanged, the documented disease higher in 37 cases and lower in 17 (its class
  42 and 18); the class is within the first 10 in 41 of 84 cases, within the first 20 in 49. LIRICAL's rule 4 (an
  observation weighed through a common ancestor) was measured and not adopted: on the first 30 cases the class top
  1 went from 4 to 1, top 5 from 6 to 2.
- **The first valid run (16 December 2026)**, one filtered annotation file (31,570 lines citing the store's 1,975
  publications left out): 200 drawn, 84 with a profile. case_diagnosis top 1 4/84 (4.8%), top 3 11/84 (13%), top 5
  17/84 (20%, interval 13-30%), found at all 18/84; the October path top 1 7/84, top 5 10/84. Paired top 5: 7 cases
  only case_diagnosis, 0 only the October path, exact McNemar p 0.016 -- **the October path is removed** (done the
  same day, with DifferentialEngine, support/contradiction and discriminating_tests). What the run showed: in 66 of
  84 cases the documented diagnosis was not among the candidates at all -- the rapid part proposes at most 8 (a cap
  set for the nexus branch's speed) and found it in 16; in 8 cases the ranking put it lower than the rapid part. So,
  as LIRICAL does, every profile with a manifestation the case shows is now ranked (`case_diagnosis.add_library`);
  that run is the reference of the next (`reference_run`, compared case by case).
- **First phenopacket-cases run (15 December 2026) -- void, decides nothing**: 200 phenopackets drawn, 84 with a
  profile; case_diagnosis top 1 4/84, top 3 19/84, top 5 29/84; the October path top 1 30/84, top 5 32/84
  (paired top 5: 8 vs 11, McNemar p 0.65). The comparison is not valid: the curated profiles left out the store's
  publications, but the concept graph the rapid part and the October path rank on was given the WHOLE annotation
  file, those publications included -- the October path's top 1 was measured on annotations made from the very
  cases. Corrected: one filtered annotation file for the profiles and the concept graph (`filter-hpoa`); each
  result row now says where the rapid part put the diagnosis (`rank_proposed`), to see whether case_diagnosis loses
  what the rapid part found. The criterion stays as fixed; the next run is the first valid one.
- **First coverage (15 December 2026)**: 837 cases loaded, 60 rejected because the presentation states the
  diagnosis; the knowledge Release has 2 profiles, so 1 case can be judged. The owner's decision: both ways -- the
  curated profiles at once (`scripts/curated_profiles.py`: HPO annotations with Orphanet's, and the Disease
  Ontology's symptoms, for every MONDO disease they cover; no model, a version of its own, joined to the Release's
  systematic reviews), and the systematic review afterwards on the most frequent diagnoses without a profile
  (`coverage` lists them). Known limit: an annotation without a frequency does not weigh in the ranking.

### The research partition: how much the knowledge counts (18 December 2026, criterion fixed before the run)

Of the 40 sequential cases whose disease has knowledge, the documented diagnosis is in the top 10 before the
genetic test in 8 (class 16): 13 are lost for lack of information in the profiles. The owner's decision: review
those diseases in every source available, in a research partition kept apart from the product (ARCHITECTURE, "The
research partition of the knowledge"): PubMed abstracts, Europe PMC's full texts under any Creative Commons
licence (BMJ's included), StatPearls, GeneReviews, and the textbooks only from PDFs the owner holds.

- **No circularity**: the store's publications are never read; for each disease only the texts published before
  the earliest publication of its case (`bench-diseases` writes `pmids.txt`, `published_before.json`).
- **Fairness**: reviewing only the documented diseases would favour them over every other candidate. So each
  case brings its competitors: the first diseases ranked before the genetic test in the reference run
  (`top_after_exams`, `--competitors`), reviewed in the same way and the same time window. The curated
  manifestations are not added twice (`research_profiles.py` keeps only what a text adds).
- **The run**: `research-knowledge`, Nemotron free and Muse paid, at most 5 USD a run (the router never spends
  more), the cases missed before the genetic test first; a first run on 3 cases with 5 competitors each and
  the index's sources only (`--index-only`: PubMed abstracts, Europe PMC reviews, StatPearls, GeneReviews)
  gives the cost of a disease, from which the rest is estimated before it is launched. Never a knowledge
  Release.
- **The measure**: `sequential-cases` with `research_run` against the reference run without it, same seed, same
  cases, paired.
- **Criterion**: the research profiles count if, in the knowledge-present stratum, the documented diagnosis
  before the genetic test enters the top 10 (strict) in more cases with McNemar p < 0.05, and no case is lost at
  the end (final top 10 stays 40/40). Otherwise the result is recorded and the knowledge is not the bottleneck.
- **First run (19 December 2026, 4.75 USD)**: 3 cases with 5 competitors each, 18 diseases, the index's sources
  only. The budget reached after 5 diseases (Niemann-Pick type A, sialuria, mucolipidosis II, ALG8-CDG with no
  text, Hurler): 34 texts, about 0.14 USD a text, abstracts as dear as full texts (the cost is in the
  verification, not in the length). Found and corrected, for every review: Europe PMC's `TITLE:"Niemann-Pick
  disease type A"` drops the one-letter word and gave four reviews of type C, read for type A (11 of its 35
  manifestations); a text is now read for a disease only when its title names it (`title_names`). Of the 168
  manifestations only a text states, 32 have an HPO code, the only ones a Phenopacket case can meet; and the
  competitors gain too (Hurler gained vomiting, axial hypotonia, language delay, all in the Niemann-Pick case).
  At this cost the fair measure on 40 cases (about 200 diseases) would need about 250 USD: beyond the credit.
- **Whatever the result**: nothing of it enters the product without a legal opinion and, where needed, the
  publishers' licences.

### The HPO linker (19 December 2026): not adopted

The first research run showed where knowledge is lost: of the 168 manifestations only a text stated, 32 had an HPO
code, and a Phenopacket case meets a profile only through HPO codes. A linker without any model was tried, in
stages: `exact` (name or exact synonym, what `Terms.find` already does), `variant` (the same content words without
order, plural or possessive), `contained` (the longest run of the words that is a term, refused for absent, family,
risk...), phenotypic abnormalities only. Measured on GSC+ (Lobo et al. 2017, from Groza et al. 2015: 2,773
mentions in 228 PubMed abstracts annotated by curators; only the annotations read; workflow run of 19 December).
Criterion fixed before the run: a stage is used when the 95% upper bound of its errors is under 2%, a term at or
above the gold one counting as correct.

| Stage | Links | Correct | Correct, broader | Wrong | 95% upper bound |
|---|---|---|---|---|---|
| exact | 968 (34.9%) | 915 | 28 | 25 | 3.6% |
| variant | 364 (13.1%) | 332 | 23 | 9 | 4.3% |
| contained | 133 (4.8%) | 28 | 41 | 64 | 55.6% |

No stage passes: `variant` and `contained` are not adopted and removed (the code kept as a patch in the notes).
`contained` is wrong in half its links (a run of words is not what the finding is: "anomalies of the collecting
system" became collectionism, "cleft lip and palate" a cleft lip only). `variant` loses meaning with the plural ("lipomas" is multiple lipomas). The `exact` matching in use
also disagrees with the curators in 25 mentions (2.6%), but mostly where GSC+ chose an older term: "severe mental
retardation" is today HPO's exact synonym of severe intellectual disability, the curators wrote profound (11 of the
25); "flat face" and "pulmonary valve atresia" are HPO terms the curators did not use. So GSC+ cannot judge the
matching HPO itself declares; it says only that no rule beyond it is safe. Linking what a publication states as a
kind of an HPO term stays with the interpreters (`reading/normalize.py`), which needs credit.

### The case's own labels (19 December 2026, criterion fixed before the run)

The owner's question after the HPO linker: "why does the case arrive only as a list of codes? It should come with
code, description and every synonym". It does: each finding of a Phenopacket is a code with its name, and through
HPO the code has its definition and its synonyms of every kind (Macrocephaly: seven exact, others broad and in
lay words, "Big head"). The linker had looked for a text's words among all of HPO's terms, and only the exact
synonyms are used by the matching in place. The question to ask is narrower: is this manifestation one of this
patient's findings?

- **The rule** (`case_diagnosis.coded_by_case`, with `hpo_below(...).labels` and `label_key`): a manifestation with
  words only takes the code of a coded finding of the case when its content words, without order, plural or
  possessive, are the name or a synonym of any kind of exactly one of the case's findings; in a copy of the profile,
  for this case only; the background is the library's with the copy in place (`background_replacing`).
- **Explored on GSC+** (designed after seeing it, so it does not count): with the right term among the case's
  findings, 1,514 correct, 1 wrong, 1,258 without a code (coverage 55%, against 35% for the matching in place); with
  the right term absent, no false match in 2,773 trials; 1 wrong in 1,661 codes (95% upper bound 0.29%).
- **The measure**: `case-label-bench` (free) on the HPO-annotated corpora not seen before (ID-68 and
  GeneReviews as published by PhenoBERT's authors on Hugging Face, any of PhenoTagger's corpora other than GSC+, and
  any other given by its URL; the first runs found in PhenoTagger's zip only GSC+, 0 wrong in 1,350 codes but seen,
  and JAX, which gives each article's terms without the words that state them): each document's annotated terms are the case's findings, each
  mention's words a manifestation, against its own document (right term present) and against another (absent).
- **Criterion**: the 95% upper bound of the wrong and false matches, among all codes given, under 2% on the unseen
  corpora. Until then `CASE_LABELS` stays off; if it passes, it is switched on and the benches are run again (no
  case worse at the end).
- **Result (19 December 2026): adopted.** Unseen corpora: ID-68, 866 mentions in 68 notes, 540 correct, 1 wrong,
  no false match; GeneReviews, 352 mentions in 10 chapters, 249 correct, no error. In all 1 wrong in 866 codes, 95%
  upper bound 0.55%; coverage with the right term present 65%. The one wrong is the gold's: "developmental
  dysplasia of the hip" was annotated as global developmental delay, the rule gave hip dysplasia. GSC+ (seen) 0
  wrong in 1,350 codes; "val" (origin unknown, set aside) 0 in 364. `CASE_LABELS` is on. The benches do not change:
  none of the 224,760 manifestations of the curated library (10,629 profiles) is without a code, so the library
  stays as it is; the rule acts on what the texts add (the research partition, the reviews, the product).
- **Not covered**: a patient's finding in words only against a coded manifestation (the reports of the product):
  the candidates would be all the library's codes, which is the linker's mistake again; it needs its own measure.
- **The opposite direction (20 December 2026, criterion fixed before the run)**: a patient's finding in words only
  (the reports of the product) against coded manifestations. The candidates cannot be all of HPO (the linker's
  mistake); they would be the manifestations of the first 20 hypotheses, a few hundred codes. `case-label-bench`
  measures it on the same unseen corpora with pools of 100, 500 and 2,000 distinct codes (the mention's own document's
  terms with others drawn with a fixed seed; without its own for the right term absent). Criterion: at 500 codes the
  95% upper bound of the wrong and false matches under 2%; if it passes, the finding in words takes the code of the
  one manifestation of the first 20 hypotheses it names, and the ranking is computed again once; else not built.
- **Result of the opposite direction (20 December 2026): adopted.** Pools of 100 codes: 1 wrong in 794 codes;
  500 codes: 1 wrong and 1 false match in 826 codes, 95% upper bound 0.76%, under the 2% fixed before; coverage with
  the right term present 66%. The pool of 2,000 could not be reached (the unseen corpora hold about 560 distinct
  codes): it is the same as 500. `CASE_LABELS_FINDINGS` is on: a first pass on a copy of the case gives the first
  20 hypotheses, the finding in words takes the code of the one manifestation of theirs it names (the fact keeps its
  words and says where the code came from, `details.concept_from`), and the path runs once on the case. A finding
  in words cannot bring a hypothesis by itself: only the coded findings do.

### The interpreters choose the term (22 December 2026, criterion fixed before the run)

Frank's question after the first published cases: why do the findings read stay without a code, when HPO has a term
for almost every symptom ("Increased circulating ferritin concentration", "Jaundice" with "Yellow skin" as a
synonym)? Because the code of an agreed finding comes from HPO's exact names, or from up to 8 candidates that share
words with the finding, and the interpreters may only choose among those: "breathless on exertion" shares no word
with "Dyspnea" or its synonyms ("Shortness of breath", "Difficulty breathing"), so the right term is never shown;
a finding with no candidate is not even asked. Not every finding needs a code (a normal finding, the history, a
treatment), but every problem of the patient does: the profiles of the diseases are written in codes.

- **The directive** (`reading/normalize.py`, `PROPOSE_TERMS`; removed 24 December 2026, below): the interpreters read the
  finding in its sentence as before and choose among the candidates; when none is right, each names the term it
  knows, with its identifier and name, from HPO's phenotypic abnormalities. Melampo only checks that the term exists
  and is a phenotypic abnormality (an identifier carrying another term's name is refused); the code stands when
  every interpreter gives the same one; otherwise the finding keeps its words, and still meets the diseases through
  names and synonyms (the case's own labels).
- **The measure**: `coding-bench` on ID-68 and GeneReviews, mentions annotated by curators and not seen; each
  mention with its sentence is a finding, coded as a case's finding (the term it is or the most specific it is a
  kind of). Correct: the gold term or one above it; wrong: any other.
- **First run (23 December 2026)**: stopped at the fourth document (a GeneReviews chapter: its findings in one
  question ran out of room, "length"), 0.15 USD; 57 mentions: 47 correct with the directive, 46 without, none
  wrong. Corrected for every reading: at most 20 findings in one question of the codes (`ITEMS`).
- **Second run (24 December 2026)**: stopped again at the same chapter, with 20 findings per question (0.16 USD; 57
  mentions: 48 correct with the directive, 47 without, none wrong). Corrected for every reading: a question out of
  room is asked again in two halves; a single finding still out of room keeps its words and is counted. In the
  bench, a document not read no longer stops the run (three in a row do).
- **Criterion**: with the directive, the 95% upper bound of the wrong codes among all codes given under 2%, and more
  correct codes than without it (the choices among candidates, read in the same answers).
- **Third run (24 December 2026), all 78 documents, 1,218 mentions, 3.61 USD**: with the directive 983 correct, 55
  wrong, 180 without a code (bound 6.6%); without it 966 correct, 51 wrong, 201 without (bound 6.3%). The 21 terms
  named by the interpreters: 17 correct, 4 wrong (bound 38%). Scored with HPO's `replaced_by` (24 December 2026,
  for every run: three gold terms are obsolete, replaced by the very codes Melampo gave). **Not passed; the
  directive was removed** (code kept as a patch in the notes). The general corrections stay: at most 20 findings
  per question, a question out of room asked again in halves.
- **What the run shows of the coding in place** (a limit, section 6): by step, HPO's exact names 11 wrong in 751
  (bound 2.4%), the choice among candidates 40 wrong in 266 (bound 19%). Many of the 51 discordances with the gold
  are not Melampo's errors: the gold's own errors (developmental dysplasia of the hip annotated as global
  developmental delay, placenta previa as placental abruption, downslanting eyes as strabismus, a thick corpus
  callosum as its hypoplasia) and codes more specific than the gold's (Chiari type I malformation, epicanthus
  inversus, miosis); others are, or may be (weakness coded as asthenia where the gold says muscle weakness, sandal
  gap for a second toe). Who decides is a person: the discordances (`discordances.jsonl` of the run, the corpus's
  words, never committed) go to two people, the second blind, a third deciding; then the bound is computed again.

**Without two people (24 December 2026)**: no two people are available for the review now; two measures that need
no one's judgment, criteria fixed before their runs.

- **The judges, measured** (`coding-bench`, mode `judge`): each of the 51 discordances goes to Melampo's two judges
  (`reference_sources.JUDGES`, Claude Sonnet 5 and Gemma 4, of other families than the interpreters), blind: the
  sentence, the words and the two terms with HPO's definitions, in an order drawn by the item's digest, never
  saying whose; answer A, B, both or neither. No example, no reading of ours. Hidden among them, 300 controls with
  a known answer: mentions where the gold and Melampo give the same code, against the nearest term of HPO that is
  neither that term nor above nor below it, nor its name with words added or taken away. **Criterion**: a verdict
  counts when the two judges give the same; the judges count when, on the controls they agree on, the 95% upper
  bound of their wrong verdicts is under 2%. Then the codes are scored again (a discordance the judges give to
  Melampo, or to both, is correct; one in doubt stays wrong) and the coding passes if its bound is under 2%. Known
  limit: the controls are easier than the discordances. A measured judgment, not a confirmation: a person's review
  stays to be done.
- **The diagnosis** (`published-cases`, every run): each case is diagnosed again, on what was read and with no
  interpreter asked, with the codes of the choice among candidates (`kind_of_in_context`) left as words
  (`rank_without_the_step`; `codes_step_effect` in the summary). The documented diagnosis is a certain source.
  **Criterion**: on the cases where the step gives codes, if the documented disease stands lower with them in more
  cases than higher, the step's codes leave the diagnosis (they stay on the card, beside the words); otherwise they
  stay, the cases where they push the disease out of the first 10 or 20 read one by one.
- **The judges' run (25 December 2026, 0.20 USD)**: on the controls Claude Sonnet 5 wrong 3 in 300, Gemma 4 1 in
  300; agreed on 298, wrong 1 (bound 1.6%): **the judges count**. The 51 discordances: 33 Melampo's code, 7 the
  gold's (weakness coded as asthenia where the sentence speaks of the muscles, 5 times; a hand's contractures as
  multiple joint contractures; absent visual fixation as an abnormality of vision), 11 in doubt (the judges differ,
  mostly one answering "both"). Scored again: 18 wrong in 1,017 (bound 2.6%): **the coding does not pass 2%**. By
  step: HPO's exact names 6 in 751 (bound 1.6%, passes); the choice among candidates 12 in 266 (bound 7.2%, does
  not pass). Whether the choice's codes help or harm the diagnosis is the next measure (published-cases, criterion
  above).

**The risky synonyms (25 December 2026)**: all six wrong codes of HPO's exact names in coding-bench came through an
exact synonym whose words HPO also uses for terms outside that term's branch ("weakness", exact synonym of
Asthenia, is also in Muscle weakness, Facial weakness; 162 such synonyms in all HPO): 64 codes, 6 wrong; the other
687 exact names and synonyms, none. The directive `RISKY_SYNONYMS` (`reading/normalize.py`, off until measured):
such a synonym is not taken as certain; its term becomes the first candidate and the interpreters choose reading the
sentence. The rule comes from HPO itself, for every word. It follows how comprehension works: every meaning of a
word is first activated, without the context, then the context selects (Swinney 1979; Rayner, Pacht and Duffy
1994; Kintsch 1998, section 5.1). On BioCreative VIII Track 3 (physical examinations, never seen) the risky synonyms
are 15 of 2,840 findings, all right: too few to measure. The measure (`coding-bench`, mode `synonyms`): up to 300
sentences never seen with a risky synonym (MedCaseReasoning's train split; published-cases reads test and val), at
most 10 for each synonym; where the interpreters' code differs from the synonym's, the two judges settle it, blind,
among 300 hidden controls of known answer from BioCreative VIII Track 3. **Criterion**: the judges count (agreed
wrong verdicts on the controls, bound under 2%) and the directive wins more mentions than it loses (a mention left
without a code, or in doubt, counted as lost), exact sign test p < 0.05.

**The first run of the measure, and why it measured nothing (27 December 2026, 0.95 USD)**: it made a finding of
every risky synonym found in a sentence, without reading the sentence: only the words, no state, no subject, no
"what". The judges counted (0 wrong in 296 agreed controls). Same code 143; a different code 25 (15 the directive's:
drug hypersensitivity, not emotional hypersensitivity; a duplicated renal collecting system, not collectionism;
decreased sweating, not hyperhidrosis; 5 the synonym's; 5 in doubt); no code 132. The 132, read one by one: 38 words
inside an expression meaning something else (elevated lactate *dehydrogenase*, ten times; tumor *markers*;
varicella-zoster virus PCR; renal collecting system; *decreased* lumbar lordosis), 18 findings denied ("She denied
weakness"), 20 hypotheses, another person's findings or a vaccine, 6 findings whose synonym is wrong too
(right-sided weakness); 40 findings the synonym coded right; 10 in doubt. In 82 the interpreters rightly gave no code,
and the criterion counted them lost. The measure is rebuilt; its result is not a decision.

**The measure rebuilt (27 December 2026)**: as a patient's text is read. 120 sentences never seen (MedCaseReasoning's
train split; the first run's 254 cases left out, `data/reading/seen_cases.txt`, identifiers only), at most 2
for each risky synonym, each read with the sentence before and after it by the one procedure (two interpreters, the
reader's knowledge, agreement); the agreed cards named by a risky synonym are coded without the directive (the
synonym's term) and with it, the question of the codes seeing each card whole (state, subject, what, site). The
judges settle, blind among 300 hidden controls, every different code and every card left without a code (the
synonym's term against the nearest other candidate). Every answer is kept; a run stopped by the budget is resumed.
**Criterion**: the judges count; the directive wins more than it loses -- won: a different code the judges give to
the directive, no code where the judges say the synonym's term was wrong; lost: a different code they give to the
synonym, no code where the synonym's term was right, any doubt -- exact sign test p < 0.05.

**The codes in context: three directives on every card read (28 December 2026)**: the first 36 texts of the rebuilt
measure (4.22 USD; then stopped, the rest not read) showed the reading working: the fragments of the first run became
whole findings ("elevated lactate dehydrogenase", "incomplete right bundle branch block", "loss of lumbar lordosis").
Of 18 cards named by a risky synonym, 10 kept their code, 1 was corrected (weakness, what "muscle strength": Muscle
weakness), 7 were left without a code, for two causes reconstructed from the questions: the state of the card
("without eosinophilia", "no muscle atrophy": both interpreters answered none with the right term among the
candidates) and candidates from the name only ("progressive generalized weakness" read as the name "weakness" and the
site "generalized": "Generalized muscle weakness" not among them). In the choice among candidates the interpreters
chose a term for 35% of the 570 findings asked. Two more directives, off until measured: `STATED_FINDING` (the
question says a finding stated absent or uncertain is coded as the finding itself, its state staying on the card)
and `WHOLE_CARD` (after today's candidates, those of the text's own words and the site, up to as many again). The
measure (`coding-bench`, mode `context`): 50 texts never seen (the cases of both synonyms runs left out,
`data/reading/seen_cases.txt`), each read by the one procedure; every agreed card coded as today and with
each directive alone; a changed code settled by the two judges, blind, among 300 hidden controls from BioCreative
VIII Track 3 (denied findings included; the judges told, as HPO annotates excluded phenotypes, that a denied finding
is named by its own term). **Criterion, for each directive**: the judges count and it wins more cards than it loses
-- won: a code the judges give to it over today's, a right code it gives where today gave none, a wrong code it
avoids; lost: the reverse, and any doubt -- exact sign test p < 0.05.

**The fourth directive (28 December 2026)**: the first 20 texts of the measure (4.10 USD, 237 cards) showed the three
directives changing few cards (7, 5 and 3) and 149 cards (63%) without a code: about half rightly (tests, age and
sex, operations, normal values, attributes of a finding such as a mass's shape), about 30 findings of the patient
whose right term was mostly not among the 8 candidates, which share words with the card and are ranked by them, the
frequent words winning ("secondary epilepsy": Secondary hyperparathyroidism, Secondary amenorrhea, not Seizure;
"lower limb paraparesis": Lower limb phocomelia, not Paraparesis; "semicoma": Hyperkalemia, not Stupor or Coma;
"erythematous papules": Jaundice, Dry skin, not Papule). `SEARCH_NAMES` (off until measured): for the findings
HPO's exact names did not code, each interpreter writes up to three names under which a clinician would look it up
in HPO; the exact terms of those names, then their candidates, join today's, and the interpreters choose among HPO's
terms with agreement, as today. A name only searches, it is never a code (unlike the directive removed on 24
December). An encoder searching by meaning was the other way (in October the right term among its first 10 in 97-99%
of cases), set aside: no encoder at run time since 5 October (D22). Measured in the same run, with the same
criterion, only on the 30 texts read after it came.

**The first judging of the codes in context is not a decision (28 December 2026)**: all 50 texts read, 605 cards
(11.99 USD in three runs). As judged, none of the four directives passed: `STATED_FINDING` won 17, lost 18;
`WHOLE_CARD` 10 and 20; `RISKY_SYNONYMS` 1 and 5; `SEARCH_NAMES` (368 cards, the 30 texts after it came) 33 and 27.
Four defects of the measure, found reading every lost card:

1. one whole question of Claude Sonnet 5 came back without a usable answer: its 20 findings of 98 were counted as
   doubts, so lost (9, 9, 1 and 11 of the losses above);
2. the 300 controls were those with the smallest digests, and the questions followed the digests: 78 of the 98
   findings stood in four questions without a control. They were not hidden among the findings, as written above. The
   same in the judging of 25 December: 31 of the 51 discordances stood in the last two questions, without controls;
   its result (18 wrong in 1,017) is to be judged again;
3. the denied findings said to be among the controls were none: the words of a finding marked normal hold its "no",
   and the controls asked for words equal to HPO's name;
4. the judges saw the terms without the state of the card: "negative antinuclear antibody", read as present, was
   given right as "Antinuclear antibody positivity", a positivity the patient does not have (5 of the 17 won by
   `STATED_FINDING`).

Without the lost question the counts are 17 and 9, 10 and 11, 1 and 4, 33 and 16; they are not a result either
(defects 2 to 4). **The judging rebuilt**, the readings and the codes unchanged and nothing asked again to the
interpreters: one way of asking for every measure (`ask_judges`), the controls spread among the findings, every
answer kept, a finding without an answer asked again twice in smaller questions and never counted as a doubt; the
judges settle two statements, a term with the state of the card (present, absent, uncertain; in whom), a more general
term not wrong for that; 396 controls in the criterion: 300 right terms, 16 right terms of findings denied, 80 right
terms in the wrong state (20 denied findings said present), known answer neither; 60 pairs of wrong near terms
reported apart, their known answer not certain. **The criterion is the one fixed before**: agreed wrong verdicts on
the controls under 2% (95% bound); each directive won more than lost, sign test p < 0.05; nothing left unjudged. Each
interpreter's choice for every finding is rebuilt from the answers kept (`choices.jsonl`), to tell a finding left
without a code by both from one the two coded differently.

**The codes in context: the result (28 December 2026, 0.34 USD)**: every finding judged, 349 controls settled by both
judges alike. None of the four directives passed:

| Directive | Won | Lost | p |
|---|---|---|---|
| `STATED_FINDING` | 18 | 17 | 1.0 |
| `WHOLE_CARD` | 14 | 15 | 1.0 |
| `RISKY_SYNONYMS` | 2 | 4 | 0.69 |
| `SEARCH_NAMES` | 34 | 26 | 0.37 |

The judges did not count either: 7 wrong on the controls (bound 3.7%), 6 of them terms nearly equivalent. On a state
said wrong Claude Sonnet 5 accepted 38 of 80, Gemma 1. The first three directives were removed on 29 December, with
their measures (`coding-bench`, modes `synonyms` and `context`). `SEARCH_NAMES` gave a code to 42 findings that had
none (34 right, 1 wrong, 7 in doubt); its other losses were 18 codes of today dropped or changed, because its
candidates joined the first question. **The cause behind the denied findings** is before the codes: both interpreters
understand a negative result, and write it in different fields of the card ("negative" and present; "positive" and
absent), so the comparison empties its state (33 of 605 cards, about 22 of them negative tests); and the question of
the codes asked for a term without its state.

**Three directives, one at a time (29 December 2026)**, off until each passes its own measure
(`scripts/directives_bench.py`, workflow `directives-bench`); no example is given in any of them:

1. *form* -- `ONE_FORM` (`reading/prompt.py`) and section 8 of the manual (`data/reading/manual_denied.md`: Kintsch
   1998, chapter 3; GA4GH Phenopacket Schema; Altman and Bland 1994): the result of a test is one finding, written as
   the result (first wording withdrawn, below);
2. *state* -- `TERM_AND_STATE` (`reading/normalize.py`): the HPO term and whether the patient has what it names,
   decided in one answer by each interpreter, the manual before the question; the same term with two states keeps the
   term, its state a doubt; the card's own state, said of its own words, is kept beside it;
3. *reserve* -- `SEARCH_NAMES`, now only for a finding every other step left without a code: it can no longer change a
   code of today.

Texts: 12 passages of case reports never seen (MedCaseReasoning's train split; one for each case, the 332 cases of the
earlier measures then left out, `data/reading/seen_cases.txt`), each with a result reported as not found; *form* reads them
twice, *state* and *reserve* use its readings. The judges answer yes or no to one statement, not knowing which way gave
it, among 240 controls of known answer (BioCreative VIII Track 3, 60 for each kind: present and absent, said rightly
and wrongly); the state is judged by Gemma alone in *form*, by both judges elsewhere. **Criteria, fixed before any
run**: the judges count with wrong verdicts on the controls under 5% (95% bound; they judge both ways alike, and are
not Melampo); *form*: fewer emptied states, Fisher's exact test p < 0.05, the wrong states and the findings read by one
interpreter alone not significantly more; *state* and *reserve*: more won than lost, exact sign test p < 0.05. Fewer
than 6 changes: "too few", no decision. **A pass is not the switch**: 12 texts cannot show an error rate under 2%; every
statement judged wrong is read again on its sentence, and the effect on the diagnosis is measured apart.

**The first wording of *form* withdrawn (29 December 2026, 3.00 USD)**: 11 of the 12 texts read both ways, then the
budget; nothing judged, and not completed. The findings with an emptied state did not decrease clearly (5 of 75 today, 4
of 85 with the directive); the negations written in the interpretation did (12 to 1). The reason to withdraw it is
another: asked for "the thing the test looks for, absent", both interpreters wrote statements the text does not make --
from a negative Mantoux test, tuberculosis absent; from negative cultures, bacteremia and bacteriuria absent; from
negative serologies, HIV, hepatitis B and hepatitis C infection absent: 6 findings in 2 texts, 5 of them with an HPO
code, some beside a second finding for the same test. The error was in the directive and in section 8 of the manual, not
in the reading: a negative result is not the absence of the disease (Altman and Bland, BMJ 1994;309:102), and the
Phenopacket Schema records a test's result as a measurement, not as an excluded feature. Both are rewritten: the result
of a test is one finding, the test with its result; a disease is written only when the text speaks of it. They were
never on for a patient. The new wording is to be measured on new texts (the 11 read are among the 343 left out).
**On these texts today's reading gave no code to any negative test**: an emptied state did not reach a coded finding, so
its effect on the diagnosis is to be shown before spending more on it.

**The training of the interpreters (29 December 2026)**, `scripts/reader_training.py`, built and never run on a
patient's data: there is no confirmed reading yet. The criterion is that of COMPLIANCE_RISK §5: on the questions of the
measuring part (one case in five, never trained on) the errors with the adapter under 2% (95% bound), fewer than
without it, none new; no training sentence returned word for word when its first half is given, unless the model in use
returns it too. With no error at all the bound asks for 149 measured confirmations, so about 750 in all. Defect found
and corrected in the rows prepared since 27 November: a row was the whole directive on a sentence with one card as its
answer, and a sentence stating three findings would have taught to write one; a row is now the question on one finding
that each interpreter already answers in the comparison. The script was run once on a toy model of random weights and
invented sentences, to verify that it trains, offline, and writes the fingerprints.

**The second look (30 December 2026, the owner's decision)**, `reading/second_look.py`: in use, NOT measured. It takes
the place of the recursive search inside the documents, which had its own pair of models and never ran on a case. Why
it matters: a finding in doubt weighs nothing in the ranking (`likelihood_ranking._contribution`), and in the 11 texts
read as today on 29 December 41 of 80 findings were in doubt, 38 of them for something the second look asks again; of the
25 with an HPO code, 8. (Texts chosen for a negative result, the hardest for the two forms: not an estimate for every
report.) What it does not know: whether two models that made the same kind of error at first make it together at the
second look; that is what is measured. **Criteria, fixed before any run**: `directives-bench`, mode *second-look*, on
the texts *form* has read (their first readings are kept: only the second look is paid), the statements it closes
judged by Gemma among the 240 controls: more won than lost, exact sign test p < 0.05, and the wrong among those closed
under 10% (95% bound); the 2% asked of Melampo needs about 150 closed statements without an error, gathered over the
runs. `published-cases` ranks each case with and without it on the same reading, at no further cost
(`second_look_effect`): with it the documented disease must not fall in more cases than it rises. **What does not pass
is turned off in the diagnosis**: until then a closed field counts as agreed, with both first readings beside it. With
the search, its benches were removed (`focused-comparison-bench`, `root-model-bench`); their results stay above.

**A doubt holds for what is in doubt (31 December 2026, the owner's decision)**: a doubt on a detail (side, how it was
observed, value, part of the report, whether it is a problem) no longer takes the weight away from a finding both
interpreters read as present or absent. In use, its effect NOT measured: in the 11 texts of 29 December 8 of the 25
findings with an HPO code were in doubt, 5 of them only for a detail (of all 80 findings, 41 and 14). `published-cases` ranks each case also as before, on the
same reading, at no further cost (`doubt_on_the_detail_effect`); the criterion is the same, fixed before the run: with
it the documented disease must not fall in more cases than it rises.

**The reading told back (31 December 2026, the owner's idea)**, `reading/told_back.py`: built, OFF, not measured. It is for
the error both interpreters make alike, which no disagreement shows. That it exists: two models that are both wrong gave
the same wrong answer 60% of the time on one leaderboard (Kim et al., ICML 2025); of the 266 codes both
chose alike 2 were wrong for both judges and 10 in doubt (24-25 December). **Criteria, fixed before any run** (`directives-bench`, mode *told-back*, on the readings of *form*,
already paid): about one finding in three altered on purpose -- 24 altered, 38 as they were on the 11 texts of 29
December, 8 findings left out -- of the altered, those at least one interpreter does not find the same, 95% lower bound over
80%; false alarms among the others (an objection to a statement Gemma finds right), 95% upper bound under 20%: a false alarm
is read again, at worst it is a doubt. **What a pass will not say**: an altered statement is an error the interpreters do not
hold themselves. Apart, and too few for a criterion, there are the 7 codes both judges found wrong: 5 the program
had given by the name alone ("weakness", a synonym of Asthenia), 2 both interpreters had chosen. Each is asked on its whole
note, with the right ones of as many other notes (corrected on 31 December, before any run: they were asked on the sentence
alone, and all called the interpreters'). Before it is turned on, its
effect on the diagnosis is measured as for the second look. The inventory of abbreviations is American English: an Italian
abbreviation it does not know is asked without a list.

**The context in every question (31 December 2026, the owner: the context is always part of it, in the reading, in the
interpretation and in the check)**, `reading/reader.py` (`IN_DOCUMENT`): built, OFF, not measured. An interpreter does not
remember what it has read: each question stands alone. The first reading, the second look and the reading told back carry
the whole document; two steps did not: the comparison of the two readings and the choice of the code carried the finding and
its sentence, and a code given by a name (HPO's, or the thesaurus's label) was given by its letters, asked of no one. With the
directive both steps carry the document, and a code given by a name is asked with the others: it changes only when both
choose the same other term, so it is never lost (the directive `RISKY_SYNONYMS`, not passed, lost 7 of 18). It is not
turned on unmeasured: HPO's exact names are today the surest step (6 in 751, doubts included), and the choice among
candidates the least sure. **Criterion, fixed before any run** (`directives-bench`, mode *in-document*, on the first readings of *form*,
already paid, with the whole case report in the questions and before the judges): more findings won than lost, exact sign
test p < 0.05, and not more wrong statements than today; with fewer than 6 findings changed, "too few". Then its effect on
the diagnosis, as for the second look.

## 6. Known limits

- The code of a finding, measured on corpora not seen (coding-bench, 24 December 2026): 51 codes in 1,017
  differ from the curators' (bound 6.3%), 40 of them from the choice among candidates (bound 19%); many are the
  gold's errors or codes more specific than the gold's. With the judges (25 December 2026): 18 wrong in 1,017
  (bound 2.6%), the choice among candidates 12 in 266 (bound 7.2%); its effect on the diagnosis is being measured;
  a person's review still to be done.
- The one procedure of reading reads the reports by default and is not measured by people yet (R18): its first run on
  60 Radiopaedia reports was analysed as development (no finding invented; 3 errors agreed by both interpreters;
  duplicates in 20 reports), and its corrections and the Kintsch reader's knowledge wait for the next run. The image side of a
  card, the pathologist's summary given to its cards and the comparison of a card's measure with the reference
  rows (R16) are in it since 27 November 2026, with the part of the document of each card and the router's choice,
  verified by tests with stand-in interpreters only. A document's identifiers are compared with the patient's (R22); a document
  that writes none cannot be checked; the review mask is built and not validated.
- The weights of the disease profiles are few: 6 of 79 manifestations of acute appendicitis with a measured
  accuracy; the numbers of the signs are often in subscription texts and in textbooks not yet among the sources.
- All labels so far are one labeller's; the "?" labels and the lists of findings of another structure wait for a
  radiologist.
- The reader does not recognise "nodule" or "free fluid" as abnormalities (they also name structures in UBERON);
  the negation of "not enlarged … with cysts" reaches the cysts.
- No Italian report of PARROT is left unused: the Italian side needs its own sample.
- The Rad-SpRL stratum of the role probe was labelled before the landmark role existed.
