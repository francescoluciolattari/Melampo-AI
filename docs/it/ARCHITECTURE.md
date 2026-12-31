# Architettura e modello dei dati

*[English](../en/ARCHITECTURE.md) · Italiano · verificata sul codice di `main`, 13 dicembre 2026*

Melampo trasforma i documenti di un caso clinico in un grafo del caso e in un differenziale ordinato. Ogni testo --
un documento del paziente o una pubblicazione medica -- si legge con una sola procedura (`melampo.reading`, 25
novembre 2026): due interpreti riempiono ciascuno una scheda per reperto (che cosa si osserva, dove, con quale
metodo, con quale interpretazione), le schede si confrontano sulla frase e campo per campo, un campo letto diverso
resta un dubbio, e i codici si danno solo dopo, a ciò su cui entrambi concordano. I testi dei pazienti li leggono
solo modelli su questa macchina. Fino al 25 novembre 2026 i referti li leggevano un lettore deterministico
(anatomia, grammatica, ontologie) e i modelli insieme; quel lettore è stato tolto il 15 dicembre 2026, quando la
procedura unica è stata confermata come lettura del progetto (VALIDATION, 2026-12-15).

## 1. Contesto

```mermaid
flowchart LR
  physician["Medico<br/>(immissione del caso, revisione)"] --> melampo
  hospital[("Documenti dell'ospedale<br/>pseudonimizzati alla fonte")] --> melampo
  subgraph melampo["Melampo (un'installazione, in ospedale)"]
    core["Acquisizione, lettori,<br/>grafo, differenziale"]
    local["Modelli linguistici locali<br/>(Nemotron 3 Ultra, Muse Spark Open;<br/>Gemma 4 come opzione)"]
    graph[("FalkorDB<br/>grafo dei concetti")]
    stores[("Archivi cifrati<br/>casi, conferme")]
  end
  ontologies[("HPO, UBERON, PATO, MONDO,<br/>LOINC, CIPI / ICD-9-CM<br/>(pin con DVC)")] --> melampo
  melampo -->|"probe di ricerca SOLO su corpora PUBBLICI"| openrouter["OpenRouter<br/>(PARROT, IU X-ray, MedMentions)"]
  melampo --> result["Differenziale strutturato<br/>+ domande per una persona"]
```

## 2. Dai documenti al differenziale

```mermaid
flowchart TD
  payload["Payload: nota, allegati (PDF, DOCX, immagini, DICOM),<br/>diagnosi confermata, identificativi"] --> prep["prepare_payload<br/>testo estratto (Nemotron-Parse se configurato)"]
  prep --> router["report_router: il modello dice solo il TIPO;<br/>indizi deterministici decidono con lui"]
  router --> lab["tabelle di laboratorio, LOINC,<br/>valori fuori range → HPO"]
  router --> path["referti di anatomia patologica<br/>(TNM, grading, margini)"]
  path -->|"la diagnosi con i suoi elementi"| rr
  router --> one["procedura unica di lettura (melampo.reading):<br/>una scheda per reperto, due interpreti su questa macchina,<br/>confrontati campo per campo; un dubbio resta un dubbio"]
  one --> codes["codici dopo: il tesauro, il nome esatto HPO,<br/>o il candidato che scelgono entrambi gli interpreti"]
  codes --> rr["lettura dei referti: schede concordate con il loro concetto,<br/>dubbi, domande per una persona"]
  rr --> cg["grafo del caso → stati delle manifestazioni<br/>→ percorso diagnostico (case_diagnosis)"]
  know[("conoscenza versionata: profili, tesauro<br/>(GitHub Release, FalkorDBLite)")] --> cg
  prep --> d1["router dei casi: caso nuovo, unione o conferma"]
  d1 -->|confirm_and_train| conf["conferma del caso:<br/>confronto con la proposta fatta prima"]
  d1 -->|nuovo / unione| ingest["CaseContext → bundle FHIR → aree<br/>→ discordanze della lettura"]
  lab --> ingest
  rr --> ingest
  ingest --> rapid["intuition engine, parte rapida:<br/>i candidati di rank_differential"]
  rapid -->|proposte| cg
  cg <-->|"parte laterale: salienza, onde,<br/>energia, ipotesi da escludere"| lateral["intuition engine,<br/>parte laterale"]
  base[("casi confermati, pseudonimizzati<br/>(FalkorDB, melampo_cases)")] -->|"MAC/FAC: casi simili,<br/>cosa cercare"| lateral
  ingest --> nexus["ramo nexus: candidati dal grafo, meccanismi,<br/>controfattuali (chiuso: non promuove nulla)"]
  cg -->|"il risultato (28 novembre 2026)"| res["DiagnosticResult"]
  graphnode[("grafo dei concetti")] --> nexus
```

Le linee continue girano oggi su `main`. La procedura unica ha avuto il suo consolidamento di sviluppo su 50
referti (VALIDATION, 2026-12-15); la revisione di una seconda persona indipendente è ancora da fare. Una parte è costruita ma mai eseguita:
l'addestramento (DPO, LoRA: nessuna GPU, nessuna etichetta confermata).

## 3. Componenti e loro stato

| Componente | Modulo | Stato |
|---|---|---|
| Estrazione dai documenti | `data/document_processing.py` | funziona; senza parser dice `no_text_extracted` |
| Procedura unica di lettura | `reading/card.py`, `reading/prompt.py`, `reading/knowledge.py`, `reading/agreement.py`, `reading/checks.py`, `reading/reader.py` | funziona; **primo run come sviluppo** (60 referti di Radiopaedia, 10-12 dicembre 2026), non ancora misurata da persone: predefinita per i referti (`MELAMPO_REPORT_READER=one`) e lettore della revisione sistematica; gli interpreti ricevono la conoscenza del lettore di Kintsch e il lettore controlla le schede concordate; vedi "Una sola procedura di lettura" sotto |
| Codici dopo l'accordo | `reading/normalize.py` | funziona: il tesauro, il nome proprio o il sinonimo esatto di HPO, o il candidato che ogni interprete sceglie nella frase tra le anomalie fenotipiche di HPO (il reperto di un caso: il termine più specifico di cui è un tipo, 13 dic 2026); spenti finché non sono misurati (29 dic 2026): lo stato del paziente deciso con il termine, e un reperto senza codice cercato con altri nomi; spento finché non è misurato (31 dic 2026, `reader.IN_DOCUMENT`): il documento intero nella domanda, e chiesto anche il codice dato da un nome; la sede dal lessico quando il suo nome è esattamente una classe |
| Tesauro | `reading/thesaurus.py` | funziona: scritto solo dalle pubblicazioni, versionato nella Release e nel grafo della conoscenza |
| Revisione sistematica per malattia | `scripts/disease_review.py`, workflow `disease-review`, `disease-review-update` | funziona, primi run: strati PRISMA, saturazione come parametro, giudici che verificano soltanto, pesi dall'accuratezza misurata, dalla frequenza aggregata, dalla direzione |
| Conoscenza versionata | `scripts/knowledge_release.py`, `memory/disease_knowledge_graph.py` | funziona: una pre-release di GitHub solo quando il contenuto cambia; file FalkorDBLite e grafo FalkorDB |
| Memoria delle prove | `memory/evidence_memory.py`, `memory/evidence_weight.py`, `memory/source_status.py`, `scripts/evidence_memory.py`, workflow `evidence-memory` | funziona su casi inventati (22 su 22) e sulla conoscenza di oggi (269.822 prove); i registri interrogati davvero il 30 dicembre 2026: 22.473 fonti, 392 con una correzione, nessuna ritrattata; nessun cambiamento vero della medicina ancora provato |
| Un libro letto una volta per tutte le malattie | `scripts/library_reading.py`, `reading/prompt.py` (`EVERY_DISEASE`) | costruito, **non misurato**: la sua direttiva non è mai stata data agli interpreti |
| Orchestratore dei referti | `data/report_router.py` | funziona: indizi deterministici e modello locale del lettore insieme (acceso quando il server locale è configurato; misura del router: 1,1% e 0,4% dei testi con un interprete mancato, contro il 20,4% dei soli indizi); un modello esterno è rifiutato per i testi dei pazienti. La procedura unica segue la sua scelta (27 novembre 2026): un documento solo per l'estrattore del laboratorio non è riletto dagli interpreti, una riga di una lettera già letta dall'estrattore entra nel caso una volta sola, e un allegato di nessun tipo riconosciuto va a una persona (inserito per errore, di un altro paziente, non medico o non pertinente) e non è letto nel caso. Prima, gli identificativi di ogni documento sono confrontati con quelli del paziente (`data/patient_check.py`, R22): il documento di un altro paziente resta fuori dal testo, dalle righe di laboratorio, dalle immagini e da entrambi i lettori, con la sua domanda per una persona |
| Linker anatomico | `memory/anatomy_linker.py`, `memory/chunk_lattice.py` | funziona; si astiene quando non è sicuro. Nella procedura unica dà dopo la sede di una scheda, con i suoi stadi deterministici e il lato della scheda (`reading/site.py`, 29 novembre 2026: sugli insiemi di collegamento 157/189, 70/87, 62/79 e 23/37 strutture, nessuna errata, come il linker stesso; prima 69%, 64%, 67% e 4%); dà anche le sedi che chiede la pipeline clinica (`read_sites`) |
| Banco del collegamento | `evaluation/linking_bench.py`, `scripts/run_linking_bench.py`, workflow `linking-bench`, `data/linking/` | funziona (29 novembre 2026), offline, nessuna chiamata a pagamento: il linker deterministico e il codice della sede della procedura unica (come scritto, e con il lato nel suo campo) sugli insiemi di collegamento, quattro esiti e il limite superiore dell'errore al 95%; 34 quasi-errori (lato, nome vicino o simile, segmento epatico, livello vertebrale), nessuno sbagliato. Tolte le modalità con embedding e la metà con i modelli di ottobre |
| Ciò che l'immagine dice contro il referto | `imaging/findings.py`, `imaging/density.py`, `imaging/size_tolerance.py` | funziona (8 dicembre 2026, regola del titolare: Melampo non valuta il referto, ne trova gli errori se esistono): a una persona va solo un errore manifesto, dove ciò che il referto dice è fisicamente impossibile oltre l'errore della misura (una dimensione fuori dai limiti di accordo tra due radiologi; «calcifico» senza calcio; «ipodenso» chiaramente più denso; «subpleurico» molto sotto la superficie; una struttura detta coinvolta distante più di un voxel di ciascun bordo). Ciò che l'immagine non può decidere è un dubbio (`doubts`), che resta nel percorso diagnostico e non va a nessuno: la lesione non trovata dal segmentatore, più regioni paragonabili (si sceglie quella nella struttura nominata, poi quella della misura scritta, quando è l'unica), una regione fuori dalla struttura nominata, una parola di composizione (i radiologi concordano su solido o subsolido con kappa 0,62-0,67). I margini a parole (spiculato, lobulato, netto, angolare) non si leggono sull'immagine: i radiologi non concordano (LIDC 0,16-0,22), quindi le parole del referto restano nel grafo come parole del referto. La composizione e le bande di densità si leggono all'interno, senza i due voxel esterni di volume parziale |
| Misure degli attributi di una lesione | `imaging/attribute_measures.py`, `data/imaging/attribute_measures.json` | funziona (29 novembre 2026; regola resa più severa l'8 dicembre 2026, prima che una misura si qualificasse): ogni attributo che misura l'interprete delle immagini, le misure fatte con le loro fonti, che cosa lo qualificherebbe. Conta nel confronto dei casi solo con due misure che rispettano la regola: contro esperti (almeno due esperti, lesioni su cui la regola non è stata scelta, almeno il 90% lette come un quinto lettore, dentro ogni categoria data dai lettori, nessun problema noto nel riferimento, e sulle lesioni in cui tutti gli esperti concordano errori sotto il 2% al limite del 95%, circa 150 lesioni così senza errori), e sulla stessa lesione ripresa due volte (RIDER Lung CT, concordanza di Lin o quota letta uguale almeno 0,90). I margini a parole (spicole, lobulazione, nettezza, angoli) non sono nel registro: non si leggono sull'immagine (`not_read_on_the_image`, con le fonti). **Oggi non ne qualifica nessuno** |
| Banco del confronto delle lesioni | `evaluation/lesion_comparison_bench.py`, `scripts/run_lesion_comparison_bench.py`, `scripts/lidc_probe.py`, `data/imaging/lidc_ratings.json` | costruito (29 novembre 2026), non ancora eseguito: ogni attributo contro i quattro lettori di LIDC-IDRI come un quinto lettore (i loro giudizi letti come le nostre categorie, o lo stesso attributo letto sul contorno di ciascun lettore), con a parte le lesioni su cui tutti i lettori concordano (8 dicembre 2026), il recupero per diagnosi con il confronto dei casi stesso (pari contati contro il bersaglio, accanto il livello del caso), e sulla stessa lesione ripresa (RIDER Lung CT) la reidentificazione, le triplette e la ripetibilità (Bland & Altman; la concordanza di Lin come misura del registro, 8 dicembre 2026). Primo run su LIDC-IDRI «misura» il 7-8 dicembre 2026 (73 noduli su 80: vedi VALIDATION). Dati pubblici, Kaggle, nessuna chiamata a modelli. Sostituisce il banco degli encoder di testo (`encoder-bench`, tolto: i suoi encoder non misurano questo confronto) |
| Parti comuni | `models/openrouter.py`, `utils/bounds.py`, `memory/mention_finder.py` | funziona (29 novembre 2026): un solo client OpenRouter per gli script (si ferma senza credito, 401/402), una sola copia dei limiti (Clopper-Pearson, Wilson), la lingua di un testo e le menzioni anatomiche fuori dal gold set. Il flusso non importa nessuna misura: `melampo.evaluation` contiene solo misure (`tests/test_flow_separation.py`) |
| Lettore Kintsch | `memory/ci_reader.py`, `memory/spatial_relation.py` | funziona; il secondo stadio legge il ruolo di riferimento |
| Biblioteca di riferimento | `memory/reference_values.py`, `data/reference/` | funziona: valori di riferimento con le fonti; ai modelli vanno solo le righe le cui parole sono state trovate sulla pagina (`verified`), una riga le cui parole non dicono ciò che dice la riga è `doubt`; il lettore ricalcola il confronto della riga citata, e la misura entra nel grafo del caso come valore con la sua riga (`add_measures`), così "milza 15 cm" rende presente la splenomegalia (20 novembre 2026). Nella procedura unica (27 novembre 2026, `reading/case_sides.py`): una scheda con una struttura e un valore scritto nella frase è mostrata a ogni interprete con le righe verificate della sua struttura, esame e unità, una domanda per documento; la riga conta solo se ogni interprete la sceglie, il confronto è fatto con il numero della frase, e interpreti che scelgono diversamente lasciano la misura senza riga, con il dubbio per una persona |
| Diagnosi di anatomia patologica al suo reperto | `data/pathology_findings.py` | funziona in entrambi i lettori (nella procedura unica dal 27 novembre 2026, `reading/case_sides.py`, `place_items`: stessa regola): la diagnosi con TNM, grado, margini, linfonodi e marcatori sulla sua scheda. Nella procedura unica il referto istologico non ha una regola sua: che cosa sia una scheda delle notizie cliniche (il quesito, un sintomo) lo dice la scheda, come in ogni testo |
| Indice delle fonti | `memory/sources_index.py`, `data/reference/sources.yml`, `scripts/sources_mask.py` | funziona: letteratura, trattati e documentazione che Melampo legge, come si raggiunge ciascuna e con quale licenza; una maschera su questo computer per aggiungere, modificare e rimuovere le fonti, attivarle per i profili delle malattie, aggiungere libri interi e documenti, siti ed editori, e provarle senza costo (29 dicembre 2026); una ricerca settimanale aggiunge documenti candidati; le righe dei riferimenti sono verificate dalle loro parole trovate sulle loro pagine |
| Sezioni del referto | `memory/report_sections.py` | funziona: indicazione, storia, confronto, tecnica, reperti, conclusioni (le sezioni LOINC dei referti). Nella procedura unica (27 novembre 2026) gli interpreti leggono la parte di ogni frase sul documento intero, come il radiologo, con o senza titolo (`part`, campo della scheda unica, obbligatorio, confrontato come gli altri); i titoli scritti nel referto la controllano, e una parte che contraddicono è un dubbio che resta nel percorso. Un sospetto del quesito è una malattia ipotizzata dal richiedente, mai un reperto attuale; una scheda del quesito, dell'anamnesi, del confronto o della tecnica non è cercata nell'immagine |
| Interprete d'immagine | `imaging/segmenters.py`, `imaging/findings.py`, `reading/case_sides.py` | funziona quando volume e segmentatori sono configurati; nella procedura unica (27 novembre 2026) ogni scheda del referto d'immagine appaiato al suo unico volume è cercata con la sua frase (VoxTell) nella sua struttura (TotalSegmentator), con gli stessi controlli; altrimenti ogni scheda dice perché non c'è immagine |
| Reperto → termine HPO | `memory/hpo_candidates.py`, `scripts/hpo_probe.py` | solo prove (90% sicuro, soglia 95%); sostituito dai codici dopo l'accordo |
| Grafo dei concetti | `memory/falkordb_graph.py`, `memory/concept_paths.py` | funziona, 636.733 archi verificati |
| Memory retriever | `memory/retriever.py` | **difetto**: inventa prove quando la memoria è vuota |
| Aree funzionali | `areas/*` | contano chiavi di dizionario, non il contenuto: da rifare |
| Discordanze del caso | `reasoning/case_discordances.py` | funziona (28 novembre 2026): ciò che la lettura manda a una persona, contato per tipo (scheda, contraddizione, riferimento, immagine, documento, non letto, termine). Dal 30 dicembre 2026 ciò che si conta è già stato riletto dai due interpreti (`reading/second_look.py`): è quello che la rilettura ha lasciato. Fanno escalation nel cancello del risultato e nei freni; non trattengono mai un risultato |
| Segnali del caso | `reasoning/case_signals.py`, `reasoning/policy_stack.py` | funziona (28 novembre 2026): regole esplicite, nessun peso. Escalation a una persona: discordanze nella lettura, un documento che nessun interprete ha letto, una gravità dichiarata `high`. Segnalazioni sul risultato: nessuna prova nella memoria, nessuna provenienza. Niente trattiene un risultato; una posizione segnaposto (`candidate_N`) non è mai il risultato (`no_candidate_found`). Sostituiscono rischio e incertezza pesati a mano e i cancelli a 0,35, 0,65 e 0,75 |
| Intuition engine, parte rapida | `reasoning/intuition_engine.py` | funziona (28 novembre 2026): i candidati di `rank_differential` (contenuto informativo dei reperti condivisi), nel suo ordine, al differenziale e a `case_diagnosis` come proposte; la parte laterale è `reasoning/lateral_intuition.py` (sotto, "L'intuition engine") |
| Casi confermati, analogia | `memory/case_base.py`, `memory/case_anonymisation.py`, `reasoning/case_analogy.py`, `scripts/case_base.py` | funziona (28 novembre 2026), **non ancora misurato**: il grafo di ogni caso la cui diagnosi è confermata da una fonte indipendente da Melampo (proposta nella maschera di revisione, confermata da una seconda persona), pseudonimizzato, in FalkorDB (grafo `melampo_cases`); ciò che esce dal titolare passa solo per la procedura di anonimizzazione; MAC/FAC sui fatti espliciti (concetti, sedi, direzioni del laboratorio, farmaci, ciò che l'interprete delle immagini ha misurato di una lesione); le diagnosi dei casi simili vanno alla guardia della parte laterale, il resto è riportato (cosa cercare, differenze) |
| Ramo nexus | `training/nexus_*` | funziona; la catena nexus è chiusa: propone e non promuove nulla finché la parte laterale non ha criteri misurati su casi pubblicati |
| Tolta: coerenza tra aree | erano `reasoning/area_coherence.py`, `reasoning/neuro_dynamics.py`, `models/quantum_belief_layer.py`, `evaluation/quantum_gate.py`, `models/quantum_research.py` | tolte il 28 novembre 2026 con i loro test: una sovrapposizione lessicale tra i riassunti delle aree e venti metriche con pesi scritti a mano, mai misurate, senza fondamento bibliografico per le formule; decidevano il router, il cancello del risultato (pi_score < 0,35, mismatch > 0,7), i freni, i tre modi dell'intuition engine e la promozione nexus. Le sostituiscono i segnali concreti |
| Grafo del caso | `clinical/case_graph.py`, `clinical/case_graph_builder.py`, `clinical/manifestation_state.py` | funziona: costruito nell'ingestione di ogni caso; quattro stati di una manifestazione |
| Ramo dei farmaci | `clinical/drug_branch.py`, `scripts/drug_sources.py` | funziona quando la cache locale è configurata (`MELAMPO_DRUG_CACHE`) |
| Profili delle malattie | `memory/disease_profiles.py`, `memory/profile_library.py`, `scripts/disease_profiles.py`, `scripts/disease_names.py` | funziona: solo fonti certe, nessuna persona conferma; li riempie la revisione sistematica, letti dalla conoscenza versionata (file, cartella, `knowledge.db` o `falkordb[:versione]`) |
| Percorso diagnostico sul grafo | `reasoning/case_diagnosis.py`, `reasoning/likelihood_ranking.py` | funziona quando i profili sono configurati (`MELAMPO_DISEASE_PROFILES`); **il risultato viene da qui dal 28 novembre 2026** (`diagnostic_orchestrator.from_case_diagnosis`): il suo ordine è il differenziale, con i dubbi, gli esami da proporre e i reperti non spiegati. Senza, il risultato è `no_candidate_found` con la ragione, e niente fa da ripiego. Il percorso di ottobre (`DifferentialEngine` e ciò che lo alimentava) è stato tolto il 16 dicembre 2026; si ordina tutta la libreria, come fa LIRICAL. Il ciclo diagnostico: l'esame successivo per informazione attesa (`reasoning/next_exam.py`, 15 dicembre 2026) |
| Conferma e unione dei casi | `training/case_confirmation.py`, `training/patient_matching.py` | funziona |
| Archivio dei casi confermati | `training/confirmed_case_store.py` | cifrato, anonimizzato (HMAC-SHA256) |
| Feedback delle revisioni | `data/review_feedback.py`, `data/deidentify.py`, `scripts/reading_confirmations.py` | costruito (27 novembre 2026), non ancora usato: il dubbio di una scheda risolto nella maschera di revisione con una risposta chiusa è una proposta; una seconda persona la conferma, una terza la decide quando non è la lettura di nessun interprete; la frase resta com'è scritta, de-identificata, e addestra solo se entrambi gli interpreti la leggono nella scheda confermata; un caso su cinque misura soltanto. L'archivio resta su questo computer |
| Addestramento degli interpreti | `scripts/reader_training.py`, `data/reading/training.yml` | costruito (29 dicembre 2026), mai eseguito: un adattatore LoRA per ogni interprete dalle letture confermate, su un computer dell'ospedale; accettato solo con errori sotto il 2%, meno che senza, nessuno nuovo, nessuna frase memorizzata (COMPLIANCE_RISK §5) |
| Addestramento | `training/dpo_config.py` | mai eseguito; dichiarato nel piano delle modifiche predeterminate ([COMPLIANCE_RISK](COMPLIANCE_RISK.md) §5): un archivio delle conferme, una procedura, un adattatore per modello; il LoRA dei ruoli delle parole (`lora_roles.py`, `model_profiles.py`) tolto il 27 novembre 2026 |
| Maschera di immissione e revisione | `scripts/review_mask.py`, `data/case_review.py`, `scripts/mask_common.py` | costruita, non validata (27 novembre 2026): una pagina su questo computer per aprire un caso, aggiungerne i documenti, dire quali si usano, leggere il caso e rispondere alle sue domande. Il documento di un altro paziente è scartato e non si può cambiare; un documento senza identificativi fa parte del fascicolo del paziente, usato salvo che una persona dica no; un documento in dubbio o di nessun tipo riconosciuto viene chiesto. Ciò che il sistema ha letto si vede solo dopo la risposta. I dubbi delle schede hanno risposte chiuse, la conferma di una seconda persona e la decisione di una terza; la diagnosi confermata va, pseudonimizzata, nell'archivio dei casi confermati (28 novembre 2026). Tutte le maschere: sezione 6 |

### Lettori locali dei referti

Le affermazioni sono lette da due modelli locali, scelti per misura su campioni etichettati prima di ogni lettura
([VALIDATION](VALIDATION.md), ctrate8 e ctrate9):

| Lettori | ctrate9, 293 item | Hardware (ordine di grandezza) |
|---|---|---|
| **Nemotron 3 Ultra + Muse Spark Open, entrambi con ragionamento** (predefinita) | 0 errori, 3 dubbi (1,0%); incertezza da Muse: 0 perse, 0 date | Nemotron 3 Ultra circa 8 GPU; Muse Spark Open circa 1 TB di memoria |
| Gemma 4 31B + Muse Spark Open con ragionamento (opzione) | 0 errori, 10 dubbi (3,4%) | Gemma 4 31B una GPU da 80 GB; Muse come sopra |
| Gemma 4 31B + Nemotron 3 Ultra con ragionamento | 3 errori, 11 dubbi (3,8%): non scelta | |

Un dubbio resta nel percorso diagnostico con il suo dubbio; solo una discordanza va a una persona. Configurazione:
`MELAMPO_LOCAL_CHAT_ENDPOINT` (solo questa macchina), `MELAMPO_LOCAL_CHAT_MODELS` con i nomi del server e
`+reasoning` (per esempio `nemotron-3-ultra+reasoning,muse-spark-open+reasoning`), `MELAMPO_UNCERTAINTY_FROM`
(predefinito Muse). Un lettore con ragionamento ha 8000 token e il ragionamento è chiesto dal template della chat
(`MELAMPO_LOCAL_CHAT_EXTRA` per un server che lo chiede in altro modo).

**Nessun'altra coppia di modelli legge il caso.** Fino al 30 dicembre 2026 una ricerca ricorsiva dentro i documenti,
spenta, aveva una coppia sua (Nemotron con Gemma 4: Muse, misurato su 25 casi il 14 novembre, capiva la domanda e
scriveva la risposta come frase invece che come l'azione attesa dal motore). La ricerca è tolta; ciò a cui serviva,
riguardare ciò che è in contrasto, è una rilettura degli stessi due lettori (sotto, "Una sola procedura di lettura").

**Termini di Muse Spark Open** (come li legge il titolare del progetto il 14 novembre 2026; da confermare nella
revisione legale): la dicitura "Built with Muse Spark Open" è obbligatoria ovunque Melampo sia distribuito o
mostrato con il modello; un modello che ne deriva (un fine-tuning, anche gli adattatori LoRA) è un derivato con gli
stessi termini e la stessa dicitura; la clausola sui minori riguarda chi usa il modello: chi usa Melampo non deve
essere minorenne.

### Una sola procedura di lettura (25 novembre 2026)

Ogni testo che Melampo legge -- un documento del paziente o una pubblicazione medica -- è letto con una sola
procedura, `melampo.reading.read_text`, con le stesse funzioni e gli stessi interpreti (Nemotron 3 Ultra e Muse
Spark Open, con ragionamento). Un referto e una pubblicazione parlano la stessa lingua: che cosa si osserva, dove,
con quale metodo, con quale interpretazione; il nome è un'etichetta.

1. **Una scheda.** Ogni reperto è descritto dagli stessi campi (`reading.card`): parole, nome, categoria, che cosa
   si osserva, la sua interpretazione (presente, aumentato, diminuito, normale, anormale, positivo, negativo),
   valore, soglia, sede, lato, metodo (`observed_by`), momento, e la frase. Cambia con il contesto solo ciò
   che il testo afferma: per un paziente, lo stato (presente, assente, incerto), quando (attuale, passato,
   ipotetico), di chi (il paziente, un familiare) e **se è un problema per il paziente** (sì, possibile, no, con il
   perché: 14 dicembre 2026, decisione del titolare); per una pubblicazione, le misure in una popolazione, la
   direzione senza numero, che cosa confrontano le misure e la natura (patologica, fisiologica). "È un problema"
   è la domanda del diagnostico, giudicata nel contesto di tutto il documento; "patologico o fisiologico" descrive
   la cosa in generale (una frequenza cardiaca alta con la febbre è fisiologica e fa parte del problema; le suture
   dopo un bypass non sono né l'uno né l'altro, e non sono un problema salvo che il testo ne dica qualcosa). Due
   letture diverse danno "possibile", un dubbio: "no" solo quando lo dicono tutti gli interpreti, così nessun
   problema si perde. Nel grafo del caso è un reperto da spiegare solo ciò che è o può essere un problema (i reperti
   non spiegati, il ciclo laterale); ciò che non è un problema resta come contesto del caso
   (`case_graph.to_explain`). Prima ogni scheda affermata era un reperto da spiegare: 1008 delle 4106 schede
   CT-RATE del 13-14 dicembre erano normali o fisiologiche ("trachea pervia"). La lettura del paziente riceve la
   stessa conoscenza dei banchi (il manuale, l'atlante con `MELAMPO_UBERON`: 15 dicembre 2026), e dopo l'accordo il
   lato del lettore segna ciò che il testo stesso mette in dubbio: un reperto detto presente e assente dallo stesso
   referto, una frase con un carattere invisibile (`reading.checks.discordances`). La direttiva è una (`reading.prompt`), la forma è una,
   e ciò che arriva in un'altra forma non si legge e si conta per il suo modello.
2. **Il confronto prima di ogni codice.** Le schede dei due interpreti si confrontano come due revisori
   confrontano i dati estratti su un modulo comune (Cochrane MECIR C45-C46): solo schede della stessa frase; lo
   stesso nome e la stessa cosa si appaiano direttamente; poi, una volta per testo, a ciascun interprete si mostra
   ciò che solo l'altro ha nominato (il nome e la frase, mai i suoi campi) e risponde: lo stesso di uno dei suoi, la
   sua scheda per esso, o non affermato; si appaia per "lo stesso" solo se lo dicono entrambi l'uno dell'altro, e
   una scheda data per il reperto dell'altro è una seconda lettura indipendente (25 novembre 2026, dopo il sesto
   run: una domanda per ogni coppia di schede è costata 722 domande per 13 testi e ha lasciato tre letture su
   quattro a un solo interprete); poi campo per campo, ciò che entrambi danno uguale è concordato e ciò che danno diverso è un dubbio
   (`reading.agreement`). Codificare prima creerebbe discordanze che il testo non ha: due codificatori
   indipendenti hanno dato lo stesso codice SNOMED CT a tre diagnosi su quattro (Del-Pinto et al., 2023), e codici
   diversi spesso dicono la stessa cosa.
   **La rilettura** (`reading.second_look`, 30 dicembre 2026, decisione del proprietario; in uso, non ancora misurata):
   in un caso, ciò che i due hanno letto in modo diverso è riletto, una volta, dagli stessi due sul documento intero. A
   ciascuno si dice quali campi sono diversi, mai che cosa era stato risposto: chi vede la risposta dell'altro la segue
   o difende la propria. Un campo si chiude solo quando ora entrambi lo leggono uguale e una delle prime letture lo
   aveva già detto (tre letture su quattro); un reperto scritto da uno solo è concordato quando ora entrambi ne danno la
   scheda; tutto il resto resta il dubbio che era, e ciò che entrambi avevano letto uguale non si tocca mai. Le due
   prime letture restano sulla scheda. Letto il caso, lo stesso reperto detto presente e assente, in un documento o in
   due, o a destra in uno e a sinistra in un altro, è riguardato da entrambi sui documenti insieme: una contraddizione,
   oppure un altro momento, un'altra sede, un'altra cosa. La stessa spiegazione da entrambi lo risolve, e le due
   affermazioni non si oppongono più nella diagnosi (`clinical.manifestation_state`); altrimenti una persona riceve una
   domanda con tutte le frasi. Nessuna affermazione è mai cambiata o tolta. Conta perché un reperto in dubbio non pesa
   nulla nella classifica. Una pubblicazione non è riletta: le sue affermazioni hanno i loro due giudici.
   **Il controllo a ritroso** (`reading.told_back`, 31 dicembre 2026, idea del proprietario; costruito, SPENTO finché non
   è misurato): la rilettura parte da un disaccordo, e un errore che i due fanno uguale non ne ha. Quando è acceso, dopo i
   codici, il programma dispone ogni reperto concordato di un caso in un modulo, una riga per ogni campo pieno della scheda
   e per il termine con cui è archiviato, copiati come sono (nessuna frase da comporre; non lo scrive un modello, che
   potrebbe aggiungere un errore o correggerne uno; un test scrive e rilegge ogni combinazione dei campi). Ogni interprete
   scrive prima che cosa vuol dire la frase con parole sue, ogni sigla per esteso, e solo dopo dice se l'affermazione è
   la stessa: una frase ricopiata nasconderebbe l'errore («IM severa» restituita come «IM severa»). I significati di una
   sigla vengono da un inventario pubblicato (`data/reference/clinical_abbreviations.tsv.gz`: 15.791 forme, inglese
   americano), si scelgono sul resto del documento, e se ne può scrivere un altro. Si chiede anche che cosa il documento
   dice e nessuna affermazione riporta. Una differenza non corregge nulla: un campo è riletto una volta da entrambi, e si
   chiude solo se entrambi ridanno ciò che c'era; una cosa, un termine o una sigla diversi sono il dubbio `told_back`; un
   reperto mancante entra solo se entrambi ne danno la scheda, altrimenti va a una persona. Che cosa non può vedere: un
   errore che i due rifanno sul documento intero.
3. **I codici dopo.** Si codifica solo la lettura concordata (`reading.normalize`): la sua etichetta nel
   tesauro; il nome proprio o il sinonimo esatto di HPO; altrimenti i candidati che condividono parole di
   contenuto si mostrano a ciascun interprete con la frase, in una sola domanda per tutto il testo, e la lettura è
   il candidato che scelgono tutti;
   altrimenti, da una pubblicazione, un nuovo concetto del tesauro, da un documento del paziente nessun concetto
   (il reperto tiene le sue parole). La sede di un reperto del paziente è la classe del lessico quando il suo nome
   è esattamente una.
4. **Il tesauro è conoscenza, non addestramento** (`reading.thesaurus`): i concetti su cui gli interpreti hanno
   concordato, ogni etichetta con la sua descrizione, la frase, la fonte e le risposte; qualunque modello lo legge
   allo stesso modo, come candidati. È versionato con la conoscenza (`thesaurus.jsonl` in ogni Release, parte
   dell'hash della versione; `KConcept` e `KLabel` nel grafo della conoscenza). Lo scrivono solo le pubblicazioni;
   la lettura di un paziente lo usa e non vi aggiunge mai nulla.

Il testo di un paziente va solo agli interpreti di questa macchina (`report_router.local_chat`, marcati
`local_only`; `read_text` rifiuta ogni altro); una pubblicazione può andare su OpenRouter. Lo stesso concetto si
incontra nel grafo del caso e nel profilo: un reperto e una manifestazione con lo stesso concetto del tesauro si
corrispondono come due con lo stesso codice HPO. Una scheda su cui gli interpreti non concordano entra nel grafo
del caso come reperto affermato con incertezza (dubbio, mai deciso). **Il dubbio vale per ciò di cui si dubita** (31
dicembre 2026, decisione del proprietario, `clinical.case_graph_builder.DETAIL_DOUBTS`): quando entrambi leggono che il
paziente ha il reperto, e differiscono sul lato, sul metodo con cui è stato visto, sul valore, sulla parte del referto o
sul fatto che sia un problema, quel dettaglio resta vuoto e in dubbio e va a una persona, e il reperto conta per ciò che
entrambi leggono uguale; prima non pesava nulla. Un dubbio sul fatto che il paziente lo abbia, su quando, su di chi sia,
sulla sua interpretazione, un reperto letto da uno solo, una contraddizione, un titolo che contraddice entrambi: il
reperto è in dubbio, come prima. Quando un interprete non dà una lettura
(una risposta interrotta non è una lettura: non si conserva, e il riepilogo lo dice), di quel testo nulla è
concordato né codificato, e in un tesauro entrano solo etichette che nominano almeno due interpreti (25 novembre
2026, dopo il quinto run). Un campo che ogni scheda deve dare (categoria, specifico, metodo, parte; la natura di una pubblicazione) che una lettura
non dà e l'altra sì è dell'altra, con il dubbio `<campo>_given_by_one`: non dato non è letto diversamente (26
novembre 2026, dopo il settimo run: 270 seconde letture senza categoria erano state scartate come disaccordo).

Dopo la prima revisione di tutto l'output (11 dicembre 2026: 60 referti di Radiopaedia, 310 schede, analizzati da
Claude come sviluppo, VALIDATION) quattro correzioni, dichiarate, ognuna universale: **le parti** -- quando guarda
i reperti dell'altro, un interprete può rispondere che un reperto dell'altro è più reperti suoi insieme ("frattura
di radio e ulna" è "frattura del radio" e "frattura dell'ulna"), e quando l'altro dice che ciascuno è quel
reperto, ogni parte è una coppia: prima il tutto e le parti restavano tre reperti (doppioni in 20 referti su 60);
un descrittore in più o in meno (dimensione, forma, margine, densità, estensione) è lo stesso reperto; **le stesse
parole** della stessa frase, lette una volta da ciascun interprete e da nessun altro, sono un reperto (due schede di
un solo interprete ciascuna avevano le stesse parole e due nomi); **l'incertezza come misurata** -- quando le
letture differiscono sull'incertezza di un reperto vale la lettura scelta per misura il 14 novembre 2026 (quella di
Muse, `reading.agreement.UNCERTAINTY_FROM`; `state_from` dice di chi), dove prima nove reperti con "likely",
"suggestive of" restavano vuoti; **la direttiva** -- il lato solo come scritto (mai dall'anatomia, mai una
direzione: "convex to the right" era diventato il lato destro), una parola che nega un'anomalia la rende assente e
una struttura normale che manca è un reperto presente (le due letture le scrivevano in modi opposti), quello che il
testo spiega come artefatto è l'artefatto e mai una lesione, una dimensione tagliata ("15x") non è un valore. Un
caso di un corpus pubblico, pubblicato anonimizzato (CT-RATE, Radiopaedia), può essere letto su OpenRouter
(`read_text(public=True)`); quello di un paziente mai.

**La conoscenza del lettore di Kintsch, data agli interpreti (12 dicembre 2026, decisione del titolare: "il lettore
come conoscenza che non porta errori e non li fa sbagliare nello stesso modo").** La lettura per affermazioni che la
procedura unica ha sostituito il 25 novembre riceveva, con ogni frase, il manuale, gli esempi verificati e l'atlante,
ed era controllata dal lettore: 0 errori su 293 item di ctrate9. La procedura unica riceveva solo la direttiva e il
testo. `reading.knowledge` dà a ciascun interprete, oltre al testo, solo ciò che vale qualunque cosa dica il testo:
**il manuale** (`data/reading/manual.md`, che cosa dicono le fonti di come una frase afferma ciò che afferma);
**l'atlante** -- per ogni struttura che il testo nomina con un nome esatto di UBERON, con un solo senso nel contesto e
che non sia il modificatore del nome di un'altra struttura, l'organo di cui è parte (raggiunto attraverso `part_of`,
mai una classe di organi, mai un lato). **Nessun esempio verificato dal 14 dicembre 2026** (decisione del titolare):
la lettura deve essere contestuale e semantica su qualunque referto, non per somiglianza con referti già letti; gli
esempi dati dal 12 al 13 dicembre erano scelti per il referto intero e portavano entrambi gli interpreti nella stessa
direzione ("evaluated in favor of" letto come affermato due volte). Il manuale dice invece, con le sue fonti, che
un'interpretazione che chi scrive offre come propria è incerta, qualunque siano le parole. Una sezione 8 del
manuale, su ciò che è negato (29 dicembre 2026), è data solo con la direttiva `ONE_FORM`, spenta finché non è misurata.
Mai dato: una lettura di questo testo (le risposte del lettore date ai modelli non davano
guadagno e venivano ripetute: role probe, 13 ottobre). Dopo il confronto **i controlli del lettore**
(`reading.checks`) svuotano, con un dubbio `checked:<campo>`, ciò che il testo non scrive: un valore il cui numero e
la cui unità non sono nella sua frase, un lato la cui parola non è scritta per il reperto (né è l'unico lato
che la sua frase nomina) o è una direzione. Altri due
controlli sono stati provati sulle 310 schede del primo run e lasciati fuori perché possono sbagliare (la portata del
rilevatore di asserzioni, 3 su 3 falsi; la sede nel testo, 29 su 29 falsi).

I referti sono passati subito alla procedura unica, per decisione del proprietario del 25 novembre 2026
e il 15 dicembre 2026 il lettore precedente (il lessico come lettore dei referti, il finding owner, le affermazioni,
l'interprete delle immagini delle sedi) è stato tolto: i tassi d'errore di quel lettore nelle tabelle di VALIDATION
sono storia, non della procedura unica. Ciò
che il lettore precedente dava ai suoi reperti è dato alle schede concordate dal 27 novembre 2026
(`reading/case_sides.py`), senza rileggere il testo: la riga della libreria dei riferimenti con cui si confronta una
misura (scelta da ogni interprete, confrontata qui), il riassunto del patologo (TNM, grado, margini alla scheda della
diagnosi) e il lato immagine (VoxTell e TotalSegmentator, quando il referto è appaiato al suo unico volume). Ogni
scheda dice anche la parte del documento in cui sta la sua frase, letta sul documento intero (quesito, anamnesi,
reperti, conclusione; per una pubblicazione introduzione, metodi, risultati, discussione): il sospetto del quesito è
un'ipotesi, non un reperto (claims4), e i titoli del referto controllano la parte. Provati solo con interpreti
fittizi; il banco di dicembre 2026 li misura con quelli veri.

## 4. Modello dei dati e interoperabilità

| Dato | Standard | Dove |
|---|---|---|
| Caso | risorse HL7 FHIR in un bundle (`ClinicalNormalizer`) | `data/normalization.py`, `clinical/schemas.py` |
| Immagini | DICOM; volume + affine in millimetri del paziente | `data/dicom_volume.py` |
| Anatomia | classi di TotalSegmentator ancorate a UBERON (`part_of`, `is_a`) | `data/linking/anatomy_lexicon.json` |
| Fenotipi | HPO con le qualità PATO delle definizioni logiche | `data/hp.obo.dvc` |
| Malattie | MONDO, DOID, annotazioni HPO | `data/*.dvc` |
| Laboratorio | LOINC | `data/` |
| Procedure e diagnosi italiane | CIPI, ICD-9-CM (aggiornamento settimanale) | `data/classifications_it/` |
| Reperto | referto, frase, menzione, struttura, affermazione, qualificatori (certezza, polarità, tempo), misure, lato immagine | `imaging/findings.py` |
| Risultato | `DiagnosticResult`: differenziale, prove a favore e contro, astensione, traccia di audit | `reasoning/diagnostic_result.py` |
| Grafo del caso | rami (farmaci, esami, patologie presenti / ipotizzate / candidate); fatti, conoscenza e inferenza separati; quattro stati di una manifestazione (presente, assente, non valutato, dubbio); scambio in GA4GH Phenopacket v2; memorizzato in FalkorDB | `clinical/case_graph.py`, `clinical/phenopacket.py`, `memory/case_graph_store.py` |

### Il grafo del caso (14 novembre 2026)

L'ingestione costruisce il grafo di ogni caso da ciò che è già letto (`clinical/case_graph_builder.from_ingestion`):
i reperti dei referti con le parole e le posizioni, le righe di laboratorio con la riga stampata e il codice LOINC,
i farmaci e le patologie dichiarati. Il ramo delle candidate è vuoto all'ingresso: solo il percorso diagnostico lo
popola (`CaseGraph.add_candidate`), ogni candidata con ciò che l'ha proposta. `clinical/manifestation_state` dà a
ogni manifestazione di una patologia il suo stato nel paziente: assente se detto, misurato nei limiti, o taciuto da
un esame che ne studia la regione; altrimenti non valutato. `reasoning/likelihood_ranking` pesa le manifestazioni
presenti e assenti come rapporti di verosimiglianza (il metodo di LIRICAL), assenze comprese: ogni osservazione conta
una volta (16 dicembre 2026), la regola del percorso vero nello sfondo e nelle assenze, la regola 2 di LIRICAL
(un'osservazione più generale di una manifestazione è spiegata), e un'annotazione senza frequenza pesa al valore
predefinito di LIRICAL, 100%, quando il reperto è presente (18 dicembre). Una manifestazione che un testo afferma solo
a parole prende il codice di un reperto di questo caso quando le sue parole sono il nome o un sinonimo di esattamente
uno dei reperti codificati del caso (`case_diagnosis.coded_by_case`, 19 dicembre: 1 errore su 866 codici su corpora
non visti; VALIDATION, «Le etichette del caso»); al contrario, un reperto del caso solo a parole prende il codice dell'unica manifestazione delle prime 20 ipotesi che nomina, e il percorso gira ancora una volta (20 dicembre). Il risultato porta solo i conteggi (`case_graph`); il grafo resta
con il caso.

### Il ramo dei farmaci e i profili delle malattie (15 novembre 2026)

`clinical/drug_branch` risolve ogni farmaco del caso attraverso una cache locale costruita solo da fonti aperte
(`scripts/drug_sources.py`, workflow `drug-sources`): le liste AIFA (nome italiano o AIC -> principio attivo, ATC;
CC BY 4.0), ATC -> nome internazionale (Wikidata CC0, tabella dei medicinali EMA), l'etichetta statunitense (openFDA,
CC0). Trova le frasi di un'etichetta che nominano un altro farmaco del paziente (`DrugInteraction`) o un reperto del
paziente tra gli effetti del farmaco, con il tempo rispetto all'inizio (`DrugEffect`). L'elenco dei farmaci del
paziente non lascia mai la macchina. DDInter (CC BY-NC-SA) e StatPearls (CC BY-NC-ND) sono non commerciali e non si
usano in produzione. `memory/disease_profiles` costruisce il profilo di una malattia da fonti curate (annotazioni HPO, che contengono
quelle di Orphanet, e Disease Ontology) e da pubblicazioni utilizzabili in un prodotto commerciale (CC0, CC BY,
CC BY-SA: NC e ND esclusi): la coppia di lettori elenca le manifestazioni con la loro frase, una frase inventata è
rifiutata, e i giudici decidono ciò che le parole non decidono. Wikipedia è solo un indice: le sue candidate entrano
con una frase di una pubblicazione che cita, mai con il suo testo. Ogni manifestazione porta il livello di evidenza
(stabilita da due fonti indipendenti, riportata da una), e la lettura si misura contro i profili curati di malattie
rare invece che da una persona (workflow `disease-profiles`, con un budget).

**Le fonti dei profili (18 novembre 2026).** Il pilota leggeva al massimo due review per malattia, e 211 delle sue
212 manifestazioni avevano una sola fonte. Ora i profili leggono tutte le fonti che l'indice segna per loro
(`data/reference/sources.yml`, `profiles: true`), ciascuna con il suo connettore
(`memory/literature_connectors.py`): review e linee guida aperte di Europe PMC (quante ne dice `max_documents`),
documenti aggiunti col loro link (PMID, PMCID, DOI, indirizzo), PDF di una cartella; abstract di PubMed, StatPearls e
i PDF personali solo in un'esecuzione di ricerca (`--research`). Una fonte si attiva o disattiva, si aggiunge, si
rimuove o riceve un PDF nella maschera (`scripts/sources_mask.py`); un nuovo tipo di fonte è una classe nel modulo
dei connettori. Un PDF chiuso resta sul computer che lo ha (`data/private/`, mai committata). I lettori sono quelli
dei referti (Nemotron 3 Ultra e Muse Spark Open, con ragionamento; senza tetto dal 20 novembre 2026) e i giudici sono indipendenti da loro (Claude
Sonnet 5, Gemma 4). Il termine HPO si sceglie nella stessa lettura (ogni lettore ne propone uno, deve esistere in
HPO, i giudici lo confermano nella domanda a cui già rispondono) e si aggiunge accanto alle parole della fonte, che
non scompaiono mai; ciò che i lettori chiamano fattore di rischio, sottotipo o meccanismo non è una manifestazione;
lo stesso reperto in altre parole è una sola manifestazione.

### La conoscenza delle malattie comuni: ogni fonte utilizzabile (29 dicembre 2026)

**Che cosa manca.** Le fonti curate (annotazioni HPO, Disease Ontology) descrivono 11.071 malattie, quasi tutte rare.
Delle 141 malattie comuni di `data/common_diseases_reference.tsv`, 76 non hanno nessuna manifestazione (scompenso
cardiaco, embolia polmonare, colecistite acuta, tubercolosi, tumore della mammella...) e 16 ne hanno almeno una con un
peso. Una malattia senza profilo non può entrare in classifica, qualunque cosa si legga del paziente. È la letteratura
che le descrive.

**Che cosa non andava nelle fonti.** Un PDF si leggeva solo se il suo titolo nominava la malattia: un trattato, un file
solo su centinaia di malattie, non dava niente. I PDF si leggevano «come impaginati», il che scrive due colonne una
accanto all'altra e ne spezza le frasi. Una pagina scansionata non dava niente, in silenzio. La revisione scartava un
documento il cui titolo non nominava la malattia in inglese, anche quando l'indice diceva che ne parlava.

**Che cosa si può usare ora.** Ogni fonte si accende, si aggiunge e si configura nell'indice
(`data/reference/sources.yml`) o nella sua maschera, senza scrivere codice:

| Fonte | Come si configura | Dove si usa |
|---|---|---|
| Libri, trattati, documenti, pubblicazioni in file: PDF (anche scansioni), EPUB, Word, HTML, Markdown, testo | il file, in una cartella della libreria; un libro intero è un file solo (`memory/library_files.py`) | licenza aperta: prodotto; ogni altra: ricerca |
| Una singola pubblicazione | il suo PMID, PMCID, DOI o indirizzo | secondo la sua licenza |
| Qualunque sito web | il suo indirizzo con `{disease}` o `{slug}`, e i collegamenti da seguire | secondo la licenza; ricerca se non è aperta |
| Europe PMC (linee guida, revisioni, serie, casi), PubMed, StatPearls, GeneReviews | accesa o spenta, documenti per malattia | i testi aperti di Europe PMC: prodotto; gli altri: ricerca |
| Schede di MedlinePlus | accesa | prodotto (pubblico dominio) |
| Springer Nature, accesso aperto | una chiave gratuita, `SPRINGER_API_KEY` | secondo la licenza di ogni articolo |
| Elsevier | una chiave e i diritti di un abbonato, `ELSEVIER_API_KEY`, `ELSEVIER_INSTTOKEN` | solo ricerca |

**Di un libro si legge ogni parola (30 dicembre 2026).** Una malattia si cercava solo nei titoli; ma un trattato ne parla
anche nella diagnosi differenziale di un'altra, nel capitolo di un sintomo, in una tabella. Ora ogni file si legge una
volta, per intero, e si conserva passaggio per passaggio, con i titoli sotto cui sta e le sue pagine, nella **memoria della
libreria** (`memory/library_memory.py`: un solo file SQLite con un indice di tutto il testo,
`data/private/library_memory.sqlite`). Una malattia si trova ovunque sia scritto uno dei suoi nomi, in inglese o in
italiano (MONDO, Wikidata). Di un libro gli interpreti leggono prima la parte sotto il titolo della malattia (i segnalibri
del PDF, la grandezza e il peso dei caratteri, gli stili di un documento), poi gli altri passaggi che la nominano, prima
quelli che la nominano di più, fino alla lunghezza di un testo (24.000 caratteri); la citazione dice il libro e le pagine.
Un indice analitico e una bibliografia non si leggono.

La memoria sta fuori dai modelli, di proposito. Dura, è la stessa per ogni interprete e per quelli che li sostituiranno, e
ogni frase conserva il suo libro e la sua pagina. Un modello addestrato sui libri non conserverebbe niente di questo,
potrebbe riscriverne le frasi a memoria, e andrebbe riaddestrato a ogni cambio di modello. Ciò che gli interpreti
capiscono dei passaggi, verificato dai giudici, entra nei profili delle malattie: è la seconda memoria, quella con cui
Melampo ragiona. Un passaggio già letto non si paga di nuovo (`--resume`). Un file che non si può leggere dice perché
(password, DRM, nessun testo).

**StatPearls e GeneReviews dall'archivio ufficiale (corretto il 30 dicembre 2026).** I loro capitoli si prendevano dalle
pagine di NCBI Bookshelf, che non lo consente ai programmi. Ora si leggono dall'archivio che la National Library of
Medicine offre per questo (`scripts/open_library.py`), che contiene anche gli altri libri ad accesso aperto.

**Provare una fonte non costa niente.** `scripts/sources_check.py` (workflow `sources-check`, il pulsante della maschera)
dice che cosa dà ogni fonte per una malattia, o perché non dà niente, senza nessun modello; con `--common`, per le
malattie comuni, la coda della loro revisione e il suo costo.

**Che cosa consente ogni fonte** è stato letto sulle sue pagine il 30 dicembre 2026 ed è scritto nell'indice, fonte per
fonte: Cochrane, BMJ Best Practice, DynaMed, Manuale MSD e NICE richiedono una licenza o un permesso; UpToDate e Mayo
Clinic vietano quest'uso; Radiopaedia non si legge in automatico senza il suo permesso; l'enciclopedia di MedlinePlus è di A.D.A.M.; OpenEvidence è essa stessa un'intelligenza artificiale, non
una fonte. Le condizioni di Medscape, WebMD, Healthline e Verywell Health non sono state verificate: non se ne legge
niente. È una lettura delle condizioni, non un parere legale.

**I libri sotto copyright non entrano mai in questo repository**, che è pubblico: nemmeno cifrati (la scelta del 18
novembre 2026, cambiata), e nemmeno i risultati della loro lettura, perché chiunque può scaricare gli artifact di un
repository pubblico. Stanno in un repository privato dell'utente (`scripts/private_library.sh`), il cui workflow
(`data/reference/private_library/libreria.yml`) li legge con questo codice pubblico. Ciò che si legge lì è solo per
ricerca, manda i passaggi sulla malattia agli interpreti su OpenRouter ed è soggetto alle condizioni di ogni libro: da
verificare con un legale prima del prodotto.

**Limiti.** I connettori di Springer Nature, Elsevier e MedlinePlus e il sito NHS sono provati su risposte costruite a
mano, non ancora sui servizi veri. Il lettore dei libri è provato su libri costruiti a mano e su otto file veri (tra cui
un libro scansionato), nessuno dei quali è un trattato di medicina: `sources-check`, o la prova della libreria privata,
dice per ogni libro quanti titoli ha trovato e quanto costerebbe leggerlo tutto. Un passaggio che descrive una malattia senza
nominarla non si trova dal nome: lo trova solo un interprete che legge il libro intero. L'archivio della National Library
of Medicine non è ancora stato scaricato: il suo lettore è provato su capitoli costruiti a mano. Per un libro senza segnalibri né titoli riconoscibili le
pagine di ogni malattia si scrivono nel suo `.yml` (`parts: {acute cholecystitis: 120-131}`). Un libro scansionato
richiede circa tre secondi a pagina per processore: 486 pagine, 12 minuti su due.

### La memoria delle prove (30 dicembre 2026)

La richiesta di Frank: una memoria persistente in FalkorDB, usata dai lettori e dalla diagnosi, in cui ogni testo si legge
una volta e i cui pesi e conclusioni si possono rivedere quando nuovi studi li cambiano, come accade in medicina.

**Cinque livelli** (`memory/evidence_memory.py`): la fonte e il suo studio; il passaggio, mai modificato; la prova (che
cosa dice il passaggio, i numeri, i pazienti, da quando a quando è ritenuta valida); la conclusione, calcolata dalle prove
in vigore; la revisione (che cosa è cambiato, quando, perché, chi, e chi ha confermato). Niente si cancella: una prova si
chiude, con il giorno e il motivo, e la memoria si può rileggere com'era in qualunque giorno.

**La logica di Graphiti, con una differenza.** Da Graphiti (arXiv 2501.13956) vengono i due tempi (quando un fatto è stato
pubblicato, quando Melampo lo ha ritenuto valido), il legame di ogni fatto con l'episodio da cui viene, e il chiudere
invece di cancellare. In Graphiti è un modello a decidere quale fatto viene superato; qui nessun modello decide. Un nuovo
studio aggiunge la sua prova e il peso si ricalcola (`memory/evidence_weight.py`); una prova si chiude solo per un fatto:
una ritrattazione, una nuova edizione che parla della stessa cosa, una fonte curata che non la contiene più, il motivo di
una persona confermato da una seconda.

| Che cosa accade | Che cosa fa la memoria |
|---|---|
| Un nuovo studio conferma | il peso si calcola su tutti i pazienti; due studi indipendenti la rendono consolidata |
| Un nuovo studio contraddice | il peso si sposta; quando gli intervalli al 95% non si toccano, la conclusione è da verificare e dice perché |
| Due pubblicazioni di uno stesso studio | contano una volta |
| Una fonte è ritrattata | la sua prova si chiude e ciò che ne dipendeva si ricalcola; se non resta nulla, è ritirata |
| Nuova edizione di una linea guida | ciò che dice chiude ciò che la vecchia diceva della stessa cosa; ciò di cui non parla è da verificare |
| Una persona corregge | solo con un motivo e una seconda persona; un peso non si scrive mai a mano |

**Chi la legge.** La diagnosi (`MELAMPO_DISEASE_PROFILES=memory.db`, oppure `falkordb:evidence` su un server) e un modello a
cui si chiede di una malattia (`dossier`) ricevono solo ciò che è valido oggi: con il vecchio accanto al nuovo i modelli li
mescolano (arXiv 2610.30631). Gli interpreti del referto di un paziente non la ricevono: leggerebbero ciò che si aspettano.

**Dove sta.** In sviluppo, un file FalkorDBLite: ogni esecuzione del workflow `evidence-memory` (gratuito, ogni lunedì) lo
scarica, impara, chiede a PubMed e Crossref (Retraction Watch) che ne è delle sue fonti, controlla che ogni conclusione
derivi dalle sue prove, e lo salva nella pre-release `evidence-memory`. I libri hanno una memoria propria, privata, nel
repository della libreria privata; una memoria aperta li rifiuta. In deploy, un server FalkorDB del titolare con
persistenza, TLS e replica: cambia solo l'indirizzo. Mai un paziente.

**Che cosa ha mostrato la prima esecuzione vera** (30 dicembre 2026). Il file salvato non si apriva dalla diagnosi: il workflow
aveva installato una FalkorDBLite più nuova (1.0.0) di quella fissata (0.10.0), e le due scrivono formati diversi. Ora la
memoria ha una **copia neutra** (`memory.jsonl.gz`, righe JSON, storia compresa): ogni esecuzione ricostruisce il database da
lì, e la stessa copia porta la memoria su un server. La versione è quella fissata ovunque, e un test la controlla. Le 392
correzioni avevano messo «da verificare» 5.586 conclusioni, per lo più per il nome di un autore: ora una correzione si dice
accanto alla conclusione e non è un dubbio. Nessuna ritrattazione trovata; perché questo non sia un mancato controllo, ogni
volta si chiede anche di un articolo ritrattato di sicuro, e l'esecuzione fallisce se non risulta tale.

**Corretto insieme.** Più annotazioni di una manifestazione davano la frequenza più alta («1 su 1» e «0 su 7»: 100%); ora i
pazienti si sommano (cambiate 2.956 manifestazioni su 249.557; sui 61 casi pubblicati delle malattie toccate, diagnosi giusta nei primi dieci: 27 prima, 30 dopo, nessuna persa). Due pubblicazioni di uno stesso studio erano due conferme.
L'aggiornamento a pagamento legge le sue misure attraverso la memoria, senza ciò che è stato chiuso.

**La prognosi non fa parte del progetto** (decisione di Frank, 30 dicembre 2026). Gli interpreti distinguono comunque un esito
(«5 su 100 sono morti entro un anno») da una manifestazione, perché non venga mai scambiato per una; è messo da parte
(`prognosis`), nessun testo si cerca per questo, e niente lo legge.

**Chi legge, e quanto costa** (30 dicembre 2026). `data/reference/models.yml` elenca le scelte dei modelli, e i workflow che
leggono le pubblicazioni ne prendono una: quelli adottati, tutti a pagamento, oppure gli stessi con Nemotron e Gemma dai loro
server gratuiti. Gli interpreti restano Nemotron 3 Ultra e Muse Spark Open, come per ogni altro testo di Melampo; Gemma 4 resta
giudice: come lettore è stato misurato e non scelto (ctrate9; 20 novembre 2026). Un giudice non è mai della famiglia di un
interprete, e una nuova scelta di modelli non scrive la conoscenza finché non è misurata. Un server gratuito può conservare ciò che riceve: vi vanno solo testi pubblici, mai i libri della libreria
privata. Quando smette di rispondere il run si ferma e si riprende; una mancata risposta non è mai un «no». La lettura parte
solo a mano: nessuna pianificazione spende.

**Limiti.** I casi provati sono inventati. Le letture fatte prima del 24 novembre 2026 non dicono quale interprete ha letto
quale numero: i loro 15 pesi restano come frasi e non pesano finché non si rileggono. PubMed segnala ritrattazioni e
aggiornamenti, ma non ogni nuova edizione di una linea guida: le altre le dichiarano due persone. Due pubblicazioni di uno
stesso studio si riconoscono quando lo dicono o quando lo dicono due persone. Una conclusione senza uno studio che abbia
misurato il reperto anche in chi non ha la malattia resta senza rapporto di verosimiglianza.

### La partizione di ricerca della conoscenza (18 dicembre 2026)

Decisione di Frank: tutte le fonti disponibili, pubblicazioni, ricerche, PubMed, libri, ma separate dal prodotto.
Melampo sarà un prodotto, e ciò che entra nella sua conoscenza deve potervi restare; molte fonti consentono solo la
ricerca.

| Fonte | Partizione di ricerca | Prodotto |
|---|---|---|
| Europe PMC, testi completi CC0 / CC BY / CC BY-SA | sì | sì |
| Europe PMC, testi completi CC BY-NC / -NC-SA / -NC-ND (collezione non commerciale di PMC, CC BY-NC predefinita di BMJ) | sì, marcati solo ricerca | no |
| Abstract di PubMed (copyright degli editori) | sì, marcati solo ricerca | no |
| StatPearls (CC BY-NC-ND) e GeneReviews (Università di Washington: solo ricerca non commerciale, senza modifiche) dall'archivio della National Library of Medicine | sì, marcati solo ricerca | no, senza la licenza dell'editore |
| Libri di testo (Harrison's, Kumar & Clark, Smith's, radiologia) e riviste in abbonamento | solo dai PDF che Frank possiede legittimamente (``data/private/``, mai committati, oppure il repository privato dell'utente, ``scripts/private_library.sh``), marcati solo ricerca | solo con la licenza dell'editore |

Come funziona: ``disease_review.py --research`` legge le fonti solo ricerca dell'indice (``data/reference/
sources.yml``: ``pubmed``, ``ncbi-bookshelf``, ``genereviews``, ``private-pdfs``) e i testi completi non
commerciali di Europe PMC (``reference_sources.text_of(research=True)``, ``disease_profiles.open_for_research``);
ogni citazione dice solo ricerca. Il workflow ``research-knowledge`` rivede così le malattie del banco Phenopacket,
senza circolarità: le pubblicazioni dello store non si leggono mai (``--exclude-references``) e per ogni malattia
solo i testi pubblicati prima del suo caso (``--published-before``). I risultati non sono mai una Release della
conoscenza: entrano solo nella libreria di un banco (``scripts/research_profiles.py``, l'input ``research_run`` di
``sequential-cases``), per misurare quanto conta la conoscenza. Prima che qualcosa appreso da fonti solo ricerca
arrivi al prodotto: un parere legale e, dove serve, le licenze degli editori (un fatto non è protetto come un
testo, ma i termini d'uso possono vincolare).

### I lettori della letteratura e il percorso diagnostico (20 novembre 2026)

**Lettori.** La letteratura si legge come i referti: Nemotron 3 Ultra e Muse Spark Open, entrambi con il proprio
ragionamento, senza tetto, e spazio sufficiente per finire (60.000 token). Il banco dei lettori
(`scripts/literature_reader_bench.py`, workflow `literature-reader-bench`) ha letto gli stessi 14 testi con tre
configurazioni; le frasi non presenti nel testo sono state 5 per Nemotron + Gemma senza ragionamento, 1 per
Nemotron + Muse con ragionamento pieno, 20 con il ragionamento limitato a 4.000 token (Nemotron riscriveva le frasi
invece di copiarle). I giudici del banco non sono partiti (credito finito): il proprietario ha scelto la
configurazione dei referti. Una citazione che differisce dal testo solo per un apostrofo, un trattino o un punto
elenco è la citazione del testo (correzione dichiarata dopo il run). Lo script dei profili si ferma subito quando
OpenRouter non ha credito e scrive il suo file dopo ogni diagnosi.

**Conoscenza.** I profili sono conoscenza, mai appresa dai pazienti: `memory/profile_library` li carica da
`MELAMPO_DISEASE_PROFILES` (un `profiles.json` del workflow, o una cartella di file), con la versione data
dall'hash del contenuto, che il grafo del caso registra nella sua fotografia. Una patologia si trova per concetto
MONDO o per nome: i nomi in italiano e in inglese vengono da MONDO e Wikidata (`scripts/disease_names.py`, un passo
di `disease-profiles`; `MELAMPO_DISEASE_NAMES`), così "sospetta appendicite acuta" trova "acute appendicitis"; un
nome condiviso da due patologie non ne sceglie nessuna.

**Il percorso diagnostico sul grafo** (`reasoning/case_diagnosis`, eseguito dalla pipeline e restituito come
`case_diagnosis`; dal 28 novembre 2026 è la diagnosi della pipeline; il percorso di ottobre è stato tolto il 16 dicembre 2026): le patologie presenti e ipotizzate
ricevono il loro profilo; le candidate entrano solo dal percorso, dal differenziale che la pipeline calcola dai
reperti e dai profili che spiegano reperti che nient'altro spiega (almeno due manifestazioni presenti); ogni
manifestazione riceve il suo stato; ipotizzate e candidate sono ordinate insieme per rapporti di verosimiglianza,
con il fondo calcolato su tutta la libreria. Il risultato dà i contributi di ogni patologia, i dubbi, gli esami da
proporre, i reperti ancora non spiegati e la versione della conoscenza. Dal 15 dicembre 2026 gli esami da proporre
sono le manifestazioni non valutate di ogni patologia ordinata, per **guadagno d'informazione atteso**
(`reasoning/next_exam.py`): prima ciò che separa le ipotesi; ciò che tutte mostrano allo stesso modo non si
propone; il risultato dà l'entropia della probabilità a posteriori e perché il ciclo si ferma
(`nothing_left_to_learn`, `nothing_left_to_assess`, `one_hypothesis`) -- il ciclo prosegue quando arriva il
risultato dell'esame e il caso si rilegge (`merge_and_rerun`). Lo stesso giorno i reperti che la lettura mette nel
grafo arrivano alla parte rapida dell'intuition engine (`_findings_for_candidates`), la memoria vuota ha smesso di
inventare prove (R11), e sono state tolte le quattro aree, i segnali degli specialisti e le impronte visive che ne
derivavano. La valutazione sui casi pubblicati ha il suo workflow (`published-cases`, criterio in VALIDATION).
Ancora da fare: i farmaci come causa di una candidata. Limite noto: una
manifestazione senza frequenza né tipicità è registrata ma non pesa; i reperti senza concetto HPO si confrontano
solo per parole (il passo reperto → termine HPO non è collegato).

**Pesi misurati (21 novembre 2026).** `scripts/disease_frequencies.py` (workflow `disease-frequencies`) legge, per
ogni patologia di un run dei profili, gli studi di accuratezza diagnostica (sensibilità, specificità, rapporti di
verosimiglianza, con il contesto clinico e i pazienti senza la malattia su cui sono stati misurati) e gli studi
descrittivi (quanti pazienti con la malattia hanno ogni manifestazione); i valori combinati di una meta-analisi si
prendono come sono, gli studi singoli si combinano con un modello a effetti casuali sulla scala logit, i contesti
restano separati; una parola di frequenza ("spesso") si usa solo quando manca un numero, tradotta nelle classi di
frequenza di HPO, e pesa la metà. La classifica usa un rapporto di verosimiglianza misurato prima di qualsiasi
frequenza, con il fondo dato dai pazienti che lo studio ha misurato.

**Una revisione sistematica per ogni patologia (22 novembre 2026).** `scripts/disease_review.py` (workflow
`disease-review`) prende il posto di `disease-profiles` e `disease-frequencies`: per ogni patologia, il metodo di una
revisione sistematica (PRISMA) con i lettori e i giudici di Melampo. I suoi nomi (MONDO, sinonimi; Europe PMC
espande da sé i sinonimi MeSH); lo strato curato (annotazioni HPO con Orphanet, Disease Ontology); tutte le fonti a
strati, ciascuna letta fino in fondo pagina dopo pagina: le fonti dell'indice accese nella maschera, poi su Europe
PMC linee guida, Rational Clinical Examination, revisioni sistematiche della diagnosi, studi di accuratezza
diagnostica, serie descrittive, revisioni, casi clinici; esclusi i titoli su un'altra causa o forma, prognosi,
terapia, fattori di rischio, epidemiologia; ogni abstract selezionato (Gemma 4) prima di leggere il testo; i due
interpreti (Nemotron e Muse, ragionamento pieno) interpretano: le parole del testo, il nome generale, che cos'è
(manifestazione, esame, punteggio, esito, fattore di rischio, forma della malattia), una cosa sola o una lista,
dove si osserva, patologica o fisiologica, il termine HPO per nome (un codice solo quando è il nome o un sinonimo
esatto di HPO), a quale manifestazione nota corrisponde; ciò che leggono in modo diverso resta un dubbio; la frase
e i suoi numeri nel testo; i due giudici verificano solo che la frase lo affermi; ogni manifestazione curata che
nessun testo ha detto cercata da sola; i pesi nell'ordine di `disease_frequencies`. Esami e punteggi vanno in
`tests.json` e `scores.json`.

**Correzioni del 23 novembre 2026, dopo il secondo run.** (A) Un segno, un valore di laboratorio oltre una soglia,
un reperto d'immagine sono manifestazioni, con la loro accuratezza; un esame è la metodica nel suo insieme (TC,
ecografia, RM), usata per l'esame successivo. (B) Un'affermazione di direzione senza numero ("rende la malattia più
probabile", "meno probabile", con le sue parole di forza) si registra sulla manifestazione e pesa con un rapporto
di verosimiglianza provvisorio (2 o 0,5, al quadrato se detta con forza), da tarare sui casi pubblicati allo step
9; fonti in disaccordo non pesano. (C) Una misura che confronta due forme della malattia non pesa sulla diagnosi.
(D) Un risultato ripetuto nello stesso articolo con gli stessi numeri conta una volta quando si combinano gli
studi; ogni frase resta una citazione.

**Correzioni del 24 novembre 2026, dopo il terzo run** (appendicite, 34 testi, 3 USD: 79 manifestazioni, 6 con
un'accuratezza misurata). (E) Un solo formato per tutti i modelli (regola del proprietario: i
modelli sono intercambiabili, con una direttiva unica): il prompt dà la forma esatta di un oggetto, con le misure
dentro un unico oggetto "measures" oppure null; ciò che arriva in un'altra forma non si legge e si conta per il
modello che l'ha mandato (`format` nel riepilogo). Nemotron metteva le misure dentro "measures" in 189 delle sue
549 voci, Muse fuori: il questionario, ora `r4`, si rilegge. (F) Una misura è un valore che il testo dice come un solo
valore: "fino al 98 % sensibile", "dal 30 all'80 %", "accurata al 79 %" non sono una sensibilità né una frequenza
(la manifestazione resta, senza la misura, con il motivo tra i dubbi). (G) La lettura di ciascun interprete è un
record a sé: una misura pesa solo se entrambi gli interpreti la leggono nella stessa fonte con gli stessi numeri,
un'affermazione di direzione solo se entrambi la leggono nella stessa fonte; un collegamento a un termine HPO o a
una manifestazione nota letto da un solo interprete non si fa (un solo interprete aveva unito la velocità di picco
sistolico al flusso al color Doppler, e il vomito prima del dolore al vomito); una fonte i cui risultati concordati
per una manifestazione sono diversi non pesa per quella manifestazione. (H) Alla fine della revisione di una
patologia, i due interpreti, ciascuno per conto suo, raggruppano i nomi del profilo che sono la stessa
manifestazione ("psoas sign" e "positive psoas sign") e uniscono un'assenza alla cosa ("absence of fever" alla
febbre, con la sua direzione per "assente"); si unisce solo ciò che entrambi raggruppano, mai un gruppo con due
codici HPO. (I) I giudici verificano un'affermazione di direzione come affermazione a sé ("il vomito prima del
dolore, se presente, rende l'appendicite meno probabile"). (J) Una pagina di Europe PMC che non risponde si riprova
quattro volte; si scrivono i risultati di ogni strato, e uno strato che non si riesce a leggere chiude la
revisione come `sources_unreachable`, non come saturata (nel terzo run quattro strati, tra cui gli studi di
accuratezza e le serie di pazienti, non hanno dato alcun testo, senza traccia del perché); uno strato saturo non si
scorre fino in fondo. Le misure delle versioni precedenti della conoscenza, lette prima di (G), non hanno
interprete e non pesano finché non vengono rilette.

**Dopo il quarto run (24 novembre 2026).** Ogni pagina chiesta a un server (Europe PMC, PubMed, le fonti
dell'indice) si richiede quando il server non risponde (un timeout, una connessione interrotta, 429, un 5xx); una
pagina abbandonata si conta in `pages_not_read` del riepilogo, e ciò che hanno dato le fonti dell'indice, fonte per
fonte, è in `index` (nel quarto run l'indice non ha dato alcun testo, senza traccia). Del budget, il 10 % (al massimo
0,50 USD) è tenuto per il raggruppamento dei nomi alla fine di ogni revisione, così una revisione fermata dal suo
budget viene comunque raggruppata; una revisione fermata perché OpenRouter non ha più credito si scrive senza
raggruppamento, e lo dice.


**25 novembre 2026: la procedura unica di lettura.** La revisione legge ogni testo con `melampo.reading`
(questionario `r5`), la stessa procedura dei documenti di un paziente (vedi "Una sola procedura di lettura").
Sostituisce il prompt proprio del lettore, l'unione dei due interpreti per nomi identici e il raggruppamento dei
nomi alla fine di ogni revisione (H): le letture dei due interpreti di un reperto si appaiano nella frase, e i nomi
di un reperto tra testi diversi si incontrano nel tesauro (un'etichetta concordata, o un candidato che entrambi
gli interpreti scelgono).


**Il budget non si supera mai (25 novembre 2026, regola del proprietario: non oltre 5 USD).** Prima di ogni
chiamata a OpenRouter il router tiene da parte il massimo che la chiamata può costare -- il prompt al prezzo
d'ingresso del modello, un token ogni tre caratteri, e ogni token che può scrivere al prezzo d'uscita, dal listino
di OpenRouter (1 USD per un modello senza prezzo noto) -- e rifiuta la chiamata quando ciò che è speso, più ciò che
tengono le chiamate in corso, più il massimo di questa, supererebbe il budget. La revisione si ferma un po' prima
del budget, mai dopo.

**Quando una revisione si ferma: la saturazione è un parametro** (regola del proprietario, 22 novembre 2026).
`--saturation N`: ogni strato di fonti della revisione di una patologia si ferma quando N testi di fila, letti e giudicati, non aggiungono
nessuna manifestazione, e la revisione passa allo strato successivo (contato strato per strato dal primo run: contato sull'intera revisione, cinque abstract di linee guida l'avevano fermata prima degli studi di accuratezza e delle serie di pazienti, dove sono i pesi). Il minimo è 5 (un valore più piccolo è portato a 5); `0` vuol dire nessun limite: si
legge ogni testo di ogni strato, fino a esaurimento delle fonti. Nessun altro limite è fissato prima; solo il
budget ferma un run, e il run successivo riprende da lì (`resume_run`). Per ogni patologia si scrive la curva
dei testi letti e delle manifestazioni aggiunte (`curves.json`).

**La conoscenza versionata e la revisione continua (22 novembre 2026).** Ogni versione della conoscenza delle
patologie è una Release di GitHub, mai un commit: una pre-release con etichetta `knowledge-<data>-<versione>` (che
non si confonde con una versione del software), creata da `scripts/knowledge_release.sh` solo dai due workflow
della conoscenza, e solo quando il contenuto è cambiato (la sua impronta): un push o un merge di codice non ne crea
nessuna. Contiene `knowledge.db` (il grafo, pronto, in FalkorDBLite), i file da cui è costruito (profili, nomi,
esami, punteggi, curve, le misure da cui si calcolano i pesi, il giorno di ogni revisione, i registri di letture e
verdetti; i testi letti non si pubblicano: un abstract o un testo intero appartiene ai suoi autori), `changes.md`
(che cosa è cambiato, patologia per patologia) e `version.json`. `disease-review-update`, **per ora avviato solo a mano** (nota sotto), scarica
l'ultima Release, rivede ogni patologia su ciò che è stato pubblicato dal giorno della sua ultima revisione, con lo
stesso metodo, senza saturazione (si legge ogni testo nuovo), ricalcola i pesi su tutte le misure, vecchie e nuove,
e crea una nuova Release se qualcosa è cambiato. Prende il posto dell'aggiornamento giornaliero della letteratura su
`main`, spento lo stesso giorno (si può ancora lanciare a mano).

**⚠ Da riattivare: l'aggiornamento periodico della conoscenza (31 dicembre 2026).** Per decisione del proprietario
`disease-review-update` parte solo a mano, per il momento: il credito su OpenRouter è poco, e ciò che spende lo avvia una
persona. Girava ogni lunedì fino al 26 novembre 2026, poi ogni trimestre. **Finché è spento la conoscenza delle malattie
non si rinnova da sola.** Che cosa continua, gratis, ogni lunedì: `evidence-memory` controlla che cosa è stato ritirato o
sostituito e conta che cosa è uscito dopo l'ultima revisione di ogni malattia. Aspettando non si perde nulla: ogni
revisione riparte dal giorno in cui è finita l'ultima, ma più si aspetta, più c'è da leggere e da pagare.
**Che cosa fare quando c'è credito**: rimettere il controllo, ogni mese o ogni trimestre, togliendo il "#" da `schedule` e
dal `cron` scelto in `.github/workflows/disease-review-update.yml` (sono scritti tutti e due lì), e togliere questo avviso
qui e dove quel file indica. A mano, intanto: "Run workflow", oppure
`gh workflow run disease-review-update.yml -f budget=...`.

**Il grafo della conoscenza (22 novembre 2026).** La diagnosi legge la conoscenza come grafo
(`memory/disease_knowledge_graph.py`): `(:KVersion)<-[:IN]-(:KDisease)-[:SHOWS {frequenza, sensibilità,
specificità, LR+, LR-}]->(:KManifestation)` e `(:KDisease)-[:DETECTED_BY]->(:KTest)`, con l'identificativo di versione
che ogni caso registra, così le patologie che mostrano certe manifestazioni sono una sola interrogazione.
`MELAMPO_DISEASE_PROFILES` indica il `knowledge.db` di una Release (aperto con FalkorDBLite, senza ricostruire
nulla), oppure un file o una cartella JSON, oppure `falkordb[:<versione>]` per un server FalkorDB
(`data/falkordb_config.toml`, `MELAMPO_FALKORDB_SERVICE`, `MELAMPO_FALKORDB_USERNAME`, `MELAMPO_FALKORDB_PASSWORD`),
che `scripts/knowledge_graph.py` carica. Lì va solo conoscenza pubblica, mai il caso di un paziente.


### L'intuition engine (28 novembre 2026)

Due parti, secondo il progetto del proprietario ("Rete di Salienza e DMN"). La **parte rapida**
(`reasoning/intuition_engine.py`) passa al percorso diagnostico i candidati di `rank_differential`. La **parte
laterale** (`reasoning/lateral_intuition.py`) gira dentro il percorso diagnostico, dove sono il grafo del caso e i
profili, e sostituisce i profili aggiunti per avere due manifestazioni presenti e una non spiegata (numeri scelti a
mano):

1. *Salienza.* Le osservazioni (reperti affermati, valori di laboratorio fuori intervallo) contro la migliore
   spiegazione che il caso ha: è saliente ciò che lascia non spiegato, ciò che è in dubbio, ciò che la contraddice.
   Un farmaco del paziente la cui scheda nomina un'osservazione che ha preceduto, o una malattia presente, la
   spiega prima.
2. *Generazione.* Ogni profilo che spiega un'osservazione, tutti. Quando la migliore ipotesi singola lascia
   osservazioni non spiegate il caso non è chiaro e si generano coppie: il complemento di ogni buona spiegazione, e
   onde di attivazione (oscillatori deterministici, una fase per osservazione, una frequenza dalla sezione aurea)
   che legano una parte delle osservazioni e inibiscono il resto, unendo la migliore spiegazione di ciascuna parte.
3. *Valutazione.* L'energia di un'ipotesi, `-log10` delle sue odds sull'intero caso
   (`likelihood_ranking.score_set`): profili da fonti certe, assenze, il rapporto "nessuna corrispondenza" di
   LIRICAL (1/100) per ogni osservazione che non spiega, il noisy-OR delle frequenze di una manifestazione condivisa,
   una seconda malattia a `SECOND_DIAGNOSIS` (0,05, dal 2-7,5% dei pazienti diagnosticati con più di una diagnosi
   nelle malattie rare; da calibrare), le assenze che un farmaco può nascondere non pesate. Il calo di energia
   rispetto alla migliore spiegazione di prima è l'"aha" (riduzione bayesiana del modello, Friston e altri 2017);
   l'entropia della probabilità a posteriori, prima e dopo, è riportata accanto.
4. *La guardia.* Una proposta entra solo come ipotesi da escludere: migliore di nessuna malattia del catalogo, che
   spiega un'osservazione saliente lasciata dalla migliore spiegazione, non dominata da un'altra proposta; una
   coppia migliore di ciascuna delle sue malattie da sola e della migliore singola.

5. *I casi confermati.* Il caso è confrontato con i casi la cui diagnosi è confermata da una fonte indipendente da
   Melampo (istologia, esito clinico, standard di riferimento, una revisione cieca al suggerimento), proposta nella
   maschera di revisione da una persona e confermata da una seconda. Stanno in FalkorDB (`memory/case_base.py`,
   grafo `melampo_cases`, `MELAMPO_CASE_BASE`), scritti come ogni grafo di un caso, **pseudonimizzati**: la chiave è
   un HMAC dell'id del caso con il segreto del titolare (`DB_PASSWORD`; Linee guida EDPB 01/2025), le parole
   de-identificate, le date spostate di giorni tratti dallo stesso segreto, tolti gli offset, gli id, le impronte
   delle immagini, il sistema di riferimento dello scanner e le coordinate, non conservati i candidati proposti da
   Melampo; un server raggiunto in rete richiede TLS. Per il titolare restano dati personali (bozza delle Linee
   guida EDPB 02/2026 sull'anonimizzazione: l'identificabilità si valuta dai mezzi di ciascun soggetto, titolare
   compreso); ciò che esce dal titolare passa solo per la procedura di anonimizzazione
   (`memory/case_anonymisation.py`: generalizzazione, classi di almeno 12 casi su malattie e farmaci, la soglia di
   rischio di reidentificazione 0,09 della Policy 0070 dell'EMA, e il resoconto dei tre criteri). Un caso su cinque
   misura e non viene mai richiamato. Il confronto è MAC/FAC (`reasoning/case_analogy.py`; Forbus, Gentner & Law
   1995): un vettore di contenuto dei fatti, coseno, il migliore e quelli entro il 10%; poi il confronto
   strutturale, uno a uno (lo stesso concetto o uno sotto di esso in HPO, la stessa polarità, una sede compatibile;
   lo stesso analita nella stessa direzione; lo stesso farmaco), ogni corrispondenza contata, con ciò che
   l'interprete delle immagini ha misurato della lesione (composizione, densità rispetto ai tessuti intorno,
   zona, struttura ospite, segnali, strutture coinvolte; la sovrapposizione delle bande di
   densità, la differenza dei descrittori di forma, il rapporto dei volumi) e normalizzato con i punteggi di
   ciascun caso con se stesso; di nuovo il migliore e quelli entro il 10%. Di una lesione contano solo gli
   attributi di cui è misurato l'accordo con gli esperti, nel vettore di contenuto come nel confronto (29 novembre
   2026, `imaging/attribute_measures.py`): un attributo non misurato aggiunge rumore (i margini non si leggono più sull'immagine dall'8 dicembre 2026; il contorno dalla maschera coincideva con
   quello dell'esperto in 5 casi MSD su 30). Oggi non ne qualifica nessuno: due casi si confrontano su reperti,
   sedi, valori di laboratorio, farmaci e malattie, e ciò che l'immagine legge uguale o diverso è mostrato accanto
   a ogni corrispondenza (`recorded`), senza contare. Le misure vengono dal banco del confronto delle lesioni
   (LIDC-IDRI, RIDER). Le diagnosi dei casi scelti sono ipotesi
   come le altre, con la stessa energia e la stessa guardia; una senza profilo è riportata. Ciò che quei casi
   avevano e che questo né afferma né nega è riportato come cosa da cercare, ciò che questo nega come differenza.
   Nessuno spazio latente appreso, JEPA o altro (decisione `imaging-vector-model`, chiusa il 28 novembre 2026 in
   `melampo-assets.yaml`).

L'ordine del percorso diagnostico pesa il caso allo stesso modo: dal 28 novembre 2026 ogni osservazione che una
malattia non spiega pesa come la "nessuna corrispondenza" di LIRICAL, che l'ordine ignorava. Non ancora costruiti,
con i dati che ciascuno richiede: i descrittori d'immagine nelle schede delle pubblicazioni (per confrontare una
lesione con le descrizioni di un profilo, non solo con i casi confermati); le relazioni tra manifestazioni (da
punteggi clinici validati e da qualità opposte nelle definizioni logiche di HPO), l'evoluzione nel tempo
(l'esordio di ogni manifestazione), e ciò che un farmaco può nascondere, letto dalla sua scheda dagli interpreti
(`DrugProfile.masks`, pesato quando c'è). Da misurare a dicembre: i benchmark multilocus pubblicati ("Finding One,
Missing Another", NeurIPS 2026) con controlli a diagnosi singola, e il confronto con i casi confermati sulla parte
che misura.

## 5. Confini dei dati

| Dati | Possono andare a | Non vanno mai a | Garantito da |
|---|---|---|---|
| Referti e note dei pazienti | modelli locali (`report_router.local_chat`, marcati `local_only`) | qualsiasi servizio esterno; il tesauro e ogni conoscenza pubblicata | il router rifiuta un endpoint esterno, `read_text` rifiuta una chat non locale per il testo di un paziente, solo le pubblicazioni scrivono il tesauro; test `test_an_external_model_is_refused`, `test_a_patients_text_is_read_only_on_this_machine`, `test_the_same_procedure_codes_afterwards_and_a_patient_never_writes_the_thesaurus` |
| Pubblicazioni lette per i profili delle malattie | OpenRouter (gli interpreti e i giudici); la Release: letture, verdetti e le brevi frasi citate con la loro fonte | la Release: i testi letti (appartengono ai loro autori ed editori) | `knowledge_publish.LOGS` senza `texts.jsonl` |
| Corpora pubblici (PARROT, IU X-ray, MedMentions, E3C, CT-RATE, RaTE-NER Radiopaedia) | OpenRouter, nelle probe, con `--public-data`; la procedura unica solo con `read_text(public=True)` (9 dicembre 2026) | il repository (i testi non si committano: solo etichette, id e risposte) | `check_endpoint`, `read_text`; test `test_an_external_endpoint_needs_public_texts`, `test_a_case_goes_to_openrouter_only_as_a_public_corpus` |
| Casi confermati | archivio cifrato, anonimizzato con HMAC-SHA256 | l'addestramento senza una base clinica dichiarata | `ConfirmedCaseStore`, `case_confirmation` |
| I casi confermati (i loro grafi, pseudonimizzati) | FalkorDB sotto il titolare (`MELAMPO_CASE_BASE`: FalkorDBLite su questo computer, o un server con TLS) | il repository, la Release, qualsiasi destinatario fuori dal titolare se non attraverso la procedura di anonimizzazione | `CaseBase.from_env` rifiuta un server senza TLS raggiunto in rete; `pseudonymise`; `confirmation_problems` rifiuta una conferma dipendente; `case_anonymisation.anonymise`; test in `test_case_analogy.py` |
| Risposte delle revisioni | feedback delle revisioni | l'addestramento prima della conferma di una seconda persona | `review_feedback`; test `test_text_that_is_not_pseudonymised_is_refused` |
| Segreti (`DB_PASSWORD`, `OPENROUTER_API_KEY`, `HF_TOKEN`) | ambiente e segreti di GitHub | codice, log, documenti | revisione; mai in un commit |

Nessun componente fa una chiamata di rete che non sia configurata esplicitamente.

## 6. Supervisione umana

Una persona decide ovunque i lettori non siano d'accordo; nulla viene tolto o promosso in silenzio.

- **Lettura di una frase:** né il lettore da solo né i modelli da soli mettono da parte un reperto. Due modelli
  contano come un solo flusso e devono prima essere d'accordo fra loro.
- **Domande per una persona:** complete in sé (frase, struttura, risposte chiuse); le letture del sistema si
  mostrano solo dopo la risposta, così non la orientano.
- **Ipotesi del ramo nexus:** `PromotionPolicy` dà `needs_review`, mai una promozione automatica.
- **Dati di addestramento:** solo casi confermati con una base clinica, e risposte alle revisioni confermate da
  una seconda persona (da una terza quando nessun interprete aveva ragione), de-identificate e rilette nella stessa scheda.
- **Diagnosi confermate:** scritte da una persona con la fonte che le conferma, confermate da una seconda, prima
  che il caso entri nell'archivio dei casi confermati.

#### Ricollegato, e il ramo laterale per analogia di famiglia (17 dicembre 2026)

**Ricollegato come definito.** Da quando si ordina tutta la libreria (16 dicembre) la parte laterale girava troppo
presto: la sua migliore spiegazione era quella della parte rapida, le sue ipotesi singole erano già ordinate, le
coppie entravano solo come malattie separate, e pesava con uno sfondo più vecchio. Ora `case_diagnosis` ordina prima
e la parte laterale riceve l'ordine (il ciclo del 16 dicembre): saliente è ciò che lascia la **prima ipotesi**; le
singole sono quelle ordinate, nessuna pesata due volte; un solo sfondo e le stesse regole per l'ordine e per
l'«aha» (la regola del percorso vero, la regola 2 di LIRICAL); una coppia che passa la guardia è **un'ipotesi
dell'ordine** (`a+b`), e l'esame successivo legge ciò che ognuna delle sue malattie ha ancora da valutare (il
noisy-OR per ciò che mostrano entrambe). I casi confermati simili che indicano un'ipotesi già ordinata la sostengono
(`supported_by_similar_cases`).

**Il ramo laterale per analogia di meccanismo** (decisione di Frank del 16-17 dicembre: generatore di ipotesi,
parallelo e separato, per ciò che nessuna ipotesi del ventaglio spiega; `claude/ramo_laterale_analogia_di_
meccanismo_2026-12-17.md` nel progetto). La prima forma, **per famiglia**, è stata costruita e misurata, e **non
adottata**: per ciò che la prima ipotesi lascia non spiegato proponeva le famiglie di una serie fenotipica OMIM il
cui copione (le manifestazioni dei membri, alla loro frequenza nella famiglia) lo spiegava. Sul banco a passi (57
casi, 44 in una famiglia) la famiglia della malattia documentata è stata proposta in tutto in 2 casi (posizioni 4 e
9): ciò che la prima ipotesi lascia è ciò che la pubblicazione del caso ha descritto per prima, e manca anche ai
fratelli. La famiglia si raggiunge già attraverso l'ordine (la classe della malattia, nelle prime 10 in 19 di quei
57 casi). La forma successiva è per ortologo nei modelli animali (fonti nuove: MGI, ZFIN, uPheno), misurata allo
stesso modo. È stata costruita e misurata anch'essa (17 dicembre), e **tolta**: per ciò che la prima ipotesi lascia,
le malattie il cui gene nel topo lo mostra (genotipi MGI di un solo gene; corrispondenze MP-HPO di MGI e di uPheno, il
46% delle annotazioni del topo con la corrispondenza del proprio termine). Sul banco a passi ha proposto la malattia
documentata in 7 casi su 84, mai prima della posizione 215, e non ha aggiunto nulla alle prime 10 ipotesi: ciò che la
prima ipotesi lascia non è nemmeno ciò che mostra il topo del gene.

### Le maschere

Ogni punto in cui una persona agisce su Melampo è una maschera: una pagina su questo computer (solo 127.0.0.1), in
italiano, senza nulla da installare oltre a Python e con un unico aspetto (`scripts/mask_common.py`). La lettura
del sistema si mostra solo dopo che una persona ha risposto, e una risposta che insegna a Melampo diventa una
conferma solo quando una seconda persona la conferma.

| Maschera | Avvio | Che cosa vi fa una persona | Dove scrive |
|---|---|---|---|
| Indice delle fonti (8 novembre 2026) | `python scripts/sources_mask.py` → `http://localhost:8765` | vede le fonti che Melampo legge (letteratura, trattati, linee guida, terminologie) con come si raggiunge ciascuna e la sua licenza; aggiunge, modifica o toglie una fonte; accende o spegne una fonte per i profili delle malattie, con il suo connettore e i documenti per malattia; aggiunge un documento dal suo collegamento (PMID, PMCID, DOI, indirizzo) per le malattie che nomina; aggiunge un libro o un documento (PDF, EPUB, Word, HTML, testo); prova ogni fonte su una malattia senza costo; accetta o scarta i documenti trovati dalla ricerca periodica | `data/reference/sources.yml` (attraverso i controlli di `memory/sources_index.py`); i PDF aperti in `data/reference/documents` (versionati), ogni altro PDF in `data/private/pdfs` (mai nel repository) |
| Revisione (27 novembre 2026), pagina dei casi | `python scripts/review_mask.py` → `http://localhost:8766` | elenca i casi e se ciascuno è letto; apre un caso con i suoi identificativi (cognome, nome, codice fiscale, data di nascita) | `data/private/cases/<caso>/patient.json` |
| Revisione, documenti di un caso | la pagina del caso | aggiunge un documento (PDF, immagine, DICOM); vede il controllo degli identificativi di ciascuno; dice se un documento si usa (sì già dato quando non ha identificativi o ha quelli del paziente), di chi è (identificativi in contrasto) o che cosa è (nessun tipo riconosciuto); il documento di un altro paziente è scartato e bloccato | `documents/`, `review.json` |
| Revisione, lettura | la pagina del caso | legge il caso con i documenti usati e una nota facoltativa del medico | `reading.json`, `graph.json` |
| Revisione, dubbi delle schede | la pagina del caso | risponde al dubbio di una scheda (due interpreti leggono un campo in modo diverso, uno solo legge il reperto, l'intestazione contraddice la parte) con una risposta chiusa; poi vede che cosa ha letto ogni interprete; una seconda persona conferma, una terza decide una risposta che non è quella di nessun interprete | `review.json`; le risposte confermate vanno, de-identificate, nell'archivio delle conferme di lettura (`scripts/reading_confirmations.py collect`, `data/private`) |
| Revisione, domande della lettura | la pagina del caso | risponde alle domande della lettura (un termine, una struttura), con risposte chiuse | `review.json` |
| Revisione, diagnosi confermata (28 novembre 2026) | la pagina del caso | scrive la diagnosi (una o due, con il codice MONDO quando è noto, proposto dalla conoscenza dal suo nome) e che cosa la conferma (istologia, esito clinico, standard di riferimento, una revisione cieca al suggerimento di Melampo; un suggerimento accettato è rifiutato); una seconda persona conferma; mette il caso nell'archivio dei casi confermati, o lo toglie | `review.json`; il grafo del caso, pseudonimizzato, in FalkorDB (`memory/case_base.py`) |
| L'output di Melampo su un campione pubblico (9 dicembre 2026) | `python scripts/output_mask.py readings.jsonl test_span.json [--hpo hp.obo]` → `http://localhost:8767` (`--summary`: i numeri del banco) | un referto alla volta, posto alle due persone una dopo l'altra (la seconda non vede le risposte della prima): le frasi del referto, poi ogni scheda scritta dalla procedura unica di Melampo (`sample_reading.py`, workflow `sample-reading`) -- parole, reperto, stato, quando, di chi, sede, valore, categoria, codice, i campi su cui i due interpreti non concordano -- ognuna giusta, sbagliata (quali campi) o in dubbio, e se manca una scheda per un reperto che il referto afferma. Due risposte uguali confermano e il referto esce dall'elenco di tutti; una terza persona decide fra due. Contro l'automation bias due controlli nascosti: in un referto su tre si inserisce una scheda di un altro referto (chi la dà per giusta non ha letto il referto: le sue risposte su quel referto non contano), e le etichette del primo etichettatore scritte prima della lettura mandano a una terza persona una scheda confermata che contraddicono e un referto dato per completo dove a un reperto etichettato manca la scheda. È una maschera separata da quella di revisione perché serve un banco (il flusso non importa le misure); il testo dei referti si legge dal suo file su questo computer e non si scrive da nessuna parte | `data/gold/<set>/output_review.json` (id, nomi, risposte, i campi detti sbagliati); quello che una persona scrive a parole in `data/private/output_review_notes.json`; `evaluation/output_review.py` |

La riga di comando fa lo stesso per chi non ha un browser: `scripts/case_base.py` (archivio dei casi confermati:
aggiungere, elencare, simili, togliere, esportazione anonimizzata), `scripts/reading_confirmations.py` (archivio
delle conferme di lettura), `scripts/sources_index.py` (fonti).

## 7. Decisioni

In forma breve; i record completi sono nel tag `docs-archive-2026-11`.

| Data | Decisione | Ancora valida |
|---|---|---|
| 2026-09-26 | Imaging: ogni regione anomala isolata e descritta per dimensione, forma, densità; la discrepanza referto↔immagine è fuori dal perimetro | sì |
| 2026-10-02 | L'archivio dei vettori e dei concetti è FalkorDB, non Weaviate | sì |
| 2026-10-02 | Catena dell'imaging: VoxTell → geometria → abbinamento → nodi del grafo | sì |
| (record RLM) | Il recupero è una navigazione ricorsiva sulla memoria governata, con primitive nominate e senza esecuzione di codice, profondità 1 | no: mai eseguito su un caso, tolto il 30 dicembre 2026 |
| 2026-12-30 | Ciò che è in contrasto è riletto dai due interpreti di ogni testo; nessun'altra coppia di modelli, nessuna ricerca a parte | sì |
| (record del motore diagnostico) | Il modello ordina le diagnosi; il grafo dice su che cosa poggia ciascuna; un calibratore deterministico decide se un risultato può uscire | sì |
| (record del flusso di ipotesi) | Le ipotesi si trovano nel grafo, non le scrive un modello; isolate dal percorso delle prove | sì |
| 2026-10-12 | Deterministico solo dove il vocabolario ha la corrispondenza esatta; altrimenti leggono il lettore e un modello | sì |
| 2026-10-14 | Opzione b: più ruoli possono essere veri insieme; lettore e modello devono concordare su ciò che cambia l'esito; una persona se si contraddicono | sì |
| 2026-10-30 | Il lettore narrativo e l'interprete d'immagine girano nell'acquisizione | sì |
| 2026-10-31 | Il ruolo di riferimento; il finding owner deciso insieme da lettore e modelli | sì |
| 2026-11-02 | Nessuna etichetta scelta da un elenco ordinato: affermazioni con parole copiate; il lettore controlla con ontologie e grammatica, mai con liste di parole fatte per i casi | sì |
| 2026-11-04 | Una misura si confronta con un valore di riferimento di una fonte citata, mai con ciò che un modello ricorda; paragrafi, non capitoli, delle fonti; per la ricerca letteratura aperta e Radiopaedia | sì |
| 2026-11-07 | Richiamo selettivo: una parola si legge prima nel contesto del referto (la sua struttura, la sua sezione, le sue conclusioni); un senso di un'altra specie non si richiama mai; dove un nome ha un senso del corpo formato e uno dell'embrione, quello dell'embrione si richiama solo in un referto sullo sviluppo (9 novembre 2026). Un reperto può avere più sedi, e più reperti una sede | sì |
| 2026-11-07 | Il principio del dubbio: ciò che non è certo resta nel percorso diagnostico come reperto in dubbio, con ogni lettura accanto, chiuso dalle conclusioni, dalla conoscenza non ambigua del lettore (HPO, PATO), da altri referti, dall'anamnesi o da un esame nuovo; certo quando lo sostengono due fonti di meccanismo diverso; alla persona solo una discordanza del documento; ogni quota di errore sotto il 2% | sì |
| 2026-11-08 | La diagnosi del patologo è data al suo reperto con TNM, grado, margini, linfonodi e marcatori; le notizie cliniche di un istologico sono il quesito, il materiale è da dove viene il campione; un elemento si dà solo dove appartiene con certezza (la sua riga della diagnosi, o l'unica struttura che la diagnosi nomina), altrimenti resta con il referto e dice perché | sì |
| 2026-11-08 | Un valore di riferimento vale perché lo dice la sua fonte: una riga è verificata quando le parole che cita si trovano sulla sua pagina, parola per parola; nessuno stato si fonda sulla memoria di una persona, nemmeno di un radiologo; le fonti sono indicizzate con il modo di raggiungerle, aggiornate ogni settimana dalla ricerca del progetto e a mano con una maschera | sì |
| 2026-11-09 | Le strutture dell'embrione non si escludono in anticipo: un nome con un solo senso lo tiene («trofoblasto»); un nome con un senso del corpo formato e uno dell'embrione («arco aortico») richiama quello dell'embrione solo in un referto ostetrico, fetale o di gravidanza | sì |
