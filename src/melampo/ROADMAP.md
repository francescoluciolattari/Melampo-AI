# Technical Roadmap — versione ottimizzata e unificata

**Sostituisce** la precedente versione a 4 fasi di questo file e il Report
EG #10 come unica fonte operativa — questa è **l'unica roadmap**.
`docs-archive-2026-11:docs/ROADMAP_VERIFICATION_LOG.md` non è una seconda roadmap: è il
registro delle verifiche contro il codice reale che ha prodotto questa
versione, utile solo a chi voglia capire perché una voce è segnata chiusa
o aperta.

**Aggiornata al**: 17 settembre 2026 per le voci P0-P3 sotto; **14 dicembre
2026** per la sezione "Dove siamo e i prossimi passi", che vale su tutto il
resto. **Non definitiva** — verificare lo stato di ogni voce contro il codice
reale prima di assumerla vera, la stessa disciplina che ha prodotto questa
versione dalla precedente. Lo stato verificato di ogni parte è in
`docs/it/README.md` (e `docs/en/README.md`); le misure e i criteri in
`docs/it/VALIDATION.md`.

## Dove siamo e i prossimi passi (14 dicembre 2026)

Nell'ordine in cui ha senso farli; ogni misura ha i criteri fissati prima del
run (VALIDATION).

1. **Ciò che conta per il paziente** (14 dicembre, decisione del titolare):
   ogni scheda di un caso dice se è un problema per il paziente (sì,
   possibile, no), giudicato nel contesto come un diagnostico, al posto di
   «patologico/fisiologico»; nella diagnosi entrano da spiegare solo i problemi
   e i problemi possibili, il resto è contesto del caso. Rileggere i 60 referti
   di Radiopaedia (`sample-reading`, `start=0`) come sviluppo e analizzarli.
2. **La revisione di due persone** su 30 referti mai visti da una correzione
   (`start=60`, `notes=30`; 13 dicembre, decisione del titolare), nella
   maschera dell'output, che conta solo ciò che cambia qualcosa per il
   paziente (come GREEN): nessuna scheda sbagliata per il paziente, nessun
   problema mancante, almeno 150 schede, limite al 95% sotto il 2%; gli errori
   minori contati a parte. Se 30 referti danno meno di 150 schede, si
   aggiungono i referti seguenti (`start=90`). È il banco della procedura
   unica. Il 15 dicembre: 50 referti, 188 schede, nessun errore per il
   paziente dopo la rilettura dei tre "sbagliati", ma una sola persona guidata
   (A e B identici): consolidamento di sviluppo. Il titolare conferma la procedura
   unica come lettura del progetto; resta la misura con una seconda persona
   indipendente.
3. **I codici dopo il confronto**: 57 schede su 188 ne hanno uno nel
   consolidamento del 15 dicembre (erano 33 su 310 nel primo run); le altre
   incontrano le manifestazioni solo per parole: la causa si legge, domanda per
   domanda, dalle domande del run (`questions.jsonl`).
4. **Il lettore precedente** (`finding_owner`, le affermazioni): tolto il 15
   dicembre (decisione del titolare), con le probe `owner-probe` e `hpo-probe`,
   la memoria degli esempi e gli adattatori dei lettori; ciò che la procedura ne
   usa resta (l'atlante in `reading/anatomy.py`, l'incertezza scelta per
   misura in `reading/agreement.py`, il manuale).
5. **Il lato immagine (LIDC-IDRI)**: i run `misura` e `verifica` con le nuove
   domande a VoxTell, poi il confine del volume sui dati nuovi; il notebook
   RIDER per la ripetibilità.
6. **Dopo**: la crescita su NLST; il test 2 (appendicite) e il test 3; le
   decisioni su gravità e assenze; l'addestramento (LoRA) quando ci saranno GPU ed etichette
   confermate da persone.
7. **In sospeso** (13 dicembre, decisione del titolare): l'accreditamento
   PhysioNet. CT-RATE e RaTE-NER ne fanno le veci; si riprende solo se serve
   un riferimento che loro non danno.
8. **Fatto il 15 dicembre** (passi A e B del report «completare il progetto»):
   tolte le prove inventate della memoria vuota (R11 controllato), le quattro
   aree, i segnali degli specialisti, le impronte visive e le domande di
   struttura (`review_question`); il ciclo diagnostico (`reasoning/next_exam.py`:
   l'esame successivo per guadagno d'informazione atteso, e perché il ciclo si
   ferma); i reperti letti arrivano alla parte rapida dell'intuition engine; il
   workflow `published-cases` con il criterio fissato prima (VALIDATION §5).
9. **La valutazione sui casi pubblicati**: prima `coverage` (nessun costo: quanti
   casi hanno un profilo), poi `run` (≤ 5 USD); il suo esito decide la rimozione
   del percorso di ottobre. Prima copertura (15 dicembre): 2 profili, 1 caso su
   837. Decisione del titolare: entrambe le strade -- i profili curati
   (`scripts/curated_profiles.py`, annotazioni HPO e Disease Ontology per ogni
   malattia MONDO, nessun costo) subito, `library=curated`; la revisione
   sistematica dopo, sulle diagnosi senza profilo più frequenti. Seconda
   copertura: 11.072 profili curati, 191 casi su 837; leggerli tutti costerebbe
   40-60 USD. Sotto i 5 EUR (decisione del titolare): il percorso diagnostico su
   Phenopacket Store (casi pubblicati già codificati, nessun costo,
   `phenopacket-cases`), che decide il percorso di ottobre; da capo a fondo su
   15 casi di MedCaseReasoning entro 5 USD.
   **16 dicembre**: primo run valido su Phenopacket Store, 84 casi; il percorso
   diagnostico trova la diagnosi nei primi 5 in 17, quello di ottobre in 10
   (appaiato 7 a 0, p 0,016): **percorso di ottobre tolto**. La diagnosi non era
   tra le candidate in 66 casi su 84: ora si ordina tutta la libreria
   (`add_library`, come LIRICAL); il prossimo run si confronta con questo.
   Secondo run: candidate trovate 66 su 84 ma primi 5 scesi a 9 -- un reperto
   pesava una volta per ogni manifestazione che rendeva presente (un termine e
   i suoi antenati); corretto: ogni osservazione conta una volta. Da rilanciare.
10. **Aperti di sempre**: la licenza del progetto e le date dell'AI Act
   (COMPLIANCE_RISK, "Open items").

**Non contiene** la rotazione del token GitHub, di proposito — gestita
separatamente, fuori da questo documento.

---

## Come leggere questa roadmap

Ogni voce ha uno stato (**Aperta**, **Parziale**, **Chiusa**), uno sforzo
stimato, e le dipendenze reali. Le priorità (P0-P3) non replicano l'ordine
di EG #10 — sono state **ricalcolate** sul valore e costo di oggi, non su
quelli del 2 settembre, perché diverse voci sono cambiate di costo da
allora (alcune sono diventate più economiche perché il lavoro propedeutico
è stato fatto; altre sono rimaste ferme).

---

## P0 — valore alto, costo basso oggi (non c'era a settembre)

Queste voci sono in cima non perché lo fossero in origine, ma perché il
lavoro di questa settimana ne ha abbassato il costo o ne ha rivelato
l'urgenza.

### ~~H1~~ — Riconciliare `diagnostic_assembly.py` con `clinical_pipeline.py`
**Riformulata, non "chiusa" nel senso semplice.** Un'indagine più
approfondita (`docs-archive-2026-11:docs/rlm_on_memory_decision_record.md`, 1-6 settembre,
mai letto prima di questa settimana) ha mostrato che H1 era una domanda
mal posta: non "quale pipeline tenere", ma la ricostruzione di un piano
già esistente — `IntuitionEngine` (veloce, associativo) e
`DifferentialEngine` (seriale, controllato) sono **due motori già dentro
`clinical_pipeline.py`**, pensati per ricevere due tipi di recupero
diversi (a un passaggio per l'intuizione, ricorsivo per il differenziale)
ma oggi alimentati dallo stesso recupero superficiale.

**Verificato con numeri, non un'opinione**: il recupero ricorsivo degrada
le ricerche semplici di circa 15-30 punti (dipendenza dalla profondità),
ed è soggetto a "overreach" (narrazioni senza fonte che superano
comunque il controllo di provenienza). Il recupero a un passaggio fallisce
nel modo opposto, per omissione. Il doppio percorso è giustificato dalla
loro asimmetria, non dalla superiorità di uno dei due.

**`IntuitionEngine` verificato per intero**: si autodichiara *"research
scaffold"*, e lo è — le sue ipotesi primarie sono etichette segnaposto
(`candidate_1`, `candidate_2`), alimentate da metriche neuro-dinamiche i
cui pesi (`AreaInteractionPrior`) sono numeri scelti a mano, a loro volta
alimentate da aree (`CaseContextArea`, `EpidemiologyArea`) che calcolano
la salienza contando le chiavi di un dizionario, non il contenuto.
*(28 novembre 2026: le metriche neuro-dinamiche, la coerenza tra aree, lo
strato quantistico e i tre modi sono stati tolti; la parte rapida
dell'`IntuitionEngine` sono ora i candidati di `rank_differential`.)*

**Un primo collegamento reale è stato fatto**: `DifferentialEngine.rank()`
ora promuove la migliore ipotesi reale e collegata al grafo (prodotta da
B1, sopra) quando la primaria di `IntuitionEngine` è un segnaposto —
verificato end-to-end: "aneurysm-osteoarthritis syndrome" con 19 cammini
di provenienza reale, al posto di "candidate_1". Il contributo
dell'intuizione non viene scartato, solo retrocesso.

**Secondo collegamento fatto**: `IntuitionEngine` produce ora nomi di
diagnosi reali (`rank_differential()`, la stessa similarità fenotipica
pesata per specificità già costruita e mai collegata a produzione),
sostituendo `candidate_1`/`candidate_2` — risalita fino alla radice del
problema: `SemanticMemoryStore` in `app.py` è vuoto, quindi il recupero a
un passaggio ricade sempre su tre prove inventate a mano
(`grounding_score` fisso a 0,58/0,46/0,5). Il collegamento non risolve
quel vuoto — dà a `IntuitionEngine` una seconda fonte indipendente di
contenuto reale. Verificato: quando l'intuizione produce già un'etichetta
vera, `DifferentialEngine` correttamente **non promuove più nulla sopra
di essa** — la rete di sicurezza della sezione precedente resta intatta
solo per quando serve davvero.

**Una scoperta interessante durante la verifica**: le due fonti reali
(similarità fenotipica e enumerazione di meccanismi) danno **risposte
diverse** sugli stessi reperti — "contractural arachnodactyly, congenital"
contro "aneurysm-osteoarthritis syndrome". Non è un difetto: è
esattamente il disaccordo informativo che l'intera architettura a doppio
percorso prevede.

**Ancora aperto**: le aree a monte (`CaseContextArea`, `EpidemiologyArea`)
restano segnaposto; le scale dei punteggi fra le due fonti restano non
comparabili (verificato ancora: 7,341 contro un massimo di 1,0 sul lato
grafo) — la formula di `IntuitionEngine` resta il problema più grande,
non affrontato. D1 (sotto) ora è reale, ma il percorso "doppio" che
dovrebbe far girare non è ancora collegato (`RlmEngine` resta scollegato
da `clinical_pipeline.py`) — D1 calcola il verdetto, non può ancora
agire su di esso oltre il percorso singolo di oggi.

### ~~B1~~ — `MechanismEnumerator` dentro `_alternative_hypotheses()`
**Chiusa.** `clinical_pipeline.py` ora collega un `MechanismEnumerator`
reale, costruito contro il grafo HPO vero (non più `KnowledgeGraphClient`,
il segnaposto da 7 righe che c'era prima), attaccato al `NexusTrainer`
solo quando un caso fornisce reperti — mai a costruzione fissa, per non
caricare il grafo reale (6,6s) su richieste che non ne hanno bisogno.
Verificato end-to-end: ipotesi enumerate reali, con cammini del grafo
autentici (inclusi collegamenti genici) come provenienza.

**Una scoperta di prestazioni non prevista, che rafforza H3**:
`MechanismEnumerator.run()` costa circa 3,5-4 secondi **per candidato**
contro il grafo reale (misurato: 2 candidati ~7s, 5 ~20s, 10 ~40s —
lineare, non un costo fisso) — mai misurato prima, perché l'enumeratore
era sempre stato esercitato solo su grafi fixture piccoli. Un limite di
sicurezza (`NEXUS_ENUMERATION_CANDIDATE_CAP = 8`) tiene il ramo nexus
utilizzabile oggi; il costo per candidato resta un problema di
prestazioni a sé, non risolto qui.

**Un difetto trovato e corretto durante la chiusura**: una prima versione
caricava il grafo reale a ogni chiamata di `_build_runtime_components()`,
indipendentemente dalla presenza di reperti — ha rallentato l'intera
suite di test da 13 a 99 secondi, perché una dozzina di test preesistenti
esercita questa pipeline senza reperti. Corretto collegando l'enumeratore
solo quando serve davvero.

---

## P1 — blocchi reali su altro lavoro, costo moderato

### A3.1 — Set di riferimento per la copertura
**Stato**: Aperta. **Sforzo**: 1 settimana, curatela clinica.
**Blocca**: B4 (valutazione clinica). Senza denominatore, `measure_coverage`
non misura nulla. **Decisione ancora pendente**: chi la cura — la
decisione più costosa rispetto al proprio beneficio in tutto il documento
precedente, e resta tale.

### ~~D1~~ — `ModelRouter` ricostruito come gate di complessità reale
**Chiusa.** Prima: 12 righe, instradamento fisso su un nome di compito,
mai chiamato da nulla (verificato con una ricerca diretta). Ora: due
passi, agganciati nei punti giusti di `clinical_pipeline.run()` —
`pick_pending_case()` (presto, riusa `pending_case_router.py`) e
`pick_mode()` (più tardi, quando le discordanze del caso e i
segnali del caso esistono davvero; fino al 28 novembre 2026 erano `area_dynamics` e i `governance_scores` pesati a mano), secondo la tabella di settembre.

**Una scoperta durante la costruzione**: `ModelRouter` serviva già uno
scopo reale e diverso — `RuntimeServices.resolve()` lo usava per
instradare il protocollo di trasporto (a2a/mcp/service), non per la
complessità clinica. Separato in `TaskProtocolRouter` (nuovo file,
comportamento originale invariato) prima di procedere, per non rompere
qualcosa che funzionava già per un altro scopo.

**Limite dichiarato, non nascosto**: il verdetto "doppio percorso" è
calcolato e riconosciuto, ma non ancora eseguibile — richiederebbe
`RlmEngine` collegato a `clinical_pipeline.py`, cosa che non esiste
ancora. Stessa cautela già usata per `confirm_and_train`.

### A3.3 + G3 — Stato SNOMED e riconciliazione concettuale (fuse)
**Stato**: Parziale. La verifica sullo stato di appartenenza dell'Italia a
SNOMED International è stata tentata questa settimana — assenza
consistente su più fonti, non conferma certa. La riconciliazione
concettuale (G3) è già parzialmente indirizzata, ma non tramite MONDO come
previsto in origine — tramite crosswalk UMLS, in attesa di registrazione.
**Sforzo residuo**: 1 giorno per la conferma diretta con SNOMED
International; il resto dipende dalla registrazione UMLS, già in corso.
**Perché fuse**: entrambe dipendono dalla stessa incertezza di licenza, e
risolverla una volta serve a entrambe.

---

## P2 — valore reale, costo alto o sequenza-dipendente

### A1 — Equivalente ricorsivo del grounding
> **30 dicembre 2026**: chiusa. La ricerca ricorsiva è stata tolta senza essere mai stata eseguita su un caso; ciò
> che è in contrasto è riletto dai due lettori di ogni testo (`reading/second_look.py`). Il testo sotto è storia.

**Stato**: Aperta, invariata. **Sforzo**: 1-2 settimane.
**Vincolo non negoziabile, ereditato da EG #10 e confermato ancora
valido**: deve precedere D5 — un A/B eseguito senza questo confronta
grandezze non commensurabili.

### A2 — Corpus di validazione longitudinale
**Stato**: Aperta, nessuna evidenza di lavoro iniziato. **Sforzo**: 2
settimane. Nessun blocco diretto su altro lavoro identificato — può
scorrere in parallelo, non in cima.

### B0b → B0c → B0d — Estrazione guidata dall'indice
**Stato**: B0c/B0d **chiuse** questa settimana passata (verificato:
`assertion.py`, 2-6 settembre). **B0b resta aperta**, bloccata da due
decisioni mai prese: lingua di riferimento per il collegamento
concettuale, ampiezza del lessico nella prima versione. **Sforzo**: 2-3
settimane una volta decise.

### B4 — Valutazione clinica su casi selezionati per densità
**Stato**: Aperta. **Blocca su**: B1 (ora più vicina), A3.1 (ancora
lontana). **Sforzo**: 2 settimane.

### D2, D3, D4, D5 — Dual-path diagnostico
> **30 dicembre 2026**: chiusa. La ricerca ricorsiva è stata tolta senza essere mai stata eseguita su un caso; ciò
> che è in contrasto è riletto dai due lettori di ogni testo (`reading/second_look.py`). Il testo sotto è storia.

**Stato**: Aperte. D1 ora calcola il verdetto "doppio percorso" — non è
più il collo di bottiglia che era. Restano bloccate su qualcosa di più
concreto: `RlmEngine` non è collegato a `clinical_pipeline.py`, quindi
D1 non ha ancora nulla su cui far agire il proprio verdetto per il
percorso ricorsivo. D5 resta anche su A1. Sforzo invariato da EG #10:
1-2 settimane ciascuna, D5 in coda per il vincolo d'ordine.

### A3.2 — Importatori LOINC, ATC, ECTO
**Stato**: Aperta. **Bloccata da**: decisione sulle categorie oltre il
fenotipo, in ordine di priorità — ancora non presa. **Sforzo**: 1-2
settimane ciascuno, meccanico una volta decise le categorie.

---

## P3 — continuo, o dipendente da eventi esterni

### E2 — Sostituire "Gemma 4" con un artefatto verificabile
**Stato**: Aperta. Verificato: "Gemma 4" compare letteralmente in quattro
file (`model_capability_registry.py`, `specialist_adapters.py`,
`rlm_model_adapter.py`, `specialist_runtime.py`) come segnaposto per *"un
modello di ragionamento generale a pesi aperti"* — non confermato se
corrisponda a un modello realmente rilasciato con questo nome esatto.
**Sforzo**: 3 giorni, principalmente verifica, non implementazione.

### E5 — Protezione dei confini contestuali nei blocchi di testo
**Riscritta rispetto a EG #10**: la voce originale parlava di blocchi
Docling. Docling è stato rimosso dal progetto (rimosso prima di questa
sessione di analisi, sostituito da Nemotron-Parse/LlamaParse). La stessa
esigenza di protezione dei confini si applica ai blocchi prodotti dal
nuovo estrattore — da riformulare per quello, non da completare come
scritta in origine. **Sforzo**: 1 settimana.

### ~~H3~~ — Prestazioni sul grafo reale
**Chiusa, dopo tre tentativi, due respinti con prove.** Riassunto del
percorso completo (dettagli verificabili in `docs-archive-2026-11:docs/recursive_engine_decision_record.md`):

1. Raggruppamento per livello (`edges_from_many`) — **respinto**: peggio
   su tutti e tre i casi reali testati, causa trovata (volume di dati su
   nodi ad alto grado, non numero di andata-ritorno).
2. `algo.BFS` nativo di FalkorDB — **respinto con prove dirette, non
   teoria**: silenziosamente vuoto su "aortic root aneurysm", un
   concetto reale, non un caso limite. Ricondotto a due segnalazioni
   aperte in FalkorDB (#2725, #2727, 4 settembre 2026) sul motore Rust
   nello stesso schema di composizione; confermato che il binario
   incorporato usa quel motore (stringhe `rustc` nel binario). Corroborato
   da un secondo progetto reale (getzep/graphiti, 23 difetti catalogati,
   stesso schema di "vuoto silenzioso").
3. **Corrispondenza di percorso Cypher nativa (`*1..N`) — funziona**,
   verificata su cinque casi reali, inclusi tutti quelli critici trovati
   in precedenza: risultati **identici** all'implementazione Python in
   tutti i casi, da **0,9x a 4,3x più veloce**. Una causa nascosta
   trovata durante la verifica (non presunta): `resolve_concept()`
   chiama `graph.concepts()` una volta per reperto — gratuito in memoria,
   un vero andata-ritorno su FalkorDB — corretta con una cache
   sull'istanza, invalidata da `clear()`/`load_edges()`.

`shortest_path_last_edges()` (in `falkordb_graph.py`) resta la logica di
ammissibilità **in Python, invariata e già testata** — mai replicata
dentro Cypher, il rischio che si era deciso di non correre fin
dall'inizio. `edges_from_many()` resta nel codice come infrastruttura
corretta ma non più necessaria sul percorso critico.

### H4 — Popolamento del deposito UMLS cifrato
**Nuova**: dipende dal completamento della registrazione UMLS, in corso.
Una volta ottenuta la chiave, il popolamento (crosswalk per i concetti già
tracciati) è meccanico. **Sforzo**: 1-2 giorni una volta sbloccata.

### E1, E3, E4 — Consolidamento
**Stato**: non riverificate in questa ottimizzazione — sforzo e stato
invariati da EG #10 (2 settimane, 2-3 settimane, 2 settimane
rispettivamente). Da controllare con la stessa disciplina prima di
pianificarle.

### F1-F5 — Privacy e oracolo a predicati
**Stato**: Aperte, nessuna evidenza di lavoro iniziato su nessuna delle
cinque. Sforzo invariato da EG #10. Tre claim bloccanti dipendono in
parte da questo blocco (vedi sotto).

### G1, G2, G4 — Vocabolario e curatela
**Stato**: Aperte, nessuna evidenza. Sforzo invariato da EG #10.

---

## Voci chiuse — verificate, non ripetute oltre questo elenco

**Abbinamento del paziente e chiusura del caso completati**
(`training/patient_matching.py`, estensione di `case_confirmation.py`,
`training/training_extraction.py`). Una diagnosi confermata ora chiude
**tutti** i casi in sospeso dello stesso paziente trovati tramite codice
fiscale o nome+cognome+data+quesito diagnostico (mai uno solo di
questi), non solo quello referenziato per `case_id`. Ogni chiusura si
registra in `ConfirmationRegistry` (mai fatto prima — collegamento
mancante trovato durante il lavoro), e `extract_and_purge()` costruisce
le coppie di addestramento DPO da `preference_pairs.py`, cancellando
**solo** i casi che hanno prodotto davvero una coppia utilizzabile — un
caso senza alternative o mai confermato resta conservato, non cancellato
come se l'addestramento l'avesse consumato quando non è vero.

**Due difetti gravi trovati e corretti eseguendo il codice per davvero**:
`ConfirmationRegistry` non aveva alcuna persistenza — stesso problema già
trovato due volte per `NexusCandidateStore`/`NexusScheduler`, corretto
con lo stesso schema a eventi. Un errore concettuale mio: avevo confuso
il canale di invio di una conferma ("maschera medico") con la base
probatoria clinica che il registro richiede per l'ammissione
(istopatologia, esito clinico, revisione indipendente) — separati in due
parametri distinti, trovato da un test che falliva.

Collegato allo script di manutenzione periodica esistente
(`scripts/run_low_activity_maintenance.py`), verificato end-to-end con
un processo davvero separato dal servizio live.



**I due percorsi di conferma costruiti** (`training/case_confirmation.py`).
Un solo punto di ingresso condiviso, `submit_confirmed_diagnosis()`, che
entrambe le vie alimentano — un documento con marcatori espliciti
("ID caso:", "Diagnosi confermata:", riconosciuti automaticamente,
deliberatamente non un tentativo di NLP generale sulla diagnosi), o un
medico che seleziona un caso da un elenco (`list_pending_cases()`) e
inserisce la diagnosi a mano. Chiudere un caso alimenta
`OutcomeFeedbackIngestor` (mai chiamato prima), conserva il record
anonimizzato e cifrato in `ConfirmedCaseStore`, e lo rimuove
dall'elenco dei casi in sospeso — conservazione, non cancellazione,
correggendo un passaggio di progettazione precedente.



**Innesco periodico reale costruito** (`scripts/run_low_activity_maintenance.py`).
Richiedeva più di quanto sembrasse: rendere persistente
`NexusCandidateStore` non bastava — un lavoro sta nella **coda** di
`NexusScheduler` prima ancora di diventare un record, e quella coda era
rimasta solo in memoria. Trovato eseguendo lo script per davvero, con
due processi genuinamente separati, non presunto. Resa persistente
anche la coda, stesso schema a eventi. **Dichiarato esplicitamente nello
script**: non è un candidato per GitHub Actions (a differenza
dell'aggiornamento della letteratura) — un esecutore CI getta via il
proprio disco ad ogni esecuzione, e questo deposito è stato scritto in
tempo reale dal servizio live, non dati di riferimento versionati.



**Instradamento dei casi in sospeso costruito e collegato**
(`training/pending_case_router.py`, agganciato dentro `clinical_pipeline.py`,
non ancora dentro il vero D1 — che resta da ricostruire). Ogni `payload`
in ingresso viene controllato contro `NexusCandidateStore` (la stessa
istanza che la catena di promozione usa) per un `case_id` già in
sospeso: nessuna corrispondenza → caso nuovo, invariato; una diagnosi
confermata nel payload → riconosciuto come `confirm_and_train` ma
**non ancora eseguito** — l'estrazione per l'addestramento e la
cancellazione dei dati grezzi restano lavoro separato, deliberatamente
non affrontato qui, con la stessa cautela già usata per
`_auto_evolution_plan`; nuovi reperti senza conferma → uniti al referto
esistente (il più recente in testa, con riferimento a quello precedente,
nulla scartato) e il processo diagnostico riparte sui dati uniti, il
caso resta in sospeso. Aggiunta anche una scadenza a un anno per i casi
mai confermati (`sweep_expired_pending_cases`), non ancora innescata da
nessun processo periodico reale.

**La scadenza dei casi in sospeso dall'ultimo documento (9 novembre 2026).**
Un caso è l'insieme dei suoi record in sospeso con lo stesso `case_id`
(ogni unione ne accoda uno nuovo): l'anno decorre dal più recente, cioè
dall'ultimo documento ricevuto, e i record si cancellano insieme
(`sweep_pending_cases`). Un caso che attende ancora un esito (coltura,
istologico: `case_context.awaited_results` con stato aperto) non si
cancella in silenzio: viene segnalato a chi l'ha inserito (evento nel suo
registro e voce `flagged_awaiting_results` della manutenzione) e si
cancella solo se entro il preavviso (`DEFAULT_NOTICE_SECONDS`, 30 giorni,
proposta da confermare) non arriva nulla. Un esito in attesa non è un
dubbio diagnostico: è un esito che altrimenti andrebbe perso (Callen et
al. 2012). Gli esiti attesi saranno riempiti dal tracciamento dei rimandi
tra documenti.



**`_auto_evolution_plan()` consolidato, non eliminato in blocco** (trovato
durante l'analisi con l'utente: eliminarlo del tutto avrebbe rotto sia la
soglia di promozione offline sia una bandiera di sicurezza dal vivo).
`candidate_score` — l'unico campo letto davvero da `promotion_policy` e
`rational_control_validator` — spostato dentro
`NexusSelfEvolutionLoop.generate_candidate()`, calcolato dagli stessi
ingressi ma nella catena offline dove viene davvero usato. `status` —
letto dal vivo da `safety/rails.py` per ogni caso, prima che la catena
offline giri mai — resta in `NexusTrainer`, ridotto al solo campo
necessario. Gli altri campi (`learning_targets`,
`rational_control_required`, ecc.) rimossi: nessun consumatore trovato.
Verificato end-to-end: entrambe le catene continuano a funzionare
correttamente separate.

**NexusTrainer → NexusScheduler collegati** (trovato durante l'analisi
architetturale con l'utente): erano due fasi di un'unica catena prevista
mai assemblate — `NexusScheduler.enqueue()` accettava già esattamente
la forma dell'output di `NexusTrainer` come proprio parametro. Collegato
in `clinical_pipeline.py`, con una scelta deliberata: `run_once()` (che
richiede metriche di attività reali e va eseguito in bassa attività)
**non** viene mai chiamato sincronamente dentro `run()` — resta un
innesco separato, non ancora costruito, coerente con i flussi
settimanali/giornalieri già usati per la letteratura. Verificato
end-to-end con la pipeline reale: i casi mettono in coda, una
simulazione di bassa attività elabora la coda con successo.

A0 (risoluzione concetti), A3 nella sua parte meccanica (grafo reale
popolato, ben oltre l'ambizione originale: 636.733 archi diretti, 29.053
concetti, ora anche migrato a FalkorDB con un secondo motore verificato
equivalente — vedi H3), B0c/B0d, B2, B3, C1 (`rlm_engine.py`, letteralmente etichettato
"Block C" nel proprio commit), C2 nella sua parte sostanziale
(`context_environment.py`).

---

## Decisioni ancora pendenti, con priorità aggiornata

| # | Decisione | Blocca | Priorità |
|---|---|---|---|
| 1 | Chi cura il set di riferimento per la copertura | A3.1 → B4 | **La più urgente**: costo di decisione basso, beneficio alto |
| 2 | Lingua di riferimento per il collegamento concettuale | B0b | Alta |
| 3 | Ampiezza del lessico nella prima versione | B0b, ne determina la durata | Alta |
| 4 | Categorie oltre il fenotipo, in ordine di priorità | A3.2 | Media |
| 5 | Classificatore di asserzione: locale o addestrato di dominio | Probabilmente risolta implicitamente da `assertion.py` — da confermare | Bassa, verifica |

---

## Claim bloccanti — stato aggiornato

| Claim | Bloccante | Stato oggi |
|---|---|---|
| `rlm.dual_path_beats_single_path` | Sì | Aperto — misurabile dopo A1 |
| `rlm.disagreement_is_informative` | Sì | Aperto — misurabile dopo D2 |
| `privacy.predicate_budget_prevents_reconstruction` | Sì | Aperto — nessuno strumento ancora (blocco F) |
| `rlm.nexus_hypotheses_add_value` | No | Aperto — **più vicino a essere misurabile** ora che B1 è a basso costo |
| `rlm.coverage_predicts_grounding` | No | Aperto |
| `rlm.open_weight_root_is_sufficient` | Dormiente | Invariato |
| `rlm.recursive_helps_only_on_complex_cases` | — | Ritirato |

---

## Nota di chiusura

Questa versione sostituisce sia le 4 fasi precedenti di questo file sia il
Report EG #10 — è l'unica roadmap. Il registro di verifica che l'ha
prodotta, con ogni controllo documentato singolarmente, resta in
`docs-archive-2026-11:docs/ROADMAP_VERIFICATION_LOG.md`. Non è definitiva: le
voci del blocco E non riverificate (E1, E3, E4) e l'intero blocco F
andrebbero controllate con la stessa disciplina di verifica diretta contro
il codice prima di pianificarle con fiducia.

**Il rilevatore a regole sostituito dalla lettura semantica (deciso il 10 novembre 2026).**
Il rilevatore di negazione, certezza, tempo e di chi (`memory/assertion.py`, sul modello di ConText: elenchi di
parole spia con una portata fissa) non comprende la frase: un elenco è sempre incompleto e non sa su quale
proposizione agisce «non», «?» o «in favore di». Si sostituisce con la lettura semantica della frase, del lettore
di Kintsch e dei modelli, e poi si cancella con i suoi elenchi, italiani compresi. L'ordine conta: oggi la
negazione la legge solo il rilevatore, e toglierlo prima del sostituto misurato farebbe entrare «non si osserva
pneumotorace» come pneumotorace.

1. Fatto: nella lettura per affermazioni l'incertezza è una sola categoria (dubbio, ipotesi, differenziale), ogni
   voce con le parole a cui si riferisce; ciò che si vede è separato da ciò che la frase dice che è; ciò che un
   modello legge come incerto resta incerto; anche ciò che si dice di un'altra persona e ciò che il paziente
   riferisce. Misura su `ctrate4` (criterio 7).
2. Il lettore di Kintsch costruisce le proposizioni della frase e la portata dei loro operatori (negazione,
   modalità, tempo, di chi), accanto ai modelli.
3. La stessa lettura per ogni documento (referti, note cliniche, anatomia patologica), misurata asse per asse su
   campioni nuovi etichettati prima (CT-RATE, PARROT italiano, MTSamples), ogni quota di errore sotto il 2%.
4. I sette usi del rilevatore sostituiti uno alla volta (ingestione, anatomia patologica, `what_is_said`,
   qualificatori della sede, discorso clinico, confini dei reperti, risposte ai quesiti, candidati HPO), poi
   `assertion.py` cancellato.

Senza il rilevatore non c'è una lettura di riserva: quando il modello locale non è raggiungibile il documento
resta in attesa di lettura, non viene interpretato con regole.
