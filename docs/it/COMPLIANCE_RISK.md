# Conformità e rischio

*[English](../en/COMPLIANCE_RISK.md) · Italiano · aggiornato al 25 novembre 2026*

Oggi Melampo è software di ricerca, ma è costruito come se dovesse diventare un dispositivo medico: classe IIa
dell'MDR, classe C della IEC 62304, sistema di IA ad alto rischio per l'AI Act. Dei ventuno pericoli
registrati, venti hanno un controllo verificato da test; uno è aperto.

## 1. Classificazione

| Quadro | Classe | Perché |
|---|---|---|
| MDR (UE 2017/745), regola 11 | almeno **IIa** | software che dà informazioni usate per prendere decisioni diagnostiche; IIb se un risultato sbagliato potesse causare un grave peggioramento della salute |
| IEC 62304 | **C**, provvisoria | un reperto sbagliato o mancato può contribuire a un danno grave. La classe B richiederebbe che la revisione del medico sia un controllo del rischio esterno al software, documentato e verificato; finché la maschera di revisione (costruita il 27 novembre 2026) non è validata, il progetto adotta la classe più severa |
| AI Act (UE 2024/1689) | **alto rischio**, tramite l'allegato I (dispositivi medici di classe IIa e superiori) | gli obblighi per l'IA nei dispositivi medici si applicano dal 2 agosto 2028 dopo il regolamento (UE) 2026/1744, secondo una fonte secondaria: da verificare su EUR-Lex |
| GDPR, art. 9 | dati sanitari | pseudonimizzazione alla fonte, trattamento locale, archivi cifrati (ARCHITECTURE §5) |

Che cosa chiede la classe C in più della B, e come il progetto lo soddisfa: progettazione di dettaglio di ogni
unità software (docstring dei moduli e ARCHITECTURE), verifica delle unità (pytest, circa 200 file), criteri di
accettazione di ogni unità scritti prima della misura (VALIDATION §1).

## 2. Pericoli, controlli, prove

Il registro è [`docs/registers/risks.yml`](../registers/risks.yml); `scripts/docs_check.py check` fallisce quando un
controllo nomina un test che non esiste. Gravità e probabilità sono prime stime (1–5), da rivedere con un medico.

| Id | Pericolo | Controllo | Stato |
|---|---|---|---|
| R01 | reperto attaccato alla struttura sbagliata | gli interpreti della procedura unica devono essere d'accordo per un reperto certo, sede compresa; altrimenti un dubbio tenuto nel percorso con ogni lettura; una persona solo per una discordanza del documento; l'atlante dà solo l'organo di una parte nominata | parziale: revisione dell'output del 15 dicembre 2026, consolidamento di sviluppo (188 schede, 3 sbagliate, nessuna un errore di lettura di Melampo); la seconda persona indipendente è da fare |
| R02 | reperto giusto tolto | nessun interprete da solo mette da parte un reperto; «nessun problema» solo se lo dicono tutti gli interpreti | parziale: revisione dell'output del 15 dicembre 2026, consolidamento di sviluppo |
| R03 | il modello afferma ciò che la frase non dice | i controlli del lettore svuotano ciò che il testo non scrive (un valore, un lato); un numero non scritto non si confronta mai | controllato |
| R04 | reperto assente o negato letto come presente | ogni scheda dice presente o assente, letto da entrambi; letto diversamente, un dubbio; assente e non valutabile tenuti distinti | controllato |
| R05 | fatto passato letto come attuale | ogni scheda dice il suo tempo e di chi è, letto da entrambi; letto diversamente, un dubbio | controllato |
| R06 | referto di un paziente mandato fuori dall'ospedale | il router rifiuta i modelli esterni; la procedura unica di lettura legge il testo di un paziente solo con interpreti su questa macchina; le probe richiedono corpora pubblici; un caso va a un servizio esterno solo se dichiarato caso di un corpus pubblico (`read_text(public=True)`) | controllato |
| R07 | testo non pseudonimizzato nelle revisioni o nell'addestramento | i record di revisione lo rifiutano | controllato |
| R08 | apprendimento da etichette non confermate | base clinica obbligatoria; una seconda persona conferma le revisioni | controllato |
| R09 | record di un altro paziente uniti al caso | identificativi esatti; i record estranei non vengono mai presi | controllato |
| R10 | ipotesi promossa senza conferma | numero minimo di conferme; la promozione chiede una persona | controllato |
| R11 | il memory retriever riporta prove da una memoria vuota | una memoria vuota non dà prove e lo dice; tolte le prove di ripiego inventate (15 dicembre 2026) | controllato |
| R12 | esame e frase nominano lati diversi | un lato solo come scritto per il reperto; lo stesso reperto detto presente e assente sullo stesso lato è una discordanza per una persona | parziale: il lato dell'esame rispetto alla frase non è più controllato (lettore precedente tolto, 15 dicembre 2026) |
| R13 | misure fatte su dati usati per tarare | split congelati, campioni nuovi, criteri della revisione dell'output fissati prima del run | controllato |
| R14 | il modello non risponde | una risposta persa non è una lettura: niente concordato, niente codificato, il testo dice che non è stato letto | controllato |
| R15 | stato normale o fisiologico letto come reperto | a ogni scheda si chiede se è o può essere un problema per il paziente; «no» solo se lo dicono tutti gli interpreti | parziale: revisione dell'output del 15 dicembre 2026, consolidamento di sviluppo |
| R16 | misura giudicata con un valore ricordato | solo una riga della biblioteca, scelta da ogni interprete, ricalcolata dal lettore | parziale: 21 righe su 29 verificate; misurato solo con interpreti di prova |
| R17 | il quesito dell'impegnativa letto come reperto attuale | ogni scheda dice la parte del documento; le intestazioni la controllano; il sospetto del richiedente è il quesito, mai un reperto attuale | parziale: revisione dell'output del 15 dicembre 2026, consolidamento di sviluppo |
| R18 | la procedura unica legge i documenti del paziente prima di essere misurata | una scheda non concordata è un reperto affermato con incertezza; letture appaiate solo nella stessa frase e da ogni interprete; data la conoscenza del lettore di Kintsch e applicati i suoi controlli (12 dicembre 2026) | parziale: primo run su 60 referti di Radiopaedia, sviluppo: nessun reperto inventato, 3 errori condivisi, doppioni in 20 referti; correzioni dichiarate; la revisione di due persone su referti mai visti è da fare |
| R19 | un codice dato prima di confrontare le letture | nessun codice sulla scheda; si codifica solo la lettura concordata, per scelta di ogni interprete | controllato |
| R20 | la frase di un paziente entra nella conoscenza condivisa | solo le pubblicazioni scrivono il tesauro; il testo di un paziente solo su questa macchina | controllato |
| R21 | un peso di un profilo da un numero letto male | un solo valore per misura; pesa solo se letto da entrambi gli interpreti; i giudici verificano numeri e direzione | controllato |
| R22 | un documento di un altro paziente, o non medico, nel caso | gli identificativi scritti in ogni documento confrontati con quelli del paziente, su questa macchina; il documento di un altro paziente tenuto fuori e la sua domanda a una persona; un documento di nessun tipo riconosciuto a una persona | parziale: un documento senza identificativi non si può controllare (è usato salvo che una persona dica no nella maschera di revisione); la maschera non è validata |
| R23 | un risultato deciso, trattenuto o promosso su una misura mai validata | la coerenza tra aree e le sue metriche tolte (28 novembre 2026); l'escalation si fonda sulle discordanze del caso, ciascuna con la sua frase, che fanno escalation e non trattengono mai un risultato; la parte rapida dell'intuizione è l'ordine di rank_differential; la catena nexus non promuove nulla; rischio e incertezza pesati a mano e i loro cancelli (0,35, 0,65, 0,75) tolti: regole esplicite (discordanze, un documento non letto, una gravità dichiarata alta fanno escalation; nessuna prova, nessuna provenienza sono segnalazioni sul risultato) | parziale: la catena nexus conserva i suoi numeri non misurati, chiusa |
| R24 | una proposta laterale dell'intuition engine presa per una diagnosi, o una seconda diagnosi dove ce n'è una | una proposta entra solo come ipotesi da escludere, con ciò che l'ha proposta; migliore di nessuna malattia del catalogo e non dominata; una coppia migliore di ciascuna malattia da sola e della migliore singola, dopo il prior di una seconda diagnosi; onde deterministiche | parziale: non misurata; dicembre 2026, benchmark multilocus pubblicati con controlli a diagnosi singola |
| R25 | un caso confermato simile che orienta male la diagnosi, o che identifica il suo paziente | nell'archivio dei casi confermati entrano solo conferme indipendenti da Melampo, scritte da una persona e confermate da una seconda; un caso su cinque misura e non viene mai richiamato; le diagnosi dei casi simili passano per la stessa energia e la stessa guardia, senza alcun peso per la somiglianza; di una lesione contano nella somiglianza solo gli attributi di cui è misurato l'accordo con gli esperti (`data/imaging/attribute_measures.json`; oggi nessuno); i casi sono pseudonimizzati in FalkorDB (chiave HMAC con il segreto del titolare, parole de-identificate, date spostate, dati identificativi delle immagini tolti; TLS per un server raggiunto in rete); ciò che esce dal titolare passa solo per la procedura di anonimizzazione (classi di almeno 12, soglia EMA 0,09; i tre criteri della bozza di linee guida EDPB) | parziale: non misurato; dicembre 2026 sulla parte che misura; per il titolare i casi restano dati personali; l'anonimato per un destinatario si valuta e si documenta per ciascuno |
| R26 | i due interpreti fanno lo stesso errore e il confronto lo lascia passare | i controlli del lettore che non possono sbagliare (un valore e un lato non scritti svuotati con un dubbio); conoscenza che vale qualunque cosa dica il testo, esempi diversi per ogni interprete, mai una lettura del testo; gli errori trovati nominati nella direttiva | parziale: i controlli hanno preso 1 dei 3 errori condivisi del primo run; il resto da misurare al prossimo run |
| R27 | lo stesso reperto entra due volte nel caso | parti appaiate una per una; le stesse parole lette una volta da ciascuno sono un reperto; un descrittore in più o in meno è lo stesso reperto | parziale: doppioni in 20 referti su 60 prima del controllo; da misurare al prossimo run |
| R28 | una persona conferma un output senza leggerlo (automation bias) | due persone a turno, la seconda alla cieca; una scheda di un altro referto inserita, un referto su tre, annulla le risposte di chi la dà per giusta; le etichette scritte prima della lettura mandano contraddizioni e reperti mancanti a una terza persona | parziale: la revisione di due persone è da eseguire |
| R29 | un problema giudicato non un problema esce dalla diagnosi (dal 14 dicembre 2026 solo i problemi sono reperti da spiegare) | "no" solo quando lo dicono tutti gli interpreti, altrimenti "possibile", un dubbio nel percorso; il perché nella scheda; la revisione dell'output conta un problema detto innocuo come sbagliato per il paziente e un problema mancante come un fallimento | parziale: la revisione di due persone è da eseguire |
| R30 | la diagnosi poggia su conoscenza che la medicina non sostiene più: uno studio ritrattato, una linea guida sostituita, un reperto confutato | la memoria delle prove chiede a PubMed e Crossref di ogni fonte, chiude ciò che è ritrattato, ricalcola ciò che ne dipendeva, segna da verificare ciò che è in dubbio, dà alla diagnosi solo ciò che è valido oggi; una correzione di una persona richiede una seconda persona | parziale: giusta sui casi inventati (22 su 22); da provare cambiamenti noti su testi veri |
| R31 | i due interpreti, rileggendo ciò che avevano letto in modo diverso, concordano sulla lettura sbagliata, e un dubbio diventa un'affermazione | una sola rilettura, sul documento intero; a ciascuno si dice quali campi sono diversi, mai che cosa era stato risposto; un campo si chiude solo se entrambi concordano e una delle prime letture lo aveva detto; ciò che entrambi avevano letto uguale non si tocca; le due prime letture restano; una contraddizione, o due spiegazioni, vanno a una persona | parziale: in uso, non misurata; criteri fissati in VALIDATION (30 dicembre 2026) |
| R32 | i due interpreti fanno lo stesso errore, concordano, e nulla lo mette in dubbio | ciò che è stato capito, disposto dal programma in un modulo che copia la scheda, è confrontato da ciascuno con il documento intero dopo aver spiegato la frase con parole sue, i significati delle sigle da un inventario pubblicato; una differenza si rilegge o è un dubbio, e non corregge nulla; il confronto delle letture e i codici chiesti sul documento intero, compreso il codice dato dal solo nome | parziale: costruiti, spenti finché non sono misurati; criteri fissati in VALIDATION (31 dicembre 2026) |

## 3. Software di terze parti e modelli esterni

- **Pacchetti Python:** [`docs/registers/soup.md`](../registers/soup.md), generato da `uv.lock` (41 dipendenze
  dirette, 207 pacchetti nel lock). La CI fallisce se non è aggiornato.
- **Modelli, ontologie, corpora:** [`melampo-assets.yaml`](../../melampo-assets.yaml), con licenza, revisione
  fissata e stato (`blocked_licence` dove l'uso non è permesso).
- **Licenze che limitano l'uso:** PARROT e i pesi di VoxTell sono CC BY-NC-SA 4.0 (non commerciale, condivisione
  allo stesso modo); VL-JEPA non si usa (decisione `imaging-vector-model`, 28 novembre 2026: vettori espliciti); i modelli NVIDIA sono solo per i
  benchmark fino a una revisione della licenza; i termini di Gemma per questo uso medico sono da verificare; Muse Spark Open chiede la dicitura "Built with Muse
  Spark Open", i suoi termini valgono per i modelli che ne derivano (anche gli adattatori LoRA) e chi lo usa non
  deve essere minorenne (ARCHITECTURE, "Lettori locali"). Una
  versione commerciale dovrebbe sostituire ciascuno di questi.
- **La licenza di Melampo:** GNU AGPLv3 con condizioni di attribuzione ai sensi della sezione 7(b) (vedi
  `LICENSE` e il README alla radice). Un decision record del 2 ottobre 2026 registrava CC BY-NC 4.0 e i punti
  legali di quel cambio; quale licenza valga lo decide la revisione legale (voce aperta).

## 4. Dove si soddisfa ogni requisito

| Requisito | Documento |
|---|---|
| Uso previsto, utilizzatori, controindicazioni (MDR allegato II §1) | [README](README.md) |
| Progettazione, architettura, flusso dei dati, supervisione umana (MDR allegato II §3; AI Act allegato IV §2–3) | [ARCHITECTURE](ARCHITECTURE.md) |
| Dati di addestramento, validazione e test; metriche; verifica (MDR allegato II §6; AI Act allegato IV §2) | [VALIDATION](VALIDATION.md) |
| Gestione del rischio (ISO 14971); SOUP (IEC 62304 §5.3, §7.1) | questo file, i registri |
| Controllo delle modifiche, risoluzione dei problemi, configurazione (IEC 62304 §6, §8, §9; AI Act allegato IV §7) | [CONTRIBUTING](CONTRIBUTING.md) |
| Segnalazione delle vulnerabilità (MDR allegato I §17.2, §17.4) | [SECURITY](../SECURITY.md) |
| Sorveglianza post-commercializzazione; valutazione clinica | non iniziate: appartengono alla fase di certificazione |

## 5. Piano delle modifiche predeterminate

Dichiarato il 27 novembre 2026 (decisione del proprietario), perché un modello addestrato di nuovo sia una modifica
prevista e valutata con il dispositivo, non un dispositivo nuovo (AI Act art. 43(4); MDCG 2025-6, sezione sulla
modifica sostanziale; la proposta COM(2025) 1023 darebbe a questi piani una base nel MDR). Nulla è ancora stato
addestrato.

**Che cosa può cambiare.** (a) L'abilità di lettura di ogni interprete della procedura unica, con un adattatore
(LoRA) di quel modello; (b) i pesi e la calibrazione della classifica delle diagnosi. La conoscenza (sinonimi,
equivalenze, i concetti su cui gli interpreti hanno concordato) non si addestra: resta nel tesauro, per ogni modello.

**Da quali dati.** (a) Le conferme di lettura (`review_feedback.ReadingConfirmation`): il dubbio di una scheda
risolto nella maschera di revisione con una risposta chiusa, confermata da una seconda persona e decisa da una terza
quando la risposta non è quella di nessun interprete; la frase tenuta com'è scritta e de-identificata
(`data/deidentify.py`: nomi, codici, contatti, indirizzi, luoghi, date spostate di un numero fisso di giorni per caso,
età oltre 89), e ammessa all'addestramento solo se entrambi gli interpreti leggono la frase de-identificata nella
scheda confermata. (b) Le diagnosi confermate ammesse da `governance/confirmation_registry.py`: una conferma da una
fonte diversa dal sistema (istologia, decorso, revisione indipendente); una diagnosi mancata perché un termine era
letto male va in (a), un peso sbagliato in (b).

**Come.** Un archivio, una procedura, un adattatore per modello: le stesse righe (la domanda su un reperto nella
sua frase de-identificata, come la fa il confronto dei due interpreti, la scheda confermata come risposta) addestrano
ogni modello con la stessa ricetta (`data/reading/training.yml`), su un computer dell'ospedale
(`scripts/reader_training.py`, 29 dicembre 2026); l'adattatore non ne esce. I metodi che spostano un adattatore da un modello a
un altro (Trans-LoRA, Cross-LoRA, CAST, PorTAL) possono solo avviare un addestramento: oggi sono provati tra
architetture simili, non tra un ibrido Mamba MoE e un transformer denso, né su compiti clinici, e tengono nel caso
migliore l'85-95% di un adattatore addestrato sul modello. **Da ricontrollare entro marzo 2027: PorTAL
(adattamento portabile del compito, luglio 2026) e CAST (proiezione delle attivazioni), i più vicini a un solo
addestramento per ogni modello.** Le diagnosi si aggiornano prima con la ricalibrazione; si rifà il modello solo se
la ricalibrazione non raggiunge le stesse prestazioni.

**Validazione prima dell'uso.** Un caso su cinque (fissato dalla sua chiave) misura soltanto e non addestra mai. Un
adattatore o una ricalibrazione si accetta solo se, su quella parte, gli errori restano sotto il 2% senza errori nuovi
rispetto alla versione in uso, i dubbi sono contati, e (per un adattatore) il modello non restituisce le frasi su cui
è stato addestrato (prova di memorizzazione). Ogni versione accettata è registrata con le impronte dei suoi dati, del
modello di base e della ricetta; una versione che non passa non si usa, e resta quella in uso.

## 6. Voci aperte

1. Correggere R11 (il memory retriever si astiene esplicitamente).
2. Misurare la procedura unica di lettura sui banchi dei referti (R18), con criteri fissati prima del run.
3. Il gold set dei radiologi: etichette, revisione delle etichette di un solo etichettatore.
4. Validare la maschera di revisione (costruita il 27 novembre 2026), che fa della revisione del medico un controllo
   del rischio esterno e verificato.
5. Revisione legale della licenza di Melampo e delle condizioni di attribuzione.
6. Verificare le date dell'AI Act su EUR-Lex; decidere quando parte un sistema di gestione della qualità
   (ISO 13485).
7. Entro marzo 2027: ricontrollare i metodi che spostano un adattatore tra modelli (PorTAL, CAST), sezione 5.
8. Fatto il 16 dicembre 2026: dopo la valutazione su Phenopacket Store (VALIDATION), il percorso diagnostico di
   ottobre (`DifferentialEngine`, supporto/contraddizione, `discriminating_tests`, il suo differenziale nel critico) è
   stato tolto con tutti i riferimenti e i file; la catena nexus resta, chiusa.
9. Dicembre 2026: misurare la parte laterale dell'intuition engine sui benchmark multilocus pubblicati ("Finding
   One, Missing Another", NeurIPS 2026) e su controlli a diagnosi singola, con criteri fissati prima del run (R24).
10. Quando l'EDPB adotterà le linee guida sull'anonimizzazione (bozza 02/2026, consultazione chiusa il 30 ottobre
    2026): ricontrollare la procedura di anonimizzazione dei casi confermati (R25) e le parole: la bozza chiede di
    non chiamare "de-identificato" ciò che è ancora identificabile, come lo sono per il titolare le frasi delle
    conferme di lettura (pseudonimizzate).
11. La revisione di due persone di tutto l'output della procedura unica (R18, R26-R28): su referti mai visti da una
    correzione, con i criteri del 9 dicembre 2026; la maschera dell'output è costruita e non validata.
12. Verificare le licenze di RaTE-NER (CC BY-NC 4.0) e dei casi di Radiopaedia (CC BY-NC-SA 3.0) per il loro uso su
    OpenRouter come corpus pubblico, e di UBERON (CC BY 3.0); decidere se fissare la release di UBERON che i
    workflow scaricano (oggi l'ultima), così che un run si possa ripetere.
