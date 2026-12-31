# Validazione e provenienza dei dati

*[English](../en/VALIDATION.md) · Italiano · aggiornato al 13 dicembre 2026*

Melampo afferma soltanto ciò che le sue probe hanno misurato, su campioni su cui nessuno ha tarato il sistema e
con criteri scritti prima del run. Oggi niente è certificato: il gold set dei radiologi non è ancora etichettato,
e le etichette usate finora sono di un solo etichettatore (Claude) e aspettano la revisione di un radiologo.

## 1. Metodo

1. **Un campione nuovo per ogni misura che conta.** I referti già visti durante lo sviluppo non contano più:
   ogni campione si estrae con il suo seed ed esclude tutti i referti dei campioni precedenti
   (`scripts/owner_probe.py sample --seed …`).
2. **Le etichette prima di ogni lettura.** Chi etichetta vede la frase, le parole marcate, la classe collegata e
   l'esame, mai le risposte dei lettori. Le etichette in dubbio finiscono con "?" e vanno a un radiologo.
3. **I criteri prima del run**, in questo file o nella pull request che aggiunge la probe.
4. **Una modifica che non passa il suo criterio resta spenta**, e il risultato si scrive qui. Un run che perde
   più del 5% delle risposte dei modelli (`lost_answers`) non conta.
5. **Nessuna taratura sul riferimento.** Un campione usato per trovare un errore diventa dato di sviluppo; la
   correzione si misura sul campione nuovo successivo.
6. **Due lettori che devono essere d'accordo.** Un lettore deterministico e i modelli linguistici; due modelli
   contano come un solo flusso; una persona decide sulle contraddizioni. L'accordo si misura su ciò che cambia
   l'esito.
   Nella procedura unica di lettura (25 novembre 2026) i due interpreti riempiono ciascuno una scheda, e le schede
   si confrontano campo per campo, come due revisori confrontano la loro estrazione: un campo letto diverso è un dubbio.

## 2. Provenienza dei dati

I testi dei corpora pubblici non si committano mai: solo le etichette, i seed e gli script che estraggono i
campioni. Licenza e stato di ogni risorsa esterna (ontologie, corpora, pesi dei modelli) sono in
[`melampo-assets.yaml`](../../melampo-assets.yaml); i pacchetti Python sono in [`uv.lock`](../../uv.lock) e
nell'[elenco SOUP](../registers/soup.md) generato.

| Fonte | Usata per | Nel repository |
|---|---|---|
| PARROT v1.0 (referti radiologici in più lingue, con traduzione inglese; CC BY-NC-SA 4.0) | campioni del finding owner, dei tipi e delle affermazioni; campioni HPO | etichette in `data/gold/*_2026-1*` |
| E3C (casi clinici italiani e inglesi) | gold set silver, role probe | etichette in `data/gold/silver_2026-10-12` |
| IU X-ray e Rad-SpRL (ruoli spaziali, CC BY 4.0) | role probe, ruolo di riferimento | etichette in `data/gold/rad_sprl_2026-10-12` |
| CRAFT, MedMentions | controllo esterno del linker | lo split di test di MedMentions è congelato: `data/linking/frozen_test_split.json` |
| MSD Task06 Lung, LIDC-IDRI | probe di imaging su Kaggle | notebook in `notebooks/` |
| CT-RATE (referti di TC del torace, CC BY-NC-SA 4.0, ad accesso controllato su Hugging Face) | i campioni ctrate dei lettori e del secondo etichettatore; le frasi degli esempi verificati dati agli interpreti dal 12 al 13 dicembre | etichette in `data/gold/ctrate*`; i testi estratti nel run (`scripts/ctrate_samples.sh`) |
| RaTE-NER, test set di Radiopaedia (frasi di referti radiologici di ogni parte del corpo e modalità; CC BY-NC 4.0, i casi di Radiopaedia CC BY-NC-SA) | il campione pubblico di tutto l'output della procedura unica (8-12 dicembre 2026) | etichette e risposte in `data/gold/rate_radiopaedia`; il file scaricato nel run, con lo sha256 controllato |
| HPO, MONDO, DOID, LOINC, CIPI, ICD-9-CM; UBERON, PATO | lettura, linking, grafo | pin DVC in `data/*.dvc`; UBERON e PATO scaricati dai workflow all'ultima release |

**Campioni della domanda «di chi è il reperto»** (tutti item inglesi di PARROT, 200 ciascuno salvo dove detto):

| Campione | Seed | Esclude | Etichette | Stato |
|---|---|---|---|---|
| HPO di sviluppo | default | — | `data/gold/hpo_silver_2026-10-31` | visto |
| HPO di verifica | 2026103102 | HPO di sviluppo | `data/gold/hpo_heldout_2026-10-31` | visto |
| owner (209 item, 9 italiani) | 20261101 | entrambi gli HPO | `data/gold/finding_owner_2026-11-01` | visto |
| statement | 20261102 | i precedenti | `data/gold/statement_2026-11-01` | visto |
| claims | 20261103 | i precedenti | `data/gold/claims_2026-11-02` | visto |
| claims2 | 20261104 | i precedenti | `data/gold/claims_2026-11-02b` | visto |
| claims3 (174 item) | 20261105 | i precedenti | `data/gold/claims_2026-11-03` | visto |
| claims4 (121 item, fino a 16 per struttura) | 20261106 | i precedenti | `data/gold/claims_2026-11-04` | visto |
| ctrate (200 item, TC torace di CT-RATE) | 20261107 | — (un altro corpus) | `data/gold/ctrate` | **nuovo, etichettato con la convenzione, non ancora lanciato** |

## 3. Il gold set dei radiologi

Il certificato a cui punta il progetto: «errore ≤ 1% sui link accettati, confidenza 95%» (Clopper-Pearson: 299 link
accettati con 0 errori, 628 con ≤ 2, 1.049 con ≤ 5, 1.941 con ≤ 12). Obiettivo: 2.000–2.300 menzioni da referti
veri pseudonimizzati, una menzione per referto, due radiologi che etichettano da soli e in cieco, un terzo che
decide i disaccordi, l'insieme congelato una volta etichettato. Come si etichetta è nella
[guida per i radiologi](RADIOLOGIST_GUIDE.md); i comandi sono `scripts/gold_set.py sample | check | agree | merge
| evaluate`. Dopo l'avvio, un campione cieco del 2–5% dei link accettati tiene aggiornato il limite.

### La convenzione di etichettatura (6 novembre 2026)

Finché non etichettano i radiologi, i campioni sono etichettati da un solo etichettatore (Claude). I casi dubbi si
decidono con regole scritte, ciascuna con la sua fonte, non con il giudizio del momento; le regole si fissano prima
di etichettare un campione e non si correggono mai guardando le risposte dei modelli.

| Caso | Regola | Fonte |
|---|---|---|
| una variante (milza accessoria, lobo di Riedel) | una variante che l'HPO tiene come fenotipo di una struttura è un reperto di quella struttura | HPO (es. HP:0001747) |
| mesentere, pleura parietale, bronco lobare | una struttura è parte di un'altra solo se UBERON lo dice (`part_of`) | UBERON |
| ciò che dicono l'impegnativa o il quesito clinico | un'indicazione, mai un reperto attuale | le sezioni del referto (LOINC 18785-6) |
| un'embolizzazione, una resezione | una procedura: storia | — |
| una valvola impiantata, un tubo, uno stent | un dispositivo, anche quando «se ne vede l'ombra» | — |
| «a livello di», «in proiezione di» | collocano, salvo che la frase dica che la struttura è toccata | indicatori spaziali di Rad-SpRL |
| «potrebbe», «non si esclude», una diagnosi differenziale (7 novembre 2026) | il dubbio del referto: il reperto con l'affermazione `uncertain` (`finding+uncertain`), tenuto nel percorso diagnostico | il principio del dubbio |
| «compatibile con», «consistent with», «compatible with» (11 novembre 2026, fino ad allora letti come certi) | un'incertezza di livello alto, oltre il 90%: `finding+uncertain_high`; ogni livello più basso («probabilmente», «sospetto per», «possibile», «?», «in favore di», «potrebbe») è `uncertain` | Panicek e Hricak, AJR 2016;207:2-3 |
| «aspecifico», «non caratterizzabile», «per quanto osservabile», «in favore del cuore», «lieve» (11 novembre 2026) | non un'incertezza: ciò che si vede è affermato, la sua natura è aperta (non determinata), il limite dell'esame, un'attribuzione, un grado | la frase afferma ciò che si vede |
| alternative unite da «o», una condizione («se presente»), «da valutare per», «considerato» (11 novembre 2026) | un'incertezza, sotto il livello alto | BioScope (Vincze et al. 2008): «o» indizio di speculazione, «non si esclude» una speculazione, non una negazione; ConText (Harkema et al. 2009): ipotetico |
| un approssimatore («circa», «-simile», «lieve»), una fonte («secondo», «valutato insieme all'ecografia, si è compreso che»), un cambiamento nel tempo («stabile», «nuovo», «ridotto») (11 novembre 2026) | non un'incertezza: gli approssimatori cambiano ciò che si dice, non l'impegno su di esso; una fonte dice da dove viene la conoscenza; il tempo è a parte | Prince, Frader e Bosk 1982 (approssimatori: adattatori, arrotondatori; scudi: di plausibilità, di attribuzione); Hyland 1996 (attenuatori di attributo e di affidabilità); FactBank (Saurí e Pustejovsky: la fattualità è l'impegno di una fonte); ConText (temporalità) |

Un'etichetta che le regole lasciano ancora aperta è segnata "?". **I criteri si calcolano sugli item senza "?"**
(`by_set.<campione>.criteria.without_doubt`); gli item "?" sono riportati a parte, con il loro esito
(`criteria.all`, `claims_kinds.for_a_radiologist`).

### Il principio del dubbio (7 novembre 2026)

Ciò che non è certo non è una domanda per una persona, che non ne sa più di quanto dica il referto: resta nel
percorso diagnostico come **reperto in dubbio** (verdetto `doubt`), con ogni lettura accanto, mai messo da parte.
Altri referti, l'anamnesi o un esame nuovo possono chiuderlo in seguito; dentro il referto, le conclusioni o la
conoscenza non ambigua del lettore (HPO, PATO) possono chiudere un dubbio di lettura. Un reperto è certo quando lo
sostengono due fonti di meccanismo diverso: i due modelli d'accordo (un solo flusso) e il lettore che non li
contraddice, oppure la lettura di un modello confermata dalle conclusioni o dal lettore. Alla persona va solo una
**discordanza del documento**: il contesto e la frase (un reperto letto nell'impegnativa), la frase e le
conclusioni, un «suo» che rimanda a un altro organo, una misura e il suo riferimento citato. Il dubbio che il
referto stesso dichiara resta con il reperto (`clinical`); la nostra lettura non lo chiude mai.

I tipi di dubbio: `reading` (i modelli leggono diversamente), `state` (un modello non sa se differisce dal
consueto), `site` (una lettura lo dà a un'altra struttura: resta dove l'ha messo il linker), `one_reading` (una
sola risposta), `reader` (il lettore legge diversamente dai modelli), `clinical`.

## 4. Risultati

Dal più recente. Il dettaglio di ogni run è nel documento indicato nell'ultima colonna, nel tag
`docs-archive-2026-11` (percorso `docs/linker/…`) o nella pull request.

| Data | Domanda | Risultato | Decisione | Dettaglio |
|---|---|---|---|---|
| 2026-12-25 | I giudici sulle discordanze di coding-bench, alla cieca, con 300 controlli nascosti (criterio fissato prima: verdetti concordi errati sui controlli sotto il 2%) | Controlli: 1 errato su 298 concordi (limite 1,6%); discordanze 33 Melampo, 7 gold, 11 dubbio; codici 18 errati su 1.017 (limite 2,6%): nomi esatti 1,6%, scelta tra i candidati 7,2% | **I giudici valgono**; la codifica non supera il 2%: la scelta tra i candidati si misura ora sulla diagnosi | `scripts/coding_bench.py` judge |
| 2026-12-24 | Gli interpreti scelgono il termine (`PROPOSE_TERMS`), coding-bench su ID-68 e GeneReviews (criterio fissato prima: codici errati sotto il 2%, più corretti che senza) | 1.218 menzioni, 3,61 USD: con 983 corretti, 55 errati (limite 6,6%); senza 966, 51 (6,3%); i 21 termini indicati 17 corretti, 4 errati | **Non adottata**, codice tolto (patch nelle note); nemmeno la codifica in uso supera il 2% contro questo gold: discordanze alla revisione di una persona | `scripts/coding_bench.py` |
| 2026-12-20 | La direzione opposta delle etichette del caso, su corpora non visti (criterio fissato prima: 500 codici, sotto il 2%) | 500 codici: 2 errati o falsi su 826 codici, limite 0,76%; copertura 66% | **Adottata** (`CASE_LABELS_FINDINGS`) | `reasoning/case_diagnosis.py`, `scripts/case_label_bench.py` |
| 2026-12-20 | published-cases: copertura, senza circolarità | 837 casi, 60 scartati (la presentazione dice la diagnosi), 191 con un profilo; i PubMed id dei 837 articoli non sono citati da nessuna annotazione HPO (0 righe tolte) | Stima prima di ogni run a pagamento | `scripts/published_cases.py` |
| 2026-12-19 | Le etichette del caso su corpora non visti (criterio fissato prima: collegamenti errati e falsi sotto il 2%, limite al 95%) | ID-68 (866 menzioni, 68 note) e GeneReviews (352 menzioni, 10 capitoli): 1 errore su 866 codici (del gold: displasia evolutiva dell'anca annotata come ritardo globale dello sviluppo), nessun falso collegamento, limite 0,55%; copertura con il termine giusto presente 65%. GSC+ (visto) 0 su 1.350 | **Adottata** (`CASE_LABELS`). I banchi non cambiano: ogni manifestazione della libreria curata ha un codice; agisce su ciò che aggiungono i testi | `reasoning/case_diagnosis.py`, `scripts/case_label_bench.py` |
| 2026-12-19 | Il linker HPO senza modello, su GSC+ (criterio fissato prima: ogni stadio sotto il 2%) | exact 968 collegamenti, 25 errati (3,6%, soprattutto termini vecchi scelti dai curatori); variant 364, 9 errati (4,3%, il plurale cambia il significato); contained 133, 64 errati (55,6%) | **Non adottato**, codice tolto (conservato come patch nelle note) | `claude/linker_hpo_non_adottato_2026-12-19` |
| 2026-12-19 | La partizione di ricerca, primo run (3 casi persi con 5 concorrenti ciascuno, solo fonti dell'indice) | 4,75 USD per 5 malattie, 34 testi, circa 0,14 USD a testo; quattro revisioni di Niemann-Pick tipo C lette per il tipo A (Europe PMC scarta la parola di una lettera): corretto per ogni revisione, un testo si legge per una malattia solo se il titolo la nomina; 32 delle 168 manifestazioni solo da testi con un codice HPO; guadagnano anche i concorrenti | Spesa fermata: la misura equa su 40 casi richiederebbe circa 250 USD | `scripts/disease_review.py`, `scripts/research_profiles.py` |
| 2026-12-18 | Il candidato da LIRICAL su tutte le malattie dello store (388 casi, runner, appaiato con un run del codice di prima) | Un'annotazione senza frequenza pesa al 100% quando il suo reperto è presente. Stretto: primo posto da 47 a 54 (17 guadagnati, 10 persi, p 0,25), prime 5 da 69 a 81 (17/5, **p 0,017**), prime 10 da 95 a 100 (13/8, p 0,38), prime 20 da 124 a 135 (16/5, **p 0,027**). Per classe: primo posto da 118 a 136 (41/23, **p 0,033**), prime 3 da 158 a 177 (34/15, **p 0,009**), prime 5 da 175 a 201 (35/9, **p 0,0001**), prime 10 da 226 a 241 (25/10, **p 0,017**) | **Adottato** (il criterio del 16 dicembre: le prime 5, appaiato, significativo). Una malattia nota soprattutto da OMIM, le cui annotazioni non danno frequenza, ora guadagna dai reperti che il suo profilo nomina | `reasoning/likelihood_ranking.py` |
| 2026-12-18 | Perché non il 100% nelle prime 10: dove si perde ogni caso, e tre misure | 40 casi con la conoscenza presente: 8 nelle prime 10 dopo gli esami; 8 persi sul sottotipo (la serie nelle prime 10: solo il gene li distingue); 13 sull'informazione non raccolta (con tutti i reperti del caso sarebbero nelle prime 10; la presentazione aveva in mediana 1 reperto); 11 sull'ordine anche con tutti i reperti (pochi reperti comuni, o le annotazioni della malattia senza frequenza che non pesavano). Passo 5, secondo run (69 casi letti da entrambi gli interpreti, 1,93 USD in tutto): prime 10 18 e 20, primo posto 4 e 3, prime 5 14 e 12 -- nessun guadagno. Esami per apparato (il custode rivela ogni reperto registrato dell'apparato del segno chiesto, gli apparati di HPO): 61 casi, nessun guadagno | Passo 5 ed esami per apparato **non adottati** (codice del passo 5 tolto il 20 dicembre 2026, conservato come patch nelle note). Un candidato: un'annotazione senza frequenza pesa al valore predefinito di LIRICAL (100%) quando il reperto è presente (mai quando è assente; anche nello sfondo). Con tutti i reperti, 84 casi: primo posto da 5 a 9, prime 10 da 19 a 21, classe al primo posto da 16 a 22, classe nelle prime 10 da 39 a 45 (7 guadagnati, 1 perso, p 0,07) -- ogni posizione nella stessa direzione, nessuna ancora significativa: si misura su tutte le malattie dello store (gratis), adottato solo se significativo | `reasoning/likelihood_ranking.py` |
| 2026-12-17 | Passo 5, primo run (40 casi, 0,81 USD) | Prime 10: percorso 8, fuso 11 (3 guadagnati, 0 persi, p 0,25); prime 5 da 5 a 7; prime 3 da 2 a 4; primo posto 1 e 1; prime 20 13 e 13. Criterio non raggiunto: non significativo. Ma Nemotron non ha dato un ordine leggibile in 21 casi su 40 (Muse in nessuno), quindi in metà dei casi la fusione aveva un solo interprete; e 40 casi non possono mostrare un guadagno di meno di 6 casi senza perdite | Prima di decidere, dichiarato prima del prossimo run: ogni chiamata registra perché è finita; l'interprete gratuito ha il doppio dello spazio (non costa nulla); un caso letto con un interprete che ha fallito si rilegge; il banco si estende a tutte le malattie dello store (`limit=0`), lo stesso criterio su tutti i casi con la conoscenza presente, e i casi letti da entrambi gli interpreti riportati a parte | `scripts/differential_reading.py` |
| 2026-12-17 | Passo 5, il ventaglio letto come lo legge il miglior diagnosta (criterio fissato prima del primo run a pagamento) | Sui casi con la conoscenza presente, dopo gli esami, le prime 20 ipotesi vanno con tutto il caso ai due interpreti (Nemotron gratis, Muse a pagamento; corpus pubblico): ognuno le ordina tutte, pesando come i reperti stanno insieme, l'esordio, il sesso, le assenze, citando i fatti per id, senza aggiungere ipotesi né fatti; Nemotron come avvocato del diavolo contro la prima; fusione per rango reciproco (k 60) dell'ordine del percorso, dei due ordini e dell'alternativa dell'avvocato. Workflow `differential-reading`: `mode=estimate` prezza ogni prompt senza chiedere nulla ai modelli; `run` entro 5 USD a run e 33 USD per tutto il passo | Criterio: la malattia documentata nelle prime 10 dell'ordine fuso più spesso che in quelle del percorso (appaiato, McNemar p < 0,05), il primo posto non peggiore. Altrimenti non adottato | `scripts/differential_reading.py` |
| 2026-12-17 | I casi con la conoscenza presente (definiti prima di leggere le posizioni) | La copertura di un caso: la quota dei suoi reperti osservati che il profilo senza circolarità della sua malattia descrive (lo stesso termine, uno sotto o uno sopra). Oltre la metà: conoscenza presente -- 40 degli 84 casi. Letto sull'ultimo run del runner (ordine invariato): **conoscenza presente**, prima del test genetico primi 10 stretti 8 su 40, classe 16; alla fine primi 10 **40 su 40**, primo posto 29. **Conoscenza mancante** (44): prima del test genetico primi 10 stretti 0 su 44, classe 14; alla fine primi 10 42 | Ogni risultato di `sequential-cases` riporta i due strati (`knowledge_present`, `knowledge_missing`). Il ragionamento prima del test genetico si misura sul primo; sul secondo nessun ragionamento può arrivare a una malattia nota solo dall'articolo del caso stesso | `scripts/sequential_cases.py` |
| 2026-12-17 | Il paziente nel contesto: l'età di esordio | La classe di esordio del paziente (l'esordio della malattia come il caso lo registra, altrimenti il primo esordio dei suoi reperti; un'età per le definizioni HPO delle classi) pesata come un rapporto in più, P(classe di esordio \| malattia) dalle annotazioni di esordio HPO senza circolarità (4.063 malattie) sulla sua media nella libreria. Banco a passi, 84 casi, 61 con un esordio: dopo gli esami primi 10 stretti 8 e 8 (3 guadagnati, 3 persi), classe al primo posto da 11 a 7, nei primi 10 da 30 a 32; alla fine primo posto da 49 a 46, primi 10 da 82 a 81. Nessun guadagno, nessuna differenza significativa | **Non adottato**, codice tolto (conservato come patch nelle note del progetto). Una malattia le cui annotazioni di esordio venivano dall'articolo del caso qui non ne ha, mentre le rivali hanno le loro: il contesto pesa contro la conoscenza che manca | -- |
| 2026-12-17 | L'intuition engine su due malattie nello stesso paziente (`scripts/dual_cases.py`, fissato prima del run) | 42 casi, ognuno due phenopacket dell'estrazione uniti. Entrambe le malattie nelle prime 20: 0 con le coppie, 0 senza; una coppia dell'intuition engine nell'ordine in 1 caso. Prima corretta la salienza: un'osservazione che la prima ipotesi «spiega» con un rapporto <= 1 (un termine generale, o un segno non più frequente in essa che in un'altra malattia) è spiegata solo di nome ed è saliente (`Ranked.support`) | Il banco resta: misura le coppie dove servono. Anche qui il profilo senza circolarità di ogni malattia manca di ciò che il suo caso mostra, quindi nessuna delle due è vicina alla cima e le coppie non hanno nulla da unire | `reasoning/likelihood_ranking.py`, `reasoning/lateral_intuition.py`, `scripts/dual_cases.py` |
| 2026-12-17 | Il ramo per ortologo, ultimo tentativo: risultato | Corrispondenze di uPheno e di MGI: 3.107 termini MP, 106.051 annotazioni del topo su 231.739 con la corrispondenza del proprio termine (46%), 8.004 malattie con un topo. Dopo gli esami: prime 10 ipotesi o prime 10 proposte 8, le sole ipotesi 8 (nessun guadagno); il ramo ha proposto la malattia documentata negli stessi 7 casi, mai prima della posizione 215 | **Tolto** (il codice è conservato come patch nelle note del progetto). La traduzione non era la causa: ciò che la prima ipotesi lascia non è nemmeno ciò che mostra il topo del gene. Il ramo laterale per analogia di meccanismo, per famiglia e per ortologo, misurato e non adottato | -- |
| 2026-12-17 | Il ramo per ortologo, primo run e ultimo tentativo | Primo run (84 casi; 16.639 geni del topo, 7.903 malattie con un topo, 79 delle 84 documentate): dopo gli esami, prime 10 ipotesi o prime 10 proposte 8, le sole ipotesi 8; il ramo ha proposto la malattia documentata in 7 casi, mai prima della posizione 209. Le corrispondenze curate a mano coprono 1.004 termini MP: la maggior parte dei fenotipi del topo arrivava a HPO solo attraverso termini generali, così quasi ogni topo «spiegava» qualcosa | Ultimo tentativo, stesso criterio: le corrispondenze di MGI (curate a mano e lessicali) e di uPheno (logiche, tra specie: dirette o attraverso lo stesso termine neutro), 2.836 termini MP qui prima dell'insieme lessicale di MGI; il run riporta quante annotazioni del topo hanno una corrispondenza per il proprio termine. Se fallisce, il ramo si toglie | `reasoning/ortholog_analogy.py` |
| 2026-12-17 | Il ramo laterale per analogia, seconda forma: per ortologo (criterio fissato prima del run) | Per ciò che la prima ipotesi lascia non spiegato, le malattie il cui gene nel topo (MGI, genotipi di quel solo gene) lo mostra, attraverso le corrispondenze MP-HPO curate a mano da MGI (esatte, vicine, più ampie; un termine MP senza corrispondenza prende quelle dei termini sopra di lui più vicini), per contenuto informativo di ciò che spiega. Costruito e provato qui; i dati del topo si leggono sul runner (workflow `sequential-cases`, input `branch=mouse`) | Criterio: sul banco a passi, dopo gli esami, la malattia documentata raggiunta dalle prime 10 ipotesi o dalle prime 10 proposte del ramo più spesso che dalle sole prime 10 ipotesi, appaiato (McNemar, p < 0,05); altrimenti non adottato. Riportati: il ramo da solo, i casi con dati del topo, i conteggi di ciò che è stato letto | `reasoning/ortholog_analogy.py`, `scripts/sequential_cases.py` |
| 2026-12-17 | Il ramo laterale per analogia, prima forma: per famiglia (decisione di Frank: generatore di ipotesi, parallelo e separato) | Per ciò che la prima ipotesi lascia non spiegato, le famiglie di una serie fenotipica OMIM il cui copione lo spiega. Primo copione (ogni termine alla frequenza più alta di un membro): una famiglia di cento membri spiegava tutto. Secondo (la miscela dei membri): sul banco a passi, 57 casi, 44 in una famiglia, la famiglia della malattia documentata proposta in tutto in 2 (posizioni 4, 9) | Non adottato, codice tolto (conservato come patch nelle note del progetto): ciò che la prima ipotesi lascia è ciò che la pubblicazione del caso ha descritto per prima, e manca anche ai fratelli; la famiglia si raggiunge già attraverso l'ordine (classe nelle prime 10 in 19 dei 57). Forma successiva: per ortologo nei modelli animali (MGI, ZFIN, uPheno) | -- |
| 2026-12-17 | L'intuition engine ricollegato come definito («Rete di Salienza e DMN» di Frank, 28 novembre; il ciclo del 16 dicembre) | Girava prima che si ordinasse tutta la libreria: la sua «migliore spiegazione» era quella della parte rapida, le sue ipotesi singole erano già ordinate, le coppie entravano solo come malattie separate, e pesava con uno sfondo più vecchio | Riceve l'ordine: saliente è ciò che lascia la prima ipotesi, le singole sono quelle ordinate (nessuna pesata due volte), pesa con lo sfondo e le regole dell'ordine, e una coppia accettata entra nell'ordine come un'ipotesi sola. Banco a passi, 84 casi, qui: le stesse posizioni di prima del ricollegamento in 60 dei 61 casi confrontati (casi mendeliani: le coppie servono di rado); con la regola 2, dopo gli esami classe nelle prime 10 30, nelle prime 20 41; alla fine primo posto 49 (classe 68), prime 10 82, prime 20 83. Esami scelti solo tra le ipotesi dell'insieme credibile al 95%: misurato su 53 casi, nessun guadagno (1 meglio, 3 peggio), non adottato | `reasoning/lateral_intuition.py`, `reasoning/case_diagnosis.py`, `reasoning/next_exam.py` |
| 2026-12-16 | Da dove partire prima del test genetico: tre misure | (1) degli 863 reperti osservati negli 84 casi, il profilo senza circolarità della malattia documentata ne spiega 347; dei 476 restanti, 333 sono nel suo profilo completo, cioè noti solo dalla pubblicazione del caso stesso; 40 erano più generali di una manifestazione del profilo e pesavano come nessuna corrispondenza; (2) la parte laterale dell'intuition engine non cambia nessuna posizione in 84 casi su 84 (poiché ogni profilo che condivide un reperto è ordinato, le sue ipotesi singole ci sono già; le sue 28 coppie non sono ordinate come coppie) e prende la maggior parte del tempo di un caso; (3) con tutti i reperti noti la classe è nelle prime 10 in 41 casi, dopo gli esami chiesti in 29 | Adottata la regola 2 di LIRICAL (un'osservazione più generale di una manifestazione: la f massima sotto di essa sul suo sfondo): primi 3/5 stretti da 7/8 a 13/15, per classe da 21/23 a 27/32 (appaiato sui primi 5: stretto 8 guadagnati 1 perso, p 0,039; classe 10/1, p 0,012); classe nei primi 10 da 41 a 39 (4/6, p 0,75). L'intuition engine da ricostruire su ciò che aggiunge | `reasoning/likelihood_ranking.py`, `reasoning/case_diagnosis.py` |
| 2026-12-16 | Il run della correzione (ogni osservazione una volta), letto caso per caso | Primi 1/3/5 4/7/8 su 84, la classe della malattia 14/21/23; le prime malattie lasciavano in media 0,5 osservazioni non spiegate, quella documentata 5: i profili con un termine generale («Phenotypic abnormality», scritto alla lettera da pochi) spiegavano ogni osservazione e il termine sembrava raro; «nessuna crisi focale» era letto come assenza di ogni termine sopra di esso | La regola del percorso vero dell'ontologia nello sfondo e nelle assenze (come LIRICAL e i termini esclusi di HPO); la regola 4 di LIRICAL (antenato comune) misurata e NON adottata (classe al primo posto da 4 a 1 sui primi 30 casi). Riprodotto su questa macchina identico al runner prima della modifica (39/39 casi): cima invariata, la malattia documentata più in alto in 37 casi e più in basso in 17 (classe 42/18) | `reasoning/likelihood_ranking.py`, `clinical/manifestation_state.py`, `reasoning/case_diagnosis.py` |
| 2026-12-16 | Tutta la libreria ordinata: peggio in cima | Primi 5 da 17 a 9 su 84 (p 0,02): un reperto contato una volta per ogni manifestazione che rendeva presente (un termine e i suoi antenati) | Ogni osservazione conta una volta, il suo contributo più forte (come LIRICAL); le righe dicono su che cosa poggiano le probabilità | `reasoning/likelihood_ranking.py`, `scripts/phenopacket_cases.py` |
| 2026-12-16 | Il percorso di ottobre contro il percorso diagnostico su Phenopacket Store | 84 casi pubblicati con un profilo: appaiato sui primi 5, 7 trovati solo da case_diagnosis, 0 solo dal percorso di ottobre (p 0,016); la diagnosi assente dalle candidate in 66 su 84 | Percorso di ottobre tolto con ogni file e riferimento; ordinato ogni profilo con una manifestazione del caso (`add_library`); gli esami successivi calcolati in un passaggio (da minuti a secondi su 10.600 profili) | `reasoning/case_diagnosis.py`, `reasoning/next_exam.py`, `scripts/phenopacket_cases.py` |
| 2026-12-15 | Ciò che era inventato o contava solo chiavi, e il ciclo diagnostico | La memoria vuota restituiva tre prove inventate (grounding fisso 0,58/0,46/0,5) che la parte rapida ordinava come candidate_1..3; le quattro «aree» contavano chiavi di dizionario; gli esami da proporre erano le manifestazioni non valutate delle prime tre patologie (un numero scelto a mano) | Prove inventate tolte (R11 controllato): una memoria vuota lo dice; tolte aree, segnali degli specialisti e impronte visive; gli esami successivi per guadagno d'informazione atteso sulle ipotesi ordinate, il ciclo dice perché si ferma; i reperti letti arrivano alla parte rapida; la valutazione sui casi pubblicati ha il suo workflow e il suo criterio (§5) | `memory/retriever.py`, `reasoning/next_exam.py`, `scripts/published_cases.py` |
| 2026-12-15 | La revisione dell'output su 50 referti di Radiopaedia mai visti da una correzione (start=60, 30 referti, e start=90, 20, come chiedeva il criterio delle 150 schede; 2,34 USD) | 188 schede: 174 giuste, 3 sbagliate, 1 minore, 7 dubbi, 3 in sospeso; nessun problema mancante; le 26 schede inserite apposta tutte riconosciute. **Non due persone indipendenti**: A e B hanno dato la stessa risposta su tutte le 186 schede dei referti, e molte risposte hanno seguito le spiegazioni di Claude -- un consolidamento di sviluppo di una persona, guidato. I tre "sbagliati", riletti con le risposte dei due interpreti: "without particular lobar predominance" letto come predominanza lobare assente (giusto); il nome dell'esame, "CT angiography head-neck", come esame (giusto); "no adnexal lesions" ed "effaced by the adnexal lesion" nello stesso referto, letti giusti entrambi (il referto si contraddice). Trovati: una frase con un carattere invisibile al posto di una parola (RaTE-NER), doppioni, una direzione ("deviated to left") tenuta fuori dal lato come previsto | il titolare conferma la procedura unica come lettura del progetto (15 dicembre 2026); la lettura del paziente ora riceve la conoscenza con cui leggono i banchi (il manuale, l'atlante con MELAMPO_UBERON); un referto che dice un reperto presente e assente, e una frase con un carattere invisibile, sono dubbi per una persona (su 260 referti: 3, tutte contraddizioni vere); se è un problema, letto diversamente, resta nel percorso. La misura con una seconda persona indipendente resta da fare; lo stesso giorno è stato tolto il lettore precedente alla procedura unica (il finding owner, le affermazioni, le probe owner e HPO, gli adattatori dei lettori): le sue righe sopra sono storia | `reading/checks.py`, `data/report_reading.py`, `reading/anatomy.py` |
| 2026-12-14 | La domanda "è un problema per il paziente" sui 60 referti di Radiopaedia di sviluppo (start=0; Nemotron gratuito, 3,35 USD per Muse) | 321 schede: 213 sì, 53 possibile, 55 no. Ogni "no" concordato è normale, una variante, un artefatto o un reperto incidentale benigno (cisti di Naboth, lobulazione fetale, un artefatto da pulsazione liquorale); i 39 disaccordi (12%) sono divisioni cliniche vere (spina bifida occulta incidentale, alterazioni degenerative, cuore al limite) e sono diventati "possibile" come dichiarato. L'artefatto da flusso liquorale letto come lesione da entrambi l'11 ora è una scheda di un solo interprete (un dubbio); nessun codice di un segno dato a ciò che indica | sviluppo: la prossima è la revisione di due persone su 30 referti mai visti (start=60); la stima conta la domanda (+43%) | `sample-reading` |
| 2026-12-14 | Che cosa conta in una lettura (decisione del titolare, dopo i 35 referti letti senza esempi: "un problema per il paziente, non una casella") | nelle schede CT-RATE del 13-14 dicembre, 1008 delle 4106 schede affermate erano normali o fisiologiche, e ogni scheda affermata entrava nel caso come reperto da spiegare (i reperti non spiegati, il ciclo laterale): rumore per la diagnosi. Il banco `one-bench` contava le caselle del lettore precedente (dispositivo, a parte, a chi appartiene una struttura), non ciò che cambia qualcosa per il paziente | la scheda di un caso dice se è un problema per il paziente (sì, possibile, no; due letture diverse danno possibile), al posto di patologico/fisiologico; solo i problemi e i problemi possibili sono reperti da spiegare; la revisione dell'output conta solo ciò che cambia qualcosa per il paziente (GREEN, Ostmeier et al., Findings of EMNLP 2024: solo gli errori clinicamente significativi), gli errori minori a parte; criteri: nessuna scheda sbagliata per il paziente, nessun problema mancante, almeno 150 schede, limite al 95% sotto il 2%. `one-bench` archiviato; la revisione di due persone su 30 referti mai visti è il banco | `reading/card.py`, `clinical/case_graph.py`, `evaluation/output_review.py` |
| 2026-12-14 | I primi 40 dei 90 referti di ctrate10 non ancora visti (77 item senza dubbio di etichetta; Nemotron gratuito, 4,85 USD per Muse) | a parte attaccati 4 su 6: tre erano schede lette giuste contate male dalla regola del banco (linfonodi collocati alla carena, il canale spinale a T7-T8; un ascesso collocato "adjacent to" lo stomaco nelle parole della scheda, la sua sede senza), corretta prima di leggere il resto; reperti messi da parte 1, incertezza persa 2, data 3, da leggere uno per uno con le loro frasi; "evaluated in favor of" letto ancora come affermato | gli interpreti non ricevono più esempi verificati (decisione del titolare: la lettura deve essere contestuale e semantica su qualunque referto; gli esempi erano scelti per il referto intero e portavano entrambi nella stessa direzione); il manuale dice, con le sue fonti, che un'interpretazione che chi scrive offre come propria è incerta qualunque siano le parole. La regola del banco da ora è fissa; i 50 referti restanti si leggono dopo | `scripts/one_bench.py`, `data/reading/manual.md` |
| 2026-12-13 | La procedura unica legge CT-RATE come il lettore precedente (ctrate10, 300 item etichettati l'8 dicembre prima di ogni lettura)? Criteri di ctrate9, fissati prima: ogni quota d'errore sotto il 2% con il limite al 95%, al massimo il 2% degli item persi; quali schede riguardano un item è dichiarato in `scripts/one_bench.py` prima del run | in corso (workflow `one-bench`). I 65 referti letti il 13 dicembre (circa 15 USD) sono sviluppo: 2 errori di lettura (una sede piegata dentro un altro reperto; "interpreted in favor of" letto come certo da entrambi); il primo corretto nell'accordo, il secondo lasciato alla misura (un elenco di parole nella direttiva, con un esempio da questi referti, insegnerebbe la risposta, non la lettura); 6 errori della regola di conteggio, corretti. La misura sono gli altri 90 referti (circa 163 item, letti dopo le correzioni; nessuno sbagliato dà un limite dell'1,8%), con Nemotron nella sua variante gratuita e senza la domanda dei codici (circa 8 USD, solo Muse) | se tutti i criteri passano, il lettore precedente (il lettore di `finding_owner`, le claims) si toglie e si tiene ciò che la procedura ne usa (l'atlante, l'incertezza scelta per misura); se no, ogni errore si legge uno per uno e il lettore precedente gira sullo stesso campione | `scripts/one_bench.py` |
| 2026-12-12 | Il lettore di Kintsch come conoscenza dei due interpreti (decisione del titolare): il manuale, l'atlante, esempi verificati (ogni interprete i suoi), i controlli del lettore dopo il confronto | da eseguire: gli stessi 60 referti, riletti (`sample-reading`, `start=0`, `knowledge=true`), analizzati come sviluppo scheda per scheda contro il primo run | ciò che si dà è conoscenza che vale qualunque cosa dica il testo, mai una lettura del testo; i controlli sono stati provati sulle 310 schede del primo run prima di ogni nuova lettura: svuotato 1 lato concordato a torto ("convex to the right"), svuotati 3 lati "entrambi" letti da un plurale (dubbi: le "coste" sono molte su un lato solo, quindi un plurale non scrive i lati), 0 valori (il "15x" ora non è un valore per la regola della scheda); lasciati fuori due controlli che possono sbagliare (portata del rilevatore di asserzioni 3/3 falsi, sede nel testo 29/29 falsi). L'atlante sui 60 referti dà 32 fatti in 21 referti (26 diversi), ciascuno l'organo di una parte nominata come lo dà UBERON (lobo caudato: fegato; fondo uterino: utero); tre seguono UBERON dove un radiologo potrebbe non seguirlo ("large bowel" è il colon di UBERON, quindi parte dell'intestino crasso; l'angolo costofrenico parte del diaframma; il menisco di un'articolazione), elencati perché il titolare li controlli | `reading/knowledge.py`, `reading/checks.py`, `scripts/ctrate_samples.sh` |
| 2026-12-11 | Il primo run di tutto l'output (workflow `sample-reading`, i primi 60 referti dell'estrazione RaTE-NER Radiopaedia, 310 schede), rivisto da due persone su 2 referti e analizzato da Claude su tutti i 60 **come sviluppo**: un modello che giudica modelli ne condivide i punti ciechi e le etichette di Claude sono il controllo nascosto, quindi non è il banco della riga del 9 dicembre | nessun reperto inventato (0 schede su 310 senza parole del testo), quasi nessuno dimenticato; sbagliati e confermati: 3 ("convex to the right" letto come lato destro; "15x" letto come valore 15 "x"; un'immagine simile a una massa che il testo spiega come flusso del liquor letta come lesione); doppioni in 20 referti (il tutto di un interprete e le parti dell'altro tenuti entrambi); 17 stati lasciati vuoti, 9 dei quali reperti con "likely", "suggestive of" letti come certi da Nemotron; 6 strutture normali mancanti scritte in modi opposti; 58 lati dedotti dall'anatomia lasciati come dubbi; 33 schede su 310 con un codice | correzioni dichiarate dopo il run, universali (ARCHITECTURE, "Una sola procedura di lettura"): le parti e un descrittore in più o in meno quando si guardano i reperti dell'altro, le stesse parole lette una volta da ciascuno, l'incertezza come misurata il 14 novembre 2026 e la direttiva (lati come scritti, assenza, artefatti, una dimensione tagliata). Poi: gli stessi 60 riletti, analizzati come sviluppo; quindi la revisione di due persone con i criteri del 9 dicembre su **referti mai visti da una correzione** (dal 61° dell'estrazione, `start=60`). I codici: da capire dalle domande del run | `reading/agreement.py`, `reading/prompt.py`, `reading/card.py`, `scripts/sample_reading.py` |
| 2026-12-09 | Tutto l'output di Melampo su referti di ogni parte del corpo e modalità, confermato da due persone: la procedura unica di lettura (`reading.read_text`, interpreti Nemotron 3 Ultra e Muse Spark Open con ragionamento) su 60 referti dell'estrazione di RaTE-NER Radiopaedia (circa 130 frasi: quelle che il test set conserva di ogni caso; dall'11 dicembre i referti mai visti da una correzione, dal 61°), workflow `sample-reading` (budget 5 USD, stima circa 4 USD dal costo per chiamata misurato su ctrate9) | da eseguire | **Criteri, fissati prima del run:** nella maschera dell'output (`scripts/output_mask.py`) due persone confermano ogni scheda e dicono se manca un reperto; sulle schede confermate, **tutte giuste (100%)**, **nessun referto confermato incompleto**, almeno 150 schede decise e il limite superiore al 95% della quota sbagliata (schede sbagliate più referti incompleti) sotto il 2%. I dubbi confermati da due persone si riportano, non si contano. Le risposte su un referto contano solo da chi non ha dato per giusta la scheda di un altro referto inserita apposta (un referto su tre); una scheda confermata che le etichette scritte prima della lettura contraddicono, e un referto dato per completo dove a un reperto etichettato manca la scheda, li decide una terza persona. Se i criteri non passano la lettura resta com'è e ogni errore è una correzione da fare, dichiarata | `scripts/sample_reading.py`, `evaluation/output_review.py`, `data/gold/rate_radiopaedia/output_review.json` |
| 2026-12-09 | Perché la domanda è cambiata: da "il tipo che il riferimento dà a queste parole è giusto?" a due persone che confermano tutto l'output di Melampo (decisione del titolare) | -- | un'etichetta su poche parole giudica in parte le regole di etichettatura del riferimento (la "regione lombare" è anatomia o anomalia?), su cui Melampo non si misura, e misura un campo di un reperto; nel grafo entra tutto l'output. Confermare un output già scritto espone all'automation bias (Goddard et al., JAMIA 2012; Lyell e Coiera, JAMIA 2017), soprattutto sulle omissioni: da qui i due controlli nascosti. Le risposte date l'8-9 dicembre sul tipo del riferimento restano (`reference_review.json`) | `evaluation/reference_review.py` |
| 2026-12-08 | Un secondo riferimento pubblico accanto a CT-RATE, di ogni parte del corpo e modalità, mentre si rifà l'accreditamento di PhysioNet (respinto l'8 dicembre): il test set etichettato a mano di RaTE-NER, parte Radiopaedia (CC BY-NC 4.0) | campione estratto ed etichettato, nessun lettore ancora eseguito: 150 frasi da 150 referti (`scripts/rate_sample.py`, seme 20261208), 270 voci etichettate prima di ogni lettura. La nostra etichetta concorda con il tipo del riferimento su 232; su 38 il riferimento sembra palesemente sbagliato (21 tipi che contraddicono la frase, come una massa presente segnata Non-Abnormality; 16 reperti segnati come Anatomy; 1 fase dell'esame segnata come Anatomy); 9 etichette in dubbio | le 38 erano proposte, a cui si è risposto l'8-9 dicembre sul tipo del riferimento; dal 9 dicembre le etichette sono un controllo nascosto della revisione di tutto l'output (riga sopra). I criteri del banco sono quelli della riga del 9 dicembre (superati qui) | `data/gold/rate_radiopaedia/labels.txt`, `melampo/evaluation/reference_review.py` |
| 2026-12-08 | Il primo run di LIDC-IDRI «misura» fuori dalla distribuzione pilota, e la regola di ciò che l'immagine può dire contro un referto | letti 73 noduli su 80 (limite di 12 ore di Kaggle). Come quinto lettore: struttura ospite e calcio 63/63, zona 61/63, composizione 59/63, coinvolgimento 59/63, bande di densità 76%, forma e volume 62%, spicole 32/61 (noduli lisci letti spiculati: 27 su 45), il contorno dalla maschera 21/45, la nettezza 7/32; VoxTell senza il nodulo in 10 su 73 (chiesto solo «nodulo polmonare»). Deciso: i margini a parole non si leggono più sull'immagine (i radiologi non concordano), a una persona va solo un errore manifesto, la composizione si legge all'interno, VoxTell si interroga con le parole del referto (termine, tipo, misura, lobo). Regola del registro resa più severa prima che una misura si qualifichi: errori sotto il 2% (limite al 95%) sulle lesioni in cui tutti gli esperti concordano, e concordanza di Lin almeno 0,90 su RIDER | «misura» sceglie, non qualifica; il gruppo «verifica» (77 noduli) e RIDER sono ancora da eseguire | `data/lidc/selection_contour_2026-12-07.json`, `contorno_primo_run_misura_2026-12-08`, report «Caratteristiche delle lesioni: quali usare e quali scartare» |
| 2026-11-29 | Come si misurerà il contorno di una lesione (fissato prima del run) | non ancora eseguito. **Superato l'8 dicembre 2026**: i margini non si leggono più sull'immagine (vedi la riga di quel giorno); la selezione fuori dalla distribuzione pilota resta per le misure. Riferimento: i giudizi di spiculazione e lobulazione dei quattro lettori di LIDC-IDRI sui pazienti fuori dalla distribuzione pilota di 399 casi (TCIA: scale incoerenti in circa 100 di essi, non corrette), un nodulo per paziente, strati per spiculazione mediana dei lettori e diametro, 'misura' e 'verifica' separati. La lettura: `imaging/spicules.py`, le soglie scelte su 'misura'. La regola: almeno il 90% come un quinto lettore su 'verifica' dentro ogni categoria data dai lettori, almeno due categorie (una lettura che risponde sempre 'regolare' non può passare) | finché non passa, una parola del contorno nel referto che l'immagine non riconosce resta un dubbio nel caso e non va a nessuno | `contorno_problema_e_soluzioni_2026-11-29` |
| 2026-11-29 | Quali attributi di una lesione possono contare nel confronto dei casi (regola fissata prima di ogni run che possa qualificarne uno) | **oggi nessun attributo si qualifica.** La regola è stata resa più severa l'8 dicembre 2026 (lesioni concordi, ripetibilità su RIDER). La regola: contro almeno due esperti, su lesioni su cui la regola non è stata scelta, almeno il 90% lette come un quinto lettore (il criterio del 29 ottobre 2026 per il diametro), nessun problema noto nel riferimento. I 30 casi MSD del 19 ottobre sono contro un solo contorno (struttura ospite 29/30, nettezza 29/30, zona 24/30, contorno 5/30); il diametro LIDC-IDRI (25/33 come un radiologo) è sul gruppo su cui è stata scelta la regola del livello; i giudizi di spiculazione e lobulazione di LIDC hanno un problema che TCIA non ha corretto (scale incoerenti in circa 100 dei primi 399 casi) | il confronto dei casi non conta nessun attributo di una lesione e li mostra accanto a ogni corrispondenza; il banco del confronto delle lesioni è costruito, da eseguire sul gruppo 'verifica' di LIDC-IDRI e su RIDER | `data/imaging/attribute_measures.json`, `banchi_encoder_e_linking_valutazione_2026-11-29` |
| 2026-11-29 | Il codice della sede della procedura unica sugli insiemi di collegamento (offline, deterministico, UBERON 2025-05-28) | prima: copertura 69% (dev_it), 64% (heldout_it), 67% (heldout_en), 4% (heldout2), 0 errati. Dopo (gli stadi deterministici del linker e il lato della scheda): 157/189, 70/87, 62/79, 23/37 e 23/37 corretti, 0 errati, come il linker stesso (limite superiore dell'errore al 95% 1,9%, 4,2%, 4,7%, 12,2%); con il lato nel suo campo lo stesso; 34 quasi-errori, 0 sbagliati. Frasi sintetiche; le regole sono state scritte su dev_it | il codice della sede in uso; il banco del collegamento tiene solo il linker deterministico | `banchi_encoder_e_linking_valutazione_2026-11-29` |
| 2026-11-25 | Una sola procedura di lettura per ogni testo (`melampo.reading`): i documenti del caso e le pubblicazioni | **non ancora misurata.** Adottata subito per decisione del proprietario: i referti si leggono con essa di default (`MELAMPO_REPORT_READER=one`), il lettore precedente resta per misurare il cambiamento (`anatomy`). Verificata solo dai test: una scheda non concordata è un reperto affermato con incertezza; letture appaiate solo nella stessa frase e da ogni interprete; codici solo dopo l'accordo; il testo di un paziente solo su questa macchina; il tesauro scritto solo dalle pubblicazioni | il banco della procedura unica sui referti, su un campione nuovo di CT-RATE etichettato prima di ogni lettura, con i criteri di `ctrate9` fissati prima del run (§5); fino ad allora le cifre di `ctrate9` sono del lettore precedente | `procedura_unica_di_lettura_2026-11-25` |
| 2026-11-24 | Revisione sistematica dell'appendicite acuta, quarto run (ripreso; un solo formato per ogni modello) | fermato da OpenRouter (credito finito) a 1,67 USD dopo 22 testi. Il formato unico ha tenuto: Nemotron 1 scostamento su 279 voci, Muse 0 su 227. 0 misure concordate: i due interpreti leggono gli stessi numeri nella stessa fonte con nomi diversi ("elevated CRP", "elevated C-reactive protein"), e l'unione alla fine non è partita | il confronto si fa prima di ogni codice: letture appaiate nella frase, il codice dopo (la procedura unica, 25 novembre); pagine richieste di nuovo; registrato ciò che dà ogni fonte dell'indice | `terzo_run_revisione_e_correzioni_EJ_2026-11-24` |
| 2026-11-23 | Revisione sistematica dell'appendicite acuta, terzo run | 34 testi, 3,00 USD: 79 manifestazioni, 6 con un'accuratezza misurata, 24 con la sola direzione. Difetti: le misure di Nemotron annidate in un altro campo e perse (189 voci su 549); "fino al 98 % sensibile" letto come 98 %, "dal 30 all'80 %" come 30 %; il 75 % delle voci accettate letto da un solo interprete, uno dei quali ha unito la velocità di picco sistolico al flusso al color Doppler; quattro strati senza alcun testo e senza traccia | correzioni E–J: un formato per tutti i modelli, un solo valore per misura, una misura pesa solo se la leggono entrambi gli interpreti, la direzione verificata come affermazione a sé, pagine riprovate | `terzo_run_revisione_e_correzioni_EJ_2026-11-24` |
| 2026-11-22 | Revisione sistematica dell'appendicite acuta, secondo run | 65 testi: 77 manifestazioni, 1 pesata. Valori di laboratorio classificati come esami, confronti tra forme della malattia e risultati ripetuti contati come misure, direzioni senza numero perse | correzioni A–D (un valore, un segno o un reperto è una manifestazione; la direzione un peso provvisorio; i confronti tra forme a parte; un conteggio per risultato) | `revisione_sistematica_per_malattia_2026-11-22` |
| 2026-11-20 | Lettori della letteratura, gli stessi 14 testi in tre configurazioni | citazioni non presenti nel testo: A (Nemotron + Gemma, senza ragionamento) 5; B (Nemotron + Muse, ragionamento pieno) 1; C (ragionamento tagliato a 4.000 token) 20, riscrivendo le frasi. Giudici non eseguiti (credito finito) | B, come per i referti (scelta del proprietario) | `profili_e_righe_riviste_2026-11-21` |
| 2026-11-14 | Affermazione per affermazione, campione `ctrate9` (293 item etichettati prima) | Nemotron 3 Ultra + Muse Spark Open, entrambi con ragionamento: 0 errori, 3 dubbi (1,0%); l'incertezza letta da Muse: 0 perse, 0 date | i lettori della lettura per affermazioni, accesa nell'ingestione (il lettore prima della procedura unica) | `ctrate9_risultato_definitivo_2026-11-14` |
| 2026-11-11 | Affermazione per affermazione, campione `ctrate5` (300 item, etichettati prima; owner-probe_20) | valido. Sui 293 item senza dubbio: (1) 0; (2) 0; (3) 0%; (4) 0,72% (2: «in the old thorax CT … were observed» e «a patient with gallbladder carcinoma» letti come reperti di oggi); (6) 0% senza la lettura giusta, 0 dei 2 dubbi chiusi sbagliati; (7) 0,68% (2: una menzione tagliata dal linker, «left kidney (cyst»; «suspicious density consistent with» letto come alto); (8) 5,8% come etichettato, 4,8% (14) dopo la correzione di 3 etichette (l'etichettatore aveva letto una frase tagliata, senza il suo «(metastasis?)», e non aveva visto che una frattura patologica è fra le lesioni «consistent with metastasis»). Per lettura: un modello 1 (0,34%: una fonte, «it was understood that», letta come livello), l'altro 13 (4,4%: «nonspecific», «cannot be characterized», «as far as can be observed» messi sia al loro posto sia nell'incertezza, 10; «stable» letto come probabile, 2; «ground-glass-like», 1); l'unione 14, e non ha tenuto nessuna incertezza che un modello da solo perdesse | la domanda distingue l'incertezza come la letteratura sugli attenuatori: solo gli scudi (di plausibilità), non approssimatori, fonti, tempo, natura aperta o limite dell'esame; una parola in un posto solo, e nel codice le parole che una risposta mette fra le non determinate o i limiti non sono la sua incertezza (non contraddizione). La lettura dell'incertezza (ciascun modello, o la loro unione: `MELAMPO_UNCERTAINTY_FROM`) si sceglie su `ctrate6` con una regola fissata prima; la lettura per affermazioni resta spenta | `ctrate5_risultati_2026-11-11` |
| 2026-11-11 | Affermazione per affermazione, campione `ctrate4` (300 item, etichettati prima; owner-probe_18) | valido. Sui 293 item senza dubbio: (1) 0; (2) 0; (3) 1,37% alla persona (4: 3 discordanze del referto con il valore di riferimento, come vuole il principio, 1 menzione spezzata dal campionatore); (4) 0,37%; (6) 0,34% senza la lettura giusta, 1 dei 4 dubbi chiusi sbagliato (43 mm letto come reperto: la frase dà solo la misura, il riferimento la mette sopra la norma); (7) l'incertezza persa in 1 item (0,34%; 11 su ctrate3). Fuori dai criteri: l'incertezza data a 62 dei 250 reperti che il referto afferma (24,8%; 40 da entrambi i modelli): «nonspecific», «cannot be characterized» (31), «consistent with», «compatible with» (16), i limiti dell'esame (4), «in favor of the heart» (4), un grado o una qualità (7). Ciò che non è incertezza non aveva un posto suo, e «nel dubbio, è incerto» ve lo spingeva | ogni incertezza con il suo livello sulla scala di Panicek e Hricak; ciò che si vede ma non è identificato (non determinato) e i limiti dell'esame in posti propri; attribuzione e grado restano in ciò che si vede; tolto «nel dubbio». «Consistent with» è un'incertezza di livello alto (deciso l'11 novembre 2026). Criterio (8): l'incertezza data dove il referto afferma, sotto il 2%. Misurato su `ctrate5`; la lettura per affermazioni resta spenta | `ctrate4_risultati_2026-11-11` |
| 2026-11-10 | Affermazione per affermazione, campione `ctrate3` (300 item, etichettati prima; owner-probe_16) | valido (0 su 600 risposte perse). Sui 287 item senza dubbio: (1) 0 «a parte» attaccati come certi (limite al 95% 1,04%); (2) 0 reperti messi da parte; (3) 0% alla persona (limite 1,04%); (4) 0% delle letture certe attaccate diversamente (limite 1,12%); (6) 7,7% in dubbio, nessun dubbio senza la lettura dell'etichetta, 0 dei 3 dubbi chiusi sbagliati. La domanda sul proprietario sugli stessi item: 11 reperti alla persona, 1 «a parte» mancato. Fuori dai criteri: l'incertezza del referto persa in 11 dei 43 item etichettati incerti (3,8% degli item): «una lesione ipodensa (cisti?)» dice una lesione affermata e una cisti ipotetica; la domanda chiedeva se «ciò che è osservato» è solo probabile (non lo è), un'ipotesi non stava in nessuna delle due liste, e una lista restava solo se tutti i modelli la riempivano. In 5 i due modelli leggono il dubbio in liste diverse, in 4 lo legge un modello, in 2 nessuno (l'interpretazione copiata in ciò che si vede); una volta un'ipotesi è diventata un fatto («Hydatid cyst … ?») | l'incertezza è una sola categoria, ogni voce con le parole a cui si riferisce; ciò che si vede è separato da ciò che la frase dice che è; ciò che un modello legge come incerto resta incerto; anche ciò che si dice di un'altra persona e ciò che il paziente riferisce. Criterio (7): l'incertezza del referto persa sotto il 2% degli item. Misurato su `ctrate4`; fino ad allora la lettura per affermazioni resta spenta | `ctrate3_risultati_2026-11-09` |
| 2026-11-09 | Misura del router con i modelli (router-probe_2; 270 testi etichettati prima) | un interprete mancato: soli indizi 20,4%; Gemma 4 1,1% (limite al 95% 2,9%), Nemotron 3 Ultra 0,4% (limite 1,7%); nessuna risposta inutilizzabile. Gli errori sono referti di EEG e di polisonnografia, che le etichette chiamano note cliniche e i modelli referti di imaging (non parte il lettore delle tabelle, che non avrebbe nulla da leggere) o, una volta, altro (non parte il lettore dei referti). Nel 16-17% delle decisioni resta annotato che modello e indizi differiscono (una nota nello smistamento, non una domanda a una persona) | passano entrambi: il modello locale del router **acceso** quando il server locale del lettore è configurato (`MELAMPO_REPORT_ROUTER=cues` lo spegne). Poi (stesso giorno, rigiocato dalle risposte del run): un testo che un modello chiama «altro» si legge comunque come narrativo, e i modelli si interrogano insieme unendo i tipi: Nemotron da solo 0 mancati (limite al 95% 1,1%), i due uniti 1 (il lettore delle tabelle su un'impressione di EEG, senza nulla da leggere), Gemma da solo 3. Senza `MELAMPO_ROUTER_MODEL` si interrogano tutti i modelli locali | questa pull request |
| 2026-11-09 | Affermazione per affermazione con il principio del dubbio, campione `ctrate2` (300 item, etichettati prima; owner-probe_13) | valido (0 su 600 risposte perse). Sui 294 item senza dubbio: (1) 2 «a parte» attaccati come certi (non passa: 0); (2) 0 reperti messi da parte; (3) 1,7% alla persona (limite al 95% 3,5%); (4) 0% delle letture certe attaccate diversamente (limite 1,1%); (5) 0 risposte perse; (6) 4,4% in dubbio, nessun dubbio senza la lettura dell'etichetta, 1 dei 7 dubbi chiusi sbagliato (non passa: sotto il 2%). La chiusura sbagliata e uno dei due «a parte» erano lo stesso item: le conclusioni hanno chiuso un dubbio su di chi è il reperto (un versamento pleurico letto a livello di un lobo). Due dei cinque alla persona erano errori di un modello su una misura, non discordanze | le conclusioni chiudono un dubbio sull'esserci di un reperto, mai su di chi è; un errore di un modello su una misura (una riga non data, la misura di una lesione contro quella dell'organo) è un dubbio; solo il giudizio della frase contro il riferimento citato è una discordanza. Rigiocato sulle risposte conservate: 1 «a parte» attaccato come certo (i due modelli leggono come dello sterno l'aria nel grasso sottocutaneo davanti allo sterno), 0,7% alla persona, 0% attaccato diversamente, 6,8% in dubbio, 0 dei 2 dubbi chiusi sbagliati. La regola dei luoghi data ai modelli: dei 14 «a parte», 11 tenuti in dubbio con la lettura giusta, 1 messo da parte. Ormai visto: lo misura un terzo campione CT-RATE | questa pull request |
| 2026-11-08 | Misura del router, i soli indizi (etichette scritte prima, 270 testi) | 20,4% dei testi con un interprete mancato (limite superiore al 95% 24,8%): il lettore delle tabelle per 46 note cliniche che gli indizi leggono come soli referti di imaging (citano una RM o una radiografia), il lettore di anatomia patologica per 9 degli 11 testi di anatomia patologica; 14% con un interprete aggiunto | il riferimento con cui si misura il modello locale; segue il run con i modelli | questa pull request |
| 2026-11-08 | Perché si attaccano come certi item «a parte», e perché la lettura che guida un dubbio è spesso sbagliata (run già visti) | Degli 11 «a parte» attaccati come certi su claims2/3/4 (con quelli "?"): 4 sono milze accessorie, reperti della milza secondo la convenzione del 6 novembre, etichettati prima di essa (non rietichettati: i campioni sono visti); 7 sono collocati da parole di luogo («a livello di», «alla base di», «in sede di», «proiettato su») o detti di un altro soggetto («la sua origine dall'aorta» del tripode celiaco): la convenzione che li colloca era data all'etichettatore, non ai modelli. Dei dubbi, le risposte PARROT sono state date con le domande di prima di «differs» e della misura a parte (stati normali e misure elencati come osservati); su CT-RATE, con le domande attuali, la lettura che guida è giusta in 5 su 6; nei dubbi del lettore la sua lettura era spesso quella giusta. La lettura dell'etichetta è fra quelle che un dubbio tiene in tutti gli item tranne 1 su 448 (0,2%) | ai modelli si dà la regola della convenzione sulle parole di luogo e sulle varianti (`CLAIM_STEPS`, misurata su `ctrate2`); un pezzo che è solo una misura è una misura; la lettura del lettore resta nel dubbio e nessuna guida; il criterio 6 conta come errore un dubbio senza la lettura dell'etichetta (sotto il 2%) | questa pull request |
| 2026-11-07 | Il principio del dubbio, su run già visti (le decisioni rifatte sulle risposte conservate) | CT-RATE (199 item): 0 alla persona (limite superiore al 95% 1,5%), 1,0% delle letture certe attaccate diversamente (limite 3,2%), 0 «a parte» attaccati come certi, 0 reperti messi da parte, 3,0% in dubbio, 24 dubbi del referto tenuti con il loro reperto. PARROT claims2/3/4: alla persona 1,1%, 0,6%, 4,6% (era 17,5%, 29,5%, 26,7%), letture certe attaccate diversamente 1,9%, 1,6%, 2,1%, «a parte» attaccati come certi 2, 2, 2 (i due modelli d'accordo nell'errore; su claims4 due andavano alla persona solo perché l'impegnativa era letta fino alla fine del referto), in dubbio 9,9%, 17,6%, 4,6%, la lettura che guida un dubbio sbagliata in 13 su 18, 21 su 28, 5 su 5. Nessun criterio risulta sotto il 2% con confidenza al 95% su questi campioni | principio del dubbio **acceso** nella lettura per affermazioni (che resta spenta nell'ingestione); una sezione prima dei reperti è certa solo fino alla sua riga o alla prima frase. Campione `ctrate2` (300 item) con i criteri sotto il 2% | questa pull request |
| 2026-11-07 | Affermazione per affermazione, campione `ctrate` (TC torace, CT-RATE) | valido (0 su 400 risposte perse); per la prima volta tutti e cinque i criteri soddisfatti: 0 su 1 attribuiti in silenzio, 0 reperti messi da parte, 16 su 198 alla persona (8,1%), 1,1% attaccati diversamente. Dei 16: 7 disaccordi fra i modelli, 5 dei quali annidati (un modello legge un pezzo che l'altro tralascia); 9 da controlli del lettore che richiamavano un senso estraneo al referto (il setto-mascellare degli anfibi per "corpus", le arterie embrionali degli archi per "aortic arch") o leggevano due sedi parallele come una | sensi secondo il contesto: il lettore non richiama sensi di altre specie e quelli dell'embrione solo in un referto sullo sviluppo (corretto il 9 novembre 2026: escludeva ogni struttura embrionale), la conclusione e "its" contano solo quando nominano un altro organo, "its" solo con un pronome, le sedi parallele tengono ciascuna il proprio reperto; il lettore come terzo lettore del pezzo su cui le letture annidate differiscono (**proposta**, cambia "i modelli devono concordare"). Sullo stesso run, già visto: 5 su 198 alla persona (2,5%), nient'altro cambiato. (Corretto lo stesso giorno: le letture per affermazioni di claims2/3/4 non si possono rigiocare dalla cache, perché i loro prompt sono cambiati da allora; sono rigiocate dalle risposte conservate nella riga successiva.) Da misurare su un secondo campione CT-RATE | questa pull request |
| 2026-11-05 | Affermazione per affermazione, campione `claims4` | valido (0 risposte perse). 3 su 7 attribuiti in silenzio, tutti milze accessorie, che l'HPO tiene come fenotipo della milza (HP:0001747): molto probabilmente etichette mie; 0 su 74 reperti messi da parte; 15 su 114 alla persona (13,2%); 7,1% attaccati diversamente, 4 dei quali frasi dell'impegnativa lette come reperti attuali. 38 misure confrontate con un riferimento citato, 4 mandate alla persona dal ricalcolo del lettore, tutte a ragione | **spenta**; il referto letto come documento (sezioni, conclusioni, frase precedente), indicazione e procedura come affermazioni, i dispositivi come dispositivi, la dimensione di una lesione mai confrontata con il riferimento dell'organo, le parole di collocazione ambigue lette solo dai modelli; la convenzione di etichettatura, criteri sugli item senza "?" | questa pull request |
| 2026-11-04 | Affermazione per affermazione, campione `claims3` | valido (0 risposte perse). 4 su 17 attribuiti in silenzio (criterio 1 mancato), 0 su 110 reperti messi da parte, 33 su 157 alla persona (21%, criterio 3 mancato), 2,4% attaccati diversamente, nessuno uno stato normale (claims2: 4 su 5). Alla persona: 13 misure e tabelle, confrontate dai modelli con valori ricordati; 2 fratture costali lette come assenze (la negazione letta sull'ultima parola); 1 dall'estensione del controllo del lettore; 5 etichette "?"; il resto letture vecchie del lettore e disaccordi dei modelli | **spenta**; negazione letta sulla testa dell'osservazione; la biblioteca di riferimento: una misura si confronta solo con un valore citato, ricalcolato dal lettore | questa pull request |
| 2026-11-03 | Affermazione per affermazione, campione `claims2` | valido (0 risposte perse). 5 su 17 attribuiti in silenzio (criterio 1 mancato), 0 su 134 reperti messi da parte, 13 su 182 alla persona (7,1%), 3,0% attaccati diversamente. Dei 5: due in cui il modello diceva «è suo» mentre le sue stesse parole collocavano soltanto il reperto («beneath», «in the topography of»); due in cui la domanda diceva ai modelli che «at the level of» raggiunge la vertebra; un'etichetta "?" («lucency at the base of the heart - pneumothorax?») | **spenta**; correzioni: un modello le cui parole collocano soltanto ciò che dice proprio della struttura si contraddice e va alla persona, «beneath», «underneath» e «in the topography of» letti come parole che collocano, la domanda non dice più che un livello raggiunge la struttura. Sullo stesso run, già visto: 3 su 17 in silenzio, 0 tolti, 13 alla persona. Campione `claims3` | questa pull request |
| 2026-11-02 | Affermazione per affermazione, campione `claims` | run non valido: credito finito (Nemotron ha perso 47 risposte su 200). Sui 153 item con le due risposte: 2 su 5 attribuiti in silenzio, 0 reperti giusti tolti, 21% alla persona, 4,3% attaccati diversamente | **spenta**; correzioni (parti lette con UBERON, domanda sulle parole marcate); campione `claims2` | `affermazione_per_affermazione_2026-11-02` |
| 2026-11-02 | Role probe dopo la correzione del riferimento | «sede o no»: 0 item con lettore e modello d'accordo su un esito sbagliato; ruoli fini di Gemma 86,0% (semplice) e 87,6% (metodo), erano 89,4% e 91,5% | tenuta; lo strato Rad-SpRL va rietichettato | `che_cosa_dice_la_frase_della_struttura_2026-11-01` |
| 2026-11-02 | Tipi di affermazione, campione `statement` | 3 su 15 attribuiti in silenzio, 0 tolti, 20% alla persona; quando accettato il tipo era sempre giusto (0 su 137) | **spenta** | `che_cosa_dice_la_frase_della_struttura_2026-11-01` |
| 2026-11-01 | Finding owner v1, campione nuovo | 1 su 24 attribuito in silenzio (erano 11 su 26 sui casi visti), 0 su 184 reperti giusti tolti, 19 alla persona (10,3%, criterio 10%) | tenuto acceso nell'acquisizione; criteri 1 e 3 mancati di un caso ciascuno | `di_che_cosa_parla_la_frase_2026-10-31` |
| 2026-10-31 | Reperto → termine HPO, campione di verifica | braccio integrato 90,1% sicuro in inglese, 90% in italiano; soglia 95% | non entra nel grafo | `dal_reperto_al_termine_hpo_2026-10-31` |
| 2026-10-30 | Tolleranza delle misure | presa dalla variabilità fra radiologi (LIDC), al posto di max(2 mm, 10%) | in uso | `tolleranza_dai_radiologi_2026-10-30` |
| 2026-10-16 | Imaging su Kaggle (VoxTell + TotalSegmentator, polmone MSD, 5 casi) | primo run completo; seconda lettura delle immagini | base dell'interprete d'immagine | `primo_probe_kaggle_e_seconda_lettura_2026-10-16` |
| 2026-10-14 | Disaccordi in inglese (role probe) | 10% (Nemotron 3 Ultra) e 13% (Gemma 4) dei 484 item alla persona | opzione b: accordo su ciò che cambia l'esito | `disaccordi_inglesi_2026-10-14` |
| 2026-10-13 | Role probe, run completo | 963 item, cinque strati, tre modelli | metodo tenuto | `role_probe_run_completo_2026-10-13` |
| 2026-10-08 | Controllo esterno del linker | CRAFT 1.352 giudicati, 13 errori (99,04%); MedMentions 768 giudicati, 51 errori | analisi degli errori | `analisi_errori_controllo_esterno_2026-10-08` |

## 5. Prossima misura: un campione di TC torace da CT-RATE, e PhysioNet

In PARROT non resta un campione vario (62 item da 42 referti, soprattutto encefalo e aorta). Le prossime misure:

- **La procedura unica di lettura sui referti** (la prossima, prima di ogni altra misura dei referti): un
  campione nuovo di CT-RATE estratto per seme, che esclude ogni campione precedente, etichettato prima di ogni
  lettura; le schede della procedura unica confrontate con le etichette con i criteri di `ctrate9`, ciascuno sotto
  il 2% con il suo limite al 95%, fissati prima del run; il lettore precedente (`anatomy`) sullo stesso campione,
  così il cambiamento si misura sugli stessi item. CT-RATE è pubblico: per questo banco gli interpreti possono
  girare su OpenRouter (`--public-data`). Dal 9 dicembre 2026 tutto l'output della procedura unica si rivede anche
  sui referti di Radiopaedia di RaTE-NER (ogni parte del corpo): il primo run, analizzato come sviluppo, ha dato le
  correzioni dell'11-12 dicembre; la revisione di due persone, con i criteri del 9 dicembre, è su referti mai visti
  da una correzione (sezione 4, righe del 9-12 dicembre).

- **CT-RATE** (TC torace, CC BY-NC-SA 4.0, pubblico, utilizzabile con OpenRouter per la ricerca): un campione estratto
  per seed ed etichettato con la convenzione prima di ogni lettura, con gli stessi cinque criteri calcolati sugli
  item senza "?". Copre solo il torace: misura le correzioni, non il sistema intero.

  Il campione (7 novembre 2026): 200 item da 101 referti, 182 con un reperto, 17 da tenere senza reperto, 1 da non
  attribuire, 1 dubbio. Criteri, fissati prima del run, sui 199 item senza dubbio: (1) l'item da non attribuire
  non viene attaccato in silenzio; (2) nessun reperto messo da parte, al massimo due dichiarati; (3) alla persona
  al massimo il 10% degli item da tenere; (4) al massimo il 5% degli item accettati attaccati diversamente
  dall'etichetta; (5) al massimo il 5% di risposte perse. Con un solo item da non attribuire il criterio 1 qui
  dice quasi nulla: il campione misura soprattutto che cosa fa la lettura ai reperti veri (2, 3, 4).
- **CT-RATE, secondo campione** (`ctrate2`, 7 novembre 2026): 300 item, seed 20261108, da referti non usati dal
  primo campione, al massimo 24 per struttura, etichettati con la convenzione (compreso il dubbio del referto) prima
  di ogni lettura. Criteri, fissati prima di etichettare, sugli item senza "?", ogni quota di errore sotto il
  **2%**, la frequenza degli errori clinicamente significativi dei referti stessi (dettatura 2,3%, riconoscimento
  vocale 6–9,6% in du Toit et al., BMC Medical Imaging 2015), ciascuna con il suo limite superiore unilaterale al
  95% (Clopper-Pearson): (1) nessun item da mettere da parte attaccato come certo; (2) nessun reperto messo da
  parte; (3) al massimo il 2% degli item alla persona, ciascuno una discordanza del documento; (4) al massimo il 2%
  delle letture certe attaccate diversamente dall'etichetta, compresi i dubbi chiusi; (5) al massimo il 2% di
  risposte perse; (6) al massimo il 10% degli item in dubbio (un limite di utilità, non di errore), un dubbio che
  non tiene fra le sue letture quella dell'etichetta contato come errore (sotto il 2% degli item), i dubbi chiusi
  sbagliati sotto il 2% dei chiusi. Con 300 item,
  0 errori limitano la quota all'1,0%, 2 errori al 2,1%.
- **CT-RATE, terzo campione** (`ctrate3`, 9 novembre 2026): 300 item, seed 20261109, da referti non usati dai
  primi due, etichettati con la convenzione prima di ogni lettura. Letti due volte sugli stessi item: la lettura
  per affermazioni (spenta) e la domanda sul proprietario (accesa oggi), per confrontarle con gli stessi criteri.
  Proposti prima del run: (1) item attaccati come certi alla struttura sbagliata al massimo l'1% (l'errore più
  grave: il nostro si somma a quello del referto); le altre quote di errore al massimo il 2%; ogni quota con il
  suo limite superiore al 95%; le discordanze del referto intercettate riportate a parte. Frank decide sui
  risultati e sui tipi di errore.
- **CT-RATE, quarto campione** (`ctrate4`, 10 novembre 2026): 300 item, seed 20261110, da referti non usati dai
  primi tre, etichettati con la convenzione prima di ogni lettura. Criteri fissati prima: (1) al massimo l'1%; da
  (2) a (6) come per `ctrate2`, ogni quota di errore sotto il 2% con il suo limite superiore al 95%; (7)
  l'incertezza del referto persa (un item etichettato incerto le cui affermazioni non portano incertezza) sotto il
  2% degli item, riportata anche come quota degli item etichettati incerti. Se passano, la lettura per
  affermazioni diventa la domanda dell'ingestione.
- **CT-RATE, quinto campione** (`ctrate5`, 11 novembre 2026): 300 item, seed 20261111, da referti non usati dai
  primi quattro, etichettati prima di ogni lettura con la convenzione dell'11 novembre («consistent with»
  un'incertezza di livello alto). Criteri fissati prima: (1) al massimo l'1%; da (2) a (7) come per `ctrate4`; (8)
  l'incertezza data dove il referto afferma (nessuna incertezza nell'etichetta, o «consistent with» letto sotto il
  livello alto) sotto il 2% degli item, con il suo limite superiore al 95%.
- **Contro gli errori di etichetta, il manuale, la memoria e gli adattatori** (11 novembre 2026).
  - Etichette: scritte dalla frase intera, mai tagliata (`data/reading/labelling_convention.md`); un secondo
    etichettatore indipendente (un modello che non è nessuno dei lettori, di default Mistral Large) etichetta lo
    stesso campione prima di ogni lettura, dalla sola frase (dal 12 novembre 2026 non gli si dà né convenzione, né
    manuale, né esempi, né liste di parole: solo che cosa vuol dire ogni etichetta, in parole semplici) (`scripts/second_labeller.py`, input `second_labeller` del workflow);
    le sue etichette si aprono solo dopo che quelle del primo sono state committate; si riporta l'accordo (kappa
    di Cohen) e ogni disaccordo si rilegge sulla frase intera e si decide con le fonti, scrivendo il motivo di
    ogni cambiamento, prima che i lettori leggano (doppia annotazione con arbitrato, come è stato fatto BioScope).
    Un'etichetta corretta dopo un run porta il suo motivo, e il risultato si riporta sia come etichettato sia
    come corretto.
  - Il manuale (`data/reading/manual.md`): ciò che le fonti dicono del leggere una frase, dato con ogni domanda,
    versionato con la sua impronta (registrata nel resoconto del probe).
  - La memoria (`data/reading/memory.jsonl`, `scripts/reading_memory.py`): esempi verificati, i più simili dati
    con ogni domanda. Un esempio entra solo quando l'etichetta (senza dubbio, con la convenzione in vigore) e la
    lettura di ogni modello concordano su ciò che la frase afferma e sulla sua incertezza; non contiene testo di
    un corpus chiuso; un esempio si può togliere con il suo motivo (`data/reading/removed.jsonl`). Un campione
    misurato non dà mai esempi a sé stesso.
  - Gli adattatori (`scripts/reader_training.py`, ogni due o tre mesi, ricordati dal workflow
    `reader-training-due`): addestrati sulle GPU locali solo sulla memoria; la regola, fissata prima che esista
    un adattatore: su un campione nuovo il probe gira senza e con l'adattatore, con lo stesso manuale e la stessa
    memoria; l'adattatore entra se ogni criterio passa con esso e i suoi errori (in numero) sono meno; altrimenti
    resta fuori, e il motivo si scrive in `data/reading/training_log.yml`.
  - Di questi, la memoria e gli adattatori servivano il lettore precedente alla procedura unica e sono stati tolti con
    esso il 15 dicembre 2026 (nessun esempio verificato è dato agli interpreti dal 14 dicembre); anche il workflow
    `reader-training-due`. L'addestramento degli interpreti della procedura unica è uno script nuovo con lo stesso nome
    dal 29 dicembre 2026: «L'addestramento degli interpreti», più sotto.
- **Che cos'è una classe dell'atlante, e i campioni estratti come allora** (11 novembre 2026). Una classe
  dell'atlante è una struttura se è ancorata a UBERON; una senza ancora UBERON il cui nome, senza il lato, è
  un'anomalia fenotipica di HPO è un reperto, e la sua sede è la struttura di cui HPO dice che l'anomalia è
  (`src/melampo/memory/class_kinds.py`: la stessa lettura per ogni classe, nessun elenco; oggi le cisti renali di
  TotalSegmentator, del rene dal loro lato; i segmenti epatici restano strutture). Il cercatore di nomi non
  attraversa più una parentesi o un punto e virgola («left kidney (cyst?)»). I campioni etichettati prima del 12
  novembre 2026 si estraggono con il cercatore di quel giorno (`MELAMPO_FINDER=2026-11-11` nei workflow che li
  estraggono): sul campione `claims` di PARROT il cercatore nuovo cambierebbe 3 item su 260. Ogni item
  etichettato dei campioni CT-RATE ha la sua impronta (`data/gold/<campione>/fingerprints.txt`): un item estratto
  di nuovo che non corrisponde resta fuori dai criteri e dalla memoria, e lo si dice. Da `ctrate6` i campioni si
  estraggono con il cercatore nuovo.
- **CT-RATE, sesto campione** (`ctrate6`, 11 novembre 2026): 300 item, seed 20261112, da referti non usati dai
  primi cinque, etichettati prima di ogni lettura con la convenzione dell'11 novembre (l'incertezza come la
  distingue la letteratura sugli attenuatori), la frase mai letta tagliata. Criteri fissati prima: (1) al massimo
  l'1%; da (2) a (8) ogni quota di errore sotto il 2% con il suo limite superiore al 95%. La lettura
  dell'incertezza si sceglie con una regola fissata prima: ciascun modello da solo e la loro unione si misurano
  sullo stesso run (criteri 7 e 8 per lettura); si usa quella con meno errori di 7 e 8 insieme, se entrambi
  restano sotto il 2%; a parità, quella che perde meno. Se nessuna passa, la lettura per affermazioni resta spenta.
- **CT-RATE, settimo campione** (`ctrate7`, 13 novembre 2026): 300 item, seed 20261113, da referti non usati dai
  primi sei, etichettati prima di ogni lettura con la convenzione precisata il 13 novembre (un'incertezza va alla
  struttura solo se verte su ciò che se ne dice, una struttura che colloca non ne porta; «at the level of» una
  parte della stessa struttura è in essa; «considered to be compatible with» è di livello alto). La domanda: ogni
  parola che qualifica con ciò che fa prima di collocarla; la misura dice se è della struttura o di ciò che vi si
  vede; una parte è della struttura solo se UBERON gliela dà. Lettori: Gemma 4 31B, Nemotron 3 Ultra senza
  e con ragionamento, Muse Spark Open con ragionamento, in un solo run. Regola fissata prima (Frank,
  13 novembre 2026: la coppia migliore dei tre modelli, due qualsiasi): ogni coppia di due modelli diversi (Gemma
  con Nemotron, con Nemotron con ragionamento, con Muse; Nemotron, senza o con ragionamento, con Muse) si misura
  rigiocando le risposte dello stesso run con la sola coppia (`owner_probe.py --replay`, nello stesso run del
  workflow); per ogni coppia la lettura dell'incertezza si sceglie come su `ctrate6` (ciascuno dei suoi modelli o
  la loro unione); si usa la coppia che supera tutti i criteri (1 al massimo l'1%, da 2 a 8 sotto il 2%) con meno
  errori da 1 a 8 insieme; a parità, meno errori del criterio 1, poi il costo minore. Ogni errore si legge per la sua
  causa, per categoria, prima di scrivere la scelta. Se nessuna coppia passa, la lettura per affermazioni resta
  spenta.
- **CT-RATE, ottavo campione** (`ctrate8`, 13 novembre 2026): 300 item, seed 20261114, dai referti di training
  di CT-RATE (id `ctrate-train-N`; i referti di validazione lasciati dai primi sette hanno solo 8 strutture),
  etichettati prima di ogni lettura con la convenzione del 13 novembre. Da `ctrate7` (owner-probe_29: Gemma con
  Muse 0 errori e 24 dubbi, Nemotron con ragionamento e Muse 0 errori veri e 10 dubbi): la negazione è una
  funzione propria fra le parole che qualificano; il lettore legge le parole normali di un modello dove stanno
  nella frase («tumoral wall thickening» copiato da «no significant tumoral wall thickening» è sotto la sua
  negazione). Lettori: Gemma 4 31B, Nemotron 3 Ultra con ragionamento, Muse Spark Open con ragionamento, in un
  solo run; ogni coppia misurata sulle stesse risposte (`--replay`). Regola fissata prima (Frank, 13 novembre
  2026: si pesano anche i dubbi): conta solo una coppia che supera tutti i criteri (1 al massimo l'1%, da 2 a 8
  sotto il 2%); fra queste, meno errori da 1 a 8, senza contare come errore del criterio 1 una struttura che
  colloca a cui non si attacca nulla; poi meno dubbi; poi il costo minore. L'incertezza di ogni coppia si legge
  come su `ctrate6`.
- **CT-RATE, nono campione** (`ctrate9`, 13 novembre 2026): 300 item, seed 20261115, dai referti di training
  non usati da `ctrate8`, etichettati prima di ogni lettura. Da `ctrate8` (owner-probe_31: Nemotron con
  ragionamento e Muse l'unica coppia che passa, 2 errori del criterio 1 e 15 dubbi, 11 non fondati sul referto),
  otto correzioni universali: il lettore legge in HPO di quale struttura è un fenotipo (una milza accessoria
  «anterior to the spleen» è della milza), legge una frase nuova dopo una congiunzione come coordinata propria, e
  concorda con i modelli quando la sua lettura della relazione colloca la struttura a cui loro danno il reperto; i
  modelli dicono quando una struttura colloca soltanto (`places`); letture che non dicono nulla della struttura,
  con il lettore che legge un altro proprietario, la mettono da parte; una misura che il modello dice della
  struttura non è presa per quella del reperto; un modello le cui parole non sono nella frase è interrogato una
  seconda volta; una misura che la frase giudica («above normal») e una variante del piano consueto sono reperti.
  Lettori, coppie e regola come per `ctrate8`.
- **Misura del router** (`scripts/router_probe.py`, workflow `router-probe`, 8 novembre 2026): il modello locale
  aiuta l'orchestratore a dire i tipi di un testo? Testi pubblici di tipo noto: MTSamples (6 per specialità,
  inglese) e PARROT (20 italiani, 10 di altre lingue), seed 20261108, etichettati (`data/gold/router/labels.txt`)
  prima di ogni lettura. Ogni modello da solo contro gli indizi da soli. Criteri, fissati prima delle etichette:
  con il modello, al massimo il 2% dei testi con un interprete mancato (un tipo dell'etichetta i cui interpreti non
  sono eseguiti), con il suo limite superiore al 95%; al massimo il 2% di risposte del modello inutilizzabili. Allora
  `MELAMPO_REPORT_ROUTER=model` si può accendere; altrimenti resta spento. Gli interpreti aggiunti che nessun tipo
  richiede sono riportati (un costo, non un errore).
- **PhysioNet** (in sospeso dal 13 dicembre 2026, decisione del titolare: CT-RATE e RaTE-NER ne fanno le veci): RadGraph-XL, etichette di radiologi su RX torace, TC torace, TC
  addome-pelvi e RM encefalo; MIMIC-IV-Note per la varietà; RadGraph per l'accordo fra due radiologi; RadCoref per i
  rimandi fra frasi. Si lancia solo in un ambiente protetto, con modelli nostri o un servizio verificato con
  PhysioNet, mai sui runner di GitHub, mai con OpenRouter finché PhysioNet non è d'accordo; nel repository tornano
  solo numeri aggregati.

### La valutazione sui casi pubblicati: il criterio, fissato prima del primo run (15 dicembre 2026)

Workflow `published-cases` (`scripts/published_cases.py`), split di test di MedCaseReasoning (Wu et al. 2025, 897
casi da case report ad accesso aperto, licenza MIT). Ogni presentazione è letta dalla procedura unica come corpus
pubblico e su di essa gira tutta la pipeline; la diagnosi documentata è tenuta a parte, e un caso la cui
presentazione la dice è scartato (`evaluation/case_corpus.py`).

- **Nessuna circolarità (20 dicembre 2026)**: le annotazioni HPO che citano l'articolo del caso stesso (il suo PMCID
  convertito in PubMed id con la ricerca di Europe PMC, richiesta di nuovo quando il server chiede di attendere: il
  21 dicembre il convertitore di NCBI ha risposto 429 e il run si è fermato; `published_cases.py pmids`) sono tolte dai profili curati e dal
  grafo dei concetti, come su Phenopacket Store.
- **Copertura e stima (20 dicembre 2026)**: 837 casi, 60 scartati (la presentazione dice la diagnosi), 191 con un
  profilo; la stima per 15 casi è al massimo 2,46 USD (circa 0,16 USD a caso: i 191 richiederebbero circa 31 USD).
  I 646 senza profilo sono soprattutto malattie comuni che la conoscenza curata non contiene come tali (sclerosi
  multipla, tubercolosi, malattia di Crohn, linfoma di Hodgkin, sindrome di Guillain-Barré, sifilide: HPO annota le
  malattie rare e i sottotipi di queste, non la malattia comune). Un nome scritto senza apostrofo («whipples
  disease», come MedCaseReasoning scrive i genitivi) non trova un profilo: una correzione statica delle parole è
  stata proposta e scartata (Frank, 20 dicembre 2026: servono direttive, non correzioni statiche); questi casi
  contano come senza profilo.
- **Il primo run che ha letto (22 dicembre 2026)**: 9 casi letti, poi il Nemotron gratuito ha risposto 404
  («function not found») e tre casi di fila non letti hanno fermato il run; 1,95 USD. Nessuno dei 9 nei primi cinque:
  la malattia documentata era al 13°, 49°, 62°, 132°, 441°, 805°, 893°, 1.004° posto, e una volta non in classifica
  (7 candidate). Nell'output nulla diceva perché: ora ogni caso scrive che cosa ha dato la lettura (parole, codice,
  polarità, certezza, problema), quali manifestazioni del profilo della malattia documentata incontrano un reperto
  codificato, e le prime dieci ipotesi (`case_detail`); il riepilogo aggiunge i primi 10 e 20.
- **Il primo run (20 dicembre 2026) non ha letto nulla**: il Nemotron gratuito ha risposto 400 a ogni lettura
  (chieste 60.000 token), 0 USD spesi, e i 30 casi sono stati contati come valutati senza candidate (0 colpiti).
  Corretto: un caso la cui presentazione non è stata letta è `not_read`, non valutato, e si rilegge alla ripresa;
  ogni interprete risponde a una domanda breve prima di ogni caso, altrimenti il run si ferma e dice perché; tre
  casi di fila non letti fermano il run; una chiamata non chiede più di quanto il modello accetta (elenco di
  OpenRouter: contesto e massimo dei token scritti, `Router.room`); le parole di OpenRouter su una chiamata
  rifiutata vengono stampate.
- **Che cosa si valuta**: solo i casi la cui diagnosi documentata ha un profilo nella Release della conoscenza
  usata; `coverage` li conta senza modelli e senza costo. Gli altri misurano la libreria, non il percorso.
- **La misura**: la posizione della diagnosi documentata nell'ordine di `case_diagnosis` -- primi 1, 3 e 5,
  ciascuno con il suo intervallo al 95% (Wilson); un caso senza ordine dice perché.
- **Il percorso di ottobre**: tolto, con ogni riferimento e file, quando sugli stessi casi non trova la diagnosi
  documentata tra i suoi primi cinque più spesso di `case_diagnosis` (appaiato, McNemar esatto, a due code, 0,05).
- **Nessun livello assoluto è fissato prima di un primo run**: nessun dato pubblicato misura una libreria di
  profili delle malattie in questo contesto; il primo run fa da riferimento, e il livello per il successivo si
  fissa su di esso prima di quel run.
- Spesa: mai oltre 5 USD a run, con la stima prima della lettura.
- **Due livelli, per restare sotto i 5 EUR (il limite del titolare, 15 dicembre 2026)**: leggere 191 casi di
  MedCaseReasoning costerebbe circa 40-60 USD. (1) Il **percorso diagnostico** si valuta su **Phenopacket Store**
  (Danis et al., HGG Advances 2025, CC BY 4.0): case report pubblicati di malattie mendeliane già codificati in HPO,
  nessun testo letto, nessun modello, nessun costo (`phenopacket-cases`, `scripts/phenopacket_cases.py`); un
  phenopacket per malattia, nell'ordine di un'estrazione con seme 20261215; i profili curati costruiti **senza le
  annotazioni HPO che citano una pubblicazione dello store** (nessun caso giudicato da un profilo fatto dal suo
  stesso report). Questo livello decide il percorso di ottobre, con il criterio sopra. (2) **Da capo a fondo**, la
  lettura e il percorso, sui primi 15 casi di MedCaseReasoning con un profilo, nell'ordine del corpus, entro 5 USD:
  riportato con i suoi intervalli, da solo non decide nulla.
- **Il secondo run (16 dicembre 2026), tutta la libreria ordinata**, confrontato col primo caso per caso: la diagnosi
  documentata è ora tra le candidate in 66 casi su 84 (prima 18), ma più in basso: primo 4/84, primi 3 6/84, primi
  5 9/84 (prima 17; appaiato sui primi 5: 1 guadagnato, 9 persi, p 0,02) -- peggio, secondo il criterio. La causa,
  trovata a mano e corretta prima di un nuovo run: un reperto rendeva presenti più manifestazioni di un profilo (un
  termine e i suoi antenati) e **ciascuna pesava come una prova a sé**, così un profilo con «crisi focale», «crisi»
  e «anomalia del sistema nervoso» superava uno con la sola «crisi focale» sullo stesso paziente. Ora, come in
  LIRICAL (un rapporto di verosimiglianza per ogni termine osservato), ogni osservazione conta una volta: conta il
  contributo più forte che poggia su un fatto, gli altri restano registrati a zero («la stessa osservazione, già
  contata»). Ogni riga del prossimo run dice anche su che cosa poggiano le probabilità della prima malattia e di
  quella documentata (`why_first`, `why_documented`).
- **La classe della malattia, accanto alla posizione stretta (16 dicembre 2026)**, fissata prima del prossimo run:
  molte malattie dello store sono sottotipi genetici che nessun clinico distingue dal solo fenotipo (sindrome di
  Bardet-Biedl 1..26). Ogni riga dà `rank_class`, la posizione della prima malattia della stessa serie fenotipica
  OMIM (il raggruppamento MONDO sopra di essa con il riferimento `OMIMPS:`; una malattia in nessuna serie è la sua
  classe), e il riepilogo `class_top1/3/5` accanto a `top1/3/5`. Il criterio resta la posizione stretta.
- **Il percorso intero, rivelato a passi (criterio fissato il 16 dicembre 2026, prima del primo run;
  `scripts/sequential_cases.py`, workflow `sequential-cases`)**. Melampo vede la presentazione (i reperti
  dell'esordio più precoce; senza esordi il primo terzo), chiede gli esami uno alla volta per informazione attesa, un
  custode risponde solo con ciò che il caso contiene (come SDBench, Nori et al. 2025), il budget sono i reperti
  nascosti del caso stesso, e alla fine il test genetico dà il gene causale (ACMG: esoma o genoma per una sospetta
  malattia mendeliana), le cui malattie vengono prima. Criterio: la malattia documentata nelle prime 10 in almeno il
  90% dei casi e nelle prime 20 in tutti, alla fine del percorso intero; accanto, la presentazione e il percorso prima
  del test genetico, stretti e per classe, e dove si è perso ogni caso.
  **Primo run (16 dicembre 2026, su questa macchina con le fonti del runner; 84 casi)**: alla fine del percorso
  intero la malattia documentata è nelle prime 10 in 82 (97,6%, intervallo 91,7-99,3%), nelle prime 20 in 83 -- il
  primo criterio è raggiunto, il secondo no: l'unico caso fuori portata ha un gene (MAPK8IP3) che le associazioni
  pubbliche non legano a nessuna malattia della libreria. Al primo posto 45 (stretto), 64 per classe. Prima del test
  genetico il percorso è debole: nelle prime 10 alla presentazione 5 (classe 26), dopo gli esami 9 (classe 29). Gli
  esami chiesti sono stati 16,4 per caso e il caso conteneva la risposta per 166 su 1.379 (80 presenti, 86 assenti):
  un caso pubblicato registra ciò che i suoi medici hanno esaminato, quindi questo banco giudica gli esami solo dove
  coincidono.
- **Il terzo run (16 dicembre 2026)**, ogni osservazione una volta: primi 1/3/5 4/7/8 su 84 (appaiato, nessun
  cambiamento), la classe della malattia 14/21/23 (17%, 25%, 27%). 60 delle 84 malattie sono in una serie OMIM.
  Letto caso per caso, le prime malattie lasciavano in media 0,5 delle ~10 osservazioni non spiegate, quella
  documentata 5 (ognuna al rapporto di nessuna corrispondenza 0,01): i profili senza circolarità mancano di molto di
  ciò che il caso mostra, e i profili con un termine generale spiegavano tutto. Corretti due errori di logica, entrambi
  la regola del percorso vero dell'ontologia: lo sfondo conta un termine dovunque ci sia un termine sotto di esso (un
  termine generale non è raro), e un'assenza vale verso il basso, mai verso l'alto. Misurato su questa macchina con
  le stesse fonti del runner (il run prima della modifica riprodotto identico, 39 casi su 39): cima invariata, la
  malattia documentata più in alto in 37 casi e più in basso in 17 (la classe 42 e 18); la classe è nelle prime 10
  in 41 casi su 84, nelle prime 20 in 49. La regola 4 di LIRICAL (un'osservazione pesata attraverso un antenato
  comune) è stata misurata e non adottata: sui primi 30 casi la classe al primo posto è scesa da 4 a 1, nei primi 5
  da 6 a 2.
- **Il primo run valido (16 dicembre 2026)**, un solo file di annotazioni filtrato (31.570 righe che citano le
  1.975 pubblicazioni dello store tolte): 200 estratti, 84 con un profilo. case_diagnosis primo 4/84 (4,8%), primi
  3 11/84 (13%), primi 5 17/84 (20%, intervallo 13-30%), trovata in qualunque posizione 18/84; il percorso di
  ottobre primo 7/84, primi 5 10/84. Appaiato sui primi 5: 7 casi solo case_diagnosis, 0 solo il percorso di
  ottobre, McNemar esatto p 0,016 -- **il percorso di ottobre si toglie** (fatto lo stesso giorno, con
  DifferentialEngine, supporto/contraddizione e discriminating_tests). Che cosa ha mostrato il run: in 66 casi su 84
  la diagnosi documentata non era proprio tra le candidate -- la parte rapida ne propone al massimo 8 (un tetto messo
  per la velocità del ramo nexus) e l'ha trovata in 16; in 8 casi l'ordine l'ha messa più in basso della parte
  rapida. Quindi, come fa LIRICAL, ora si ordina ogni profilo con una manifestazione che il caso mostra
  (`case_diagnosis.add_library`); quel run è il riferimento del prossimo (`reference_run`, confronto caso per caso).
- **Primo run di phenopacket-cases (15 dicembre 2026) -- nullo, non decide nulla**: 200 phenopacket estratti, 84
  con un profilo; case_diagnosis primi 1 4/84, primi 3 19/84, primi 5 29/84; il percorso di ottobre primo 30/84,
  primi 5 32/84 (appaiato sui primi 5: 8 contro 11, McNemar p 0,65). Il confronto non è valido: i profili curati
  avevano escluso le pubblicazioni dello store, ma il grafo dei concetti su cui ordinano la parte rapida e il
  percorso di ottobre ha ricevuto TUTTO il file delle annotazioni, quelle pubblicazioni comprese -- il primo posto
  del percorso di ottobre è stato misurato su annotazioni fatte dagli stessi casi. Corretto: un solo file di
  annotazioni filtrato per i profili e per il grafo dei concetti (`filter-hpoa`); ogni riga del risultato dice ora
  dove la parte rapida ha messo la diagnosi (`rank_proposed`), per vedere se case_diagnosis perde ciò che la parte
  rapida ha trovato. Il criterio resta quello fissato; il prossimo run è il primo valido.
- **Prima copertura (15 dicembre 2026)**: 837 casi caricati, 60 scartati perché la presentazione dice la diagnosi;
  la Release della conoscenza ha 2 profili, quindi si può giudicare 1 caso. Decisione del titolare: entrambe le
  strade -- subito i profili curati (`scripts/curated_profiles.py`: annotazioni HPO con quelle di Orphanet, e i
  sintomi della Disease Ontology, per ogni malattia MONDO che coprono; nessun modello, una versione propria, unita
  alle revisioni sistematiche della Release), e dopo la revisione sistematica sulle diagnosi senza profilo più
  frequenti (`coverage` le elenca). Limite noto: un'annotazione senza frequenza non pesa nell'ordine.

### La partizione di ricerca: quanto conta la conoscenza (18 dicembre 2026, criterio fissato prima del run)

Dei 40 casi sequenziali la cui malattia ha conoscenza, la diagnosi documentata è nei primi 10 prima del test
genetico in 8 (classe 16): 13 si perdono per mancanza di informazione nei profili. Decisione di Frank: rivedere
quelle malattie in tutte le fonti disponibili, in una partizione di ricerca separata dal prodotto (ARCHITECTURE,
"La partizione di ricerca della conoscenza"): abstract di PubMed, testi completi di Europe PMC sotto qualunque
licenza Creative Commons (compresi quelli di BMJ), StatPearls, GeneReviews, e i libri di testo solo dai PDF che
Frank possiede.

- **Nessuna circolarità**: le pubblicazioni dello store non si leggono mai; per ogni malattia solo i testi
  pubblicati prima della prima pubblicazione del suo caso (`bench-diseases` scrive `pmids.txt`,
  `published_before.json`).
- **Equità**: rivedere solo le malattie documentate le favorirebbe rispetto a ogni altro candidato. Perciò ogni
  caso porta i suoi concorrenti: le prime malattie in classifica prima del test genetico nel run di riferimento
  (`top_after_exams`, `--competitors`), riviste allo stesso modo e nella stessa finestra temporale. Le
  manifestazioni curate non si aggiungono due volte (`research_profiles.py` tiene solo ciò che un testo aggiunge).
- **Il run**: `research-knowledge`, Nemotron gratuito e Muse a pagamento, al massimo 5 USD per run (il router non
  spende mai di più), prima i casi persi prima del test genetico; un primo run su 3 casi con 5 concorrenti
  ciascuno e le sole fonti dell'indice (`--index-only`: abstract PubMed, revisioni Europe PMC, StatPearls,
  GeneReviews) dà il costo di una malattia, da cui si stima il resto prima di lanciarlo. Mai una Release della
  conoscenza.
- **La misura**: `sequential-cases` con `research_run` contro il run di riferimento senza, stesso seme, stessi casi,
  appaiati.
- **Criterio**: i profili di ricerca contano se, nello strato con conoscenza, la diagnosi documentata prima del test
  genetico entra nei primi 10 (stretto) in più casi con McNemar p < 0,05, e nessun caso si perde alla fine (i primi
  10 finali restano 40/40). Altrimenti il risultato si registra e la conoscenza non è il collo di bottiglia.
- **Primo run (19 dicembre 2026, 4,75 USD)**: 3 casi con 5 concorrenti ciascuno, 18 malattie, solo le fonti
  dell'indice. Il budget si è esaurito dopo 5 malattie (Niemann-Pick tipo A, sialuria, mucolipidosi II, ALG8-CDG
  senza testi, Hurler): 34 testi, circa 0,14 USD a testo, gli abstract costano quanto i testi completi (il costo è
  nella verifica, non nella lunghezza). Trovato e corretto, per ogni revisione: `TITLE:"Niemann-Pick disease type
  A"` di Europe PMC scarta la parola di una lettera e ha dato quattro revisioni del tipo C, lette per il tipo A (11
  delle sue 35 manifestazioni); ora un testo si legge per una malattia solo se il titolo la nomina
  (`title_names`). Delle 168 manifestazioni che solo un testo afferma, 32 hanno un codice HPO, le sole che un caso
  Phenopacket può incontrare; e guadagnano anche i concorrenti (Hurler ha guadagnato vomito, ipotonia assiale,
  ritardo del linguaggio, tutti presenti nel caso di Niemann-Pick). A questo costo la misura equa su 40 casi (circa
  200 malattie) richiederebbe circa 250 USD: oltre il credito.
- **Qualunque sia il risultato**: nulla entra nel prodotto senza un parere legale e, dove serve, le licenze degli
  editori.

### Il linker HPO (19 dicembre 2026): non adottato

Il primo run di ricerca ha mostrato dove si perde la conoscenza: delle 168 manifestazioni affermate solo da un
testo, 32 avevano un codice HPO, e un caso Phenopacket incontra un profilo solo attraverso i codici HPO. È stato
provato un linker senza alcun modello, per stadi: `exact` (nome o sinonimo esatto, ciò che `Terms.find` fa già),
`variant` (le stesse parole di contenuto senza ordine, plurale o genitivo sassone), `contained` (la sequenza più
lunga delle parole che è un termine, rifiutata per absent, family, risk...), solo anomalie fenotipiche. Misurato su
GSC+ (Lobo et al. 2017, da Groza et al. 2015: 2.773 menzioni in 228 abstract PubMed annotate dai curatori; lette
solo le annotazioni; run del workflow del 19 dicembre). Criterio fissato prima del run: uno stadio si usa quando il
limite superiore al 95% dei suoi errori è sotto il 2%, e un termine uguale o sopra quello del gold conta come
corretto.

| Stadio | Collegamenti | Corretti | Corretti, più generali | Errati | Limite superiore 95% |
|---|---|---|---|---|---|
| exact | 968 (34,9%) | 915 | 28 | 25 | 3,6% |
| variant | 364 (13,1%) | 332 | 23 | 9 | 4,3% |
| contained | 133 (4,8%) | 28 | 41 | 64 | 55,6% |

Nessuno stadio passa: `variant` e `contained` non sono adottati e sono tolti (il codice resta come patch nelle
note). `contained` sbaglia metà dei collegamenti (una sequenza di parole non è ciò che il reperto è: «anomalies of the
collecting system» è diventato collezionismo, «cleft lip and palate» solo labbro leporino). `variant`
perde significato con il plurale («lipomas» sono lipomi multipli). Anche il confronto `exact` in uso discorda dai
curatori in 25 menzioni (2,6%), ma soprattutto dove GSC+ ha scelto un termine più vecchio: «severe mental
retardation» è oggi sinonimo esatto HPO di disabilità intellettiva grave, i curatori hanno scritto profonda (11 dei
25); «flat face» e «pulmonary valve atresia» sono termini HPO che i curatori non hanno usato. Quindi GSC+ non può
giudicare il confronto che HPO stesso dichiara; dice solo che nessuna regola oltre quello è sicura. Collegare ciò
che una pubblicazione afferma come tipo di un termine HPO resta agli interpreti (`reading/normalize.py`), e richiede
credito.

### Le etichette del caso (19 dicembre 2026, criterio fissato prima del run)

La domanda di Frank dopo il linker HPO: «perché il caso arriva solo come lista di codici? Dovrebbe arrivare con
codice, descrizione e tutti i sinonimi». È così: ogni reperto di un Phenopacket è un codice con il suo nome, e
attraverso HPO il codice ha la definizione e i sinonimi di ogni tipo (Macrocephaly: sette esatti, altri larghi e in
linguaggio comune, «Big head»). Il linker cercava le parole di un testo tra tutti i termini di HPO, e il confronto
in uso usa solo i sinonimi esatti. La domanda giusta è più stretta: questa manifestazione è uno dei reperti di
questo paziente?

- **La regola** (`case_diagnosis.coded_by_case`, con `hpo_below(...).labels` e `label_key`): una manifestazione con
  sole parole prende il codice di un reperto codificato del caso quando le sue parole di contenuto, senza ordine,
  plurale o genitivo sassone, sono il nome o un sinonimo di qualunque tipo di esattamente uno dei reperti del caso;
  in una copia del profilo, solo per quel caso; lo sfondo è quello della libreria con la copia al suo posto
  (`background_replacing`).
- **Esplorata su GSC+** (disegnata dopo averlo visto, quindi non conta): con il termine giusto tra i reperti del
  caso, 1.514 corretti, 1 errato, 1.258 senza codice (copertura 55%, contro il 35% del confronto in uso); con il
  termine giusto assente, nessun falso collegamento in 2.773 prove; 1 errore su 1.661 codici (limite superiore al
  95% 0,29%).
- **La misura**: `case-label-bench` (gratuito) sui corpora annotati con HPO non ancora visti (i corpora di
  PhenoTagger diversi da GSC+, ID-68 e GeneReviews come pubblicati dagli autori di PhenoBERT su Hugging Face, e
  qualunque altro dato con il suo URL; i primi run hanno trovato nello zip di PhenoTagger solo GSC+, 0 errori su
  1.350 codici ma già visto, e JAX, che dà i termini di ogni articolo senza le parole che li affermano): i termini annotati di ogni documento sono i
  reperti del caso, le parole di ogni menzione una manifestazione, contro il proprio documento (termine giusto
  presente) e contro un altro (assente).
- **Criterio**: il limite superiore al 95% dei collegamenti errati e falsi, tra tutti i codici dati, sotto il 2% sui
  corpora non visti. Fino ad allora `CASE_LABELS` resta spento; se passa, si accende e si rifanno i banchi (nessun
  caso peggiore alla fine).
- **Risultato (19 dicembre 2026): adottata.** Corpora non visti: ID-68, 866 menzioni in 68 note, 540 corrette, 1
  errata, nessun falso collegamento; GeneReviews, 352 menzioni in 10 capitoli, 249 corrette, nessun errore. In tutto
  1 errore su 866 codici, limite superiore al 95% 0,55%; copertura con il termine giusto presente 65%. L'unico
  errore è del gold: «developmental dysplasia of the hip» era annotato come ritardo globale dello sviluppo, la
  regola ha dato displasia dell'anca. GSC+ (visto) 0 errori su 1.350 codici; «val» (origine ignota, messo da parte)
  0 su 364. `CASE_LABELS` è acceso. I banchi non cambiano: nessuna delle 224.760 manifestazioni della libreria
  curata (10.629 profili) è senza codice, quindi la libreria resta com'è; la regola agisce su ciò che aggiungono i
  testi (la partizione di ricerca, le revisioni, il prodotto).
- **Non coperto**: un reperto del paziente con sole parole contro una manifestazione codificata (i referti del
  prodotto): i candidati sarebbero tutti i codici della libreria, cioè di nuovo l'errore del linker; serve una
  misura propria.
- **La direzione opposta (20 dicembre 2026, criterio fissato prima del run)**: un reperto del paziente con sole
  parole (i referti del prodotto) contro manifestazioni codificate. I candidati non possono essere tutto HPO
  (l'errore del linker); sarebbero le manifestazioni delle prime 20 ipotesi, alcune centinaia di codici.
  `case-label-bench` la misura sugli stessi corpora non visti con insiemi di 100, 500 e 2.000 codici distinti (i
  termini del documento della menzione con altri estratti con seme fisso; senza i propri per il termine giusto
  assente). Criterio: a 500 codici il limite superiore al 95% dei collegamenti errati e falsi sotto il 2%; se passa,
  il reperto a parole prende il codice dell'unica manifestazione delle prime 20 ipotesi che nomina, e la classifica
  si ricalcola una volta; altrimenti non si costruisce.
- **Risultato della direzione opposta (20 dicembre 2026): adottata.** Insiemi di 100 codici: 1 errore su 794
  codici; 500 codici: 1 errore e 1 falso collegamento su 826 codici, limite superiore al 95% 0,76%, sotto il 2%
  fissato prima; copertura con il termine giusto presente 66%. L'insieme di 2.000 non si è potuto raggiungere (i
  corpora non visti contengono circa 560 codici distinti): è uguale a quello di 500. `CASE_LABELS_FINDINGS` è
  acceso: un primo passaggio su una copia del caso dà le prime 20 ipotesi, il reperto a parole prende il codice
  dell'unica loro manifestazione che nomina (il fatto conserva le parole e dice da dove viene il codice,
  `details.concept_from`), e il percorso gira una volta sul caso. Un reperto a parole non può portare un'ipotesi da
  solo: lo fanno solo i reperti codificati.

### Gli interpreti scelgono il termine (22 dicembre 2026, criterio fissato prima del run)

La domanda di Frank dopo i primi casi pubblicati: perché i reperti letti restano senza codice, quando HPO ha un
termine per quasi ogni sintomo («Increased circulating ferritin concentration», «Jaundice» con sinonimo «Yellow
skin»)? Perché il codice di un reperto concordato viene dai nomi esatti di HPO, o da al massimo 8 candidati che
hanno parole in comune con il reperto, e gli interpreti possono scegliere solo tra quelli: «breathless on exertion»
non ha parole in comune con «Dyspnea» né con i suoi sinonimi («Shortness of breath», «Difficulty breathing»), quindi
il termine giusto non viene mai mostrato; un reperto senza candidati non viene nemmeno chiesto. Non ogni reperto ha
bisogno di un codice (un reperto normale, la storia, una terapia), ma ogni problema del paziente sì: i profili delle
malattie sono scritti in codici.

- **La direttiva** (`reading/normalize.py`, `PROPOSE_TERMS`; tolta il 24 dicembre 2026, sotto): gli interpreti leggono
  il reperto nella sua frase come prima e scelgono tra i candidati; quando nessuno va bene, ciascuno indica il
  termine che conosce, con identificativo e nome, tra le anomalie fenotipiche di HPO. Melampo controlla solo che il
  termine esista e sia un'anomalia fenotipica (un identificativo con il nome di un altro termine è rifiutato); il
  codice vale quando tutti gli interpreti danno lo stesso; altrimenti il reperto resta a parole, e incontra ancora
  le malattie per nome e sinonimi (le etichette del caso).
- **La misura**: `coding-bench` su ID-68 e GeneReviews, menzioni annotate dai curatori e non viste; ogni menzione
  con la sua frase è un reperto, codificato come quello di un caso (il termine che è o il più specifico di cui è un
  tipo). Corretto: il termine del gold o uno sopra; errato: qualunque altro.
- **Primo run (23 dicembre 2026)**: fermato al quarto documento (un capitolo di GeneReviews: i suoi reperti in una
  sola domanda hanno esaurito lo spazio, «length»), 0,15 USD; 57 menzioni: 47 corrette con la direttiva, 46 senza,
  nessuna errata. Corretto per ogni lettura: al massimo 20 reperti in una domanda dei codici (`ITEMS`).
- **Secondo run (24 dicembre 2026)**: fermato di nuovo allo stesso capitolo, con 20 reperti per domanda (0,16 USD; 57
  menzioni: 48 corrette con la direttiva, 47 senza, nessuna errata). Corretto per ogni lettura: una domanda senza
  spazio è posta di nuovo in due metà; un solo reperto ancora senza spazio resta in parole ed è contato. Nel banco,
  un documento non letto non ferma più il run (tre di fila sì).
- **Criterio**: con la direttiva, il limite superiore al 95% dei codici errati tra tutti i codici dati sotto il 2%,
  e più codici corretti che senza (le scelte tra i candidati, lette nelle stesse risposte).
- **Terzo run (24 dicembre 2026), tutti i 78 documenti, 1.218 menzioni, 3,61 USD**: con la direttiva 983 corretti,
  55 errati, 180 senza codice (limite 6,6%); senza 966 corretti, 51 errati, 201 senza (limite 6,3%). I 21 termini
  indicati dagli interpreti: 17 corretti, 4 errati (limite 38%). Valutato con il `replaced_by` di HPO (24 dicembre
  2026, per ogni run: tre termini del gold sono obsoleti, sostituiti proprio dai codici che Melampo ha dato). **Non
  superato; la direttiva è stata tolta** (codice conservato come patch nelle note). Restano le correzioni generali:
  al massimo 20 reperti per domanda, una domanda senza spazio rifatta in due metà.
- **Che cosa mostra il run della codifica in uso** (un limite, sezione 6): per passo, i nomi esatti di HPO 11 errati
  su 751 (limite 2,4%), la scelta tra i candidati 40 errati su 266 (limite 19%). Molte delle 51 discordanze con il
  gold non sono errori di Melampo: errori del gold stesso (displasia evolutiva dell'anca annotata come ritardo
  globale dello sviluppo, placenta previa come distacco di placenta, occhi rivolti in basso come strabismo, corpo
  calloso spesso come sua ipoplasia) e codici più specifici di quelli del gold (malformazione di Chiari tipo I,
  epicanto inverso, miosi); altre lo sono, o possono esserlo (debolezza codificata come astenia dove il gold dice
  debolezza muscolare, sandal gap per un secondo dito). Chi decide è una persona: le discordanze
  (`discordances.jsonl` del run, parole del corpus, mai committate) vanno a due persone, la seconda alla cieca, una
  terza decide; poi il limite si ricalcola.

**Senza due persone (24 dicembre 2026)**: per ora non ci sono due persone per la revisione; due misure che non
richiedono il giudizio di nessuno, criteri fissati prima dei loro run.

- **I giudici, misurati** (`coding-bench`, modo `judge`): ognuna delle 51 discordanze va ai due giudici di Melampo
  (`reference_sources.JUDGES`, Claude Sonnet 5 e Gemma 4, di famiglie diverse da quelle degli interpreti), alla
  cieca: la frase, le parole e i due termini con le definizioni di HPO, in un ordine estratto dall'impronta
  dell'elemento, senza mai dire di chi è ciascuno; risposta A, B, entrambi o nessuno. Nessun esempio, nessuna nostra
  lettura. Nascosti tra loro, 300 controlli con risposta nota: menzioni in cui il gold e Melampo danno lo stesso
  codice, contro il termine di HPO più vicino che non è quello, né sopra né sotto, né il suo nome con parole
  aggiunte o tolte. **Criterio**: un verdetto vale quando i due giudici danno lo stesso; i giudici valgono quando,
  sui controlli su cui concordano, il limite superiore al 95% dei loro verdetti errati è sotto il 2%. Allora i codici
  si rivalutano (una discordanza che i giudici danno a Melampo, o a entrambi, è corretta; una in dubbio resta errata)
  e la codifica passa se il suo limite è sotto il 2%. Limite noto: i controlli sono più facili delle discordanze.
  Un giudizio misurato, non una conferma: la revisione di una persona resta da fare.
- **La diagnosi** (`published-cases`, ogni run): ogni caso è diagnosticato una seconda volta, su ciò che è stato
  letto e senza chiedere nulla agli interpreti, con i codici della scelta tra i candidati (`kind_of_in_context`)
  lasciati in parole (`rank_without_the_step`; `codes_step_effect` nel riepilogo). La diagnosi documentata è una
  fonte certa. **Criterio**: sui casi in cui il passo dà codici, se la malattia documentata sta più in basso con
  quei codici in più casi che più in alto, i codici del passo escono dalla diagnosi (restano sulla scheda, accanto
  alle parole); altrimenti restano, e i casi in cui spingono la malattia fuori dai primi 10 o 20 si leggono uno per
  uno.
- **Il run dei giudici (25 dicembre 2026, 0,20 USD)**: sui controlli Claude Sonnet 5 sbaglia 3 su 300, Gemma 4 1 su
  300; concordano su 298, sbagliando 1 (limite 1,6%): **i giudici valgono**. Le 51 discordanze: 33 il codice di
  Melampo, 7 quello del gold (debolezza codificata come astenia dove la frase parla dei muscoli, 5 volte; contratture
  di una mano come contratture articolari multiple; fissazione visiva assente come anomalia della vista), 11 in dubbio
  (i giudici differiscono, per lo più uno risponde «entrambi»). Rivalutati: 18 errati su 1.017 (limite 2,6%): **la
  codifica non supera il 2%**. Per passo: nomi esatti di HPO 6 su 751 (limite 1,6%, supera); scelta tra i candidati
  12 su 266 (limite 7,2%, non supera). Se i codici della scelta aiutano o danneggiano la diagnosi è la prossima
  misura (published-cases, criterio sopra).

**I sinonimi a rischio (25 dicembre 2026)**: tutti e sei i codici errati dei nomi esatti di HPO in coding-bench sono
venuti da un sinonimo esatto le cui parole HPO usa anche per termini fuori dal ramo di quel termine («weakness»,
sinonimo esatto di Asthenia, è anche in Muscle weakness, Facial weakness; 162 sinonimi così in tutta HPO): 64
codici, 6 errati; gli altri 687 nomi e sinonimi esatti, nessuno. La direttiva `RISKY_SYNONYMS`
(`reading/normalize.py`, spenta finché non è misurata): un sinonimo così non è preso come certo; il suo termine
diventa il primo candidato e gli interpreti scelgono leggendo la frase. La regola viene da HPO stessa, per ogni
parola. Segue il modo in cui funziona la comprensione: ogni significato di una parola si attiva prima, senza il
contesto, poi il contesto sceglie (Swinney 1979; Rayner, Pacht e Duffy 1994; Kintsch 1998, sezione 5.1). Su
BioCreative VIII Track 3 (esami obiettivi, mai visti) i sinonimi a rischio sono 15 reperti su 2.840, tutti giusti:
troppo pochi per misurare. La misura (`coding-bench`, modo `synonyms`): fino a 300 frasi mai viste con un sinonimo a
rischio (lo split train di MedCaseReasoning; published-cases legge test e val), al massimo 10 per sinonimo; dove il
codice degli interpreti differisce da quello del sinonimo, decidono i due giudici, alla cieca, tra 300 controlli
nascosti a risposta nota presi da BioCreative VIII Track 3. **Criterio**: i giudici valgono (verdetti concordi errati
sui controlli, limite sotto il 2%) e la direttiva vince più menzioni di quante ne perda (una menzione senza codice, o
in dubbio, contata come persa), test del segno esatto p < 0,05.

**Il primo run della misura, e perché non ha misurato nulla (27 dicembre 2026, 0,95 USD)**: faceva un reperto di
ogni sinonimo a rischio trovato in una frase, senza leggere la frase: solo le parole, niente stato, soggetto, «what».
I giudici valevano (0 errati su 296 controlli concordi). Stesso codice 143; codice diverso 25 (15 quello della
direttiva: ipersensibilità a un farmaco, non emotiva; sistema collettore renale duplicato, non collezionismo;
sudorazione ridotta, non iperidrosi; 5 quello del sinonimo; 5 in dubbio); nessun codice 132. I 132, letti uno per
uno: 38 parole dentro un'espressione con un altro significato (elevated lactate *dehydrogenase*, dieci volte; tumor
*markers*; PCR per varicella-zoster virus; sistema collettore renale; lordosi lombare *ridotta*), 18 reperti negati
(«She denied weakness»), 20 ipotesi, reperti di un'altra persona o un vaccino, 6 reperti per cui anche il sinonimo è
sbagliato (debolezza del lato destro); 40 reperti che il sinonimo codificava bene; 10 in dubbio. In 82 gli interpreti
non hanno dato codice a ragione, e il criterio li contava persi. La misura è rifatta; il suo risultato non è una
decisione.

**La misura rifatta (27 dicembre 2026)**: come si legge il testo di un paziente. 120 frasi mai viste (split train di
MedCaseReasoning; esclusi i 254 casi del primo run, `data/reading/seen_cases.txt`, solo identificativi), al
massimo 2 per sinonimo a rischio, ognuna letta con la frase prima e dopo dalla procedura unica (due interpreti, la
conoscenza del lettore, accordo); le schede concordate nominate da un sinonimo a rischio sono codificate senza la
direttiva (il termine del sinonimo) e con essa, e la domanda dei codici vede ogni scheda intera (stato, soggetto,
what, sede). I giudici decidono, alla cieca tra 300 controlli nascosti, ogni codice diverso e ogni scheda rimasta
senza codice (il termine del sinonimo contro il candidato più vicino). Ogni risposta è conservata; un run fermato dal
budget riprende. **Criterio**: i giudici valgono; la direttiva vince più di quanto perda -- vinta: un codice diverso
che i giudici danno alla direttiva, nessun codice dove i giudici dicono che il termine del sinonimo era sbagliato;
persa: un codice diverso che danno al sinonimo, nessun codice dove il termine del sinonimo era giusto, ogni dubbio --
test del segno esatto p < 0,05.

**I codici nel contesto: tre direttive su ogni scheda letta (28 dicembre 2026)**: i primi 36 testi della misura
rifatta (4,22 USD; poi fermata, il resto non letto) hanno mostrato che la lettura funziona: i frammenti del primo run
sono diventati reperti interi («elevated lactate dehydrogenase», «incomplete right bundle branch block», «loss of
lumbar lordosis»). Delle 18 schede nominate da un sinonimo a rischio, 10 hanno tenuto il codice, 1 è stata corretta
(weakness, what «forza muscolare»: Muscle weakness), 7 sono rimaste senza codice, per due cause ricostruite dalle
domande: lo stato della scheda («without eosinophilia», «no muscle atrophy»: i due interpreti hanno risposto nessuno
con il termine giusto tra i candidati) e i candidati presi dal solo nome («progressive generalized weakness» letto
come nome «weakness» e sede «generalized»: «Generalized muscle weakness» non c'era). Nella scelta tra i candidati gli
interpreti hanno scelto un termine per il 35% dei 570 reperti chiesti. Altre due direttive, spente finché non sono
misurate: `STATED_FINDING` (la domanda dice che un reperto assente o incerto si codifica come il reperto stesso, e il
suo stato resta sulla scheda) e `WHOLE_CARD` (dopo i candidati di oggi, quelli delle parole del testo e della sede,
fino ad altrettanti). La misura (`coding-bench`, modo `context`): 50 testi mai visti (esclusi i casi dei due run dei
sinonimi, `data/reading/seen_cases.txt`), ognuno letto dalla procedura unica; ogni scheda concordata
codificata come oggi e con ciascuna direttiva da sola; un codice cambiato deciso dai due giudici, alla cieca, tra 300
controlli nascosti da BioCreative VIII Track 3 (reperti negati compresi; ai giudici è detto, come HPO annota i fenotipi
esclusi, che un reperto negato si nomina con il suo termine). **Criterio, per ogni direttiva**: i giudici valgono e
vince più schede di quante ne perda -- vinta: un codice che i giudici le danno rispetto a quello di oggi, un codice
giusto dato dove oggi non c'era, un codice sbagliato evitato; persa: il contrario, e ogni dubbio -- test del segno
esatto p < 0,05.

**La quarta direttiva (28 dicembre 2026)**: i primi 20 testi della misura (4,10 USD, 237 schede) hanno mostrato che
le tre direttive cambiano poche schede (7, 5 e 3) e che 149 schede (63%) restano senza codice: circa metà a ragione
(esami, età e sesso, interventi, valori normali, attributi di un reperto come la forma di una massa), circa 30
reperti del paziente il cui termine giusto per lo più non era tra gli 8 candidati, che condividono parole con la
scheda e sono ordinati per quelle, con le parole frequenti che vincono («secondary epilepsy»: Secondary
hyperparathyroidism, Secondary amenorrhea, non Seizure; «lower limb paraparesis»: Lower limb phocomelia, non
Paraparesis; «semicoma»: Hyperkalemia, non Stupor o Coma; «erythematous papules»: Jaundice, Dry skin, non Papule).
`SEARCH_NAMES` (spenta finché non è misurata): per i reperti che i nomi esatti di HPO non hanno codificato, ogni
interprete scrive fino a tre nomi con cui un clinico lo cercherebbe in HPO; i termini esatti di quei nomi, poi i loro
candidati, si aggiungono a quelli di oggi, e gli interpreti scelgono tra i termini di HPO con accordo, come oggi. Un
nome serve solo a cercare, non è mai un codice (a differenza della direttiva tolta il 24 dicembre). Un encoder che
cerca per significato era l'altra strada (a ottobre il termine giusto tra i suoi primi 10 nel 97-99% dei casi), messa
da parte: nessun encoder durante l'esecuzione dal 5 ottobre (D22). Misurata nello stesso run, con lo stesso
criterio, solo sui 30 testi letti dopo il suo arrivo.

**Il primo giudizio sui codici nel contesto non è una decisione (28 dicembre 2026)**: letti tutti i 50 testi, 605
schede (11,99 USD in tre run). Com'era giudicata, nessuna delle quattro direttive superava il criterio:
`STATED_FINDING` 17 vinte e 18 perse; `WHOLE_CARD` 10 e 20; `RISKY_SYNONYMS` 1 e 5; `SEARCH_NAMES` (368 schede, i 30
testi letti dopo il suo arrivo) 33 e 27. Quattro difetti della misura, trovati leggendo ogni scheda persa:

1. una domanda intera di Claude Sonnet 5 è tornata senza una risposta utilizzabile: i suoi 20 reperti su 98 sono
   stati contati come dubbi, quindi persi (9, 9, 1 e 11 delle perdite sopra);
2. i 300 controlli erano quelli con le impronte più piccole, e le domande seguivano le impronte: 78 dei 98 reperti
   stavano in quattro domande senza un controllo. Non erano nascosti tra i reperti, come scritto sopra. Lo stesso nel
   giudizio del 25 dicembre: 31 delle 51 discordanze stavano nelle ultime due domande, senza controlli; il suo
   risultato (18 errati su 1.017) è da rigiudicare;
3. i reperti negati che si dicevano tra i controlli erano zero: le parole di un reperto segnato normale contengono il
   suo «no», e i controlli chiedevano parole uguali al nome di HPO;
4. i giudici vedevano i termini senza lo stato della scheda: «negative antinuclear antibody», letto come presente, è
   stato dato giusto come «Antinuclear antibody positivity», una positività che il paziente non ha (5 delle 17 vinte
   da `STATED_FINDING`).

Senza la domanda persa i conti sono 17 e 9, 10 e 11, 1 e 4, 33 e 16; nemmeno questi sono un risultato (difetti da 2 a
4). **Il giudizio rifatto**, con le letture e i codici invariati e nulla di nuovo chiesto agli interpreti: un solo
modo di chiedere per ogni misura (`ask_judges`), i controlli sparsi tra i reperti, ogni risposta conservata, un
reperto senza risposta chiesto di nuovo due volte in domande più piccole e mai contato come dubbio; i giudici
decidono tra due affermazioni, un termine con lo stato della scheda (presente, assente, incerto; in chi), e un termine
più generale non è sbagliato per questo; 396 controlli nel criterio: 300 termini giusti, 16 termini giusti di reperti
negati, 80 termini giusti nello stato sbagliato (20 reperti negati detti presenti), risposta nota nessuno; 60 coppie
di termini vicini sbagliati riportate a parte, perché la loro risposta nota non è certa. **Il criterio è quello
fissato prima**: verdetti concordi errati sui controlli sotto il 2% (limite al 95%); ogni direttiva vince più di
quanto perda, test del segno p < 0,05; nulla resta non giudicato. La scelta di ogni interprete per ogni reperto si
ricostruisce dalle risposte conservate (`choices.jsonl`), per distinguere un reperto lasciato senza codice da entrambi
da uno che i due hanno codificato in modo diverso.

**I codici nel contesto: il risultato (28 dicembre 2026, 0,34 USD)**: ogni reperto giudicato, 349 controlli decisi
allo stesso modo dai due giudici. Nessuna delle quattro direttive ha superato il criterio:

| Direttiva | Vinte | Perse | p |
|---|---|---|---|
| `STATED_FINDING` | 18 | 17 | 1,0 |
| `WHOLE_CARD` | 14 | 15 | 1,0 |
| `RISKY_SYNONYMS` | 2 | 4 | 0,69 |
| `SEARCH_NAMES` | 34 | 26 | 0,37 |

Nemmeno i giudici valevano: 7 errati sui controlli (limite 3,7%), 6 dei quali termini quasi equivalenti. Su uno stato
detto sbagliato Claude Sonnet 5 ne ha accettati 38 su 80, Gemma 1. Le prime tre direttive sono state tolte il 29
dicembre, con le loro misure (`coding-bench`, modi `synonyms` e `context`). `SEARCH_NAMES` ha dato un codice a 42
reperti che non l'avevano (34 giusti, 1 sbagliato, 7 in dubbio); le altre sue perdite erano 18 codici di oggi lasciati
o cambiati, perché i suoi candidati entravano nella prima domanda. **La causa dietro i reperti negati** viene prima dei
codici: i due interpreti capiscono un risultato negativo e lo scrivono in campi diversi della scheda («negative» e
presente; «positive» e assente), così il confronto ne svuota lo stato (33 schede su 605, circa 22 di esami negativi); e
la domanda dei codici chiedeva un termine senza il suo stato.

**Tre direttive, una alla volta (29 dicembre 2026)**, spente finché ciascuna non supera la sua misura
(`scripts/directives_bench.py`, workflow `directives-bench`); in nessuna c'è un esempio:

1. *form* -- `ONE_FORM` (`reading/prompt.py`) e la sezione 8 del manuale (`data/reading/manual_denied.md`: Kintsch
   1998, capitolo 3; GA4GH Phenopacket Schema; Altman e Bland 1994): il risultato di un esame è un solo reperto,
   scritto come risultato (prima formulazione ritirata, più sotto);
2. *state* -- `TERM_AND_STATE` (`reading/normalize.py`): il termine HPO e se il paziente ha ciò che il termine nomina,
   decisi in una sola risposta da ogni interprete, con il manuale prima della domanda; lo stesso termine con due stati
   tiene il termine e il suo stato è un dubbio; lo stato della scheda, detto delle sue parole, resta scritto accanto;
3. *reserve* -- `SEARCH_NAMES`, ora solo per un reperto che ogni altro passo ha lasciato senza codice: non può più
   cambiare un codice di oggi.

Testi: 12 passaggi di casi pubblicati mai visti (MedCaseReasoning, parte train; uno per caso, esclusi i 332 casi delle
misure precedenti, `data/reading/seen_cases.txt`), ciascuno con un risultato riferito come non trovato; *form* li legge
due volte, *state* e *reserve* usano le sue letture. I giudici rispondono sì o no a un'affermazione, senza sapere quale
modo l'ha data, tra 240 controlli di risposta nota (BioCreative VIII Track 3, 60 per tipo: presenti e assenti, detti
giusti e sbagliati); lo stato lo giudica solo Gemma in *form*, entrambi i giudici altrove. **Criteri, fissati prima di
ogni run**: i giudici valgono con i verdetti errati sui controlli sotto il 5% (limite al 95%; giudicano i due modi allo
stesso modo, e non sono Melampo); *form*: meno stati svuotati, test esatto di Fisher p < 0,05, gli stati sbagliati e i
reperti letti da un solo interprete non significativamente di più; *state* e *reserve*: più vinte che perse, test del
segno esatto p < 0,05. Meno di 6 cambiamenti: «troppo pochi», nessuna decisione. **Superare la misura non accende la
direttiva**: 12 testi non possono mostrare un errore sotto il 2%; ogni affermazione giudicata sbagliata si rilegge sulla
sua frase, e l'effetto sulla diagnosi si misura a parte.

**La prima formulazione di *form* ritirata (29 dicembre 2026, 3,00 USD)**: letti nei due modi 11 testi su 12, poi il
budget; nulla è stato giudicato, e la misura non si completa. I reperti con lo stato svuotato non sono diminuiti in modo
chiaro (5 su 75 oggi, 4 su 85 con la direttiva); le negazioni scritte nell'interpretazione sì (da 12 a 1). Il motivo del
ritiro è un altro: alla richiesta di scrivere «la cosa che l'esame cerca, assente», i due interpreti hanno scritto
affermazioni che il testo non fa -- da una Mantoux negativa, tubercolosi assente; da colture negative, batteriemia e
batteriuria assenti; da sierologie negative, infezioni da HIV, epatite B ed epatite C assenti: 6 reperti in 2 testi, 5
con un codice HPO, alcuni accanto a un secondo reperto per lo stesso esame. L'errore era nella direttiva e nella sezione
8 del manuale, non nella lettura: un risultato negativo non è l'assenza della malattia (Altman e Bland, BMJ
1994;309:102), e lo schema Phenopacket registra il risultato di un esame come una misura, non come un segno escluso.
Entrambe sono riscritte: il risultato di un esame è un solo reperto, l'esame con il suo risultato; una malattia si scrive
solo quando il testo ne parla. Non sono mai state accese per un paziente. La formulazione nuova va misurata su testi
nuovi (gli 11 letti sono tra i 343 esclusi). **In questi testi la lettura di oggi non ha dato un codice a nessun esame
negativo**: uno stato svuotato non è arrivato a un reperto codificato, quindi il suo effetto sulla diagnosi va mostrato
prima di spenderci altro.

**L'addestramento degli interpreti (29 dicembre 2026)**, `scripts/reader_training.py`, costruito e mai eseguito su dati
di un paziente: non c'è ancora nessuna lettura confermata. Il criterio è quello di COMPLIANCE_RISK §5: sulle domande
della parte di misura (un caso su cinque, mai addestrato) gli errori con l'adattatore sotto il 2% (limite al 95%), meno
di quelli senza, nessuno nuovo; nessuna frase di addestramento restituita parola per parola quando se ne dà la prima
metà, a meno che la restituisca anche il modello in uso. Anche senza nessun errore il limite chiede 149 conferme di
misura, quindi circa 750 in tutto. Difetto trovato e corretto nelle righe preparate dal 27 novembre: una riga era la
direttiva intera su una frase con una sola scheda come risposta, e una frase che afferma tre reperti avrebbe insegnato a
scriverne uno; ora una riga è la domanda su un reperto a cui ogni interprete risponde già nel confronto. Lo script è
stato eseguito una volta su un modello giocattolo con pesi casuali e frasi inventate, per verificare che addestri, senza
rete, e scriva le impronte.

**La rilettura (30 dicembre 2026, decisione del proprietario)**, `reading/second_look.py`: in uso, NON misurata. Prende
il posto della ricerca ricorsiva dentro i documenti, che aveva una sua coppia di modelli e non è mai stata eseguita su
un caso. Perché conta: un reperto in dubbio non pesa nulla nella classifica (`likelihood_ranking._contribution`), e
negli 11 testi letti come oggi il 29 dicembre 41 reperti su 80 erano in dubbio, 38 per qualcosa che la rilettura chiede
di nuovo; dei 25 con un codice HPO, 8. (Testi scelti per un risultato negativo, i più difficili per le due forme: non è
una stima per ogni referto.) Che cosa non sa: se due modelli che sbagliano allo stesso modo la prima volta sbagliano
insieme anche alla rilettura; è ciò che si misura. **Criteri, fissati prima di ogni run**: `directives-bench`, modo
*second-look*, sui testi letti da *form* (le prime letture sono conservate: si paga solo la rilettura), le affermazioni
che chiude giudicate da Gemma tra i 240 controlli: più vinte che perse, test del segno esatto p < 0,05, e le sbagliate
tra quelle chiuse sotto il 10% (limite al 95%); il 2% chiesto a Melampo richiede circa 150 affermazioni chiuse senza
errori, raccolte nei run. `published-cases` ordina ogni caso con e senza la rilettura sulla stessa lettura, senza altro
costo (`second_look_effect`): con lei la malattia documentata non deve scendere in più casi di quanti sale. **Ciò che non
passa si spegne nella diagnosi**: fino ad allora un campo chiuso vale come concordato, con le due prime letture accanto.
Con la ricerca sono stati tolti i suoi banchi (`focused-comparison-bench`, `root-model-bench`); i loro risultati restano
sopra.

**Il dubbio vale per ciò di cui si dubita (31 dicembre 2026, decisione del proprietario)**: un dubbio su un dettaglio
(lato, metodo d'esame, valore, parte del referto, se è un problema) non toglie più peso a un reperto che entrambi gli
interpreti leggono presente o assente. In uso, effetto NON misurato: negli 11 testi del 29 dicembre 8 dei 25 reperti con
un codice HPO erano in dubbio, 5 dei quali solo per un dettaglio (di tutti gli 80 reperti, 41 e 14). `published-cases` ordina ogni caso anche come prima, sulla
stessa lettura, senza altro costo (`doubt_on_the_detail_effect`); il criterio è lo stesso, fissato prima del run: con
questa scelta la malattia documentata non deve scendere in più casi di quanti sale.

**Il controllo a ritroso (31 dicembre 2026, idea del proprietario)**, `reading/told_back.py`: costruito, SPENTO, non
misurato. Serve per l'errore che i due interpreti fanno uguale, che nessun disaccordo mostra. Che esista: su una classifica
due modelli che sbagliavano entrambi davano la stessa risposta sbagliata nel 60% dei casi (Kim et al., ICML 2025); dei 266
codici scelti uguali dai due, 2 erano sbagliati per entrambi i giudici e 10 in dubbio (24-25 dicembre). **Criteri, fissati prima di ogni run** (`directives-bench`,
modo *told-back*, sulle letture di *form*, già pagate): circa un reperto su tre alterato apposta -- 24 alterati, 38 come
erano sugli 11 testi del 29 dicembre, 8 reperti lasciati fuori --; degli alterati, quelli che almeno un interprete non trova
uguali, limite inferiore al 95% sopra l'80%; falsi allarmi tra gli altri (un'obiezione a un'affermazione che Gemma trova
giusta), limite superiore al 95% sotto il 20%: un falso allarme si rilegge, al peggio è un dubbio. **Che cosa un esito
positivo non dirà**: un'affermazione alterata è un errore che gli interpreti non condividono. A parte, e troppo pochi per un
criterio, ci sono i 7 codici che entrambi i giudici hanno trovato sbagliati: 5 li aveva dati il programma dal solo nome
(«weakness», sinonimo di Asthenia), 2 li avevano scelti entrambi gli interpreti. Ognuno si chiede sulla sua nota intera, con
quelli giusti di altrettante note (corretto il 31 dicembre, prima di ogni run: si chiedevano sulla sola frase, ed erano
detti tutti degli interpreti). Prima di accenderlo si misura l'effetto sulla diagnosi,
come per la rilettura. L'inventario delle sigle è in inglese americano: una sigla italiana che non conosce si chiede senza
elenco.

**Il contesto in ogni domanda (31 dicembre 2026, il proprietario: il contesto fa sempre parte della lettura,
dell'interpretazione e del controllo)**, `reading/reader.py` (`IN_DOCUMENT`): costruito, SPENTO, non misurato. Un interprete
non ricorda ciò che ha letto: ogni domanda sta da sola. La prima lettura, la rilettura e il controllo a ritroso portano il
documento intero; due passi no: il confronto tra le due letture e la scelta del codice portavano il reperto e la sua frase, e
un codice dato da un nome (di HPO, o un'etichetta del tesauro) era dato dalle lettere, senza chiederlo a nessuno. Con la
direttiva i due passi portano il documento, e il codice dato da un nome si chiede con gli altri: cambia solo se entrambi
scelgono lo stesso altro termine, quindi non si perde mai (la direttiva `RISKY_SYNONYMS`, non superata, ne perdeva 7 su
18). Non si accende senza misura: i nomi esatti di HPO sono oggi il passo più sicuro (6 su 751, dubbi compresi), la scelta tra i
candidati il meno sicuro. **Criterio, fissato prima di ogni run** (`directives-bench`, modo *in-document*, sulle prime letture di
*form*, già pagate, con il caso intero nelle domande e davanti ai giudici): più reperti vinti che persi, test dei segni
esatto p < 0,05, e affermazioni sbagliate non più di oggi; con meno di 6 reperti cambiati, «troppo pochi». Poi l'effetto
sulla diagnosi, come per la rilettura.

## 6. Limiti noti

- Il codice di un reperto, misurato su corpora non visti (coding-bench, 24 dicembre 2026): 51 codici su 1.017
  diversi da quelli dei curatori (limite 6,3%), 40 dalla scelta tra i candidati (limite 19%); molti sono errori del
  gold o codici più specifici dei suoi. Con i giudici (25 dicembre 2026): 18 errati su 1.017 (limite 2,6%), la
  scelta tra i candidati 12 su 266 (limite 7,2%); il suo effetto sulla diagnosi è in misura; la revisione di una
  persona resta da fare.
- La procedura unica di lettura legge i referti di default e non è ancora misurata da persone (R18): il suo primo run
  su 60 referti di Radiopaedia è stato analizzato come sviluppo (nessun reperto inventato; 3 errori concordati da
  entrambi gli interpreti; doppioni in 20 referti), e le sue correzioni e la conoscenza del lettore di Kintsch
  aspettano il prossimo run. Il lato immagine di una
  scheda, il riassunto del patologo dato alle sue schede e il confronto della misura di una scheda con le righe di
  riferimento (R16) vi sono dal 27 novembre 2026, con la parte del documento di ogni scheda e la scelta del router,
  verificati solo da test con interpreti fittizi. Gli identificativi di un documento sono confrontati con quelli del paziente
  (R22); un documento che non ne scrive non si può controllare; la maschera di revisione è costruita e non validata.
- I pesi dei profili delle malattie sono pochi: 6 manifestazioni su 79 dell'appendicite acuta con un'accuratezza
  misurata; i numeri dei segni stanno spesso nei testi in abbonamento e nei trattati, non ancora tra le fonti.
- Tutte le etichette finora sono di un solo etichettatore; le etichette "?" e gli elenchi dei reperti di un'altra
  struttura aspettano un radiologo.
- Il lettore non riconosce come anomalie "nodule" e "free fluid" (in UBERON nominano anche strutture); la
  negazione di "not enlarged … with cysts" arriva fino alle cisti.
- Non è rimasto nessun referto italiano di PARROT inutilizzato: per l'italiano serve un campione proprio.
- Lo strato Rad-SpRL della role probe è stato etichettato prima che esistesse il ruolo di riferimento.
