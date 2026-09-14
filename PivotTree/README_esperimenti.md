# Ottimizzazione dell'esplorazione della Distance Matrix nel PivotTree — Protocollo sperimentale

Questo documento descrive **come sono stati condotti gli esperimenti e le valutazioni** del lavoro di ottimizzazione del PivotTree: quali script sono stati usati, con quali dataset, parametri, metriche e procedure di misura, e come vanno letti i risultati ottenuti.

Il lavoro si articola in quattro fasi, ciascuna con la propria campagna sperimentale:

| Fase | Obiettivo | Script | Output |
|---|---|---|---|
| 1. Profiling | Individuare i colli di bottiglia di `fit` | `tests/test_profiling.py` | report a terminale |
| 2. Complessità spaziale | Confrontare la memoria richiesta dalla matrice precalcolata (Naive) e dall'accesso on-demand (Lazy) | `tests/benchmark_nystrom.py` (solo Benchmark 1) | tabella a terminale |
| 3–4. Filtro dei margini | Valutare il filtro dei candidati pivot (accuratezza / tempo / celle visitate) | `tests/benchmark_margin_filter_params.py` | `tests/benchmark_margin_plots/2d_*.png` |
| 4b. Delay injection | Simulare una distanza costosa per verificare l'impatto sui tempi | `tests/benchmark_margin_filter_params.py` + ritardo in `PivotTree.py` | heatmap Iris |
| 5. Dataset Covid | Validare il filtro su embedding ad alta dimensionalità | `tests/benchmark_margin_filter_param_covidData.py` | `tests/benchmark_margin_plots/2d_*_CovidDataset.png` |

---

## 0. Ambiente e riproducibilità

- **Directory di lavoro**: tutti gli script vanno lanciati dalla cartella `PivotTree/` (lo script Covid usa il path relativo `./tests/data/new_Covid.joblib`).
- **Dipendenze**: `pip install -r requirements.txt` (in particolare `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `colorama`, `joblib`).
- **Seed**: `random_state=42` per split train/test, PivotTree e cross-validation.
- **Metrica di distanza**: sempre `euclidean`.
- **Hardware**: tutti i tempi sono tempi *wall-clock* della singola macchina di sviluppo, in esecuzione single-thread (`n_jobs=1`). Hanno valore **comparativo** (tra configurazioni dello stesso esperimento) e non assoluto.

```bash
cd PivotTree
python tests/test_profiling.py                         # Fase 1
python tests/benchmark_nystrom.py                      # Fase 2 (memoria Naive vs Lazy)
python tests/benchmark_margin_filter_params.py         # Fasi 3-4 (+ delay injection)
python tests/benchmark_margin_filter_param_covidData.py  # Fase 5
python tests/show_lazy_distance_usage.py               # demo del tracking degli accessi
```

### Configurazione di default del PivotTree rilevante per gli esperimenti

Salvo diversa indicazione, gli esperimenti ereditano questi default del costruttore `PivotTree`:

| Parametro | Default | Effetto sugli esperimenti |
|---|---|---|
| `max_nbr_nodes` | 32 | limita la dimensione dell'albero anche con `max_depth` elevato |
| `approximation` | `True` | se il nodo ha più di `max_samples_approximation` campioni, il pivot discriminativo viene scelto con una `RandomRuleStumpForest` invece che con un singolo stump |
| `n_estimators` | 50 | numero di stump casuali della forest |
| `max_samples_approximation` | 100 | soglia di attivazione della forest |
| `bootstrap` | `False` | ogni stump della forest vede tutte le righe e `ceil(sqrt(n_candidati))` colonne casuali |
| `allow_oblique_splits` | `False` | solo split paralleli agli assi |
| `split_subsample_ratio` | `None` | lo split del nodo usa tutti i campioni |
| `margin_filter_params` | `None` | filtro **disattivato**; passando un dict si attiva e i valori mancanti prendono i default `max_candidates=20`, `keep_ratio=0.60`, `use_relative_distance=False`, `max_evaluations=100` |

---

## 1. Infrastruttura di misura

### 1.1 Accesso lazy e tracciamento delle celle (`distance_methods.py`)

Le strategie usate negli esperimenti implementano l'interfaccia `AbstractPairwiseDistance` (`matrix[rows, cols]` restituisce il blocco `len(rows) × len(cols)`):

- **`NaivePairwiseDistance`** — precalcola la matrice `N×N` completa (modello *eager*, memoria `O(N²)`).
- **`LazyPairwiseDistance`** — non alloca nulla: calcola `pairwise_distances(X[rows], X[cols])` a ogni accesso. Con `track_usage=True` mantiene una maschera booleana `visited_mask` di forma `N×N` in cui ogni cella richiesta viene marcata a `True`.

### 1.2 Viste locali (`DistanceMatrixView` in `PivotTree.py`)

`find_medoids` e `choose_pivot_fast` non leggono direttamente la matrice globale ma una **vista** che rimappa indici locali (nodo/classe/candidati) su indici globali. Creare una vista non calcola nulla: le celle vengono calcolate e marcate solo quando la vista viene indicizzata. Il tracking resta globale anche per viste annidate (verificabile con `tests/show_lazy_distance_usage.py`).

### 1.3 Metriche

Negli esperimenti sul filtro (Fasi 3–5) ogni configurazione produce tre metriche, calcolate dalla funzione `evaluate()`:

| Metrica | Definizione |
|---|---|
| **Accuracy** | `accuracy_score(y_test, pt.predict(X_test))` sul test set |
| **Tempo di fit** | `time.time()` misurato attorno a `pt.fit(X_train, y_train)`; esclude predict e costruzione dell'oggetto distanza |
| **Celle distanze visitate (%)** | `sum(visited_mask) / N_train² × 100` |

Note sulla percentuale di celle visitate:
- è un'**unione** di celle distinte: una cella richiesta più volte in nodi o fasi diverse conta una sola volta;
- il denominatore è la matrice completa del training set (`N_train × N_train`, diagonale inclusa);
- include tutte le fasi del `fit`: ricerca dei medoidi, filtro dei margini (`D_in`, `D_out`, spread), forest/stump di scelta del pivot, fit dello split del nodo;
- per ogni configurazione viene creata una nuova `LazyPairwiseDistance`, quindi la maschera riparte da zero.

---

## 2. Fase 1 — Profiling

**Script**: `tests/test_profiling.py`

### Obiettivo
Capire dove si concentra il costo del `fit` e quanto di questo costo è dovuto all'accesso alla distance matrix.

### Metodo: monkey-patching
Senza modificare il sorgente, lo script sostituisce a runtime tre metodi della classe `PivotTree` con wrapper strumentati:

1. **`ProfiledDistanceMatrix`** — wrapper trasparente attorno alla `LazyPairwiseDistance` che, a ogni `__getitem__`/`pairwise_to`, accumula tempo, numero di chiamate e numero di celle restituite, attribuendoli alla **fase corrente**.
2. **Patch di fase** — `find_medoids`, `choose_pivot_fast` e `_fit_node_split` vengono avvolti da funzioni che impostano la fase (`medoids`, `pivot_select`, `split_fit`) prima di chiamare l'originale e la riportano a `other` al termine. In predict la matrice viene rigenerata con `for_new_data` e le chiamate sono attribuite alla fase `predict`.
3. **`MethodTimer`** — seconda patch che misura il tempo totale (wall-clock) trascorso in ciascun metodo.

Il tempo della "logica interna" di `choose_pivot_fast` si ottiene per differenza:

```
t_forest/stump = t_totale(choose_pivot_fast) − t_accesso_distance_matrix(pivot_select)
```

### Setup
- **Dataset**: Iris, Wine, Breast Cancer, Digits (sklearn) e un dataset sintetico `make_classification` (800 campioni, 100 feature, 5 classi).
- **Preprocessing**: split 70/30 (`random_state=42`) e `StandardScaler` fittato sul train.
- **PivotTree**: `max_depth=4`, `min_samples_leaf=3`, `model_type='clf'`, `pairwise_metric='euclidean'`, `prune_tree=False`, filtro dei margini disattivato.
- **Distanza**: `LazyPairwiseDistance(metric='euclidean', track_usage=True)`.

### Output
Per ogni dataset: tempo per metodo e % sul fit, tabella accessi per fase (tempo, chiamate, celle), dettaglio di `choose_pivot_fast` e una tabella riassuntiva finale. I risultati vengono solo stampati a terminale.

### Risultati (Iris; gli altri dataset si comportano in modo analogo)
- Il **94.8%** del tempo di fit è in `choose_pivot_fast`.
- Di questo, solo l'**1.9%** è accesso alla distance matrix; il **98.1%** è fit della forest/stump.

Ne segue che ridurre gli accessi alla matrice riduce soprattutto la **memoria e il numero di distanze calcolate**, mentre con una distanza economica come l'euclidea il guadagno di tempo sarà limitato. La Fase 4b verifica proprio questo punto.

---

## 3. Fase 2 — Complessità spaziale: Naive vs Lazy

**Script**: `tests/benchmark_nystrom.py` (Benchmark 1, memoria)

### Obiettivo
Mostrare che eliminare il precalcolo della matrice `N×N` rende la memoria indipendente da `N²`.

### Setup
- **Dati**: matrici casuali uniformi `float64`, `D=100`, generate con `np.random.default_rng(42)`.
- **Metodi**: `Naive` (matrice `N×N` precalcolata) e `Lazy` (`track_usage=False`, nessuna allocazione).
- **Misura della memoria**: `tracemalloc`. La memoria è la differenza tra lo snapshot prima e quello dopo la **costruzione** dell'oggetto.
- **Valori di N**: 500, 1000, 3000, 5000, 7500, 10000, 15000, 20000.

Nel `main` è attivo solo il **Benchmark 1 (memoria)**; la tabella con i MB allocati per ogni `N` viene stampata a terminale.

### Risultati
- **Naive** cresce in modo quadratico: circa 3 GB a `N=20000` (`20000² × 8 byte`). A `N=50000`, anche con float a 32 bit, servirebbero circa 10 GB.
- **Lazy** ha un'allocazione praticamente nulla e indipendente da `N`: il carico si sposta dalla RAM alla CPU, perché ogni blocco viene calcolato quando serve.

L'approccio Lazy è quello usato in tutti gli esperimenti successivi.

---

## 4. Fasi 3–4 — Benchmark del filtro dei margini

**Script**: `tests/benchmark_margin_filter_params.py`
**Codice valutato**: `PivotTree._filter_candidates_by_margin` (chiamato da `choose_pivot_fast` per ogni classe del nodo)

### 4.1 Cosa fa il filtro (riassunto operativo)

Per ogni classe `C` del nodo, dati i candidati pivot della classe e i medoidi già calcolati:

1. **Early exit**: se le classi nel nodo sono ≤ 1, se `max_candidates` è `None`/0 o se `n_candidati ≤ max_candidates`, il filtro non si applica.
2. **Subsampling**: se `max_evaluations` è definito e `n_candidati > max_evaluations`, si estraggono `max_evaluations` candidati a caso senza reinserimento.
3. **`D_in`**: distanza media di ogni candidato dai medoidi di `C` (accessi `|med_C| × n_cand`).
4. **`D_out`**: per ogni classe avversaria `A`, distanza media dai medoidi di `A`; si tiene il minimo elemento per elemento (accessi `Σ_A |med_A| × n_cand`).
5. Con `use_relative_distance=True`, le distanze vengono divise per lo *spread* della classe, cioè la distanza media dei suoi punti dai propri medoidi.
6. **Score** `= |D_in − D_out|`. I candidati si ordinano per score crescente e si tengono i primi `n_keep = max(int(n_cand · keep_ratio), min(n_cand, max_candidates))`.

La sottomatrice su cui la forest/stump sceglie il pivot passa da `N_nodo × N_cand` a `N_nodo × N_keep`.

### 4.2 Dataset

| Dataset | N | Feature | Classi | Distribuzione |
|---|---|---|---|---|
| Iris | 150 | 4 | 3 | bilanciata (50/50/50) |
| Wine | 178 | 13 | 3 | leggermente sbilanciata (59/71/48) |
| Breast Cancer | 569 | 30 | 2 | sbilanciata (212 maligni / 357 benigni) |
| Digits | 1797 | 64 | 10 | quasi perfettamente bilanciata |

Tutti i dataset sono caricati da `sklearn.datasets` **senza standardizzazione**.

### 4.3 Protocollo

- **Split**: holdout 70/30 con `train_test_split(test_size=0.3, random_state=42)`, non stratificato. Lo stesso split è usato per tutte le configurazioni di un dataset. **Nessuna cross-validation** nelle grid-search, per ragioni di tempo.
- **PivotTree** (`COMMON_PARAMS`): `max_depth=100`, `min_samples_leaf=3`, `min_samples_split=5`, `pairwise_metric='euclidean'`, `random_state=42`. Gli altri parametri restano ai default della sezione 0; in particolare `max_nbr_nodes=32` resta il vincolo che limita davvero la crescita dell'albero.
- **Distanza**: una nuova `LazyPairwiseDistance(track_usage=True)` per ogni run.
- **Selezione dei dataset**: nel dizionario `DATASETS` si attivano o commentano i dataset da eseguire.

### 4.4 Grid-search 2D

Ogni griglia fa variare **due** parametri, mentre gli altri prendono i default del filtro (sezione 0):

| Griglia | Parametro righe | Parametro colonne | Parametri fissi (default) |
|---|---|---|---|
| **Grid 1** | `keep_ratio` ∈ {0.1, 0.2, 0.4, 0.6, 0.8, 1.0} | `max_candidates` ∈ {2, 5, 10, 20, 40, 80, 150, None} | `max_evaluations=100`, `use_relative_distance=False` |
| **Grid 2** | `keep_ratio` ∈ {0.1, 0.2, 0.4, 0.6, 0.8, 1.0} | `max_evaluations` ∈ {20, 50, 100, 200, None} | `max_candidates=20`, `use_relative_distance=False` |

Come leggere i valori:
- **`max_candidates=None`** disattiva il filtro (early exit). La colonna `None` della Grid 1 è quindi la **baseline senza ottimizzazione**, e anche la cella `keep_ratio=1.0, max_candidates=None`.
- **`max_evaluations=None`** disattiva il subsampling, ma il ranking per score resta attivo.
- Se `max_candidates` supera il numero di campioni per classe nel training (es. `150` su Digits, circa 126 campioni per classe), il filtro non si applica mai e il risultato coincide con la baseline.

Per ogni coppia (griglia, dataset) si esegue un fit+predict per ogni cella (48 run per la Grid 1, 30 per la Grid 2). Le tre matrici di risultati vengono salvate come figura con tre heatmap affiancate (Accuracy, Tempo di fit, Celle visitate):

```
tests/benchmark_margin_plots/2d_keep_ratio_x_max_candidates_<Dataset>.png
tests/benchmark_margin_plots/2d_keep_ratio_x_max_evaluations_<Dataset>.png
```

### 4.5 Rivalutazione della configurazione migliore in CV

Dopo le griglie, `run_best_heatmap_config_with_relative_cv` fa due cose:
1. Per ogni dataset seleziona la configurazione con **accuratezza holdout massima**; a parità di accuratezza sceglie quella con **tempo di fit minore**.
2. La rivaluta con `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` sull'intero dataset, una volta con `use_relative_distance=False` e una con `True`, riportando media ± deviazione standard delle tre metriche e la differenza tra le due varianti.

### 4.6 Test "a parametri estremi"

Per spingere il filtro al limite, le griglie sono state ristrette manualmente alle righe commentate nello script (`keep_ratio ∈ {0.05, 0.10}`, `max_candidates = [2]`), con `max_evaluations=4`:

| Dataset | Configurazione | Accuracy | Celle visitate |
|---|---|---|---|
| Digits | `max_candidates=2`, `keep_ratio=0.05`, `max_evaluations=4` | 0.827 | 15.2% |
| Iris | stessa configurazione | 0.977 | 41.8% |

### 4.7 Lower bound teorico sulle celle visitate

Il filtro riduce i candidati pivot ma non tocca `find_medoids`. Il medoide di una classe richiede tutte le distanze intra-classe, quindi già nel **nodo radice** vengono visitate `Σ_k n_k²` celle. Poiché la metrica conta l'unione delle celle, i nodi figli, che sono sottoinsiemi, non aggiungono celle nuove a questo blocco. Ne segue un limite inferiore alla percentuale visitata:

```
% celle ≥ Σ_k (n_k / N)²      →  vale 1/K con K classi bilanciate
```

| Dataset | Lower bound (distribuzione del dataset) |
|---|---|
| Iris | ≈ 33% |
| Wine | ≈ 34% |
| Breast Cancer | ≈ 53% |
| Digits | ≈ 10% |
| Covid | ≈ 53% |

Con classi bilanciate e numerose l'ottimizzazione ha più margine; con classi sbilanciate il blocco della classe maggioritaria domina. Su Breast Cancer, ad esempio, la percentuale visitata resta ferma a circa il 57% in tutta la Grid 2.

### 4.8 Sintesi dei risultati

- Per ogni dataset esistono **regioni di compromesso** in cui l'accuratezza resta vicina alla baseline e le celle visitate crollano. Su Iris e Wine, dove i cluster sono ben separati, la zona di massima accuratezza coincide quasi con quella di minimi accessi.
- Su **Digits** (Grid 1) la configurazione più aggressiva (`kr=0.1`, `mc=5`) visita il **24.5%** della matrice con accuracy **0.82**, contro 0.840 della baseline (`kr=1.0`, `mc=None`).
- `keep_ratio`, `max_candidates` e `max_evaluations` controllano in modo deterministico la riduzione degli accessi.
- **Il tempo di fit non segue lo stesso andamento degli accessi**. Solo su Digits c'è una correlazione favorevole; su Iris e Wine (Grid 1) non emerge un pattern, su Breast Cancer e Wine (Grid 2) il pattern è sfavorevole. Il motivo è quello visto nel profiling: l'accesso alla matrice pesa circa il 2% del fit, mentre il resto è addestramento degli stump (sklearn, compilato), e l'overhead Python del filtro può superare il tempo risparmiato.

---

## 5. Fase 4b — Delay injection (simulazione di distanze costose)

### Obiettivo
Verificare l'ipotesi che, con una funzione di distanza costosa (Levenshtein, DTW, …), la riduzione degli accessi si traduca anche in una riduzione del tempo di fit.

### Metodo
In `DistanceMatrixView.__getitem__` (`PivotTree.py`) c'è un blocco *stress-test*, normalmente commentato, che introduce un ritardo deterministico proporzionale al numero di celle richieste:

```python
delay_per_distance = 0.0001          # secondi per cella
n_cells = len(global_rows) * len(global_cols)
if n_cells > 0:
    time.sleep(n_cells * delay_per_distance)
```

Per riprodurre l'esperimento:
1. togliere il commento al blocco e impostare il ritardo per cella voluto (nel report il costo simulato è di **1 ms per accesso**; nel sorgente è attualmente `0.0001` s = 0.1 ms);
2. in `benchmark_margin_filter_params.py` lasciare attivo solo `'Iris'` in `DATASETS`;
3. rilanciare lo script con le stesse griglie della sezione 4.4.

A differenza della `visited_mask`, il ritardo viene pagato **a ogni richiesta**, anche per celle già calcolate: simula quindi l'assenza di cache. Si applica solo agli accessi che passano per `DistanceMatrixView`, cioè `find_medoids` e la matrice nodo×candidati di `choose_pivot_fast`. Non si applica agli accessi diretti a `self.distance_matrix` del filtro (`D_in`, `D_out`, spread) e di `_fit_split_full`, che sono però i blocchi più piccoli.

### Risultato
Con il ritardo attivo, la heatmap del tempo di fit di Iris riproduce lo stesso pattern di quella delle celle visitate. Le configurazioni con meno accessi sono anche le più veloci: nelle figure in `tests/benchmark_margin_plots/` si passa da circa 18 s della baseline a circa 6 s con `kr=0.1`, `mc=2`. L'ipotesi è quindi confermata: il guadagno temporale compare quando la distanza domina il costo.

---

## 6. Fase 5 — Benchmark sul dataset Covid (embedding)

**Script**: `tests/benchmark_margin_filter_param_covidData.py`
**Dati**: `tests/data/new_Covid.joblib`

### Dataset
Embedding di frasi ottenuti con il modello **`all-mpnet-base-v2`** (sentence-transformers), salvati con uno split train/test già definito:

| | Campioni | Dimensioni | Classe 0 | Classe 1 |
|---|---|---|---|---|
| Train | 20 915 | 768 | 7 828 (37.4%) | 13 087 (62.6%) |
| Test | 5 229 | 768 | 1 957 (37.4%) | 3 272 (62.6%) |
| **Totale** | **26 144** | | | |

Per contenere i tempi, gli esperimenti del report sono stati eseguiti su un **sottocampione casuale del 30%** delle istanze, mantenendo la distribuzione originale delle classi (stratificato).

### Protocollo
- **PivotTree**: `max_depth=4`, `min_samples_leaf=3`, `min_samples_split=5`, `pairwise_metric='euclidean'`, `random_state=42`.
- **Distanza**: `LazyPairwiseDistance(track_usage=True)`, con metriche identiche alla sezione 1.3.
- **Griglie**:
  - Grid 1: `keep_ratio` ∈ {0.1, 0.2, 0.4, 0.6, 0.8, 1.0} × `max_candidates` ∈ {5, 10, 20, 40, 80, 150}
  - Grid 2: `keep_ratio` ∈ {0.1, 0.2, 0.4, 0.6, 0.8, 1.0} × `max_evaluations` ∈ {20, 50, 100, 200, None}
- Le metriche di ogni cella vengono stampate a terminale e le heatmap salvate come `2d_<p1>_x_<p2>_CovidDataset.png`.
- **Baseline**: sullo stesso sottocampione è stato eseguito il PivotTree **senza filtro** (`margin_filter_params=None`) in **cross-validation a 5 fold**, per confrontare accuratezza e tempi.

### Risultati
- Il picco di accuratezza della Grid 1 si ottiene con **`kr=0.2`, `mc=10`**, che riduce gli accessi al **54.2%** della matrice e registra anche il **tempo di fit più basso** della griglia.
- La versione senza ottimizzazione ha un'accuratezza media **inferiore** al massimo ottenuto con il filtro (0.742) in **tutti e 5 i fold**, e tempi di fit più alti.

---

## 7. Note, limiti e discrepanze note

Si tratta di punti emersi confrontando il report con il codice attuale. Vanno tenuti presenti se si rilanciano gli esperimenti:

1. **Niente CV nelle grid-search**: tutte le heatmap usano un solo holdout 70/30. Solo la configurazione migliore delle Fasi 3–4 e la baseline Covid sono state valutate in CV a 5 fold.
2. **Tempi wall-clock**: profiling e benchmark usano `time.time()`, non il tempo CPU. Differenze di pochi decimi di secondo tra celle adiacenti rientrano nel rumore di misura.
3. **Casualità del subsampling**: `_filter_candidates_by_margin` usa `np.random.choice` sul generatore globale di NumPy, non su un generatore inizializzato con `random_state`. Il generatore globale viene re-inizializzato dalla `RandomRuleStumpForest`, ma il primo subsampling nel nodo radice può variare tra esecuzioni quando `max_evaluations` è attivo.
4. **Figure nel repository vs numeri del report**: le PNG in `tests/benchmark_margin_plots/` sono state rigenerate in momenti diversi e con configurazioni diverse, quindi alcuni valori non coincidono con quelli del report.
   - Le figure di **Iris** (tempi di 6–18 s) sono quelle dell'esperimento di **delay injection**, non del benchmark "pulito".
   - Su **Digits** la figura riporta, per `kr=0.1`, `mc=5`, 18.0% di celle e accuracy 0.8167, contro i 24.5% e 0.82 del report.
   - Nel codice attuale `COMMON_PARAMS` imposta `max_depth=100`, mentre nella versione committata precedente valeva il default `max_depth=4`: è la causa più probabile della differenza.
5. **Delay injection**: il report indica 1 ms per accesso, il sorgente contiene `0.0001` s (0.1 ms). Il valore va impostato esplicitamente prima di rilanciare.
6. **Script Covid rispetto al protocollo descritto**:
   - lo script carica l'intero split del file joblib (20 915 / 5 229) e **non contiene** il sottocampionamento al 30%;
   - la baseline senza filtro in CV a 5 fold **non è presente nel repository**;
   - il dict dei parametri usa la chiave `"use_relative": True`, che **non** corrisponde a `use_relative_distance` e viene quindi ignorata: le griglie girano con `use_relative_distance=False`;
   - gli embedding hanno 768 dimensioni, e nel file la classe maggioritaria è l'etichetta **1** (62.6%).

---

## 8. Conclusioni

- La memoria richiesta dalla distance matrix viene eliminata passando a un accesso **lazy**, che rende l'algoritmo utilizzabile su dataset dove la matrice completa non entrerebbe in RAM.
- Il **filtro geometrico dei margini** (score `|D_in − D_out|` calcolato sui soli medoidi) riduce in modo controllabile le celle visitate, fino al limite inferiore imposto dalla ricerca dei medoidi (`Σ (n_k/N)²`), mantenendo un'accuratezza vicina alla baseline e in alcuni casi superiore (Covid).
- Con la distanza euclidea il guadagno di **tempo** non è sistematico, perché il costo è dominato dal fit degli stump. Quando il calcolo della distanza è costoso, come simulato con la delay injection, la riduzione degli accessi si traduce direttamente in una riduzione del tempo di fit.
