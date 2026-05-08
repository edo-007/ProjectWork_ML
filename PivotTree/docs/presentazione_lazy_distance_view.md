# Presentazione: LazyPairwiseDistance e DistanceMatrixView

## Obiettivo

Nel progetto PivotTree vengono usati due oggetti strettamente collegati:

1. `LazyPairwiseDistance`
2. `DistanceMatrixView`

Anche se spesso vengono percepiti come "due matrici", in realta' svolgono ruoli diversi:

- `LazyPairwiseDistance` e' il backend globale che sa davvero calcolare le distanze.
- `DistanceMatrixView` e' una vista locale che rimappa indici locali in indici globali.

La separazione tra questi due livelli permette di ottenere contemporaneamente:

- accesso lazy alle distanze,
- riuso della stessa matrice globale in tutto l'albero,
- tracciamento globale delle celle effettivamente toccate,
- slicing locale comodo per i sotto-problemi del PivotTree.

---

## Idea di fondo

L'algoritmo non vuole quasi mai l'intera matrice delle distanze `N x N`.
Vuole invece, di volta in volta, solo piccoli blocchi del tipo:

- punti della classe contro punti della stessa classe,
- punti del nodo contro candidati pivot,
- punti contro medoidi,
- sottoinsiemi ulteriormente ridotti durante bootstrap o subsampling.

Per questo motivo conviene distinguere:

- la matrice globale concettuale delle distanze,
- la vista locale del blocco che in quel momento interessa all'algoritmo.

---

## 1. LazyPairwiseDistance: backend globale

### Che cos'e'

`LazyPairwiseDistance` e' una implementazione dell'interfaccia `AbstractPairwiseDistance`.
Non costruisce in memoria tutta la matrice delle distanze. Quando qualcuno richiede un blocco `[rows, cols]`, estrae le feature corrispondenti e calcola solo quel blocco.

### Responsabilita'

`LazyPairwiseDistance` fa tre cose principali:

1. conserva il dataset globale `X`,
2. calcola le distanze on-demand,
3. opzionalmente tiene traccia delle celle visitate tramite `visited_mask`.

### Come lavora

Quando riceve un accesso come:

```python
distance_matrix[rows, cols]
```

esegue questi passi:

1. prende `X[rows]` e `X[cols]`,
2. forza il risultato a 2D se necessario,
3. aggiorna la `visited_mask` se il tracking e' attivo,
4. calcola `pairwise_distances(subset_A, subset_B)`.

### Vantaggi

- non richiede memoria `O(N^2)` per memorizzare tutta la matrice,
- conta solo gli accessi realmente effettuati,
- mantiene una vista globale del dataset,
- e' ideale per analisi e debugging del costo reale del pivoting.

### Limiti

- se lo stesso blocco viene richiesto molte volte, viene ricalcolato ogni volta,
- il tracking con `visited_mask` richiede comunque una matrice booleana `N x N`,
- non rappresenta una vista locale del problema: lavora sempre nel sistema di indici globale.

---

## 2. DistanceMatrixView: vista locale

### Che cos'e'

`DistanceMatrixView` non calcola distanze da sola.
E' un adattatore che prende:

- una matrice pairwise sottostante,
- un insieme di indici di riga globali,
- un insieme di indici di colonna globali,

e li espone come se fossero una piccola matrice locale.

### Responsabilita'

`DistanceMatrixView` serve a:

1. costruire una sottomatrice logica del problema corrente,
2. permettere all'algoritmo di lavorare con indici locali `0, 1, 2, ...`,
3. tradurre ogni accesso locale in un accesso globale verso il backend.

### Come lavora

Supponiamo di avere:

- `row_indices = [10, 30, 40]`
- `col_indices = [5, 8, 9, 11]`

La view si comporta come una matrice `3 x 4`.

Se il codice chiede:

```python
view[1, 2]
```

la view traduce l'accesso in:

- riga locale `1` -> riga globale `30`
- colonna locale `2` -> colonna globale `9`

e poi inoltra al backend:

```python
distance_matrix[[30], [9]]
```

### Vantaggi

- il codice dei learner puo' lavorare come se avesse una matrice locale normale,
- non viene materializzata tutta la sottomatrice in anticipo,
- gli accessi restano lazy,
- gli accessi restano globalmente tracciabili se il backend sottostante li traccia.

### Limiti

- non memorizza le distanze,
- non possiede una propria `visited_mask`,
- dipende completamente dal backend sottostante per il calcolo reale.

---

## 3. Differenza concettuale tra i due oggetti

La differenza fondamentale e' questa:

- `LazyPairwiseDistance` risponde alla domanda: "come vengono calcolate le distanze?"
- `DistanceMatrixView` risponde alla domanda: "quale blocco locale della matrice globale sto mostrando in questo momento?"

In altri termini:

- `LazyPairwiseDistance` e' il motore,
- `DistanceMatrixView` e' la finestra.

Oppure, se preferisci una metafora diversa:

- `LazyPairwiseDistance` e' l'intero archivio,
- `DistanceMatrixView` e' la cartella locale che seleziona solo i documenti che servono in quel momento.

---

## 4. Flusso completo nel PivotTree

### Fase iniziale: normalizzazione

Durante `fit`, `PivotTree` normalizza `distance_matrix` a un oggetto `AbstractPairwiseDistance`.
Quindi il resto dell'algoritmo parla sempre con la stessa interfaccia.

Questo significa che il tree puo' usare sempre lo stesso pattern logico:

1. backend pairwise globale,
2. view locale del sotto-problema,
3. accessi reali delegati al backend.

### Schema generale

```text
Dataset globale X
        |
        v
LazyPairwiseDistance
        |
        v
DistanceMatrixView del nodo / della classe / dei candidati
        |
        v
Learner o metodo locale
        |
        v
Accessi globali segnati nella visited_mask
```

---

## 5. Uso in find_medoids

### Obiettivo della fase

`find_medoids` deve trovare, per ogni classe presente nel nodo, il punto piu' centrale, cioe' quello con somma minima delle distanze rispetto agli altri punti della stessa classe.

### Come usa le due strutture

Per ogni classe:

1. seleziona gli indici globali dei punti della classe,
2. costruisce una `DistanceMatrixView` quadrata classe-vs-classe,
3. legge le righe della view per sommare le distanze,
4. sceglie il minimo.

### Perche' e' utile la view qui

La view permette di trattare il blocco classe-vs-classe come una piccola matrice locale, ma senza perdere il riferimento alla matrice globale.

### Effetto sul tracking

Quando `find_medoids` accede a una riga della view, la view traduce quell'accesso in indici globali e chiama il backend.
Se il backend e' una `LazyPairwiseDistance` con tracking attivo, quelle celle vengono marcate nella `visited_mask` globale.

Quindi:

- `find_medoids` contribuisce alla mask globale,
- le celle vengono registrate con coordinate del dataset originale,
- non viene creata una mask separata locale alla classe.

---

## 6. Uso in choose_pivot_fast

### Obiettivo della fase

`choose_pivot_fast` seleziona, per ogni classe del nodo, i pivot discriminativi.
Questi sono candidati che producono buoni split quando vengono usati come colonne della matrice delle distanze verso i campioni del nodo.

### Come usa le due strutture

Per ogni classe:

1. seleziona i candidati pivot,
2. opzionalmente filtra i candidati con il margin filter,
3. costruisce una `DistanceMatrixView` nodo-vs-candidati,
4. passa la view al learner,
5. il learner fa slicing, bootstrap, selezione di colonne e fit,
6. ogni richiesta reale viene tradotta in accessi globali al backend.

### Perche' la view e' ancora piu' importante qui

In `choose_pivot_fast` il blocco locale puo' essere grande, ma il learner spesso non legge tutto subito. Puo' leggere solo sottoinsiemi di righe e colonne durante il proprio processo interno.

Usare `DistanceMatrixView` consente di:

- evitare la materializzazione anticipata dell'intera matrice nodo-vs-candidati,
- lasciare che il learner richieda solo i blocchi che gli servono davvero,
- mantenere il tracking globale sulle celle effettivamente usate.

### Accessi tracciati anche nel filtro di margine

Se il margin filter e' attivo, `choose_pivot_fast` fa accessi ulteriori alla matrice per:

- `D_in`,
- `D_out`,
- eventuale `spread`.

Anche questi accessi passano dal backend globale, quindi finiscono nella stessa `visited_mask`.

### Pseudocodice del filtro basato su `D_in` e `D_out`

Il filtro viene eseguito prima di costruire la `DistanceMatrixView` nodo-vs-candidati finale.
Il suo scopo e' scartare i candidati troppo interni alla classe e mantenere quelli piu' vicini al confine decisionale.

L'idea e' la seguente:

- `D_in` misura quanto ogni candidato e' vicino ai medoidi della propria classe,
- `D_out` misura quanto ogni candidato e' vicino alla classe avversaria piu' vicina,
- se `|D_in - D_out|` e' piccolo, il candidato e' vicino al confine e viene tenuto,
- se `|D_in - D_out|` e' grande, il candidato e' molto piu' interno a una classe e puo' essere scartato.

```text
FILTER_CANDIDATES_BY_MARGIN(candidate_idxs, class_label, medoids):

        if ci sono pochi candidati:
                return candidate_idxs

        per ogni candidato:
                D_in <- distanza dalla propria classe
                D_out <- distanza dalla classe avversaria piu' vicina
                score <- abs(D_in - D_out)

        ordina i candidati per score crescente

        tieni i candidati con score piu' basso
        return candidati_filtrati
```

In forma ancora piu' intuitiva:

```text
per ogni candidato:
        se e' vicino alla propria classe ma anche vicino a una classe avversaria:
                e' vicino al confine -> lo tengo

        se e' molto piu' vicino alla propria classe che alle altre:
                e' interno alla classe -> posso scartarlo
```

Dal punto di vista degli accessi alla matrice, il filtro tocca questi blocchi:

- un blocco per `D_in`: `target_medoids x candidate_idxs`,
- un blocco per ogni classe avversaria in `D_out`: `adv_medoids x candidate_idxs`,
- opzionalmente un blocco per ogni `spread`: `medoid_idxs x class_points`.

Quindi il filtro `D_in / D_out` non e' solo un passaggio logico di ranking, ma e' una fase che contribuisce davvero agli accessi globali registrati dal backend `LazyPairwiseDistance`.

---

## 7. Perche' il tracking resta globale anche con le sottoview

Uno dei punti piu' importanti del design e' che anche una view costruita sopra un'altra view continua a rimappare fino agli indici globali finali.

Questo significa che:

- la view principale puo' rappresentare un blocco del nodo,
- una sottoview puo' rappresentare un blocco ancora piu' piccolo,
- ma la `visited_mask` della `LazyPairwiseDistance` continua a segnare celle globali della matrice originale.

In altre parole, il sistema di coordinate non si perde mai.

Questo e' esattamente cio' che mostra lo script dimostrativo `tests/show_lazy_distance_usage.py`:

- creare una view non segna nulla,
- indicizzare la view marca solo il blocco globale richiesto,
- creare una sottoview non segna nulla,
- indicizzare la sottoview continua a marcare la mask globale.

---

## 8. Vantaggi architetturali della separazione backend/view

La separazione tra `LazyPairwiseDistance` e `DistanceMatrixView` porta vantaggi concreti.

### 8.1 Chiarezza dei ruoli

- il backend calcola,
- la view rimappa,
- il learner decide cosa leggere.

### 8.2 Efficienza

Non viene materializzata in anticipo ogni sottomatrice intermedia.
Si paga solo per i blocchi effettivamente richiesti.

### 8.3 Tracciamento corretto

La `visited_mask` e' unica e globale.
Non ci sono tante mask locali difficili da ricostruire o fondere.

### 8.4 Modularita'

Lo stesso `DistanceMatrixView` puo' lavorare sopra backend diversi:

- `LazyPairwiseDistance`,
- `NaivePairwiseDistance`,
- `PrecomputedPairwiseDistance`,
- `NystromLazySimilarity`.

Il codice del PivotTree resta quindi piu' uniforme.

---

## 9. Cosa non bisogna confondere

### Errore concettuale comune 1

Pensare che `DistanceMatrixView` sia una nuova matrice delle distanze.

Non lo e'. E' solo una vista logica sopra una matrice pairwise gia' esistente.

### Errore concettuale comune 2

Pensare che creare la view equivalga a leggere la matrice.

Non e' cosi'. La view prepara solo il mapping degli indici. Le celle vengono toccate solo quando qualcuno indicizza davvero la view.

### Errore concettuale comune 3

Pensare che gli accessi alla sottoview vengano registrati in coordinate locali.

Non succede. La registrazione resta globale perche' la catena di mapping termina sempre nel backend globale.

---

## 10. Riassunto finale

`LazyPairwiseDistance` e `DistanceMatrixView` non sono due alternative, ma due livelli complementari.

- `LazyPairwiseDistance` e' il livello di calcolo e tracking globale.
- `DistanceMatrixView` e' il livello di rappresentazione locale del sotto-problema.

Nel PivotTree il loro uso combinato permette di:

- lavorare su blocchi locali piccoli,
- evitare materializzazioni inutili,
- delegare il calcolo solo quando serve,
- sapere con precisione quali celle globali sono state realmente usate,
- riusare la stessa infrastruttura sia in `find_medoids` sia in `choose_pivot_fast`.

In breve:

- senza `LazyPairwiseDistance` mancherebbe il backend lazy e il tracking globale;
- senza `DistanceMatrixView` mancherebbe una rappresentazione locale comoda dei blocchi del problema;
- insieme forniscono la base operativa con cui il PivotTree accede alla matrice delle distanze in modo efficiente, tracciabile e coerente.