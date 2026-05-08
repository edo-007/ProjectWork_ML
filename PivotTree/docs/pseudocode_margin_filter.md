# Selezione Pivot Discriminativi: Pseudocodice

## Contesto

Per ogni nodo dell'albero, `choose_pivot_fast` seleziona un **pivot discriminativo**
per ciascuna classe presente. Un pivot discriminativo è il punto della classe che,
usato come riferimento per le distanze, massimizza l'impurity gain nella partizione.

La ricerca avviene addestrando un Decision Stump su una matrice di distanze dove:
- **Righe** = tutti i punti del nodo
- **Colonne** = candidati pivot (punti della classe corrente)

Lo Stump sceglie la **colonna** (= candidato) che produce il miglior split.

---

## Algoritmo SENZA filtro

```
CHOOSE_PIVOT_FAST(idx_iter, y):

    per ogni classe C nel nodo:

        candidati ← punti di idx_iter con etichetta C
        N_nodo    ← |idx_iter|
        N_cand    ← |candidati|

        ┌─────────────────────────────────────────────────┐
        │  sub_matrix ← distance_matrix[idx_iter, candidati]        
        │  shape: (N_nodo × N_cand)                       
        │                                                 
        │  Accessi matrice: N_nodo × N_cand               
        │  Es: 398 × 270 = 107.460 celle                  
        └─────────────────────────────────────────────────┘

        stump ← addestra DecisionStump(sub_matrix, y[idx_iter])
        pivot_C ← candidati[colonna scelta dallo stump]

    return tutti i pivot selezionati
```

**Costo totale per classe**: `N_nodo × N_cand` accessi alla matrice distanze.

---

## Algoritmo CON filtro (margin filter)

```
CHOOSE_PIVOT_FAST(idx_iter, y, medoids, y_medoids):

    per ogni classe C nel nodo:

        candidati ← punti di idx_iter con etichetta C
        N_nodo    ← |idx_iter|
        N_cand    ← |candidati|

        ┌─── FASE 0: Early exit ──────────────────────────┐
        │  se N_cand ≤ max_candidates:                     │
        │      salta il filtro, usa tutti i candidati      │
        └──────────────────────────────────────────────────┘

        ┌─── FASE 1: Subsampling (opzionale) ─────────────┐
        │  se max_evaluations ≠ None e N_cand > max_eval:  │
        │      candidati ← campiona max_eval da candidati  │
        │      N_cand ← max_evaluations                    │
        │                                                  │
        │  Accessi matrice: 0 (solo selezione indici)      │
        └──────────────────────────────────────────────────┘

        ┌─── FASE 2: Calcolo D_in ────────────────────────┐
        │  med_C ← medoidi della classe C                  │
        │  D_in  ← media(distance_matrix[med_C, candidati])│
        │                                                  │
        │  Accessi matrice: |med_C| × N_cand               │
        │  Es: 1 × 100 = 100 celle                        │
        └──────────────────────────────────────────────────┘

        ┌─── FASE 3: Calcolo D_out ───────────────────────┐
        │  D_out ← [+∞, +∞, ..., +∞]      (lungo N_cand)  │
        │                                                  │
        │  per ogni classe avversaria A ≠ C:               │
        │      med_A ← medoidi della classe A              │
        │      d_A ← media(distance_matrix[med_A, candidati])
        │      D_out ← min(D_out, d_A)   (elemento per el.)
        │                                                  │
        │  Accessi matrice: Σ_A |med_A| × N_cand           │
        │  Es: 1 × 100 = 100 celle (caso 2 classi)        │
        └──────────────────────────────────────────────────┘

        ┌─── FASE 4: Ranking e taglio ────────────────────┐
        │  score ← |D_in - D_out|                         │
        │                                                  │
        │  score ≈ 0  → punto sul confine (TENERE)         │
        │  score >> 0 → punto lontano dal confine (SCARTARE)
        │                                                  │
        │  ordina candidati per score crescente            │
        │  N_keep ← max(N_cand × keep_ratio, max_candidates)
        │  candidati ← primi N_keep candidati              │
        │                                                  │
        │  Accessi matrice: 0 (solo aritmetica array)      │
        └──────────────────────────────────────────────────┘

        ┌─── sub_matrix RIDOTTA ──────────────────────────┐
        │  sub_matrix ← distance_matrix[idx_iter, candidati]        
        │  shape: (N_nodo × N_keep)    ← molto più piccola!
        │                                                  │
        │  Accessi matrice: N_nodo × N_keep                │
        │  Es: 398 × 60 = 23.880 celle                    │
        └──────────────────────────────────────────────────┘

        stump ← addestra DecisionStump(sub_matrix, y[idx_iter])
        pivot_C ← candidati[colonna scelta dallo stump]

    return tutti i pivot selezionati
```

## Subsampling Globale vs Subsampling Locale

Il campionamento usato qui **non** è un subsampling globale del dataset fatto prima di costruire l'albero.
È invece un **subsampling locale**, eseguito dinamicamente **dentro il singolo nodo** e solo quando il numero di candidati è troppo grande.

In pratica:

- nel subsampling globale si riduce il dataset una volta per tutte, prima del training;
- qui invece il nodo mantiene tutti i suoi campioni, e il campionamento serve solo a ridurre il numero di **candidati pivot** da valutare in quella fase.

Questo significa che, se un nodo contiene `N` campioni, tutti e `N` continueranno comunque a essere usati dal taglio finale e a contribuire alla crescita dell'albero.
Il campionamento estrae soltanto un sottoinsieme di candidati, per esempio `500`, da usare come **sonde** per la ricerca iniziale.

Per questo motivo si può interpretare questo passaggio come un **subsampling informato**:

- non serve a scartare dati dal modello;
- serve a limitare il costo della ricerca preliminare;
- lascia poi all'albero la selezione finale "di fino" sul sottoinsieme più promettente.

In altre parole, il filtro non sostituisce la ricerca del pivot discriminativo, ma la rende più efficiente facendo una prima scrematura locale dei candidati meno utili.

## Significato dei parametri

- `max_candidates` (intero, default = `20`): definisce la soglia sotto la quale il filtro viene bypassato. Se per una classe il numero di candidati è `<= max_candidates`, l'algoritmo restituisce direttamente tutti i candidati senza calcolare `D_in` e `D_out`. Inoltre, quando il filtro è attivo, `max_candidates` funge anche da soglia minima di sopravvivenza: dopo il ranking finale, il numero di candidati tenuti è `max(int(n_candidates * keep_ratio), min(n_candidates, max_candidates))`.

- `keep_ratio` (float, default = `0.60`): è la quota di candidati da mantenere dopo il ranking per `boundary_score`. I candidati vengono ordinati per `|D_in - D_out|` crescente e si conservano i primi, cioè quelli più vicini al margine. Non è quindi una soglia assoluta, ma una frazione dinamica applicata al numero di candidati effettivamente valutati in quel nodo.

- `use_relative_distance` (booleano, default = `False`): se attivato, `D_in` e `D_out` non vengono confrontati in termini di distanza assoluta, ma vengono normalizzati tramite lo `spread` della rispettiva classe, calcolato come distanza media dei punti della classe dai propri medoidi. Questo rende il confronto più stabile quando classi diverse hanno dispersioni molto diverse.

- `max_evaluations` (intero oppure `None`, default = `100`): è il tetto massimo al numero di candidati effettivamente valutati dal filtro in un nodo. Se il numero di candidati supera questa soglia, viene eseguito un campionamento casuale uniforme senza rimpiazzo e solo quel sottoinsieme viene usato per il calcolo di `D_in` e `D_out`. Questo non rende il costo totale `O(1)` in senso stretto, perché il costo dipende ancora dal numero di medoidi/classi e dalla successiva costruzione della `sub_matrix`; però limita il costo del filtro rispetto al numero originario di candidati.

---

## Confronto costi (esempio: BreastCancer, 2 classi, 398 punti, 270 cand.)

```
                           SENZA FILTRO         CON FILTRO (default)
                           ────────────         ────────────────────
max_evaluations = —             —               100 (subsample)
Costo filtro (D_in)             0               1 × 100 =     100
Costo filtro (D_out)            0               1 × 100 =     100
                           ────────────         ────────────────────
Candidati superstiti          270               max(60, 20) =   60
Costo sub_matrix        398 × 270 =        398 × 60  =
                         107.460              23.880
                           ────────────         ────────────────────
TOTALE ACCESSI            107.460              24.080

Risparmio:                                     ≈ 78%
```

---

## Intuizione geometrica

```
    Classe A (●)                    Classe B (■)

        ●                               ■
       ● ●                            ■ ■
      ● ● ●    ← lontani dal       ■ ■ ■
     ● ● ● ●     confine          ■ ■ ■ ■
    ● ● ● ● ●                    ■ ■ ■ ■ ■
     ● ◆ ● ●    medoid A          ■ ◆ ■ ■    medoid B
      ●   ● ●                      ■   ■ ■
        ● ●                          ■ ■
    - - ● ● - - - - - ■ ■ - - -      confine
          ↑             ↑
        D_in ≈ D_out   D_in ≈ D_out
        score ≈ 0       score ≈ 0
        → TENUTI        → TENUTI

I punti interni (score alto) vengono scartati.
I punti sul confine (score ≈ 0) sono i più informativi
per lo Stump, perché separano meglio le classi.
```
