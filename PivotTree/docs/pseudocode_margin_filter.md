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
