# Ricostruzione approssimata da discretizzazione — figure esplicative

Dataset: **Iris** (feature: `sepal length`), 3 classi (setosa, versicolor, virginica), 150 campioni.  
Cut points scelti: **5.5** e **6.5** cm → 3 intervalli.

L'idea centrale è che, dopo la discretizzazione, l'intera informazione utile per addestrare un classificatore univariato si riduce a:
- i **cut point** (confini degli intervalli)
- la **distribuzione di classe** all'interno di ogni intervallo (quanti campioni di ogni classe cadono in quell'intervallo)

Con questi dati si costruisce un **dataset compatto** di pochissime righe (una per ogni coppia `intervallo × classe`), usando i conteggi come `sample_weight`. Il classificatore addestrato su questo dataset compatto è matematicamente equivalente a quello addestrato sull'intero dataset originale (almeno per i modelli basati su statistiche ponderate, come i Decision Tree).

---

## Fig 1 – Distribuzione di y in ogni intervallo

![fig1_distributions](fig1_distributions.png)

Mostra, per ogni intervallo di discretizzazione, quanti campioni di ciascuna classe vi appartengono.

| Intervallo | Setosa | Versicolor | Virginica |
|---|---|---|---|
| `< 5.5` (bin 0) | **45** | 6 | 1 |
| `5.5 – 6.5` (bin 1) | 5 | **35** | 23 |
| `≥ 6.5` (bin 2) | 0 | 9 | **26** |

Questi conteggi sono esattamente i `sample_weight` che verranno passati al classificatore. Ogni intervallo viene rappresentato da un unico **valore rappresentativo** (il midpoint): rispettivamente 5.0, 6.0 e 7.0 cm.  
Il dataset compatto risultante ha **8 righe** (escludendo i conteggi pari a 0) invece di 150.

---

## Fig 2 – Decision Tree (`max_depth=1`): curva P(classe | sepal length)

![fig2_decision_tree](fig2_decision_tree.png)

Confronto diretto tra:
- **Sinistra**: DT addestrato sul dataset completo (150 campioni)
- **Destra**: DT addestrato sul dataset compatto (8 righe + `sample_weight`)

Le due figure mostrano curve di probabilità **identiche**. Questo dimostra la garanzia matematica del metodo: per i Decision Tree (criterio Gini/Entropy ponderato) il compact dataset produce un modello esattamente equivalente.

> Il threshold numerico differisce leggermente (5.45 vs 5.50) perché il DT lo sceglie come midpoint tra i valori rappresentativi del compact dataset — non tra i valori originali. La classificazione e le probabilità risultanti sono però identiche.

---

## Fig 3 – Logistic Regression: curva P(classe | sepal length)

![fig3_logistic_regression](fig3_logistic_regression.png)

Stesso confronto per la Logistic Regression.

Le curve sono **molto simili ma non identiche**: la LR è un modello parametrico sensibile alla distribuzione continua dei dati (non solo ai conteggi per intervallo). La compressione introduce una piccola perdita di informazione sulla forma della distribuzione intra-intervallo.

La forma complessiva delle curve è comunque ben preservata: le regioni di decisione corrispondono agli stessi intervalli, e l'ordinamento delle probabilità è lo stesso. Questo rende l'approssimazione comunque molto utile in pratica.

---

## Fig 4 – Il compact dataset: punti rappresentativi e pesi

![fig4_compact_dataset](fig4_compact_dataset.png)

Visualizzazione sovrapposta di:
- **Punti piccoli traslucidi**: i 150 campioni originali (con jitter verticale per leggibilità)
- **Cerchi grandi**: i punti del compact dataset, con **area proporzionale al peso** (`sample_weight`)

I tre valori rappresentativi (x = 5.0, 6.0, 7.0) sostituiscono tutti i campioni dei rispettivi intervalli. Le linee tratteggiate verticali indicano i cut point (5.5 e 6.5).

Si vede chiaramente come il cerchio `w=45` della setosa nel bin 0 catturi la grande concentrazione di setose in quella zona, e come `w=35` della versicolor nel bin 1 rappresenti il gruppo dominante in quel range.

---

## Come riprodurre

```bash
source .venv/bin/activate
python test_visual.py
```

Le figure vengono salvate nella cartella `figures/`.
