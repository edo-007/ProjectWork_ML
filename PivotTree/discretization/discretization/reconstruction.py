"""
reconstruction.py
=================
Ricostruzione approssimata dell'input a partire dalla discretizzazione.

Dati i cut point di una feature numerica discretizzata e la distribuzione
delle classi all'interno di ogni intervallo, questo modulo fornisce utilità
per costruire un *dataset compatto* (X_mini, y_mini, weights) che è
matematicamente equivalente al dataset originale per qualsiasi classificatore
che supporti ``sample_weight`` (es. DecisionTreeClassifier, LogisticRegression,
GradientBoostingClassifier di scikit-learn, …).

Idea chiave
-----------
Dopo la discretizzazione di una colonna x con cut point [c1, c2, …, ck]
si ottengono k+1 intervalli. Per ogni intervallo conosciamo:
  - un valore rappresentativo (es. il punto medio o il cut point stesso)
  - il numero di campioni appartenenti a ciascuna classe in quell'intervallo

Invece di ricostruire l'intero dataset originale, costruiamo un piccolo dataset
con una riga *per ogni coppia (intervallo, classe)*, usando il conteggio come
sample_weight.  Un criterio Gini pesato calcolerà esattamente le stesse soglie
di split che si otterrebbero sui dati originali.

API Pubblica
------------
  get_interval_distributions(X_col, y, cut_points, ...)
      Calcola le distribuzioni di classe per ogni intervallo dai dati grezzi.

  build_compact_dataset(cut_points, distributions, strategy='midpoint')
      Trasforma (cut_points, distributions) in (X_mini, y_mini, weights).

  reconstruct_from_column(X_col, y, cut_points, ...)
      Helper one-shot: dati grezzi → dataset compatto.
"""

from __future__ import annotations

from typing import List, Dict, Literal, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Passo 1 – calcolo delle distribuzioni dai dati grezzi
# ---------------------------------------------------------------------------

def get_interval_distributions(
    X_col: np.ndarray,
    y: np.ndarray,
    cut_points: List[float],
    *,
    classes: np.ndarray | None = None,
) -> Tuple[List[float], List[Dict[int, int]]]:
    """Calcola la distribuzione di classe per-intervallo di una singola colonna numerica.

    Parametri
    ---------
    X_col : array-like di shape (n_campioni,)
        Valori della colonna feature (1-D).
    y : array-like di shape (n_campioni,)
        Etichette di classe (intere o convertibili a intero).
    cut_points : lista di float
        Cut point interni ordinati che definiscono i bin.
        ``len(cut_points)`` intervalli saranno creati, più uno su ogni lato,
        per un totale di ``len(cut_points) + 1`` bin.
    classes : array-like, opzionale
        Lista esplicita dei valori di classe. Se *None* vengono usati i valori
        unici di *y*. Passare questo parametro quando si vuole garantire un
        ordine fisso anche per classi assenti da un particolare intervallo.

    Restituisce
    -----------
    cut_points : lista di float
        Gli stessi cut_points passati in input (restituiti per comodità).
    distributions : lista di dict  {valore_classe: conteggio}
        Un dizionario per intervallo (len = len(cut_points) + 1).
        Ogni classe nota appare come chiave, anche se il suo conteggio è 0.
    """
    X_col = np.asarray(X_col, dtype=float).ravel()
    y = np.asarray(y).ravel()
    cut_points = sorted(cut_points)

    if classes is None:
        classes = np.unique(y)
    else:
        classes = np.asarray(classes)

    # np.digitize assegna ogni valore a un indice di bin (0-based dopo il -1)
    # bin_idx = 0 significa x < cut_points[0]
    # bin_idx = j significa cut_points[j-1] <= x < cut_points[j]
    # bin_idx = k significa x >= cut_points[-1]
    bin_indices = np.digitize(X_col, cut_points)  # valori in [0, n_intervalli-1]

    n_intervals = len(cut_points) + 1
    distributions: List[Dict[int, int]] = []

    for b in range(n_intervals):
        mask = bin_indices == b
        y_in_bin = y[mask]
        dist: Dict[int, int] = {}
        for c in classes:
            dist[int(c)] = int(np.sum(y_in_bin == c))
        distributions.append(dist)

    return list(cut_points), distributions


# ---------------------------------------------------------------------------
# Passo 2 – costruzione del dataset compatto (X_mini, y_mini, weights)
# ---------------------------------------------------------------------------

def build_compact_dataset(
    cut_points: List[float],
    distributions: List[Dict[int, int]],
    *,
    strategy: Literal['midpoint', 'left_cut', 'right_cut', 'cut_point'] = 'midpoint',
    left_extension: float = 1.0,
    right_extension: float = 1.0,
    drop_zero_weights: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Costruisce un dataset compatto pesato da cut point + distribuzioni per-intervallo.

    Ogni intervallo è rappresentato da un singolo *valore rappresentativo*
    (vedi ``strategy``). Per ogni coppia (intervallo, classe) viene emessa una
    riga il cui ``sample_weight`` è uguale al conteggio di quella classe
    in quell'intervallo.

    Parametri
    ---------
    cut_points : lista di float
        Valori di confine interni ordinati (lunghezza k → k+1 intervalli).
    distributions : lista di dict  {etichetta_classe: conteggio}
        Un dizionario per intervallo (lunghezza deve essere ``len(cut_points) + 1``).

    strategy : {'midpoint', 'left_cut', 'right_cut', 'cut_point'}
        Come scegliere il valore rappresentativo (rep) per ogni intervallo.

        Dato un esempio con cut_points = [c1, c2, c3] e 4 intervalli:

        ::

            asse x:   ──────|─────────|─────────|──────
                            c1        c2        c3

        - ``'midpoint'``: punto medio tra i due bordi dell'intervallo.
          Gli intervalli estremi si estendono di ``left/right_extension``
          oltre il primo/ultimo cut point.

          ::

            ext ◄-----►              ext: left_extension / right_extension
              ──|──•──|─────•─────|─────•─────|──•──|──
                   ▲  c1    ▲     c2    ▲    c3  ▲
                  rep      rep         rep      rep
        intrvl:    0        1           2        3

        - ``'left_cut'``: bordo sinistro dell'intervallo.
          L'intervallo più a sinistra (illimitato) usa
          ``cut_points[0] - left_extension``.

          ::

              ──•──────|•────────|•────────|•─────────
                ▲       ▲         ▲         ▲
               rep     rep       rep       rep
            (c1-ext)   c1        c2        c3

        - ``'right_cut'``: bordo destro dell'intervallo.
          L'intervallo più a destra (illimitato) usa
          ``cut_points[-1] + right_extension``.

          ::

              ────────•|────────•|────────•|───────•──
                      ▲         ▲         ▲        ▲
                     rep       rep       rep      rep
                      c1       c2        c3    (c3+ext)

        - ``'cut_point'``: il cut point più vicino dell'intervallo (bordo
          destro per tutti tranne l'ultimo, che usa il bordo sinistro).
          Posiziona il rappresentativo esattamente su un cut point, dando
          ai classificatori la migliore possibilità di riprodurre la stessa
          soglia di split dei dati originali.

          ::

              ─────────•────────•────────•─────────
                       ▲        ▲        ▲
                      rep      rep      rep
                       c1       c2       c3
          (gli intervalli estremi collassano sul cut point adiacente)

    left_extension : float
        Estensione usata per l'intervallo illimitato più a sinistra.
        Rappresentativo = ``cut_points[0] - left_extension``.
    right_extension : float
        Estensione usata per l'intervallo illimitato più a destra.
        Rappresentativo = ``cut_points[-1] + right_extension``.
    drop_zero_weights : bool
        Se *True* (default) le righe con peso == 0 vengono rimosse,
        mantenendo il dataset il più piccolo possibile.

    Restituisce
    -----------
    X_mini : ndarray di shape (n_righe, 1)
        Valori rappresentativi della feature.
    y_mini : ndarray di shape (n_righe,)
        Etichette di classe.
    weights : ndarray di shape (n_righe,)
        Pesi dei campioni (interi non negativi).

    Esempio
    -------
    >>> cut_points = [1.2, 4.5, 8.0]
    >>> distributions = [
    ...     {0: 10, 1: 3, 2: 1},   # intervallo (-inf, 1.2)
    ...     {0:  0, 1: 1, 2: 7},   # intervallo [1.2, 4.5)
    ...     {0:  5, 1: 0, 2: 2},   # intervallo [4.5, 8.0)
    ...     {0:  2, 1: 1, 2: 0},   # intervallo [8.0, +inf)
    ... ]
    >>> X_mini, y_mini, weights = build_compact_dataset(cut_points, distributions)
    """
    cut_points = sorted(cut_points)
    n_intervals = len(cut_points) + 1

    if len(distributions) != n_intervals:
        raise ValueError(
            f"Expected {n_intervals} distributions for {len(cut_points)} cut "
            f"points, got {len(distributions)}."
        )

    # Costruisci i bordi degli intervalli: [−∞, c0, c1, …, ck, +∞]
    boundaries = [-np.inf] + list(cut_points) + [np.inf]

    X_rows: List[float] = []
    y_rows: List[int] = []
    w_rows: List[int] = []

    for i in range(n_intervals):
        lo, hi = boundaries[i], boundaries[i + 1]

        # --- valore rappresentativo ---
        if strategy == 'midpoint':
            # Punto medio tra i due bordi; estende i lati illimitati.
            lo_finite = lo if np.isfinite(lo) else (hi - left_extension)
            hi_finite = hi if np.isfinite(hi) else (lo + right_extension)
            rep = (lo_finite + hi_finite) / 2.0
        elif strategy == 'left_cut':
            # Usa il bordo SINISTRO di questo intervallo.
            # L'intervallo più a sinistra non ha bordo sinistro finito → sposta a sinistra.
            if np.isfinite(lo):
                rep = lo
            else: rep = hi - left_extension
        elif strategy == 'right_cut':
            # Usa il bordo DESTRO di questo intervallo.
            # L'intervallo più a destra non ha bordo destro finito → sposta a destra.
            if np.isfinite(hi):
                rep = hi
            else: rep = lo + right_extension
        elif strategy == 'cut_point':
            # Posiziona il rappresentativo sul cut point più vicino:
            #   - tutti tranne l'ultimo intervallo → bordo destro (= cut point)
            #   - ultimo intervallo → bordo sinistro (= cut point)
            # Se non c'è un cut point finito sul lato rilevante, usa l'estensione.
            if i < n_intervals - 1 and np.isfinite(hi):   # usa bordo destro
                rep = hi
            elif np.isfinite(lo):                          # usa bordo sinistro
                rep = lo
            elif np.isfinite(hi):                          # intervallo singolo, caso limite
                rep = hi - left_extension
            else: rep = 0.0                                  # caso degenere
        else:
            raise ValueError(f"Strategia sconosciuta: {strategy!r}")

        dist = distributions[i]
        for cls_label, cnt in dist.items():
            if drop_zero_weights and cnt == 0:
                continue
            X_rows.append(rep)
            y_rows.append(int(cls_label))
            w_rows.append(int(cnt))

    X_mini = np.array(X_rows, dtype=float).reshape(-1, 1)
    y_mini = np.array(y_rows, dtype=int)
    weights = np.array(w_rows, dtype=float)

    return X_mini, y_mini, weights


# ---------------------------------------------------------------------------
# Passo 3 – helper one-shot di convenienza
# ---------------------------------------------------------------------------

def reconstruct_from_column(
    X_col: np.ndarray,
    y: np.ndarray,
    cut_points: List[float],
    *,
    classes: np.ndarray | None = None,
    strategy: Literal['midpoint', 'left_cut', 'right_cut', 'cut_point'] = 'midpoint',
    left_extension: float = 1.0,
    right_extension: float = 1.0,
    drop_zero_weights: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Helper one-shot: colonna grezza + y → dataset compatto pesato.

    Combina :func:`get_interval_distributions` e
    :func:`build_compact_dataset`.

    Parametri
    ---------
    X_col, y, cut_points, classes
        Vedi :func:`get_interval_distributions`.
    strategy, left_extension, right_extension, drop_zero_weights
        Vedi :func:`build_compact_dataset`.

    Restituisce
    -----------
    X_mini, y_mini, weights
        Vedi :func:`build_compact_dataset`.
    """
    cp, dists = get_interval_distributions(
        X_col, y, cut_points, classes=classes
    )
    return build_compact_dataset(
        cp, dists,
        strategy=strategy,
        left_extension=left_extension,
        right_extension=right_extension,
        drop_zero_weights=drop_zero_weights,
    )
