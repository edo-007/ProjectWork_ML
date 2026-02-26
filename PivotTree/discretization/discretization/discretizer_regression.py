"""
discretizer_regression.py
=========================
Binning basato sui quantili per problemi di regressione.

Data una feature continua X (es. distanze dai pivot) e un target continuo y,
questo modulo:

  1. **Binning** — Divide X in ``n_bins`` intervalli usando i quantili
     (equal-frequency), in modo che ogni bin contenga circa lo stesso numero
     di campioni.

  2. **Aggregazione** — Calcola le statistiche sufficienti per ogni bin:
     - conteggio  Ni
     - media del target  ȳi
     - valore rappresentativo di X (punto medio dei bordi del bin)

  3. **Mini-dataset** — Costruisce un dataset sintetico di ``n_bins`` righe
     pronto per essere passato a
     ``DecisionTreeRegressor(max_depth=1).fit(X_mini, y_means, sample_weight=counts)``.

API Pubblica
------------
  quantile_binning(X, y, n_bins=100)
      Vettori grezzi → (X_mini, y_means, counts, bin_edges).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def quantile_binning(
    X: np.ndarray,
    y: np.ndarray,
    n_bins: int = 100,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Binning a quantili + aggregazione per regressione.

    Parametri
    ---------
    X : array-like di shape (n_campioni,)
        Valori della feature continua (es. distanze da un pivot).
    y : array-like di shape (n_campioni,)
        Valori del target continuo.
    n_bins : int, default 100
        Numero desiderato di bin. Il numero effettivo può essere inferiore
        se ci sono meno di ``n_bins`` bordi quantile distinti.

    Restituisce
    -----------
    X_mini : ndarray di shape (n_bin_effettivi, 1)
        Valore rappresentativo della feature per ogni bin (punto medio dei bordi).
    y_means : ndarray di shape (n_bin_effettivi,)
        Media di y per i campioni che cadono in ogni bin.
    counts : ndarray di shape (n_bin_effettivi,)
        Numero di campioni in ogni bin (utilizzabile come ``sample_weight``).
    bin_edges : ndarray di shape (n_bin_effettivi + 1,)
        I bordi degli intervalli (inclusi gli estremi).

    Esempio
    -------
    >>> import numpy as np
    >>> rng = np.random.default_rng(42)
    >>> X = rng.standard_normal(500)
    >>> y = 3.0 * X + rng.standard_normal(500) * 0.5
    >>> X_mini, y_means, counts, edges = quantile_binning(X, y, n_bins=10)
    >>> X_mini.shape
    (10, 1)
    >>> # Pronto per sklearn
    >>> from sklearn.tree import DecisionTreeRegressor
    >>> dt = DecisionTreeRegressor(max_depth=1)
    >>> dt.fit(X_mini, y_means, sample_weight=counts)   # doctest: +SKIP
    """
    X = np.asarray(X, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()

    if X.shape[0] != y.shape[0]:
        raise ValueError(
            f"X e y devono avere la stessa lunghezza, ricevuti {X.shape[0]} e {y.shape[0]}."
        )

    # ── filtra valori non finiti ───────────────────────────────────────
    mask = np.isfinite(X) & np.isfinite(y)
    X, y = X[mask], y[mask]

    if len(X) == 0:
        empty = np.empty((0, 1))
        return empty, np.empty(0), np.empty(0), np.empty(0)

    # ── calcola i bordi dei bin basati sui quantili ───────────────────────
    # np.percentile a quantili equi-spaziati → bin equal-frequency
    percentiles = np.linspace(0, 100, n_bins + 1)
    bin_edges = np.percentile(X, percentiles)

    # Deduplica bordi (può succedere quando molti valori coincidono)
    bin_edges = np.unique(bin_edges)

    # Assicura che i bordi estremi catturino tutto
    bin_edges[0] = X.min()
    bin_edges[-1] = X.max()

    n_actual_bins = len(bin_edges) - 1

    # ── assegna ogni campione a un bin ────────────────────────────────────
    # np.digitize restituisce indici 1-based; clamp a [1, n_actual_bins]
    bin_indices = np.digitize(X, bin_edges, right=False)
    bin_indices = np.clip(bin_indices, 1, n_actual_bins)
    bin_indices -= 1  # → 0-based

    # ── aggregazione per bin ──────────────────────────────────────────────
    X_rep = np.empty(n_actual_bins)
    y_mean = np.empty(n_actual_bins)
    cnt = np.empty(n_actual_bins)

    for b in range(n_actual_bins):
        members = bin_indices == b
        n_b = members.sum()
        cnt[b] = n_b
        if n_b > 0:
            y_mean[b] = y[members].mean()
        else:
            y_mean[b] = 0.0
        # X rappresentativo = punto medio dei bordi del bin
        X_rep[b] = (bin_edges[b] + bin_edges[b + 1]) / 2.0

    # ── rimuovi bin vuoti ─────────────────────────────────────────────────
    non_empty = cnt > 0
    X_rep = X_rep[non_empty]
    y_mean = y_mean[non_empty]
    cnt = cnt[non_empty]

    return X_rep.reshape(-1, 1), y_mean, cnt, bin_edges
