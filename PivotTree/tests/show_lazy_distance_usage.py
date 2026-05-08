"""
Dimostrazione dell'uso di LazyPairwiseDistance con DistanceMatrixView.

Mostra che:
1. creare una view non tocca alcuna cella della mask globale;
2. indicizzare le prime 2 colonne della view marca solo quelle celle globali;
3. creare una sottoview non tocca nulla;
4. indicizzare la sottoview continua a marcare la mask della matrice globale.

Eseguire con:
  python tests/show_lazy_distance_usage.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PivotTree import DistanceMatrixView
from distance_methods import LazyPairwiseDistance


def _count_block(mask, rows, cols):
    return int(mask[np.ix_(rows, cols)].sum())


def main():
    n_samples = 150
    X = np.column_stack(
        (
            np.arange(n_samples, dtype=float),
            (np.arange(n_samples, dtype=float) * 3) % 17,
        )
    )

    lazy_distance = LazyPairwiseDistance(X, metric='euclidean', track_usage=True)

    global_rows = np.arange(n_samples)
    global_cols = np.array([10, 20, 30, 40, 50])
    distance_view = DistanceMatrixView(lazy_distance, global_rows, global_cols)
    print("Creata la view principale.")

    print(f"Nuova ViewMatrix: {int(lazy_distance.visited_mask.sum())} celle accedute")

    _ = distance_view[:, :2]

    print("Indicizzazione delle prime 2 colonne.")
    first_two_cols_global = global_cols[:2]
    
    
    touched_first_access = _count_block(
        lazy_distance.visited_mask, 
        global_rows, 
        first_two_cols_global
    )
    print(f"Elementi segnati come toccati nella mask globale: {touched_first_access} celle.")

    print(
        "Blocco globale coinvolto: "
        f"{len(global_rows)} righe x {len(first_two_cols_global)} colonne : {len(global_rows) * len(first_two_cols_global)} celle."
    )
    print("="*40)

    print("\n\tControllo per sottoview (DistanceMatrixView delle ultime 2 righe) \n")

    nested_row_indices = np.arange(0, n_samples, 5)
    nested_col_indices = np.array([2, 3])
    nested_view = DistanceMatrixView(
        distance_view, 
        nested_row_indices, 
        nested_col_indices
    )

    _ = nested_view[:, :]
    nested_rows_global = global_rows[nested_row_indices]
    nested_cols_global = global_cols[nested_col_indices]

    print(
        "Blocco coinvolto dalla sottoview: "
        f"{len(nested_rows_global)} righe x {len(nested_cols_global)} colonne : {len(nested_rows_global) * len(nested_cols_global)} celle"
    )
    print(f"Totale celle toccate nella mask globale dopo la sottoview: {int(lazy_distance.visited_mask.sum())}")

    print()

if __name__ == "__main__":
    main()
