
"""
Studio parametrico di _filter_candidates_by_margin.

Analizza l'impatto di max_candidates, keep_ratio, max_evaluations e
use_relative_distance su accuratezza, tempo di fit e celle visitate
della matrice delle distanze.

Genera:
  - Grafici 1D: una metrica al variare di un singolo parametro (per dataset)
  - Grafici 2D (heatmap): metriche al variare di due parametri contemporaneamente

Eseguire con:  python tests/benchmark_margin_filter_params.py
Dalla directory: PivotTree/
"""

import time
import joblib
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')          # backend non-interattivo

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from sklearn.datasets import load_iris, load_wine, load_breast_cancer, load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from PivotTree import PivotTree
from distance_methods import LazyPairwiseDistance

# ═══════════════════════════════════════════════════════════════
# CONFIGURAZIONE
# ═══════════════════════════════════════════════════════════════

def load_embeddings(embeddings_file):
    """
    Carica gli embeddings da file.
    
    Args:
        embeddings_file (str): Percorso del file degli embeddings
        
    Returns:
        dict: Dictionary contenente gli embeddings, None se il caricamento fallisce
    """
    print(f"Caricamento embedding da: {embeddings_file}")
    
    embeddings = joblib.load(embeddings_file)
    
    # Verifica integrità
    required_keys = ['X_train', 'X_test', 'y_train', 'y_test']
    if all(key in embeddings for key in required_keys):
        print(f"Embedding caricati correttamente!")
        
        if 'metadata' in embeddings:
            print("\nMetadati embedding:")
            for key, value in embeddings['metadata'].items():
                print(f"  {key}: {value}")
        
        return embeddings



def update_progress_bar(prefix, current, total, width=28):
    """Stampa una progress bar testuale sulla stessa riga."""
    filled = int(width * current / max(total, 1))
    bar = '#' * filled + '-' * (width - filled)
    print(f'\r{prefix} [{bar}] {current}/{total}', end='', flush=True)
    if current >= total:
        print()



COMMON_PARAMS = dict(
    max_depth=4,
    min_samples_leaf=3,
    min_samples_split=5,
    pairwise_metric='euclidean',
    random_state=42,
)

OUT_DIR = os.path.join(os.path.dirname(__file__), 'benchmark_margin_plots')

GRID_2D = {
    ('keep_ratio', 'max_candidates'): {
        'keep_ratio':     [0.10, 0.20, 0.40, 0.60, 0.80, 1.0],
        'max_candidates': [5, 10, 20, 40, 80, 150],
    },
    ('keep_ratio', 'max_evaluations'): {
        'keep_ratio':      [0.10, 0.20, 0.40, 0.60, 0.80, 1.0],
        'max_evaluations': [20, 50, 100, 200, None],
    },
}

METRIC_LABELS = {
    'accuracy': 'Accuracy',
    'time':     'Tempo di fit (s)',
    'dist_pct': 'Celle distanze visitate (%)',
}

# ═══════════════════════════════════════════════════════════════
# FUNZIONE DI VALUTAZIONE
# ═══════════════════════════════════════════════════════════════

def evaluate(X_train, X_test, y_train, y_test, filter_params):
    """
    Esegue fit+predict con i parametri di filtro dati.
    filter_params: dict (filtro attivo) o None (filtro disattivato).
    Ritorna dict con accuracy, time, dist_pct.
    """
    lazy_dist = LazyPairwiseDistance(X_train, metric='euclidean', track_usage=True)
    filter_params['use_relative_distance'] = True
    pt = PivotTree(
        **COMMON_PARAMS,
        distance_matrix=lazy_dist,  
        margin_filter_params=filter_params,
    )

    t0 = time.time()
    pt.fit(X_train, y_train)
    elapsed = time.time() - t0

    y_pred = pt.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    visited = np.sum(lazy_dist.visited_mask)
    total = lazy_dist.shape[0] * lazy_dist.shape[1]
    pct = (visited / total) * 100

    return {'accuracy': acc, 'time': elapsed, 'dist_pct': pct}

def load_split(loader):
    X, y = loader(return_X_y=True)
    return train_test_split(X, y, test_size=0.3, random_state=42)

# ═══════════════════════════════════════════════════════════════
# 2D SWEEP (HEATMAP)
# ═══════════════════════════════════════════════════════════════
sample_ratio = 0.3

def random_sample(X, y, ratio):
    # Genera una permutazione casuale degli indici
    indices = np.random.permutation(len(X))
    # Calcola quanti elementi prendere
    limit = int(len(X) * ratio)
    # Seleziona i primi 'limit' indici e applicali a X e y
    sampled_indices = indices[:limit]
    return X[sampled_indices], y[sampled_indices]

def run_2d_sweep():
    """Per ogni coppia di parametri, genera heatmap accuracy/time/dist per dataset."""
    print('\n' + '=' * 70)
    print('  SWEEP 2D (heatmap)')
    print('=' * 70)

    import seaborn as sns

    for (p1, p2), grids in GRID_2D.items():
        v1_list = grids[p1]
        v2_list = grids[p2]

        embs = load_embeddings('./tests/data/new_Covid.joblib')
        ds_name = "CovidDataset"
        print("hxush")

        # Applicazione del campionamento
        X_tr, y_tr = random_sample(embs['X_train'], embs['y_train'], sample_ratio)
        X_te, y_te = random_sample(embs['X_test'], embs['y_test'], sample_ratio)


        n1, n2 = len(v1_list), len(v2_list)
        mat = {m: np.zeros((n1, n2)) for m in METRIC_LABELS}

        print('\n')

        total_points = len(v1_list) * len(v2_list)
        current_point = 0
        for i, v1 in enumerate(v1_list):
            for j, v2 in enumerate(v2_list):
                update_progress_bar(
                    prefix=f'    progresso {p1} x {p2}',
                    current=current_point,
                    total=total_points,
                )
                params = {p1: v1, p2: v2, "use_relative":True}
                res = evaluate(X_tr, X_te, y_tr, y_te, filter_params=params)
                for m in METRIC_LABELS:
                    mat[m][i, j] = res[m]

                lbl1 = 'None' if v1 is None else v1
                lbl2 = 'None' if v2 is None else v2
                print(f'  [{ds_name}] {p1}={lbl1}, {p2}={lbl2}  '
                        f'acc={res["accuracy"]:.4f}  t={res["time"]:.3f}s  '
                        f'dist={res["dist_pct"]:.2f}%')

                current_point += 1
        

        # Genera la figura con 3 heatmap
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        fig.suptitle(f'{ds_name}:  {p1}  ×  {p2}', fontsize=13, fontweight='bold')

        xlabels = [str(v) for v in v2_list]
        ylabels = [str(v) for v in v1_list]

        cmaps = {'accuracy': 'RdYlGn', 'time': 'YlOrRd', 'dist_pct': 'YlOrRd'}
        fmts  = {'accuracy': '.4f', 'time': '.2f', 'dist_pct': '.1f'}

        for k, metric in enumerate(METRIC_LABELS):
            ax = axes[k]
            sns.heatmap(
                mat[metric], annot=True, fmt=fmts[metric],
                cmap=cmaps[metric],
                xticklabels=xlabels, yticklabels=ylabels,
                ax=ax, cbar_kws={'label': METRIC_LABELS[metric]}
            )
            ax.set_xlabel(p2, fontsize=10)
            ax.set_ylabel(p1, fontsize=10)
            ax.set_title(METRIC_LABELS[metric], fontsize=11)

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        safe_ds = ds_name.replace(' ', '_')
        path = os.path.join(OUT_DIR, f'2d_{p1}_x_{p2}_{safe_ds}.png')
        plt.savefig(path, dpi=150)
        plt.close()
        print(f'  → Salvato: {path}')


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    # os.makedirs(OUT_DIR, exist_ok=True)
    # print(f'Output directory: {OUT_DIR}\n')
    #
    run_2d_sweep()
    #
    # print('\n' + '=' * 70)
    # print(f'  COMPLETATO — tutti i grafici in {OUT_DIR}/')
    # print('=' * 70)
    #

if __name__ == '__main__':
    main()
