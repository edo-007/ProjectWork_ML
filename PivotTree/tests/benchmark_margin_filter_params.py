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
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')          # backend non-interattivo

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from sklearn.datasets import load_iris, load_wine, load_breast_cancer, load_digits
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score

from PivotTree import PivotTree
from distance_methods import LazyPairwiseDistance

# ═══════════════════════════════════════════════════════════════
# CONFIGURAZIONE
# ═══════════════════════════════════════════════════════════════

DATASETS = {
    'Iris':         load_iris,
    # 'Wine':         load_wine,
    # 'BreastCancer': load_breast_cancer,
    # 'Digits':       load_digits,
}

COMMON_PARAMS = dict(
    # max_depth=4,
    # min_samples_leaf=3,
    # min_samples_split=5,
    pairwise_metric='euclidean',
    random_state=42,
)

OUT_DIR = os.path.join(os.path.dirname(__file__), 'benchmark_margin_plots')

# Griglie 1D ─ un parametro alla volta, gli altri ai default
GRID_1D = {
    'keep_ratio':      [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0],
    'max_candidates':  [5, 10, 20, 40, 60, 80, 100, 150, 200],
    'max_evaluations': [20, 50, 100, 150, 200, 300, None],  # None = nessun subsampling
}

# Griglia 2D ─ coppie da esplorare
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

CV_SPLITS = 5


def update_progress_bar(prefix, current, total, width=28):
    """Stampa una progress bar testuale sulla stessa riga."""
    filled = int(width * current / max(total, 1))
    bar = '#' * filled + '-' * (width - filled)
    print(f'\r{prefix} [{bar}] {current}/{total}', end='', flush=True)
    if current >= total:
        print()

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


def load_dataset(loader):
    return loader(return_X_y=True)


def evaluate_cv(X, y, filter_params, n_splits=CV_SPLITS):
    """Valuta una configurazione con cross-validation stratificata."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_results = {metric: [] for metric in METRIC_LABELS}

    for train_idx, test_idx in cv.split(X, y):
        res = evaluate(
            X[train_idx],
            X[test_idx],
            y[train_idx],
            y[test_idx],
            filter_params=filter_params,
        )

        for metric in METRIC_LABELS:
            fold_results[metric].append(res[metric])

    summary = {}
    for metric, values in fold_results.items():
        summary[metric] = float(np.mean(values))
        summary[f'{metric}_std'] = float(np.std(values))

    return summary


# ═══════════════════════════════════════════════════════════════
# 1D SWEEP
# ═══════════════════════════════════════════════════════════════

def run_1d_sweep():
    """Per ogni parametro ed ogni dataset, varia il parametro e registra le metriche."""
    print('\n' + '=' * 70)
    print('  SWEEP 1D')
    print('=' * 70)

    for param_name, values in GRID_1D.items():
        fig, axes = plt.subplots(len(METRIC_LABELS), len(DATASETS),
                                 figsize=(4 * len(DATASETS), 3.5 * len(METRIC_LABELS)),
                                 squeeze=False)
        fig.suptitle(f'Impatto di {param_name}', fontsize=14, fontweight='bold')

        for j, (ds_name, loader) in enumerate(DATASETS.items()):
            X_tr, X_te, y_tr, y_te = load_split(loader)

            # Baseline senza filtro
            baseline = evaluate(X_tr, X_te, y_tr, y_te, filter_params=None)

            results = {m: [] for m in METRIC_LABELS}
            x_vals = []

            for v in values:
                label = 'None' if v is None else v
                x_vals.append(label)

                params = {param_name: v}
                res = evaluate(X_tr, X_te, y_tr, y_te, filter_params=params)

                for m in METRIC_LABELS:
                    results[m].append(res[m])

            # Plot
            x_pos = np.arange(len(x_vals))
            for i, metric in enumerate(METRIC_LABELS):
                ax = axes[i][j]
                ax.plot(x_pos, results[metric], 'o-', linewidth=1.5, markersize=5, color='#1f77b4')
                ax.axhline(baseline[metric], color='#d62728', linestyle='--',
                           linewidth=1, alpha=0.7, label='no filter')
                ax.set_xticks(x_pos)
                ax.set_xticklabels([str(v) for v in x_vals], fontsize=8, rotation=45)
                if i == len(METRIC_LABELS) - 1:
                    ax.set_xlabel(param_name, fontsize=9)
                if j == 0:
                    ax.set_ylabel(METRIC_LABELS[metric], fontsize=9)
                if i == 0:
                    ax.set_title(ds_name, fontsize=10)
                ax.legend(fontsize=7, loc='best')
                ax.grid(True, alpha=0.3)

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        path = os.path.join(OUT_DIR, f'1d_{param_name}.png')
        plt.savefig(path, dpi=150)
        plt.close()
        print(f'  → Salvato: {path}')

    # ── use_relative_distance (booleano, grafico a barre) ──
    fig, axes = plt.subplots(1, len(METRIC_LABELS),
                             figsize=(4 * len(METRIC_LABELS), 4), squeeze=False)
    fig.suptitle('Impatto di use_relative_distance', fontsize=14, fontweight='bold')

    bar_data = {m: {} for m in METRIC_LABELS}
    ds_names_list = list(DATASETS.keys())

    for ds_name, loader in DATASETS.items():
        X_tr, X_te, y_tr, y_te = load_split(loader)

        for urd in [False, True]:
            params = {'use_relative_distance': urd}
            res = evaluate(X_tr, X_te, y_tr, y_te, filter_params=params)
            label = 'True' if urd else 'False'
            for m in METRIC_LABELS:
                bar_data[m].setdefault(label, []).append(res[m])

    x = np.arange(len(ds_names_list))
    width = 0.35
    for i, metric in enumerate(METRIC_LABELS):
        ax = axes[0][i]
        vals_f = bar_data[metric]['False']
        vals_t = bar_data[metric]['True']
        ax.bar(x - width / 2, vals_f, width, label='False', color='#1f77b4')
        ax.bar(x + width / 2, vals_t, width, label='True', color='#ff7f0e')
        ax.set_xticks(x)
        ax.set_xticklabels(ds_names_list, fontsize=9)
        ax.set_ylabel(METRIC_LABELS[metric], fontsize=9)
        ax.set_title(METRIC_LABELS[metric], fontsize=10)
        ax.legend(fontsize=8, title='use_relative_distance')
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    path = os.path.join(OUT_DIR, '1d_use_relative_distance.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f'  → Salvato: {path}')


# ═══════════════════════════════════════════════════════════════
# 2D SWEEP (HEATMAP)
# ═══════════════════════════════════════════════════════════════

def run_2d_sweep():
    """Per ogni coppia di parametri, genera heatmap accuracy/time/dist per dataset."""
    print('\n' + '=' * 70)
    print('  SWEEP 2D (heatmap)')
    print('=' * 70)

    import seaborn as sns
    best_configs = {}

    for (p1, p2), grids in GRID_2D.items():
        v1_list = grids[p1]
        v2_list = grids[p2]

        for ds_name, loader in DATASETS.items():
            X_tr, X_te, y_tr, y_te = load_split(loader)

            n1, n2 = len(v1_list), len(v2_list)
            mat = {m: np.zeros((n1, n2)) for m in METRIC_LABELS}
            total_points = n1 * n2
            current_point = 0

            print(f'  [{ds_name}] calcolo heatmap {p1} x {p2}')

            for i, v1 in enumerate(v1_list):
                for j, v2 in enumerate(v2_list):
                    params = {p1: v1, p2: v2}
                    res = evaluate(X_tr, X_te, y_tr, y_te, filter_params=params)
                    for m in METRIC_LABELS:
                        mat[m][i, j] = res[m]

                    current_best = best_configs.get(ds_name)
                    candidate = {
                        'params': dict(params),
                        'source': (p1, p2),
                        'accuracy': res['accuracy'],
                        'time': res['time'],
                        'dist_pct': res['dist_pct'],
                    }
                    if current_best is None:
                        best_configs[ds_name] = candidate
                    elif candidate['accuracy'] > current_best['accuracy']:
                        best_configs[ds_name] = candidate
                    elif np.isclose(candidate['accuracy'], current_best['accuracy']) and candidate['time'] < current_best['time']:
                        best_configs[ds_name] = candidate

                    current_point += 1
                    update_progress_bar(
                        prefix=f'    progresso {p1} x {p2}',
                        current=current_point,
                        total=total_points,
                    )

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

    return best_configs


# ═══════════════════════════════════════════════════════════════
# BEST HEATMAP CONFIG + use_relative_distance=True IN CV
# ═══════════════════════════════════════════════════════════════

def run_best_heatmap_config_with_relative_cv(best_configs):
    """Prende la miglior configurazione osservata nelle heatmap e la rivaluta in CV."""
    print('\n' + '=' * 70)
    print(f'  MIGLIORE CONFIGURAZIONE DELLE HEATMAP + CV k={CV_SPLITS}')
    print('=' * 70)

    for ds_name, loader in DATASETS.items():
        if ds_name not in best_configs:
            continue

        X, y = load_dataset(loader)
        best_from_heatmap = best_configs[ds_name]
        base_params = {**best_from_heatmap['params'], 'use_relative_distance': False}
        relative_params = {**best_from_heatmap['params'], 'use_relative_distance': True}

        base_res = evaluate_cv(X, y, filter_params=base_params, n_splits=CV_SPLITS)
        relative_res = evaluate_cv(X, y, filter_params=relative_params, n_splits=CV_SPLITS)

        print(f'\n  [{ds_name}]')
        print('    Miglior configurazione osservata nelle heatmap:')
        print(f'      source={best_from_heatmap["source"]}  params={best_from_heatmap["params"]}')
        print(
            f'      holdout acc={best_from_heatmap["accuracy"]:.4f}  '
            f't={best_from_heatmap["time"]:.3f}s  '
            f'dist={best_from_heatmap["dist_pct"]:.2f}%'
        )

        print('    Stessa configurazione in CV con use_relative_distance=False:')
        print(f'      {base_params}')
        print(
            f'      acc={base_res["accuracy"]:.4f} ± {base_res["accuracy_std"]:.4f}  '
            f't={base_res["time"]:.3f} ± {base_res["time_std"]:.3f}s  '
            f'dist={base_res["dist_pct"]:.2f} ± {base_res["dist_pct_std"]:.2f}%'
        )

        print('    Stessa configurazione in CV con use_relative_distance=True:')
        print(f'      {relative_params}')
        print(
            f'      acc={relative_res["accuracy"]:.4f} ± {relative_res["accuracy_std"]:.4f}  '
            f't={relative_res["time"]:.3f} ± {relative_res["time_std"]:.3f}s  '
            f'dist={relative_res["dist_pct"]:.2f} ± {relative_res["dist_pct_std"]:.2f}%'
        )

        print(
            '      Delta relative - base CV: '
            f'acc={relative_res["accuracy"] - base_res["accuracy"]:+.4f}, '
            f't={relative_res["time"] - base_res["time"]:+.3f}s, '
            f'dist={relative_res["dist_pct"] - base_res["dist_pct"]:+.2f}%'
        )


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f'Output directory: {OUT_DIR}\n')

    run_1d_sweep()
    best_configs = run_2d_sweep()
    run_best_heatmap_config_with_relative_cv(best_configs)

    print('\n' + '=' * 70)
    print(f'  COMPLETATO — tutti i grafici in {OUT_DIR}/')
    print('=' * 70)


if __name__ == '__main__':
    main()
