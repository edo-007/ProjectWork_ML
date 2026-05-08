"""
Profiling del PivotTree: dove viene speso il tempo durante fit e predict.

Misura il tempo e il numero di accessi alla matrice delle distanze
suddivisi per operazione:
  - find_medoids        (selezione pivot rappresentativi)
  - choose_pivot_fast   (selezione pivot discriminativi)
  - _fit_node_split     (fit dello stump + partizionamento)
  - _predict            (predizione)

Per ogni operazione, distingue:
  - tempo totale
  - tempo speso in accesso alla distance matrix vs resto (forest fit, ecc.)

Esegue il profiling su diversi dataset e con diverse strategie di distanza
(LazyPairwiseDistance vs NystromLazySimilarity).
"""

import os
import sys
import time
import warnings
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sklearn.datasets import (load_iris, load_wine, load_breast_cancer,
                               load_digits, make_classification)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from PivotTree import PivotTree
from distance_methods import LazyPairwiseDistance

from colorama import Back, Style

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "Output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════
# Classe wrapper per tracciare gli accessi alla matrice
# ══════════════════════════════════════════════════════════════════════════

class ProfiledDistanceMatrix:
    """Wrapper trasparente che traccia tempo e conteggio accessi
    alla distance matrix, suddivisi per fase (caller)."""

    def __init__(self, inner):

        # Matrice interna
        self._inner = inner

        self._current_phase = 'other'

        # Contatori per fase
        self.stats = {}
        self._reset_stats()

    def _reset_stats(self):
        for phase in ['medoids', 'pivot_select', 'split_fit', 'predict', 'other']:
            self.stats[phase] = {
                'time': 0.0,
                'calls': 0,
                'cells': 0,
            }

    def set_phase(self, phase):
        self._current_phase = phase

    def __getitem__(self, key):
        t0 = time.time()
        result = self._inner[key] # Accesso alla matrice
        elapsed = time.time() - t0

        # Aggiornamento delle statistiche
        phase = self._current_phase
        self.stats[phase]['time'] += elapsed
        self.stats[phase]['calls'] += 1

        # Conta le celle accedute
        if isinstance(result, np.ndarray):
            self.stats[phase]['cells'] += result.size
        else: self.stats[phase]['cells'] += 1

        return result

    def __getattr__(self, name):
        # Delega tutto il resto all'inner
        return getattr(self._inner, name)

    def for_new_data(self, X):
        inner_new = self._inner.for_new_data(X)
        wrapped = ProfiledDistanceMatrix(inner_new)
        wrapped._current_phase = 'predict'
        # Nella predict, tutte le chiamate sono phase='predict'
        return wrapped

    def pairwise_to(self, *args, **kwargs):
        t0 = time.time()
        result = self._inner.pairwise_to(*args, **kwargs)
        elapsed = time.time() - t0

        phase = self._current_phase
        self.stats[phase]['time'] += elapsed
        self.stats[phase]['calls'] += 1
        if isinstance(result, np.ndarray):
            self.stats[phase]['cells'] += result.size

        return result

    def get_usage_stats(self):
        return self._inner.get_usage_stats()

    def print_report(self, title=""):

        total_time = sum(s['time'] for s in self.stats.values())
        total_cells = sum(s['cells'] for s in self.stats.values())

        print(f"\n{'─'*70}")
        print(f"  Accessi Distance Matrix {title}")
        print(f"{'─'*70}")
        print(f"  {'Fase':<20s} {'Tempo':>8s} {'%':>6s} {'Chiamate':>10s} {'Celle':>12s} {'%celle':>7s}")
        print(f"  {'─'*65}")

        for phase in ['medoids', 'pivot_select', 'split_fit', 'predict', 'other']:
            s = self.stats[phase]
            if s['calls'] == 0:
                continue
            pct_t = s['time'] / max(total_time, 1e-9) * 100
            pct_c = s['cells'] / max(total_cells, 1) * 100
            print(f"  {phase:<20s} {s['time']:>7.3f}s {pct_t:>5.1f}% {s['calls']:>10d} {s['cells']:>12,d} {pct_c:>6.1f}%")

        print(f"  {'─'*65}")
        print(f"  {'TOTALE':<20s} {total_time:>7.3f}s {'':>6s} {'':>10s} {total_cells:>12,d}")


# ══════════════════════════════════════════════════════════════════════════
# Monkey-patch per iniettare il tracking delle fasi
# ══════════════════════════════════════════════════════════════════════════

# Inietta dinamicamente un sistema di tracciamento delle performance 
# all'interno della classe `PivotTree`, senza la necessità di modificarne 
# il codice sorgente originale.
#
# Funzionamento:
# 1. Salvataggio: Memorizza i metodi originali dell'algoritmo (find_medoids, 
#    choose_pivot_fast, _fit_node_split).
# 2. Wrapping: Crea delle versioni alternative ("patchate") di questi metodi.
#     3. Iniezione della fase: Prima di eseguire i calcoli, il wrapper segnala 
#        alla matrice delle distanze (se supportato) in quale fase ci troviamo 
#        (es. 'medoids').
#     4. Esecuzione: Richiama il metodo originale salvato per fare il lavoro vero.
#     5. Ripristino: Al termine, reimposta la fase su 'other' per evitare 
#        conteggi errati nelle operazioni successive.
# 6. Sostituzione: Sovrascrive i metodi originali della classe `PivotTree` 
#    con queste nuove versioni "spia".



# Copie de imetodi di PivotTree
_orig_find_medoids = PivotTree.find_medoids
_orig_choose_pivot = PivotTree.choose_pivot_fast
_orig_fit_split    = PivotTree._fit_node_split


# Funzioni patchate 
def _patched_find_medoids(self, *args, **kwargs):
    if hasattr(self.distance_matrix, 'set_phase'):
        self.distance_matrix.set_phase('medoids') # Fase 3.
    result = _orig_find_medoids(self, *args, **kwargs) # Fase 4.
    if hasattr(self.distance_matrix, 'set_phase'):
        self.distance_matrix.set_phase('other') # Fase 5.
    return result


def _patched_choose_pivot(self, *args, **kwargs):
    if hasattr(self.distance_matrix, 'set_phase'):
        self.distance_matrix.set_phase('pivot_select')
    result = _orig_choose_pivot(self, *args, **kwargs)
    if hasattr(self.distance_matrix, 'set_phase'):
        self.distance_matrix.set_phase('other')
    return result


def _patched_fit_split(self, *args, **kwargs):
    if hasattr(self.distance_matrix, 'set_phase'):
        self.distance_matrix.set_phase('split_fit')
    result = _orig_fit_split(self, *args, **kwargs)
    if hasattr(self.distance_matrix, 'set_phase'):
        self.distance_matrix.set_phase('other')
    return result


# Applicazione monkey Patch
PivotTree.find_medoids = _patched_find_medoids
PivotTree.choose_pivot_fast = _patched_choose_pivot
PivotTree._fit_node_split = _patched_fit_split

# ══════════════════════════════════════════════════════════════════════════
# Profiling per-metodo (tempo totale, non solo dist matrix)
# ══════════════════════════════════════════════════════════════════════════

# Utility per il profiling (temporale) dei metodi principali del PivotTree.
#
# Utilizza il monkey patching per intercettare alcune funzioni della classe 
# PivotTree e misurare il tempo totale di esecuzione accumulato durante fit 
# e predict.
#
#   - salva i riferimenti ai metodi originali;
#   - sostituisce temporaneamente i metodi con wrapper "timed_*";
#   - ogni wrapper registra il tempo di esecuzione del metodo chiamato;
#   - i tempi vengono accumulati nel dizionario `timings`.
#
# I metodi monitorati sono:
# - find_medoids
# - choose_pivot_fast
# - _fit_node_split
#
# Il metodo `print_report()` stampa infine un report riassuntivo con:
# - tempo assoluto per metodo;
# - percentuale rispetto al tempo totale di fit;
# - tempo residuo non attribuito ai metodi profilati.
#
# Utilizzata per creare i colli computazionali

class MethodTimer:
    """Misura il tempo totale speso in ogni metodo del PivotTree."""

    def __init__(self):
        self.timings = {
            'find_medoids': 0.0,
            'choose_pivot_fast': 0.0,
            '_fit_node_split': 0.0,
            'predict': 0.0,
        }

    def patch(self):
        timer = self

        _real_medoids = PivotTree.find_medoids
        _real_pivot   = PivotTree.choose_pivot_fast
        _real_split   = PivotTree._fit_node_split

        # registrazione tempi tramite Monkey Patch
        def timed_medoids(self_pt, *a, **kw):
            t0 = time.time()
            _return = _real_medoids(self_pt, *a, **kw)
            timer.timings['find_medoids'] += (time.time() - t0)
            return _return

        def timed_pivot(self_pt, *a, **kw):
            t0 = time.time()
            _return = _real_pivot(self_pt, *a, **kw)
            timer.timings['choose_pivot_fast'] += (time.time() - t0)
            return _return

        def timed_split(self_pt, *a, **kw):
            t0 = time.time()
            _return = _real_split(self_pt, *a, **kw)
            timer.timings['_fit_node_split'] += (time.time() - t0)
            return _return

        PivotTree.find_medoids = timed_medoids
        PivotTree.choose_pivot_fast = timed_pivot
        PivotTree._fit_node_split = timed_split

    def print_report(self, total_fit, total_pred, title=""):
        print(f"\n{'─'*70}")
        print(f"  Tempo per metodo {title}")
        print(f"{'─'*70}")
        print(f"  {'Metodo':<25s} {'Tempo':>8s} {'% fit':>8s}")
        print(f"  {'─'*45}")

        for name in ['find_medoids', 'choose_pivot_fast', '_fit_node_split']:
            t = self.timings[name]
            pct = t / max(total_fit, 1e-9) * 100
            print(f"  {name:<25s} {t:>7.3f}s {pct:>7.1f}%")

        rest = total_fit - sum(self.timings[k] for k in ['find_medoids', 'choose_pivot_fast', '_fit_node_split'])
        print(f"  {'altro (queue, pruning...)':<25s} {rest:>7.3f}s {rest/max(total_fit,1e-9)*100:>7.1f}%")
        print(f"  {'─'*45}")
        print(f"  {'TOTALE FIT':<25s} {total_fit:>7.3f}s")
        print(f"  {'TOTALE PREDICT':<25s} {total_pred:>7.3f}s")


# ══════════════════════════════════════════════════════════════════════════
# Dataset
# ══════════════════════════════════════════════════════════════════════════

def load_datasets():
    datasets = []
    for name, loader in [
        ("Iris",            load_iris),
        ("Wine",            load_wine),
        ("Breast Cancer",   load_breast_cancer),
        ("Digits",          load_digits),
    ]:
        data = loader()
        datasets.append((name, data.data, data.target))

    X, y = make_classification(
        n_samples=800, n_features=100, n_informative=20,
        n_redundant=10, n_classes=5, n_clusters_per_class=2,
        random_state=RANDOM_STATE,
    )
    datasets.append(("Synth D=100", X, y))

    return datasets


# ══════════════════════════════════════════════════════════════════════════
# Profiling principale
# ══════════════════════════════════════════════════════════════════════════

def profile_dataset(name, X, y, dm_class, dm_kwargs, pt_kwargs):
    """Esegue il profiling completo su un dataset."""

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)

    # Crea la distance matrix e wrappala
    inner_dm = dm_class(X_tr, **dm_kwargs)
    profiled_dm = ProfiledDistanceMatrix(inner_dm)

    # Timer per i metodi
    timer = MethodTimer()
    timer.patch()

    # Crea il PivotTree
    pt = PivotTree(
        distance_matrix=profiled_dm,
        **pt_kwargs,
    )

    # Fit
    t0 = time.time()
    pt.fit(X_tr, y_tr)
    total_fit = time.time() - t0

    # Predict
    t0 = time.time()
    y_pred = pt.predict(X_te)
    total_pred = time.time() - t0

    acc = np.mean(y_pred == y_te)

    # Report
    dm_name = dm_class.__name__

    title = Back.GREEN + f"[{name} — {dm_name}]"+ Style.RESET_ALL


    print(f"\n{'═'*70}")
    print(f"  {title}")
    print(f"  N_train={len(X_tr)}, D={X.shape[1]}, K={len(np.unique(y))}")
    print(f"  Accuracy: {acc:.1%}")
    print(f"{'═'*70}")

    timer.print_report(total_fit, total_pred, title)
    profiled_dm.print_report(title)

    # Separazione: tempo dist_matrix vs tempo "altro" in choose_pivot_fast
    t_dm_pivot = profiled_dm.stats['pivot_select']['time']
    t_total_pivot = timer.timings['choose_pivot_fast']
    t_forest = t_total_pivot - t_dm_pivot

    print("\n")
    print(f"  ┌─ Dettaglio choose_pivot_fast ─────────────────────────")
    print(f"  │  Tempo totale:          {t_total_pivot:.3f}s")
    print(f"  │  ├─ Accesso dist matrix: {t_dm_pivot:.3f}s ({t_dm_pivot/max(t_total_pivot,1e-9)*100:.1f}%)")
    print(f"  │  └─ Forest/stump fit:    {t_forest:.3f}s ({t_forest/max(t_total_pivot,1e-9)*100:.1f}%)")
    print(f"  │  Celle accedute:         {profiled_dm.stats['pivot_select']['cells']:,d}")
    print(f"  └─────────────────────────────────────────────────────")

    return {
        'name': name,
        'dm': dm_name,
        'acc': acc,
        'fit_time': total_fit,
        'pred_time': total_pred,
        'dm_stats': {k: dict(v) for k, v in profiled_dm.stats.items()},
        'method_timings': dict(timer.timings),
    }


# ══════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════

def main():
    datasets = load_datasets()

    pt_base_params = dict(
        max_depth=4,
        min_samples_leaf=3,
        model_type='clf',
        pairwise_metric='euclidean',
        random_state=RANDOM_STATE,
        prune_tree=False,
    )

    all_results = []

    for name, X, y in datasets:

        # ── Test 1: LazyPairwiseDistance (esatta) ──
        res = profile_dataset(
            name, X, y,
            dm_class=LazyPairwiseDistance,
            dm_kwargs={'metric': 'euclidean', 'track_usage': True},
            pt_kwargs=pt_base_params,
        )
        all_results.append(res)

    # ── Tabella riassuntiva ──
    print("\n\n" + "═"*90)
    print("  RIEPILOGO PROFILING")
    print("═"*90)

    header = (f"  {'Dataset':<18s} │ {'Fit':>7s} │ {'Pred':>6s} │ {'Acc':>6s} │"
              f" {'DM pivot':>9s} │ {'Forest':>8s} │ {'DM split':>9s} │ {'Celle tot':>10s}")
    print(header)
    print("  " + "─"*87)

    for r in all_results:
        dm_piv  = r['dm_stats']['pivot_select']['time']
        dm_spl  = r['dm_stats']['split_fit']['time']
        forest  = r['method_timings']['choose_pivot_fast'] - dm_piv
        cells   = sum(s['cells'] for s in r['dm_stats'].values())

        print(f"  {r['name']:<18s} │ {r['fit_time']:>6.2f}s │ {r['pred_time']:>5.3f}s │ {r['acc']:>5.1%} │"
              f" {dm_piv:>8.3f}s │ {forest:>7.3f}s │ {dm_spl:>8.3f}s │ {cells:>10,d}")


if __name__ == "__main__":
    main()
