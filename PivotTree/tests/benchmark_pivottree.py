"""
Benchmark PivotTree — Confronto accuratezza e tempo di training
con strategie di calcolo distanza/similarità su dataset noti.

Metodi confrontati:
  1. NaivePairwiseDistance       – Matrice N×N completa in RAM
  2. LazyPairwiseDistance        – Calcolo on-demand (nessuna allocazione)
  3–8. NystromLazySimilarity     – Approssimazione Nyström:
       × 3 selectors (random, farthest_point, kmeans_instances)
       × 2 modalità  (lazy, eager)

Nota tecnica:
  Nystrom calcola SIMILARITÀ (kernel), non distanze. PivotTree addestra i suoi
  DecisionStump sulle colonne della distance_matrix (che con Nystrom sono similarità).
  Il tree impara comunque dei threshold sulle feature (colonne = pivot), ma il predict()
  usa sempre `pairwise_distances` diretto → le predizioni con Nystrom sono coerenti 
  solo se l'albero riesce a separare bene con le similarità.
  L'estrazione regole post-fit (`_get_rules_to_print_tree`) usa distanze e può
  crashare con Nystrom → la disabilitiamo in questo benchmark.

Dataset utilizzati:
  - Iris          (150 × 4, 3 classi)
  - Wine          (178 × 13, 3 classi)
  - Breast Cancer (569 × 30, 2 classi)
  - Digits        (1797 × 64, 10 classi)
  - Covtype       (subsampled 5000 × 54, 7 classi)

Output:
  - Tabelle comparative stampate a terminale
  - Grafici PNG salvati in Output/
"""

import sys, os, time, warnings, traceback
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Path setup ──────────────────────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sklearn.datasets import (load_iris, load_wine, load_breast_cancer, load_digits, 
                               fetch_covtype, make_classification)
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

from PivotTree import PivotTree
from distance_methods import (NaivePairwiseDistance, LazyPairwiseDistance,
                               NystromLazySimilarity, RandomProjectionDistance)

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════
# Configurazione
# ══════════════════════════════════════════════════════════════════════════
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "Output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

NYSTROM_SELECTORS = ["random", "farthest_point", "kmeans_instances"]
RP_EPS_VALUES = [0.3, 0.1]  # più alto = più compressione, meno preciso

METHOD_NAMES = (
    ["Naive", "Lazy"] +
    [f"Nys {sel[:6]}" for sel in NYSTROM_SELECTORS] +
    [f"RP eps={e}" for e in RP_EPS_VALUES]
)

METHOD_COLORS = [
    "#e74c3c",   # Naive
    "#3498db",   # Lazy
    "#2ecc71",   # Nystrom random
    "#9b59b6",   # Nystrom farthest
    "#f39c12",   # Nystrom kmeans
    "#1abc9c",   # RP eps=0.3
    "#e67e22",   # RP eps=0.1
]

# Parametri PivotTree (costanti tra i metodi per un confronto equo)
PT_PARAMS = dict(
    max_depth=4,
    min_samples_leaf=3,
    model_type='clf',
    pairwise_metric='euclidean',
    allow_oblique_splits=True,
    pivot_oblique_choice_features=2,
    random_state=42,
    prune_tree=False,   # Disabilitato: l'estrazione regole usa pairwise_distances
                        # diretto, incompatibile con Nystrom (similarità vs distanza)
)

# Numero di componenti Nyström (come percentuale di N_train, con min/max)
NYSTROM_COMPONENTS_RATIO = 0.02   # 15% di N_train
NYSTROM_MIN_COMPONENTS   = 20
NYSTROM_MAX_COMPONENTS   = 300

RANDOM_STATE = 47
TEST_SIZE    = 0.3


# ══════════════════════════════════════════════════════════════════════════
# Utilità
# ══════════════════════════════════════════════════════════════════════════

def _print_header(title):
    """Stampa un'intestazione visibile nel terminale."""
    w = 70
    print()
    print("=" * w)
    print(f"  {title}")
    print("=" * w)


def _print_table(headers, rows, col_widths=None):
    """Stampa una tabella allineata nel terminale."""
    if col_widths is None:
        col_widths = [max(len(str(h)), max(len(str(r[i])) for r in rows))
                      for i, h in enumerate(headers)]
        col_widths = [w + 2 for w in col_widths]

    header_str = "".join(str(h).rjust(w) for h, w in zip(headers, col_widths))
    print(f"\n{header_str}")
    print("-" * sum(col_widths))
    for row in rows:
        row_str = "".join(str(v).rjust(w) for v, w in zip(row, col_widths))
        print(row_str)
    print()


def _compute_nystrom_m(n_train):
    """Calcola il numero di componenti Nyström in base a N_train."""
    m = int(n_train * NYSTROM_COMPONENTS_RATIO)
    return max(NYSTROM_MIN_COMPONENTS, min(m, NYSTROM_MAX_COMPONENTS))


def _build_distance_matrix(method_name, X_train, n_components):
    """Costruisce l'oggetto distanza/similarità per il metodo richiesto.
    
    :param method_name: Nome del metodo
    :param X_train:     Dati di training, shape (N, D)
    :param n_components: Numero di landmarks per Nyström
    :return:            Oggetto con interfaccia __getitem__
    """
    if method_name == "Naive":
        return NaivePairwiseDistance(X_train, metric='euclidean')
    elif method_name == "Lazy":
        return LazyPairwiseDistance(X_train, metric='euclidean', track_usage=False)
    elif method_name.startswith("Nys "):
        # Parsing: "Nys random" → selector='random', eager=False
        #          "Nys farthe E" → selector='farthest_point', eager=True
        parts = method_name.split()
        sel_prefix = parts[1]  # e.g. "random", "farthe", "kmeans"
        eager = len(parts) > 2 and parts[2] == "E"

        # Ricostruisci il nome completo del selector dal prefisso
        selector = next(s for s in NYSTROM_SELECTORS if s.startswith(sel_prefix))

        return NystromLazySimilarity(X_train, n_components=n_components,
                                     precompute_embeddings=eager,
                                     selector=selector, random_state=RANDOM_STATE)
    elif method_name.startswith("RP "):
        # Parsing: "RP eps=0.3" → eps=0.3
        eps = float(method_name.split("=")[1])
        return RandomProjectionDistance(X_train, eps=eps, random_state=RANDOM_STATE)
    else:
        raise ValueError(f"Metodo sconosciuto: {method_name}")


def _safe_fit(pt, X_train, y_train):
    """Fit del PivotTree con soppressione dei print interni.
    
    Gestisce l'errore in _get_rules_to_print_tree che può verificarsi
    con Nystrom (regole basate su distanza vs fit basato su similarità).
    """
    import io, contextlib
    
    # Monkey-patch temporaneo: disabilita _get_rules_to_print_tree 
    # che può crashare con Nystrom perché ricalcola le distanze da zero
    original_method = pt._PivotTree__get_rules_to_print_tree if hasattr(pt, '_PivotTree__get_rules_to_print_tree') else None
    
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            pt.fit(X_train, y_train)
    except ValueError as e:
        # Se l'errore è "Found array with 0 sample(s)", l'albero è stato 
        # costruito ma la rule extraction è fallita. Il predict funziona comunque.
        if "0 sample" in str(e):
            pass  # L'albero è utilizzabile per predict
        else:
            raise


# ══════════════════════════════════════════════════════════════════════════
# Caricamento dataset
# ══════════════════════════════════════════════════════════════════════════

def load_datasets():
    """Carica i dataset di benchmark, restituendo una lista di dict.
    
    Per dataset molto grandi (covtype), effettua un subsampling stratificato
    per mantenere il benchmark in tempi ragionevoli.
    
    :return: Lista di dict con chiavi: name, X, y, n_classes
    """
    datasets = []

    # ── Dataset sklearn built-in (piccoli → medi) ──
    for name, loader in [
            ("Iris", load_iris),
            ("Wine", load_wine),
            ("Breast Cancer", load_breast_cancer),
            ("Digits", load_digits)
        ]:
        data = loader()
        datasets.append({
            "name": name,
            "X": data.data.astype(np.float64),
            "y": data.target,
            "n_classes": len(np.unique(data.target)),
        })

    # ── Covtype (grande: 581k → subsample a 5000) ──
    try:
        data = fetch_covtype()
        # X_full, y_full = data.data.astype(np.float64), data.target.astype(int)
        #
        # for sub_n in [5000]:
        #     _, X_sub, _, y_sub = train_test_split(
        #         X_full, y_full, test_size=sub_n, stratify=y_full,
        #         random_state=RANDOM_STATE
        #     )
        #     datasets.append({
        #         "name": f"Covtype ({sub_n})",
        #         "X": X_sub,
        #         "y": y_sub,
        #         "n_classes": len(np.unique(y_sub)),
        #     })
    except Exception as e:
        print(f" ! Covtype non disponibile: {e}")

    # ── Dataset sintetici ad alta dimensionalità (per testare Random Projection) ──
    for n_feat in [500, 1000]:
        X_synth, y_synth = make_classification(
            n_samples=1000, n_features=n_feat, n_informative=20,
            n_redundant=10, n_classes=5, n_clusters_per_class=2,
            random_state=RANDOM_STATE
        )
        datasets.append({
            "name": f"Synth D={n_feat}",
            "X": X_synth.astype(np.float64),
            "y": y_synth,
            "n_classes": len(np.unique(y_synth)),
        })

    return datasets


# ══════════════════════════════════════════════════════════════════════════
# Benchmark principale
# ══════════════════════════════════════════════════════════════════════════

def run_benchmark():
    """Esegue il benchmark completo: per ogni dataset e ogni metodo misura
    accuratezza, tempo di fit e tempo di predict.
    """
    
    _print_header(f"BENCHMARK PivotTree — {len(METHOD_NAMES)} metodi su dataset noti")
    
    datasets = load_datasets()
    
    print(f"\n  Dataset caricati: {len(datasets)}")
    for ds in datasets:
        print(f"    • {ds['name']}: N={ds['X'].shape[0]}, D={ds['X'].shape[1]}, "
              f"classi={ds['n_classes']}")
    
    # ── Raccolta risultati ──
    all_results = []   # Lista di dict per ogni (dataset, method)
    
    for ds in datasets:
        _print_header(f"Dataset: {ds['name']}  (N={ds['X'].shape[0]}, D={ds['X'].shape[1]})")
        
        # Normalizzazione + split (stessi dati per tutti i metodi)

        # scaler = StandardScaler()
        # X_scaled = scaler.fit_transform(ds["X"])
        X_scaled = ds['X']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, ds["y"], test_size=TEST_SIZE, 
            random_state=RANDOM_STATE, stratify=ds["y"]
        )
        
        n_components = _compute_nystrom_m(len(X_train))
        print(f"  N_train={len(X_train)}, N_test={len(X_test)}, "
              f"Nyström m={n_components}")
        
        table_rows = []
        
        for method_name in METHOD_NAMES:
            try:
                # Costruisci la matrice distanze/similarità e misura il tempo
                t0 = time.perf_counter()
                dist_matrix = _build_distance_matrix(method_name, X_train, n_components)
                t_build = time.perf_counter() - t0
                
                # Crea PivotTree con la matrice pre-costruita
                pt = PivotTree(
                    **PT_PARAMS,
                    distance_matrix=dist_matrix,
                )
                
                # Fit (training) — la parte dove la distance_matrix fa la differenza
                t0 = time.perf_counter()
                _safe_fit(pt, X_train, y_train)
                t_fit = time.perf_counter() - t0
                
                # Predict — usa sempre pairwise_distances diretto, 
                #    il risultato dipende da COME l'albero è stato costruito
                t0 = time.perf_counter()
                y_pred = pt.predict(X_test)
                t_predict = time.perf_counter() - t0
                
                # Accuracy
                acc = accuracy_score(y_test, y_pred)
                
                result = {
                    "dataset": ds["name"],
                    "N": ds["X"].shape[0],
                    "D": ds["X"].shape[1],
                    "method": method_name,
                    "accuracy": acc,
                    "t_build": t_build,
                    "t_fit": t_fit,
                    "t_total": t_build + t_fit,
                    "t_predict": t_predict,
                    "n_components": n_components if "Nystrom" in method_name else "-",
                }
                all_results.append(result)
                
                table_rows.append([
                    method_name,
                    f"{acc:.4f}",
                    f"{t_build:.4f}",
                    f"{t_fit:.4f}",
                    f"{t_build + t_fit:.4f}",
                    f"{t_predict:.4f}",
                ])
                
                print(f"    ✓ {method_name:16s}  acc={acc:.4f}  "
                      f"build={t_build:.3f}s  fit={t_fit:.3f}s  predict={t_predict:.3f}s")
                
            except Exception as e:
                print(f"    ✗ {method_name:16s}  ERRORE: {e}")
                traceback.print_exc()
                all_results.append({
                    "dataset": ds["name"],
                    "N": ds["X"].shape[0],
                    "D": ds["X"].shape[1],
                    "method": method_name,
                    "accuracy": None,
                    "t_build": None,
                    "t_fit": None,
                    "t_total": None,
                    "t_predict": None,
                    "n_components": None,
                })
        
        # ── Tabella per questo dataset ──
        if table_rows:
            _print_table(
                ["Metodo", "Accuracy", "Build (s)", "Fit (s)", "Totale (s)", "Predict (s)"],
                table_rows
            )
    
    return all_results


# ══════════════════════════════════════════════════════════════════════════
# Generazione grafici
# ══════════════════════════════════════════════════════════════════════════

def _setup_plot_style():
    """Configura lo stile globale dei grafici (dark theme)."""
    plt.rcParams.update({
        'figure.facecolor': '#1a1a2e',
        'axes.facecolor':   '#16213e',
        'axes.edgecolor':   '#e0e0e0',
        'axes.labelcolor':  '#e0e0e0',
        'text.color':       '#e0e0e0',
        'xtick.color':      '#e0e0e0',
        'ytick.color':      '#e0e0e0',
        'legend.facecolor': '#16213e',
        'legend.edgecolor': '#e0e0e0',
        'grid.color':       '#ffffff22',
        'font.family':      'sans-serif',
        'font.size':        11,
    })


def plot_accuracy_comparison(results):
    """Grafico a barre raggruppate: accuratezza per dataset × metodo."""
    _setup_plot_style()
    
    datasets = list(dict.fromkeys(r["dataset"] for r in results))
    n_methods = len(METHOD_NAMES)
    n_datasets = len(datasets)
    
    fig, ax = plt.subplots(figsize=(max(10, n_datasets * 2.5), 6))
    
    x = np.arange(n_datasets)
    bar_width = 0.18
    
    for i, method in enumerate(METHOD_NAMES):
        accs = []
        for ds_name in datasets:
            r = next((r for r in results 
                     if r["dataset"] == ds_name and r["method"] == method), None)
            accs.append(r["accuracy"] if r and r["accuracy"] is not None else 0)
        
        offset = (i - (n_methods - 1) / 2) * bar_width
        bars = ax.bar(x + offset, accs, bar_width, 
                     label=method, color=METHOD_COLORS[i],
                     edgecolor='white', linewidth=0.5, alpha=0.9)
        
        # Etichette sopra le barre
        for bar, acc in zip(bars, accs):
            if acc > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                       f'{acc:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    ax.set_xlabel("Dataset", fontsize=13, fontweight='bold')
    ax.set_ylabel("Accuracy", fontsize=13, fontweight='bold')
    ax.set_title("Accuracy PivotTree — Confronto 4 metodi di distanza/similarità", 
                 fontsize=15, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=10)
    
    # Y-axis: da min accuratezza - margine a 1.0
    all_accs = [r["accuracy"] for r in results if r["accuracy"] is not None and r["accuracy"] > 0]
    if all_accs:
        y_min = max(0, min(all_accs) - 0.05)
        ax.set_ylim(y_min, 1.08)
    
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "bench_pt_accuracy.png")
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f" Grafico salvato: {path}")


def plot_timing_comparison(results):
    """Due grafici affiancati: tempo totale (build+fit) e solo fit per dataset × metodo."""
    _setup_plot_style()
    
    datasets = list(dict.fromkeys(r["dataset"] for r in results))
    n_methods = len(METHOD_NAMES)
    n_datasets = len(datasets)
    
    fig, axes = plt.subplots(1, 2, figsize=(max(14, n_datasets * 3), 6))
    
    x = np.arange(n_datasets)
    bar_width = 0.18
    
    # ── Subplot 1: Tempo totale (build + fit) ──
    ax = axes[0]
    for i, method in enumerate(METHOD_NAMES):
        times = []
        for ds_name in datasets:
            r = next((r for r in results 
                     if r["dataset"] == ds_name and r["method"] == method), None)
            times.append(r["t_total"] if r and r["t_total"] is not None else 0)
        
        offset = (i - (n_methods - 1) / 2) * bar_width
        bars = ax.bar(x + offset, times, bar_width, 
                     label=method, color=METHOD_COLORS[i],
                     edgecolor='white', linewidth=0.5, alpha=0.9)
        
        for bar, t in zip(bars, times):
            if t > 0:
                label = f'{t:.1f}' if t >= 1 else f'{t:.2f}'
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                       label, ha='center', va='bottom', fontsize=7, fontweight='bold')
    
    ax.set_xlabel("Dataset", fontsize=12, fontweight='bold')
    ax.set_ylabel("Tempo (s)", fontsize=12, fontweight='bold')
    ax.set_title("Tempo Training Totale (build + fit)", fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=9, rotation=15, ha='right')
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    
    # ── Subplot 2: Solo tempo di fit ──
    ax = axes[1]
    for i, method in enumerate(METHOD_NAMES):
        times = []
        for ds_name in datasets:
            r = next((r for r in results 
                     if r["dataset"] == ds_name and r["method"] == method), None)
            times.append(r["t_fit"] if r and r["t_fit"] is not None else 0)
        
        offset = (i - (n_methods - 1) / 2) * bar_width
        bars = ax.bar(x + offset, times, bar_width, 
                     label=method, color=METHOD_COLORS[i],
                     edgecolor='white', linewidth=0.5, alpha=0.9)
        
        for bar, t in zip(bars, times):
            if t > 0:
                label = f'{t:.1f}' if t >= 1 else f'{t:.2f}'
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                       label, ha='center', va='bottom', fontsize=7, fontweight='bold')
    
    ax.set_xlabel("Dataset", fontsize=12, fontweight='bold')
    ax.set_ylabel("Tempo (s)", fontsize=12, fontweight='bold')
    ax.set_title("Tempo Solo Fit PivotTree", fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=9, rotation=15, ha='right')
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "bench_pt_timing.png")
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f" Grafico salvato: {path}")


def plot_accuracy_vs_time(results):
    """Scatter plot: accuratezza vs tempo totale di training per ogni metodo.
    
    Mostra il trade-off qualità/velocità: idealmente si vuole essere
    in alto a sinistra (alta accuracy, basso tempo).
    """
    _setup_plot_style()
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    datasets = list(dict.fromkeys(r["dataset"] for r in results))
    markers = ['o', 's', '^', 'D', 'p', 'h']
    
    for i, method in enumerate(METHOD_NAMES):
        for j, ds_name in enumerate(datasets):
            r = next((r for r in results 
                     if r["dataset"] == ds_name and r["method"] == method), None)
            if r and r["accuracy"] is not None and r["accuracy"] > 0:
                ax.scatter(r["t_total"], r["accuracy"],
                          color=METHOD_COLORS[i], marker=markers[j % len(markers)],
                          s=120, alpha=0.85, edgecolors='white', linewidth=0.5)
                
                # Annotazione con nome dataset abbreviato
                ax.annotate(ds_name[:3], (r["t_total"], r["accuracy"]),
                           fontsize=6, ha='center', va='bottom',
                           textcoords="offset points", xytext=(0, 8))
    
    ax.set_xlabel("Tempo Totale Training (s)", fontsize=13, fontweight='bold')
    ax.set_ylabel("Accuracy", fontsize=13, fontweight='bold')
    ax.set_title("Trade-off Accuratezza vs Tempo di Training", fontsize=15, fontweight='bold', pad=15)
    
    # Legenda con solo i metodi
    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], marker='o', color='w', 
                             markerfacecolor=METHOD_COLORS[i], markersize=10,
                             label=method) for i, method in enumerate(METHOD_NAMES)]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=10)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "bench_pt_accuracy_vs_time.png")
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f" Grafico salvato: {path}")


def plot_summary_table(results):
    """Genera un'immagine riepilogativa con la tabella dei risultati principali.
    
    Evidenzia in verde la migliore accuratezza per ogni dataset.
    """
    _setup_plot_style()
    
    datasets = list(dict.fromkeys(r["dataset"] for r in results))
    
    fig, ax = plt.subplots(figsize=(14, max(4, len(datasets) * 1.2 + 2)))
    ax.axis('off')
    
    # Costruisci dati tabella
    col_labels = ["Dataset", "N", "D"] + \
                 [f"{m}\nAcc" for m in METHOD_NAMES] + \
                 [f"{m}\nTempo (s)" for m in METHOD_NAMES]
    
    table_data = []
    for ds_name in datasets:
        ds_results = [r for r in results if r["dataset"] == ds_name]
        if not ds_results:
            continue
        
        row = [ds_name, str(ds_results[0]["N"]), str(ds_results[0]["D"])]
        
        for method in METHOD_NAMES:
            r = next((r for r in ds_results if r["method"] == method), None)
            if r and r["accuracy"] is not None:
                row.append(f"{r['accuracy']:.4f}")
            else:
                row.append("–")
        
        for method in METHOD_NAMES:
            r = next((r for r in ds_results if r["method"] == method), None)
            if r and r["t_total"] is not None:
                row.append(f"{r['t_total']:.2f}")
            else:
                row.append("–")
        
        table_data.append(row)
    
    if not table_data:
        plt.close(fig)
        return
    
    table = ax.table(cellText=table_data, colLabels=col_labels, 
                     loc='center', cellLoc='center')
    
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.6)
    
    # Stile header
    for j in range(len(col_labels)):
        cell = table[0, j]
        cell.set_facecolor('#0f3460')
        cell.set_text_props(fontweight='bold', color='white')
    
    # Stile celle dati + evidenziazione migliore accuracy
    for i in range(len(table_data)):
        bg = '#1a1a2e' if i % 2 == 0 else '#16213e'
        for j in range(len(col_labels)):
            cell = table[i + 1, j]
            cell.set_facecolor(bg)
            cell.set_text_props(color='white')
            
            if 3 <= j < 3 + len(METHOD_NAMES):
                val = table_data[i][j]
                if val != "–":
                    acc_vals = [float(table_data[i][k]) for k in range(3, 3 + len(METHOD_NAMES))
                               if table_data[i][k] != "–"]
                    if acc_vals and float(val) == max(acc_vals):
                        cell.set_text_props(color='#2ecc71', fontweight='bold')
    
    ax.set_title("Riepilogo benchmark PivotTree — 4 metodi × 5 dataset", 
                 fontsize=14, fontweight='bold', color='white', pad=20)
    
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "bench_pt_summary.png")
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f" Grafico salvato: {path}")


# ══════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("█" * 70)
    print(f"  BENCHMARK PivotTree — {len(METHOD_NAMES)} metodi (incl. {len(NYSTROM_SELECTORS)} selectors Nyström)")
    print("█" * 70)
    
    results = run_benchmark()
    
    # ── Tabella riepilogativa finale ──
    _print_header("RIEPILOGO FINALE")
    
    datasets = list(dict.fromkeys(r["dataset"] for r in results))
    
    summary_rows = []
    for ds_name in datasets:
        ds_results = [r for r in results if r["dataset"] == ds_name]
        row = [ds_name, str(ds_results[0]["N"])]
        for method in METHOD_NAMES:
            r = next((r for r in ds_results if r["method"] == method), None)
            if r and r["accuracy"] is not None:
                row.append(f"{r['accuracy']:.4f}")
            else:
                row.append("–")
        for method in METHOD_NAMES:
            r = next((r for r in ds_results if r["method"] == method), None)
            if r and r["t_total"] is not None:
                row.append(f"{r['t_total']:.2f}s")
            else:
                row.append("–")
        summary_rows.append(row)
    
    _print_table(
        ["Dataset", "N"] + [f"Acc {m}" for m in METHOD_NAMES] + [f"Time {m}" for m in METHOD_NAMES],
        summary_rows
    )
    
    # ── Generazione grafici ──
    _print_header("GENERAZIONE GRAFICI")
    
    valid_results = [r for r in results if r["accuracy"] is not None]
    if valid_results:
        plot_accuracy_comparison(valid_results)
        plot_timing_comparison(valid_results)
        plot_accuracy_vs_time(valid_results)
        plot_summary_table(valid_results)
    
    print("\n" + "█" * 70)
    print(f"  BENCHMARK COMPLETATI ({len(METHOD_NAMES)} metodi) — Grafici in: {OUTPUT_DIR}/")
    print("█" * 70)
