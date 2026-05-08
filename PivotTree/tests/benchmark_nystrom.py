"""
Benchmark suite per i metodi di distanza/similarità.

Confronta 4 approcci:
  1. Naive     — NaivePairwiseDistance (matrice completa precalcolata)
  2. Lazy      — LazyPairwiseDistance  (calcolo on-demand)
  3. Nystrom Lazy  — NystromLazySimilarity(precompute_embeddings=False)
  4. Nystrom Eager — NystromLazySimilarity(precompute_embeddings=True)

$ python tests/benchmark_nystrom.py

Genera:
  - Tabelle a terminale con risultati
  - Grafici PNG in Output/
"""

import sys
import os
import time
import tracemalloc
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import rbf_kernel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from distance_methods import NaivePairwiseDistance, LazyPairwiseDistance, NystromLazySimilarity


# ──────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "Output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Palette coerente per i 4 metodi
COLORS = {
    "Naive":         "#e74c3c",
    "Lazy":          "#3498db",
    "Nystrom Lazy":  "#2ecc71",
    "Nystrom Eager": "#f39c12",
}
MARKERS = {
    "Naive":         "D",
    "Lazy":          "^",
    "Nystrom Lazy":  "o",
    "Nystrom Eager": "s",
}

# Colori per selector
COLORS_SEL = {
    "random":          "#3498db",
    "farthest_point":  "#e67e22",
    "kmeans_instances": "#27ae60",
}

METHOD_ORDER = ["Naive", "Lazy", "Nystrom Lazy", "Nystrom Eager"]


# ──────────────────────────────────────────────────────────────
# Utilità misurazione
# ──────────────────────────────────────────────────────────────

def _measure_memory(factory):
    """Ritorna (oggetto, MB allocati)."""
    tracemalloc.start()
    snap1 = tracemalloc.take_snapshot()
    obj = factory()
    snap2 = tracemalloc.take_snapshot()
    diff_mb = sum(s.size_diff for s in snap2.compare_to(snap1, 'lineno')) / 1024**2
    tracemalloc.stop()
    return obj, max(diff_mb, 0.0)


def _measure_time(fn, repeats=3):
    """Ritorna il tempo medio in secondi."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return np.mean(times)


def _frobenius_error(K_approx, K_exact):
    """Errore relativo di Frobenius."""
    return np.linalg.norm(K_exact - K_approx, 'fro') / np.linalg.norm(K_exact, 'fro')


def _print_header(title):
    print()
    print("=" * 70)
    print(f"  {title}")
    print("=" * 70)


def _print_table(headers, rows, col_widths=None):
    """Stampa tabella formattata."""
    if col_widths is None:
        col_widths = [max(len(str(h)), max((len(str(r[i])) for r in rows), default=0)) + 2
                      for i, h in enumerate(headers)]

    header_line = "  ".join(f"{h:>{w}}" for h, w in zip(headers, col_widths))
    print(f"\n{header_line}")
    print("-" * len(header_line))
    for row in rows:
        print("  ".join(f"{str(v):>{w}}" for v, w in zip(row, col_widths)))
    print()


def _add_legend(ax, **kwargs):
    """Aggiunge legenda con stile coerente."""
    ax.legend(fontsize=10, framealpha=0.9, **kwargs)


# ══════════════════════════════════════════════════════════════
# BENCHMARK 1: Memoria — tutti e 4 i metodi
# ══════════════════════════════════════════════════════════════

def bench_memory_comparison(N_list, D=20, n_components=100):
    _print_header("BENCHMARK 1: Confronto memoria  (4 metodi)")
    print(f"  D={D}, n_components={n_components}")

    rng = np.random.default_rng(42)
    results = []

    for N in N_list:
        X = rng.random((N, D)).astype(np.float64)
        row = {"N": N}

        # Naive
        try:
            _, mem = _measure_memory(lambda: NaivePairwiseDistance(X))
            row["Naive"] = mem
        except MemoryError:
            row["Naive"] = None

        # Lazy (senza tracking)
        _, mem = _measure_memory(lambda: LazyPairwiseDistance(X, track_usage=False))
        row["Lazy"] = mem

        # Nystrom Lazy
        _, mem = _measure_memory(lambda: NystromLazySimilarity(
            X, n_components=min(n_components, N), random_state=0))
        row["Nystrom Lazy"] = mem

        # Nystrom Eager
        _, mem = _measure_memory(lambda: NystromLazySimilarity(
            X, n_components=min(n_components, N), precompute_embeddings=True, random_state=0))
        row["Nystrom Eager"] = mem

        results.append(row)

    # Tabella
    headers = ["N", "Naive (MB)", "Lazy (MB)", "Nystrom Lazy (MB)", "Nystrom Eager (MB)"]
    table_rows = [
        [r["N"],
         f"{r['Naive']:.2f}" if r["Naive"] is not None else "OOM",
         f"{r['Lazy']:.2f}",
         f"{r['Nystrom Lazy']:.2f}",
         f"{r['Nystrom Eager']:.2f}"]
        for r in results
    ]
    _print_table(headers, table_rows)

    # Grafico
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Confronto memoria  |  D={D}, m={n_components}", fontsize=14, fontweight='bold')

    ns = [r["N"] for r in results]
    for method in METHOD_ORDER:
        vals = [r[method] for r in results]
        if any(v is None for v in vals):
            valid = [(n, v) for n, v in zip(ns, vals) if v is not None]
            if valid:
                axes[0].plot([v[0] for v in valid], [v[1] for v in valid],
                             f'{MARKERS[method]}-', color=COLORS[method], label=method, linewidth=2, markersize=7)
        else:
            axes[0].plot(ns, vals, f'{MARKERS[method]}-', color=COLORS[method], label=method, linewidth=2, markersize=7)

    axes[0].set_xlabel("N (campioni)", fontsize=12)
    axes[0].set_ylabel("Memoria allocata (MB)", fontsize=12)
    axes[0].set_title("Tutti i metodi", fontsize=12)
    axes[0].grid(True, linestyle='--', alpha=0.4)
    _add_legend(axes[0])

    # Zoom: solo i 3 metodi efficienti (senza Naive)
    for method in ["Lazy", "Nystrom Lazy", "Nystrom Eager"]:
        vals = [r[method] for r in results]
        axes[1].plot(ns, vals, f'{MARKERS[method]}-', color=COLORS[method], label=method, linewidth=2, markersize=7)

    axes[1].set_xlabel("N (campioni)", fontsize=12)
    axes[1].set_ylabel("Memoria allocata (MB)", fontsize=12)
    axes[1].set_title("Zoom: Lazy + Nystrom", fontsize=12)
    axes[1].grid(True, linestyle='--', alpha=0.4)
    _add_legend(axes[1])

    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, "bench_memory.png")
    fig.savefig(path, dpi=150)
    print(f"  📊 Grafico salvato: {path}")
    plt.close(fig)
    return results


# ══════════════════════════════════════════════════════════════
# BENCHMARK 2: Tempo init — tutti e 4 i metodi
# ══════════════════════════════════════════════════════════════

def bench_init_time(X, n_components_list):
    _print_header("BENCHMARK 2: Tempo di inizializzazione (4 metodi)")
    print(f"  N={X.shape[0]}, D={X.shape[1]}")

    results = []
    for m in n_components_list:
        row = {"m": m}

        row["Naive"] = _measure_time(lambda: NaivePairwiseDistance(X))
        row["Lazy"] = _measure_time(lambda: LazyPairwiseDistance(X, track_usage=False))
        row["Nystrom Lazy"] = _measure_time(lambda: NystromLazySimilarity(X, 
                                                    n_components=m, 
                                                    precompute_embeddings=False, 
                                                    random_state=0)
                                        )
        row["Nystrom Eager"] = _measure_time(lambda: NystromLazySimilarity(X, 
                                                    n_components=m, 
                                                    precompute_embeddings=True, 
                                                    random_state=0)
                                        )
        results.append(row)

    # Tabella
    headers = ["n_comp", "Naive (s)", "Lazy (s)", "Nystrom Lazy (s)", "Nystrom Eager (s)"]
    table_rows = [[r["m"], f"{r['Naive']:.4f}", f"{r['Lazy']:.6f}",
                    f"{r['Nystrom Lazy']:.4f}", f"{r['Nystrom Eager']:.4f}"] for r in results]
    _print_table(headers, table_rows)

    # Grafico
    ms = [r["m"] for r in results]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Tempo di inizializzazione  |  N={X.shape[0]}", fontsize=14, fontweight='bold')

    # Grafico con tutti
    for method in METHOD_ORDER:
        vals = [r[method] for r in results]
        # Naive e Lazy sono costanti rispetto a m, li disegniamo come linee orizzontali
        if method in ("Naive", "Lazy"):
            axes[0].axhline(y=vals[0], color=COLORS[method], linestyle='--',
                            label=f"{method} ({vals[0]:.4f}s)", linewidth=2, alpha=0.8)
        else:
            axes[0].plot(ms, vals, f'{MARKERS[method]}-', color=COLORS[method],
                         label=method, linewidth=2, markersize=7)

    axes[0].set_xlabel("n_components (m)", fontsize=12)
    axes[0].set_ylabel("Tempo (s)", fontsize=12)
    axes[0].set_title("Tutti i metodi", fontsize=12)
    axes[0].grid(True, linestyle='--', alpha=0.4)
    _add_legend(axes[0])

    # Zoom: solo Nystrom
    for method in ["Nystrom Lazy", "Nystrom Eager"]:
        vals = [r[method] for r in results]
        axes[1].plot(ms, vals, f'{MARKERS[method]}-', color=COLORS[method],
                     label=method, linewidth=2, markersize=7)

    axes[1].set_xlabel("n_components (m)", fontsize=12)
    axes[1].set_ylabel("Tempo (s)", fontsize=12)
    axes[1].set_title("Zoom: Nystrom Lazy vs Eager", fontsize=12)
    axes[1].grid(True, linestyle='--', alpha=0.4)
    _add_legend(axes[1])

    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, "bench_init_time.png")
    fig.savefig(path, dpi=150)
    print(f"  📊 Grafico salvato: {path}")
    plt.close(fig)
    return results


# ══════════════════════════════════════════════════════════════
# BENCHMARK 3: Tempo query — tutti e 4 i metodi
# ══════════════════════════════════════════════════════════════

def bench_query_time(X, n_components_list, query_size=200):
    _print_header(f"BENCHMARK 3: Tempo query  (4 metodi, query {query_size}×{query_size})")

    rows_idx = np.arange(query_size)
    cols_idx = np.arange(query_size, 2 * query_size)

    # Naive e Lazy: costanti rispetto a m, li misuriamo una volta
    naive_obj = NaivePairwiseDistance(X)
    lazy_obj = LazyPairwiseDistance(X, track_usage=False)
 
    # Li calcolo una volta sola, sono indipendenti da `m`
    t_naive = _measure_time(lambda: naive_obj[rows_idx, cols_idx], repeats=5)
    t_lazy = _measure_time(lambda: lazy_obj[rows_idx, cols_idx], repeats=5)

    results = []
    for m in n_components_list:
        row = {"m": m, "Naive": t_naive, "Lazy": t_lazy}

        nys_lazy = NystromLazySimilarity(X, n_components=m, precompute_embeddings=False, random_state=0)
        nys_eager = NystromLazySimilarity(X, n_components=m, precompute_embeddings=True, random_state=0)

        row["Nystrom Lazy"] = _measure_time(lambda: nys_lazy[rows_idx, cols_idx], repeats=5)
        row["Nystrom Eager"] = _measure_time(lambda: nys_eager[rows_idx, cols_idx], repeats=5)
        results.append(row)

    # Tabella
    headers = ["n_comp", "Naive (s)", "Lazy (s)", "Nystrom Lazy (s)", "Nystrom Eager (s)"]
    table_rows = [
        [r["m"], f"{r['Naive']:.5f}", f"{r['Lazy']:.5f}", f"{r['Nystrom Lazy']:.5f}", f"{r['Nystrom Eager']:.5f}"] 
        for r in results 
    ]
    _print_table(headers, table_rows)

    # Grafico
    ms = [r["m"] for r in results]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Tempo di query ({query_size}×{query_size})  |  N={X.shape[0]}", fontsize=14, fontweight='bold')

    for method in METHOD_ORDER:
        vals = [r[method] for r in results]
        if method in ("Naive", "Lazy"):
            axes[0].axhline(y=vals[0], color=COLORS[method], linestyle='--',
                            label=f"{method} ({vals[0]*1000:.2f}ms)", linewidth=2, alpha=0.8)
        else:
            axes[0].plot(ms, vals, f'{MARKERS[method]}-', color=COLORS[method],
                         label=method, linewidth=2, markersize=7)

    axes[0].set_xlabel("n_components (m)", fontsize=12)
    axes[0].set_ylabel("Tempo query (s)", fontsize=12)
    axes[0].set_title("Tutti i metodi", fontsize=12)
    axes[0].grid(True, linestyle='--', alpha=0.4)
    _add_legend(axes[0])

    # Zoom: solo Nystrom
    for method in ["Nystrom Lazy", "Nystrom Eager"]:
        vals = [r[method] for r in results]
        axes[1].plot(ms, vals, f'{MARKERS[method]}-', color=COLORS[method],
                     label=method, linewidth=2, markersize=7)
    axes[1].set_xlabel("n_components (m)", fontsize=12)
    axes[1].set_ylabel("Tempo query (s)", fontsize=12)
    axes[1].set_title("Zoom: Nystrom Lazy vs Eager", fontsize=12)
    axes[1].grid(True, linestyle='--', alpha=0.4)
    _add_legend(axes[1])

    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, "bench_query_time.png")
    fig.savefig(path, dpi=150)
    print(f"  📊 Grafico salvato: {path}")
    plt.close(fig)
    return results


# ══════════════════════════════════════════════════════════════
# BENCHMARK 4: Errore vs n_components (curva convergenza)
# ══════════════════════════════════════════════════════════════

def bench_error_vs_m(X, n_components_list, sample=300):
    _print_header("BENCHMARK 4: Errore di approssimazione vs n_components")
    print("  (Naive e Lazy sono esatti → errore = 0, mostrati solo Nystrom)")

    rng = np.random.default_rng(99)
    idx = rng.choice(X.shape[0], size=min(sample, X.shape[0]), replace=False)
    K_exact = rbf_kernel(X[idx], X[idx])

    results = []
    for m in n_components_list:
        nys = NystromLazySimilarity(X, n_components=m, random_state=0)
        K_approx = nys[idx, idx]
        err = _frobenius_error(K_approx, K_exact)
        max_abs = np.max(np.abs(K_exact - K_approx))
        results.append({"m": m, "frob_rel": err, "max_abs": max_abs})

    # Tabella
    headers = ["n_comp", "Errore Frob Rel", "Max |Diff|"]
    table_rows = [[r["m"], f"{r['frob_rel']:.6f}", f"{r['max_abs']:.6f}"] for r in results]
    _print_table(headers, table_rows)

    # Grafico
    ms = [r["m"] for r in results]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"Convergenza dell'approssimazione Nystrom  |  N={X.shape[0]}, sample={len(idx)}", fontsize=14, fontweight='bold')

    ax = axes[0]
    ax.plot(ms, [r["frob_rel"] for r in results], 'o-', color="#e74c3c", linewidth=2, markersize=6)
    ax.axhline(y=0, color='gray', linestyle=':', alpha=0.5, label="Esatto (Naive/Lazy)")
    ax.set_xlabel("n_components (m)", fontsize=12)
    ax.set_ylabel("Errore relativo di Frobenius", fontsize=12)
    ax.set_title("Errore Frobenius", fontsize=12)
    ax.set_ylim(bottom=-0.002)
    ax.grid(True, linestyle='--', alpha=0.4)
    _add_legend(ax)

    ax = axes[1]
    ax.plot(ms, [r["max_abs"] for r in results], 's-', color="#8e44ad", linewidth=2, markersize=6)
    ax.axhline(y=0, color='gray', linestyle=':', alpha=0.5, label="Esatto (Naive/Lazy)")
    ax.set_xlabel("n_components (m)", fontsize=12)
    ax.set_ylabel("Max |K_exact - K_approx|", fontsize=12)
    ax.set_title("Errore massimo elemento", fontsize=12)
    ax.set_ylim(bottom=-0.005)
    ax.grid(True, linestyle='--', alpha=0.4)
    _add_legend(ax)

    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, "bench_error_convergence.png")
    fig.savefig(path, dpi=150)
    print(f"  📊 Grafico salvato: {path}")
    plt.close(fig)
    return results


# ══════════════════════════════════════════════════════════════
# BENCHMARK 5: Confronto selector (con asse Y fisso)
# ══════════════════════════════════════════════════════════════

def bench_selectors(X, n_components=100, sample=300):
    _print_header(f"BENCHMARK 5: Confronto selector  (n_components={n_components})")

    selectors = ["random", "farthest_point", "kmeans_instances"]
    rng = np.random.default_rng(99)
    idx = rng.choice(X.shape[0], size=min(sample, X.shape[0]), replace=False)
    K_exact = rbf_kernel(X[idx], X[idx])

    results = []
    for sel in selectors:
        _, mem = _measure_memory(lambda: NystromLazySimilarity(
            X, n_components=n_components, selector=sel, random_state=0))

        t_init = _measure_time(lambda: NystromLazySimilarity(
            X, n_components=n_components, selector=sel, random_state=0))

        nys = NystromLazySimilarity(X, n_components=n_components, selector=sel, random_state=0)
        K_approx = nys[idx, idx]
        err = _frobenius_error(K_approx, K_exact)

        results.append({"selector": sel, "mem_mb": mem, "t_init": t_init, "frob_error": err})

    # Tabella
    headers = ["Selector", "Mem (MB)", "Init (s)", "Errore Frob"]
    table_rows = [
        [r["selector"], f"{r['mem_mb']:.2f}", f"{r['t_init']:.4f}", f"{r['frob_error']:.6f}"]
        for r in results
    ]
    _print_table(headers, table_rows)

    # Grafico
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(f"Confronto selector  |  N={X.shape[0]}, m={n_components}", fontsize=14, fontweight='bold')

    sels = [r["selector"] for r in results]
    bar_colors = [COLORS_SEL.get(s, "#95a5a6") for s in sels]

    metrics_cfg = [
        ("mem_mb",     "Memoria (MB)",          "Memoria"),
        ("t_init",     "Tempo init (s)",         "Tempo di init"),
        ("frob_error", "Errore Frobenius relativo", "Qualità approssimazione"),
    ]

    for ax, (metric, ylabel, title) in zip(axes, metrics_cfg):
        vals = [r[metric] for r in results]
        bars = ax.bar(sels, vals, color=bar_colors, edgecolor='white', linewidth=1.2)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.grid(axis='y', linestyle='--', alpha=0.4)

        # Etichette sui bar
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f"{v:.4f}", ha='center', va='bottom', fontsize=9)

        # Asse Y fisso per errore: da 0 a un range leggibile
        if metric == "frob_error":
            max_err = max(vals) if vals else 0.01
            ax.set_ylim(0, max_err * 1.5)
            ax.ticklabel_format(axis='y', style='scientific', scilimits=(-3, -3))
        elif metric == "mem_mb":
            ax.set_ylim(0, max(vals) * 1.6)

    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, "bench_selectors.png")
    fig.savefig(path, dpi=150)
    print(f"  📊 Grafico salvato: {path}")
    plt.close(fig)
    return results


# ══════════════════════════════════════════════════════════════
# BENCHMARK 6: Scalabilità su N — tutti e 4 i metodi
# ══════════════════════════════════════════════════════════════

def bench_scalability(N_list, D=20, n_components=100):
    _print_header(f"BENCHMARK 6: Scalabilità su N  (4 metodi, D={D}, m={n_components})")

    rng = np.random.default_rng(42)
    results = []

    for N in N_list:
        X = rng.random((N, D)).astype(np.float64)
        row = {"N": N}

        q = min(100, N // 3)
        rows_q = np.arange(q)
        cols_q = np.arange(q, min(2 * q, N))

        # ── Naive ──
        try:
            row["Naive_init"] = _measure_time(
                lambda: NaivePairwiseDistance(X), repeats=2)
            naive = NaivePairwiseDistance(X)
            row["Naive_query"] = _measure_time(
                lambda: naive[rows_q, cols_q], repeats=3)
            _, mem = _measure_memory(lambda: NaivePairwiseDistance(X))
            row["Naive_mem"] = mem
        except MemoryError:
            row["Naive_init"] = None
            row["Naive_query"] = None
            row["Naive_mem"] = None

        # ── Lazy ──
        row["Lazy_init"] = _measure_time(
            lambda: LazyPairwiseDistance(X, track_usage=False), repeats=2)
        lazy = LazyPairwiseDistance(X, track_usage=False)
        row["Lazy_query"] = _measure_time(
            lambda: lazy[rows_q, cols_q], repeats=3)
        _, mem = _measure_memory(lambda: LazyPairwiseDistance(X, track_usage=False))
        row["Lazy_mem"] = mem

        # ── Nystrom Lazy ──
        m = min(n_components, N)
        row["NysLazy_init"] = _measure_time(
            lambda: NystromLazySimilarity(X, n_components=m, random_state=0), repeats=2)
        nys_l = NystromLazySimilarity(X, n_components=m, random_state=0)
        row["NysLazy_query"] = _measure_time(
            lambda: nys_l[rows_q, cols_q], repeats=3)
        _, mem = _measure_memory(lambda: NystromLazySimilarity(X, n_components=m, random_state=0))
        row["NysLazy_mem"] = mem

        # ── Nystrom Eager ──
        row["NysEager_init"] = _measure_time(
            lambda: NystromLazySimilarity(X, n_components=m, precompute_embeddings=True, random_state=0), repeats=2)
        nys_e = NystromLazySimilarity(X, n_components=m, precompute_embeddings=True, random_state=0)
        row["NysEager_query"] = _measure_time(
            lambda: nys_e[rows_q, cols_q], repeats=3)
        _, mem = _measure_memory(
            lambda: NystromLazySimilarity(X, n_components=m, precompute_embeddings=True, random_state=0))
        row["NysEager_mem"] = mem

        results.append(row)

    # Tabella
    headers = ["N",
               "Naive init(s)", "Lazy init(s)", "NysL init(s)", "NysE init(s)",
               "Naive qry(s)", "Lazy qry(s)", "NysL qry(s)", "NysE qry(s)",
               "Naive (MB)", "Lazy (MB)", "NysL (MB)", "NysE (MB)"]
    table_rows = []
    for r in results:
        def fmt(v, prec=4):
            return f"{v:.{prec}f}" if v is not None else "OOM"
        table_rows.append([
            r["N"],
            fmt(r["Naive_init"]), fmt(r["Lazy_init"]), fmt(r["NysLazy_init"]), fmt(r["NysEager_init"]),
            fmt(r["Naive_query"], 5), fmt(r["Lazy_query"], 5), fmt(r["NysLazy_query"], 5), fmt(r["NysEager_query"], 5),
            fmt(r["Naive_mem"], 2), fmt(r["Lazy_mem"], 2), fmt(r["NysLazy_mem"], 2), fmt(r["NysEager_mem"], 2),
        ])
    _print_table(headers, table_rows)

    # Grafici
    ns = [r["N"] for r in results]

    method_map = {
        "Naive":         {"init": "Naive_init",    "query": "Naive_query",    "mem": "Naive_mem"},
        "Lazy":          {"init": "Lazy_init",     "query": "Lazy_query",     "mem": "Lazy_mem"},
        "Nystrom Lazy":  {"init": "NysLazy_init",  "query": "NysLazy_query",  "mem": "NysLazy_mem"},
        "Nystrom Eager": {"init": "NysEager_init", "query": "NysEager_query", "mem": "NysEager_mem"},
    }

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    fig.suptitle(f"Scalabilità  |  D={D}, m={n_components}", fontsize=14, fontweight='bold')

    metric_labels = [
        ("init",  "Tempo init (s)",  "Tempo inizializzazione"),
        ("query", "Tempo query (s)", f"Tempo query ({min(100, min(N_list)//3)}×{min(100, min(N_list)//3)})"),
        ("mem",   "Memoria (MB)",    "Memoria allocata"),
    ]

    for ax, (metric_key, ylabel, title) in zip(axes, metric_labels):
        for method_name in METHOD_ORDER:
            key = method_map[method_name][metric_key]
            vals = [r[key] for r in results]

            # Gestione OOM per Naive
            if any(v is None for v in vals):
                valid = [(n, v) for n, v in zip(ns, vals) if v is not None]
                if valid:
                    ax.plot([p[0] for p in valid], [p[1] for p in valid],
                            f'{MARKERS[method_name]}-', color=COLORS[method_name],
                            label=method_name, linewidth=2, markersize=7)
            else:
                ax.plot(ns, vals, f'{MARKERS[method_name]}-', color=COLORS[method_name],
                        label=method_name, linewidth=2, markersize=7)

        ax.set_xlabel("N (campioni)", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.4)
        _add_legend(ax, loc='upper left')

        # Asse Y: forza il minimo a 0 per leggibilità
        ax.set_ylim(bottom=0)

    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, "bench_scalability.png")
    fig.savefig(path, dpi=150)
    print(f"  📊 Grafico salvato: {path}")
    plt.close(fig)

    # ── Grafici zoom (senza Naive) ──
    fig2, axes2 = plt.subplots(1, 3, figsize=(18, 5.5))
    fig2.suptitle(f"Scalabilità (Zoom senza Naive)  |  D={D}, m={n_components}", fontsize=14, fontweight='bold')

    for ax, (metric_key, ylabel, title) in zip(axes2, metric_labels):
        for method_name in ["Lazy", "Nystrom Lazy", "Nystrom Eager"]:
            key = method_map[method_name][metric_key]
            vals = [r[key] for r in results]
            ax.plot(ns, vals, f'{MARKERS[method_name]}-', color=COLORS[method_name],
                    label=method_name, linewidth=2, markersize=7)

        ax.set_xlabel("N (campioni)", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(f"{title} (zoom)", fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.set_ylim(bottom=0)
        _add_legend(ax, loc='upper left')

    fig2.tight_layout()
    path2 = os.path.join(OUTPUT_DIR, "bench_scalability_zoom.png")
    fig2.savefig(path2, dpi=150)
    print(f"  📊 Grafico salvato: {path2}")
    plt.close(fig2)

    return results


# ══════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "█" * 70)
    print("  BENCHMARK SUITE — Confronto 4 metodi di distanza/similarità")
    print("█" * 70)

    N, D = 20000, 100
    rng = np.random.default_rng(42)
    X = rng.random((N, D)).astype(np.float64)
    print(f"\n  Dataset principale: N={N}, D={D}")

    # ── 1. Memoria ────────────────────────────────────────────
    bench_memory_comparison([500, 1000, 3000, 5000, 7500, 10000, 15000, 20000], D=D)

    # ── 2. Tempo init ─────────────────────────────────────────
    N_COMP = [10, 25, 50, 100, 200, 400]
    # bench_init_time(X, N_COMP)

    # ── 3. Tempo query ────────────────────────────────────────
    # bench_query_time(X, N_COMP, query_size=200)

    # ── 4. Errore convergenza ─────────────────────────────────
    # bench_error_vs_m(X, [5, 10, 25, 50, 100, 200, 400, 800])

    # ── 5. Confronto selector ─────────────────────────────────
    # bench_selectors(X, n_components=100)

    # ── 6. Scalabilità ────────────────────────────────────────
    # bench_scalability([500, 1000, 2000, 5000, 10000], D=D, n_components=100)

    print("\n" + "█" * 70)
    print("  BENCHMARK COMPLETATI")
    print(f"  Grafici salvati in: {os.path.abspath(OUTPUT_DIR)}/")
    print("█" * 70 + "\n")
