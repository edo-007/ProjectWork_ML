"""
Benchmark comparativo:

  ORIG  discretizer.py             puro Python/NumPy, ricorsione
  V2    discretizer_numba.py       @njit stack iterativo + build contingency njit

Misura EqualFreq e EntropyMDL al variare di N e produce un grafico con 4 subplot.

Esecuzione:
    python -m tests.benchmarks

Dipendenze: numpy, matplotlib
Dipendenze opzionali: numba  (se assente @njit e' un no-op — benchmark mostra
                              comunque la differenza algoritmica)
"""

import sys
import time
import unittest.mock as mock

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D

# ---------------------------------------------------------------------------
# Gestione Numba opzionale
# ---------------------------------------------------------------------------
try:
    import numba  # noqa: F401
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    def _njit(*args, **kwargs):
        def decorator(f):
            return f
        return decorator
    _numba_mock = mock.MagicMock()
    _numba_mock.njit = _njit
    sys.modules["numba"] = _numba_mock

# Gli import standard devono avvenire DOPO l'eventuale mock di Numba
from discretization.discretizer import EqualFreq as OrigEqualFreq, EntropyMDL as OrigEntropyMDL
from discretization.discretizer_numba import EqualFreq as NumbaEqualFreq, EntropyMDL as NumbaEntropyMDL

# ---------------------------------------------------------------------------
# Generatori di dati
# ---------------------------------------------------------------------------

def make_1d(n, rng):
    return rng.normal(0, 1, n)

def make_xy(n, n_classes, rng):
    per_class = n // n_classes
    xs, ys = [], []
    for c in range(n_classes):
        xs.append(rng.normal(c * 5, 1.0, per_class))
        ys.append(np.full(per_class, c))
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    idx = rng.permutation(len(x))
    return x[idx], y[idx]

# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------

def timeit(fn, *args, repeats=7):
    """Tempo minimo in ms su `repeats` esecuzioni."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(*args)
        times.append((time.perf_counter() - t0) * 1000)
    return min(times)

# ---------------------------------------------------------------------------
# Configurazione
# ---------------------------------------------------------------------------

SIZES_EQ  = [100, 500, 1_000, 5_000, 10_000, 50_000, 100_000, 500_000]
SIZES_MDL = [100, 500, 1_000, 5_000, 10_000, 20_000, 50_000]
N_CLASSES = 4
N_BINS    = 8
REPEATS   = 7
RNG       = np.random.default_rng(42)

# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

print("=" * 50)
print("Benchmark EqualFreq")
print("=" * 50)

ef_orig, ef_v2 = [], []
for n in SIZES_EQ:
    data = make_1d(n, RNG)
    t_orig = timeit(OrigEqualFreq(n=N_BINS), data, repeats=REPEATS)
    t_v2   = timeit(NumbaEqualFreq(n=N_BINS),   data, repeats=REPEATS)
    ef_orig.append(t_orig)
    ef_v2.append(t_v2)
    print(f"  N={n:>8,}  orig={t_orig:7.3f} ms  v2={t_v2:7.3f} ms")

print()
print("=" * 50)
print("Benchmark EntropyMDL")
print("=" * 50)

mdl_orig, mdl_v2 = [], []
for n in SIZES_MDL:
    x, y = make_xy(n, N_CLASSES, RNG)
    t_orig = timeit(OrigEntropyMDL(), x, y, repeats=REPEATS)
    t_v2   = timeit(NumbaEntropyMDL(),   x, y, repeats=REPEATS)
    mdl_orig.append(t_orig)
    mdl_v2.append(t_v2)
    print(f"  N={n:>8,}  orig={t_orig:7.3f} ms  v2={t_v2:7.3f} ms")

# ---------------------------------------------------------------------------
# Grafico
# ---------------------------------------------------------------------------

DARK_BG  = "#0f1117"
PANEL_BG = "#181c24"
GRID_COL = "#2a2e3a"
C_ORIG   = "#e05c5c"   # rosso   — originale
C_V2     = "#4ec9b0"   # acqua   — v2 njit+stack

plt.rcParams.update({
    "figure.facecolor": DARK_BG,
    "axes.facecolor":   PANEL_BG,
    "axes.edgecolor":   GRID_COL,
    "axes.labelcolor":  "#c8cdd8",
    "axes.grid":        True,
    "grid.color":       GRID_COL,
    "grid.linewidth":   0.6,
    "xtick.color":      "#7a8090",
    "ytick.color":      "#7a8090",
    "text.color":       "#c8cdd8",
    "font.family":      "monospace",
    "legend.facecolor": "#1e2330",
    "legend.edgecolor": GRID_COL,
    "figure.dpi":       130,
})

fig, axes = plt.subplots(2, 2, figsize=(15, 9))

numba_note = (
    "[Numba JIT attivo]"
    if NUMBA_AVAILABLE else
    "[Numba non installato — @njit disabilitato, differenza solo algoritmica]"
)
fig.suptitle(
    f"Benchmark discretizzatori — {numba_note}",
    fontsize=11, fontweight="bold", color="#e8ecf4", y=0.99
)

fmt_x = ticker.FuncFormatter(lambda x, _: f"{int(x):,}".replace(",", "."))
fmt_y = ticker.FuncFormatter(lambda x, _: f"{x:.3g}")


def plot_times(ax, sizes, t_orig, t_v2, title):
    ax.set_title(title, fontsize=10, color="#e8ecf4", pad=8)
    ax.plot(sizes, t_orig, color=C_ORIG, lw=2, marker="o", ms=5, label="originale")
    ax.plot(sizes, t_v2, color=C_V2,  lw=2, marker="s", ms=5,
            label="Numba ottimizzato")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("N campioni", fontsize=9)
    ax.set_ylabel("Tempo (ms)", fontsize=9)
    ax.xaxis.set_major_formatter(fmt_x)
    ax.yaxis.set_major_formatter(fmt_y)
    ax.legend(fontsize=8)


def plot_speedup(ax, sizes, t_orig, t_v2, title):
    ax.set_title(title, fontsize=10, color="#e8ecf4", pad=8)
    ax.axhline(1, color="#555a6a", lw=1.2, linestyle="--", label="baseline (1x)")

    sp_v2 = [o / n for o, n in zip(t_orig, t_v2)]
    ax.fill_between(sizes, 1, sp_v2,
                    where=[s >= 1 for s in sp_v2], color=C_V2, alpha=0.12)
    ax.fill_between(sizes, 1, sp_v2,
                    where=[s <  1 for s in sp_v2], color=C_ORIG, alpha=0.12)
    ax.plot(sizes, sp_v2, color=C_V2, lw=2.5, marker="s", ms=5,
            label="speedup vs orig")

    # Annota max e min di v2
    max_i = int(np.argmax(sp_v2))
    min_i = int(np.argmin(sp_v2))
    ax.annotate(f" {sp_v2[max_i]:.1f}x", xy=(sizes[max_i], sp_v2[max_i]),
                color=C_V2, fontsize=9, fontweight="bold", va="bottom")
    if sp_v2[min_i] < 0.95:
        ax.annotate(f" {sp_v2[min_i]:.2f}x", xy=(sizes[min_i], sp_v2[min_i]),
                    color=C_ORIG, fontsize=9, fontweight="bold", va="top")

    ax.set_xscale("log")
    ax.set_xlabel("N campioni", fontsize=9)
    ax.set_ylabel("Speedup  (orig / versione)", fontsize=9)
    ax.xaxis.set_major_formatter(fmt_x)
    ax.legend(fontsize=8)


plot_times(axes[0, 0], SIZES_EQ,  ef_orig,  ef_v2,
           f"EqualFreq — tempo assoluto  (n_bins={N_BINS})")
plot_speedup(axes[0, 1], SIZES_EQ, ef_orig, ef_v2,
             "EqualFreq — speedup vs originale")

plot_times(axes[1, 0], SIZES_MDL, mdl_orig, mdl_v2,
           f"EntropyMDL — tempo assoluto  ({N_CLASSES} classi)")
plot_speedup(axes[1, 1], SIZES_MDL, mdl_orig, mdl_v2,
             "EntropyMDL — speedup vs originale")

# Legenda globale
legend_elements = [
    Line2D([0],[0], color=C_ORIG, lw=2, marker="o", ms=5, label="originale (puro Python/NumPy)"),
    Line2D([0],[0], color=C_V2,   lw=2, marker="s", ms=5, label="Numba + ottimizzazione iterativa"),
]
fig.legend(handles=legend_elements, loc="lower center", ncol=2,
           fontsize=9, framealpha=0.85, bbox_to_anchor=(0.5, 0.01))

fig.tight_layout(rect=[0, 0.05, 1, 0.97])

out_path = "benchmark_discretizer.png"
fig.savefig(out_path, bbox_inches="tight", facecolor=DARK_BG)
print(f"\nGrafico salvato in: {out_path}")

# ---------------------------------------------------------------------------
# Tabella riassuntiva speedup
# ---------------------------------------------------------------------------
print("\n--- Speedup Numba vs originale ---")
print(f"{'Metodo':<14} {'N':>10}  {'orig':>9}  {'Numba':>9}  {'speedup':>8}")
print("-" * 55)
for n, o, v2 in zip(SIZES_EQ, ef_orig, ef_v2):
    print(f"{'EqualFreq':<14} {n:>10,}  {o:>8.3f}  {v2:>8.3f}  {o/v2:>7.2f}x")
print()
for n, o, v2 in zip(SIZES_MDL, mdl_orig, mdl_v2):
    print(f"{'EntropyMDL':<14} {n:>10,}  {o:>8.3f}  {v2:>8.3f}  {o/v2:>7.2f}x")
