"""
test_visual_regression.py
=========================
Visual tests: confronto grafico tra il modello di regressione addestrato
sul dataset completo e quello addestrato sul mini-dataset (quantile-binned).

Produce 3 figure:
  Fig R1 – Binning: scatter dei campioni originali + bin edges + medie per bin
  Fig R2 – Decision Tree Regressor: predizione full vs compact
  Fig R3 – Compact dataset: visualizzazione dei punti rappresentativi e pesi
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor

import sys as _sys
_sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from discretization import quantile_binning

_HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(_HERE, "figures/regression"), exist_ok=True)
FIG_DIR = os.path.join(_HERE, "figures/regression")

# ─────────────────────────────────────────────────────────────────────────────
# Setup: synthetic regression data  (y ≈ sin(x) + noise)
# ─────────────────────────────────────────────────────────────────────────────
rng = np.random.default_rng(42)
N = 500
X_full_1d = rng.uniform(0, 10, size=N)
y_full = np.sin(X_full_1d) + 0.3 * rng.standard_normal(N)

X_full = X_full_1d.reshape(-1, 1)   # (N, 1) for sklearn

n_bins = 50
X_mini, y_means, counts, bin_edges = quantile_binning(X_full_1d, y_full, n_bins=n_bins)


print(f"Dataset originale : {X_full.shape[0]} campioni")
print(f"Mini-dataset      : {X_mini.shape[0]} righe  (n_bins richiesti={n_bins})")
print(f"Bin edges         : {len(bin_edges)} boundaries  →  {len(bin_edges)-1} bins")

# Grid for prediction curves
x_grid = np.linspace(X_full_1d.min() - 0.5, X_full_1d.max() + 0.5, 500).reshape(-1, 1)

# ─────────────────────────────────────────────────────────────────────────────
# Common style
# ─────────────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "figure.facecolor": "#f8f9fa",
    "axes.facecolor": "#ffffff",
    "axes.grid": True,
    "grid.alpha": 0.3,
})

COLOR_SCATTER = "#90caf9"     # azzurro chiaro per i punti raw
COLOR_MEAN    = "#e53935"     # rosso per le medie dei bin
COLOR_FULL    = "#1565c0"     # blu per la curva full
COLOR_COMPACT = "#e53935"     # rosso per la curva compact


# ─────────────────────────────────────────────────────────────────────────────
# Fig R1 – Binning: scatter + bin edges + medie per bin
# ─────────────────────────────────────────────────────────────────────────────
fig1, ax1 = plt.subplots(figsize=(10, 5))
fig1.suptitle("Fig R1 – Quantile Binning: campioni, bin edges e medie per bin",
              fontweight="bold")

# Raw scatter
ax1.scatter(X_full_1d, y_full, s=8, alpha=0.35, color=COLOR_SCATTER,
            label="Campioni originali", zorder=2)

# Bin edges (vertical lines)
for edge in bin_edges:
    ax1.axvline(edge, color="gray", ls="--", lw=0.6, alpha=0.5)

# Bin midpoints + mean targets (big red dots with error bars for real weight)
sizes = counts / counts.max() * 20 + 20   # area proporzionale al conteggio
ax1.scatter(X_mini[:, 0], y_means, s=sizes, color=COLOR_MEAN,
            edgecolors="black", linewidths=0.6, zorder=5, alpha=0.85,
            label="ȳ per bin (size ∝ Ni)")

# Horizontal bars showing the bin extent for each point
for i in range(len(y_means)):
    # find the edges surrounding this midpoint
    lo_idx = np.searchsorted(bin_edges, X_mini[i, 0], side="right") - 1
    lo_idx = max(lo_idx, 0)
    hi_idx = min(lo_idx + 1, len(bin_edges) - 1)
    ax1.hlines(y_means[i], bin_edges[lo_idx], bin_edges[hi_idx],
               color=COLOR_MEAN, lw=1.5, alpha=0.5, zorder=4)

ax1.set_xlabel("X (feature)")
ax1.set_ylabel("y (target)")
ax1.legend(loc="upper right")

fig1.tight_layout()
fig1.savefig(f"{FIG_DIR}/fig_r1_binning.png", dpi=150, bbox_inches="tight")
print("✓ Salvato figures/fig_r1_binning.png")


# ─────────────────────────────────────────────────────────────────────────────
# Fig R2 – Decision Tree Regressor: full vs compact
# ─────────────────────────────────────────────────────────────────────────────
dt_full = DecisionTreeRegressor(max_depth=1, random_state=0)
dt_full.fit(X_full, y_full)

dt_mini = DecisionTreeRegressor(max_depth=1, random_state=0)
dt_mini.fit(X_mini, y_means, sample_weight=counts)

pred_full = dt_full.predict(x_grid)
pred_mini = dt_mini.predict(x_grid)

fig2, axes2 = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
fig2.suptitle("Fig R2 – Decision Tree Regressor (max_depth=1): full vs compact",
              fontweight="bold")

for ax, pred, title, dt, color in [
    (axes2[0], pred_full, f"Dataset COMPLETO ({N} campioni)", dt_full, COLOR_FULL),
    (axes2[1], pred_mini, f"Dataset COMPATTO ({X_mini.shape[0]} righe pesate)",
     dt_mini, COLOR_COMPACT),
]:
    # Raw scatter (same on both panels)
    ax.scatter(X_full_1d, y_full, s=6, alpha=0.2, color=COLOR_SCATTER, zorder=1)
    # Prediction curve
    ax.plot(x_grid, pred, color=color, lw=2.5, zorder=3,
            label=f"Pred (threshold={dt.tree_.threshold[0]:.3f})")

    # DT threshold line
    ax.axvline(dt.tree_.threshold[0], color="purple", ls=":", lw=2, alpha=0.7,
               label=f"split @ {dt.tree_.threshold[0]:.3f}")

    ax.set_title(title)
    ax.set_xlabel("X")
    ax.legend(loc="upper right")

axes2[0].set_ylabel("y")

# On compact panel, show the bin representative points
ax_mini = axes2[1]
ax_mini.scatter(X_mini[:, 0], y_means, s=30, color=COLOR_MEAN,
                edgecolors="black", linewidths=0.5, zorder=4, alpha=0.8,
                label="Punti mini-dataset")
ax_mini.legend(loc="upper right")

fig2.tight_layout()
fig2.savefig(f"{FIG_DIR}/fig_r2_decision_tree_regressor.png", dpi=150,
             bbox_inches="tight")
print("✓ Salvato figures/fig_r2_decision_tree_regressor.png")

# Print the comparison
print(f"\n  DT full  → split threshold = {dt_full.tree_.threshold[0]:.6f}")
print(f"  DT mini  → split threshold = {dt_mini.tree_.threshold[0]:.6f}")
diff = abs(dt_full.tree_.threshold[0] - dt_mini.tree_.threshold[0])
print(f"  Differenza assoluta       = {diff:.6f}")


# ─────────────────────────────────────────────────────────────────────────────
# Fig R3 – Compact dataset: punti rappresentativi e i loro pesi
# ─────────────────────────────────────────────────────────────────────────────
fig3, ax3 = plt.subplots(figsize=(10, 4.5))
fig3.suptitle("Fig R3 – CIAO Compact dataset: punti rappresentativi (size ∝ Ni)",
              fontweight="bold")

# Raw scatter in background
ax3.scatter(X_full_1d, y_full, s=6, alpha=0.35, color=COLOR_SCATTER,
            label="Campioni originali", zorder=1)

# Bin edges
for edge in bin_edges:
    ax3.axvline(edge, color="gray", ls="--", lw=0.5, alpha=0.35)

# Big dots for the mini-dataset
ax3.scatter(X_mini[:, 0], y_means, s=9, color=COLOR_MEAN,
            edgecolors="black", linewidths=0.7, zorder=5, alpha=0.85,
            label="ȳ per bin")

ax3.set_xlabel("X (feature)")
ax3.set_ylabel("ȳ (media target nel bin)")
ax3.legend(loc="upper right")

fig3.tight_layout()
fig3.savefig(f"{FIG_DIR}/fig_r3_compact_dataset.png", dpi=150, bbox_inches="tight")
print("✓ Salvato figures/fig_r3_compact_dataset.png")

print("\nTutti i grafici di regressione salvati in figures/")
