"""
test_visual.py
==============
Visual tests: confronto grafico tra il modello addestrato sul dataset completo
(Iris, sepal length) e quello addestrato sul dataset compatto (3 righe pesate).

Produce 3 figure:
  Fig 1 – Distribuzione intervalli: bar chart delle distribuzioni di y per bin
  Fig 2 – Decision Tree: curva P(classe | x) per full vs compact
  Fig 3 – Logistic Regression: curva P(classe | x) per full vs compact
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")          # salva su file, non apre finestre
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

import sys as _sys
_sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from discretization import EntropyMDLNumba as EntropyMDL
from discretization import get_interval_distributions, build_compact_dataset

_HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(_HERE, "figures/classification"), exist_ok=True)
FIG_DIR = os.path.join(_HERE, "figures/classification")

# ─────────────────────────────────────────────────────────────────────────────
# Setup: Iris, sepal length, cut points
# ─────────────────────────────────────────────────────────────────────────────
column_index = 1    
iris = load_iris()
feature_name = iris.feature_names[column_index]
X_full = iris.data[:, [column_index]]   # (150, 1)
y_full = iris.target          # 0=setosa, 1=versicolor, 2=virginica
class_names = iris.target_names
CLASS_COLORS = ["#4e9af1", "#f1834e", "#6ec96e"]

disc = EntropyMDL()
cut_points = disc(X_full[:, 0], y_full)

cp, distributions = get_interval_distributions(X_full[:, 0], y_full, cut_points)

X_mini, y_mini, weights = build_compact_dataset(cp, distributions, strategy="midpoint")

# Grid for plotting P(y|x)
x_grid = np.linspace(X_full.min() - 0.3, X_full.max() + 0.3, 500).reshape(-1, 1)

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


def add_cut_lines(ax, cuts, ymax=1.0):
    """Draw vertical lines at cut points."""
    for c in cuts:
        ax.axvline(c, color="black", ls="--", lw=1.2, alpha=0.6, label=f"cut @ {c}")


def add_raw_rug(ax, X, y, y_offset=-0.03, height=0.025):
    """Rug plot: one tiny tick per sample at the bottom."""
    for cls in range(3):
        mask = y == cls
        ax.plot(X[mask, 0],
                np.full(mask.sum(), y_offset),
                "|", color=CLASS_COLORS[cls], alpha=0.4,
                markersize=8, markeredgewidth=0.8,
                transform=ax.get_xaxis_transform(), clip_on=False)


# ─────────────────────────────────────────────────────────────────────────────
# Fig 1 – Distribuzione intervalli (bar chart)
# ─────────────────────────────────────────────────────────────────────────────
n_bins = len(distributions)

interval_labels = []
if n_bins == 1:
    interval_labels = ["Tutti i dati\n(bin 0)"]
else:
    for i in range(n_bins):
        if i == 0:
            interval_labels.append(f"< {cut_points[0]:.2f}\n(bin 0)")
        elif i == n_bins - 1:
            interval_labels.append(f"≥ {cut_points[-1]:.2f}\n(bin {i})")
        else:
            interval_labels.append(f"{cut_points[i-1]:.2f} - {cut_points[i]:.2f}\n(bin {i})")

n_classes = 3
bar_width = 0.25

fig1, ax1 = plt.subplots(figsize=(8, 4.5))
fig1.suptitle("Fig 1 – Distribuzione di y in ogni intervallo", fontweight="bold")

x_pos = np.arange(n_bins)
for cls in range(n_classes):
    counts = [distributions[b][cls] for b in range(n_bins)]
    bars = ax1.bar(x_pos + cls * bar_width, counts,
                   width=bar_width, color=CLASS_COLORS[cls],
                   label=class_names[cls], edgecolor="white", linewidth=0.6)
    for bar, cnt in zip(bars, counts):
        if cnt > 0:
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                     str(cnt), ha="center", va="bottom", fontsize=8)

ax1.set_xticks(x_pos + bar_width)
ax1.set_xticklabels(interval_labels)
ax1.set_ylabel("Conteggio campioni")
ax1.set_xlabel("Intervallo di discretizzazione")
ax1.legend(title="Classe")

# Annotate representative values (midpoints used for compact dataset)
unique_reps = np.unique(X_mini)
for i, rv in enumerate(unique_reps):
    ax1.text(i + bar_width, -4.5, f"rep={rv:.2f}", ha="center",
             fontsize=8, color="#555", style="italic",
             transform=ax1.transData)

fig1.tight_layout()
fig1.savefig(f"{FIG_DIR}/fig1_distributions.png", dpi=150, bbox_inches="tight")
print("✓ Salvato figures/fig1_distributions.png")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 2 – Decision Tree: P(y|x)
# ─────────────────────────────────────────────────────────────────────────────
clf_full = DecisionTreeClassifier(max_depth=1, random_state=0)
clf_full.fit(X_full, y_full)

clf_mini = DecisionTreeClassifier(max_depth=1, random_state=0)
clf_mini.fit(X_mini, y_mini, sample_weight=weights)

proba_full = clf_full.predict_proba(x_grid)
proba_mini = clf_mini.predict_proba(x_grid)

fig2, axes2 = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
fig2.suptitle(f"Fig 2 – Decision Tree (max_depth=1): P(classe | {feature_name})", fontweight="bold")

for ax, proba, title, clf in [
    (axes2[0], proba_full, "Dataset COMPLETO (150 campioni)", clf_full),
    (axes2[1], proba_mini, "Dataset COMPATTO (3 righe pesate)", clf_mini),
]:
    for cls in range(3):
        ax.plot(x_grid, proba[:, cls],
                color=CLASS_COLORS[cls], lw=2.5, label=class_names[cls])
    add_cut_lines(ax, cut_points)
    ax.axvline(clf.tree_.threshold[0], color="purple", ls=":", lw=2,
               label=f"DT threshold={clf.tree_.threshold[0]:.2f}")
    add_raw_rug(ax, X_full, y_full)
    ax.set_title(title)
    ax.set_xlabel(feature_name)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="upper right")

axes2[0].set_ylabel("P(classe | x)")

# Annotate the compact dataset points
ax_mini = axes2[1]
unique_reps = np.unique(X_mini)
for rep in unique_reps:
    ax_mini.axvline(rep, color="gray", ls="-", lw=0.8, alpha=0.4)
    ax_mini.text(rep, 1.02, f"x={rep:.1f}", ha="center", fontsize=7,
                 color="gray", transform=ax_mini.get_xaxis_transform())

fig2.tight_layout()
fig2.savefig(f"{FIG_DIR}/fig2_decision_tree.png", dpi=150, bbox_inches="tight")
print("✓ Salvato figures/fig2_decision_tree.png")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 3 – Logistic Regression: P(y|x)
# ─────────────────────────────────────────────────────────────────────────────
lr_full = LogisticRegression(max_iter=1000, random_state=0)
lr_full.fit(X_full, y_full)

lr_mini = LogisticRegression(max_iter=1000, random_state=0)
lr_mini.fit(X_mini, y_mini, sample_weight=weights)

proba_lr_full = lr_full.predict_proba(x_grid)
proba_lr_mini = lr_mini.predict_proba(x_grid)

fig3, axes3 = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
fig3.suptitle(f"Fig 3 – Logistic Regression: P(classe | {feature_name})", fontweight="bold")

for ax, proba, title in [
    (axes3[0], proba_lr_full, "Dataset COMPLETO (150 campioni)"),
    (axes3[1], proba_lr_mini, "Dataset COMPATTO (3 righe pesate)"),
]:
    for cls in range(3):
        ax.plot(x_grid, proba[:, cls],
                color=CLASS_COLORS[cls], lw=2.5, label=class_names[cls])
    add_cut_lines(ax, cut_points)
    add_raw_rug(ax, X_full, y_full)
    ax.set_title(title)
    ax.set_xlabel(feature_name)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="upper right")

axes3[0].set_ylabel("P(classe | x)")

fig3.tight_layout()
fig3.savefig(f"{FIG_DIR}/fig3_logistic_regression.png", dpi=150, bbox_inches="tight")
print("✓ Salvato figures/fig3_logistic_regression.png")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 4 – Compact dataset: punti rappresentativi e loro pesi
# ─────────────────────────────────────────────────────────────────────────────
fig4, ax4 = plt.subplots(figsize=(8, 3.5))
fig4.suptitle("Fig 4 – Compact dataset: punti rappresentativi e pesi", fontweight="bold")

# Scatter dei punti originali (rug verticale)
jitter = np.random.default_rng(0).uniform(-0.15, 0.15, size=len(y_full))
for cls in range(3):
    mask = y_full == cls
    ax4.scatter(X_full[mask, 0], np.zeros(mask.sum()) + cls + jitter[mask],
                color=CLASS_COLORS[cls], alpha=0.25, s=15, label=f"{class_names[cls]} (full)")

# Bolle per il compact dataset (area ∝ peso)
for xv, yv, w in zip(X_mini[:, 0], y_mini, weights):
    ax4.scatter(xv, yv, s=w * 8, color=CLASS_COLORS[yv],
                edgecolors="black", linewidths=0.8, zorder=5, alpha=0.85)
    ax4.text(xv, yv + 0.18, f"w={int(w)}", ha="center", fontsize=7,
             color="black", zorder=6)

add_cut_lines(ax4, cut_points, ymax=2)
ax4.set_yticks([0, 1, 2])
ax4.set_yticklabels(class_names)
ax4.set_xlabel(feature_name)
ax4.set_title("Cerchi grandi = alto peso; i punti rappresentativi sono i midpoint degli intervalli")
ax4.set_ylim(-0.5, 2.8)

# Legend patches
patches = [mpatches.Patch(color=CLASS_COLORS[c], label=class_names[c]) for c in range(3)]
ax4.legend(handles=patches, loc="upper left")

fig4.tight_layout()
fig4.savefig(f"{FIG_DIR}/fig4_compact_dataset.png", dpi=150, bbox_inches="tight")
print("✓ Salvato figures/fig4_compact_dataset.png")

print("\nTutti i grafici salvati in figures/")
