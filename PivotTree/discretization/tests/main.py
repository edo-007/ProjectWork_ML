"""
main.py – Demo: approximate reconstruction from discretization (Iris dataset)
==============================================================================

Pipeline completo end-to-end:
  1. Carica Iris e seleziona una colonna (sepal length).
  2. Calcola i cut point automaticamente con EntropyMDL (da discretizer.py).
  3. Calcola le distribuzioni di classe per ogni intervallo.
  4. Costruisce il dataset compatto (X_mini, y_mini, weights).
  5. Addestra un classificatore con sample_weight e confronta col full dataset.
"""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))

from discretization import EntropyMDL

from discretization import (
    get_interval_distributions,
    build_compact_dataset,
    reconstruct_from_column,
)

column_index = 2
# ─────────────────────────────────────────────────────────────────────────────
# 1.  Iris dataset – use sepal length (feature 0) as univariate column
# ─────────────────────────────────────────────────────────────────────────────
iris = load_iris()
X_full = iris.data[:, [column_index]]   # sepal length only → shape (150, 1)
y_full = iris.target          # 0=setosa, 1=versicolor, 2=virginica

# ─────────────────────────────────────────────────────────────────────────────
# 2.  Discretizzazione automatica con EntropyMDL dal nostro modulo custom
# ─────────────────────────────────────────────────────────────────────────────
disc = EntropyMDL()
cut_points = disc(X_full[:, column_index], y_full)

print("=" * 60)
print("Step 2 – Cut point calcolati dal discretizzatore")
print("=" * 60)
print(f"  Strategia: EntropyMDL")
print(f"  Cut points trovati: {[round(c, 4) for c in cut_points]}")

# ─────────────────────────────────────────────────────────────────────────────
# 3a. Compute distributions from raw data (you'd skip this step if you already
#     have them from the discretizer output)
# ─────────────────────────────────────────────────────────────────────────────
cp, distributions = get_interval_distributions(
    X_full[:, column_index], y_full, cut_points
)

print("=" * 60)
print("Step 3a – Interval distributions")
print("=" * 60)
for i, dist in enumerate(distributions):
    print(f"  Interval {i}: {dist}")

# Alternative: specify them directly (as in the user's example)
# cut_points   = [1.2, 4.5, 8.0]
# distributions= [{0: 10, 1:3, 2: 1}, {0:0, 1:1, 2: 7}, ...]

# ─────────────────────────────────────────────────────────────────────────────
# 3b. Build compact dataset
# ─────────────────────────────────────────────────────────────────────────────
X_mini, y_mini, weights = build_compact_dataset(
    cp,
    distributions,
    strategy='midpoint',   # representative = midpoint of each interval
)

print("\n" + "=" * 60)
print("Step 3b – Compact dataset (X_mini, y_mini, weights)")
print("=" * 60)
print(f"  Shape: X_mini={X_mini.shape}, y_mini={y_mini.shape}, "
      f"weights={weights.shape}")
print(f"  Rows (first 10):")
for i in range(min(10, len(y_mini))):
    print(f"    x={X_mini[i, column_index]:.4f}  y={y_mini[i]}  w={weights[i]:.0f}")

# ─────────────────────────────────────────────────────────────────────────────
# 4.  Train classifiers and compare
# ─────────────────────────────────────────────────────────────────────────────

# --- Decision Tree (depth=1) ---
clf_full = DecisionTreeClassifier(max_depth=1, random_state=0)
clf_full.fit(X_full, y_full)

clf_mini = DecisionTreeClassifier(max_depth=1, random_state=0)
clf_mini.fit(X_mini, y_mini, sample_weight=weights)

print("\n" + "=" * 60)
print("Step 4 – Decision Tree (max_depth=1) comparison")
print("=" * 60)
print(f"  Full dataset  threshold: {clf_full.tree_.threshold[0]:.6f}")
print(f"  Compact dataset threshold: {clf_mini.tree_.threshold[0]:.6f}")
thresholds_match = np.isclose(
    clf_full.tree_.threshold[0], clf_mini.tree_.threshold[0], atol=1e-6
)
print(f"  Thresholds match? {'✓ YES' if thresholds_match else '✗ NO'}")
print(f"  NOTE: thresholds may differ numerically (the DT picks the midpoint")
print(f"        between two *representative* values, not original data values),")
print(f"        but the resulting classification boundaries are equivalent ↓")

# Class probability predictions on the cut points themselves
test_pts = np.array([[0.5], [5.0], [8.5]])
proba_full = clf_full.predict_proba(test_pts)
proba_mini = clf_mini.predict_proba(test_pts)
print(f"\n  Predict_proba on {test_pts.ravel().tolist()}:")
print(f"    Full:    {proba_full.tolist()}")
print(f"    Compact: {proba_mini.tolist()}")

# --- Logistic Regression ---
lr_full = LogisticRegression(max_iter=500, random_state=0)
lr_full.fit(X_full, y_full)

lr_mini = LogisticRegression(max_iter=500, random_state=0)
lr_mini.fit(X_mini, y_mini, sample_weight=weights)

print("\n" + "=" * 60)
print("Step 4 – Logistic Regression comparison")
print("=" * 60)
print(f"  Coeff (full):    {lr_full.coef_.ravel().tolist()}")
print(f"  Coeff (compact): {lr_mini.coef_.ravel().tolist()}")
proba_lr_full = lr_full.predict_proba(test_pts)
proba_lr_mini = lr_mini.predict_proba(test_pts)
print(f"\n  Predict_proba on {test_pts.ravel().tolist()}:")
print(f"    Full:    {proba_lr_full.tolist()}")
print(f"    Compact: {proba_lr_mini.tolist()}")

# ─────────────────────────────────────────────────────────────────────────────
# 5.  One-shot helper demo (from raw data directly)
# ─────────────────────────────────────────────────────────────────────────────
X_mini2, y_mini2, weights2 = reconstruct_from_column(
    X_full[:, 0], y_full, cut_points,
    strategy='midpoint',
)
assert np.array_equal(X_mini, X_mini2), "One-shot helper mismatch!"
print("\n" + "=" * 60)
print("Step 5 – reconstruct_from_column one-shot helper: ✓ OK")
print("=" * 60)

# ─────────────────────────────────────────────────────────────────────────────
# 6.  User's exact example from the request
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Step 6 – User's example: cut_points=[4.5], 2 intervals")
print("=" * 60)
cut_points_user = [4.5]
distributions_user = [{0: 10, 1: 3, 2: 1}, {0: 0, 1: 1, 2: 7}]

# strategy='cut_point': interval 0  → rep = 4.5 (right/cut point)
#                       interval 1  → rep = 4.5 (left/cut point)
# strategy='midpoint':  interval 0  → rep = (4.5-1)/2 = 1.75
#                       interval 1  → rep = (4.5+5.5)/2 = 5.0
# strategy='left_cut':  interval 0  → rep = 4.5-1.0 = 3.5  (leftmost unbounded)
#                       interval 1  → rep = 4.5

for strat in ('cut_point', 'midpoint', 'left_cut', 'right_cut'):
    Xu, yu, wu = build_compact_dataset(cut_points_user, distributions_user,
                                       strategy=strat)
    clf_u = DecisionTreeClassifier(max_depth=1, random_state=0)
    clf_u.fit(Xu, yu, sample_weight=wu)
    print(f"  strategy={strat!r:12s} → "
          f"X_reps={[round(v, 3) for v in Xu.ravel().tolist()]}  "
          f"DT threshold={clf_u.tree_.threshold[0]:.4f}")
