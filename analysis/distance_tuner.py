"""Inner-loop grid search for the distance-only arms, and their grids under the unequalized tuning budget.

far_tune scores each grid value by the mean topo_r over inner leave-one-site-out folds of the training
sites, on each inner fold's contacts at >= cut, and returns the best value, or `default` when no value can be
scored. SIGMA_FAR (Gaussian width) and LAM_FAR (exponential length), in mm, are the grids of the unequalized
budget; under the equalized budget both arms search the shared length grid in reports/results/TUNING_BUDGET.json.
Used by analysis/model_comparison.py and read by analysis/tuning_budget.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

import loso as L  # noqa: E402

MIN_C = 8                                                 # fewest scored contacts per fold
SIGMA_FAR = [5, 10, 15, 20, 30, 50, 75, 100, 125, 150]   # Gaussian width, unequalized budget (mm)
LAM_FAR = [3, 6, 10, 20, 40, 60, 100]                    # exponential length, unequalized budget (mm)


def far_tune(grid, build, cs, train, cut, default, usable):
    """Inner grid search shared by every tuned arm.

    Each grid value is scored by the mean topo_r over inner leave-one-out folds of the training
    sites, on each inner fold's contacts at >= cut; values whose prediction fails `usable` on a fold
    are skipped there. Returns (value, tuned); tuned=False means no value could be scored and
    `default` is returned.
    """
    best, best_s = None, -np.inf
    for p in grid:
        rs = []
        for j in train:
            inner = [t for t in train if t != j]
            if len(inner) < 3:
                continue
            Dj = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[j][None], axis=1)
            mj = L._valid_mask(cs, j, inner) & np.isfinite(Dj) & (Dj >= cut)
            if mj.sum() < MIN_C:
                continue
            pr = build(Dj, p, inner)
            if not usable(pr, mj):
                continue
            r = L.topo_r(pr, cs.responses[j], mj)
            if np.isfinite(r):
                rs.append(r)
        if not rs:
            continue
        s = float(np.mean(rs))
        if s > best_s:
            best, best_s = p, s
    return (best, True) if best is not None else (default, False)
