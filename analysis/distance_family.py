#!/usr/bin/env python
"""Distance-only kernel families and their tuning grids, for comparison with the propagation operator.

Families (none uses connectivity):
  gaussian     exp(-D^2 / 2s^2)
  exponential  exp(-D / lam)                          exponential distance rule
  powerlaw     (D + 1)^(-g)
  matern32     (1 + sqrt(3)D/l) exp(-sqrt(3)D/l)      tails between Gaussian and exponential
  twocomp      a exp(-D/l1) + (1-a) exp(-D/l2)        local + distal mixture
  gravity      exp(-D / lam) * receptivity^(g)        receptivity: |mean response| of each contact
                                                      over the training sites, normalized to mean 1
  isotonic     monotone-decreasing fit of response on distance over the training sites, evaluated
               at the held-out site's distances
Each parametric family is tuned over its own grid (GRIDS) by inner leave-one-site-out on the
training sites. Used by analysis/model_ladder.py (GRIDS, kernel and the receptivity weights) and read
by analysis/tuning_budget.py (GRIDS).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))


OUT = ROOT / "reports" / "results"
DUPLICATES = {"ds004457/sub-1", "ds004457/sub-2", "ds004457/sub-4", "ds003708/sub-01"}

# grids of similar size to SIGMA_GRID (6 points; twocomp and gravity 12)
GRIDS = {
    "gaussian":    [{"s": s} for s in [5, 10, 15, 20, 30, 50]],
    "exponential": [{"lam": v} for v in [3, 6, 10, 15, 25, 40]],
    "powerlaw":    [{"g": v} for v in [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]],
    "matern32":    [{"l": v} for v in [5, 10, 15, 20, 30, 50]],
    "twocomp":     [{"l1": a, "l2": b, "a": c}
                    for a in [4, 8] for b in [20, 40] for c in [0.3, 0.5, 0.7]],
    # gravity: exponential distance decay times the contact's receptivity (training sites only).
    "gravity":     [{"lam": v, "g": g} for v in [6, 10, 15, 25] for g in [0.5, 1.0, 1.5]],
}


def kernel(name, D, p, recept=None):
    if name == "gravity":
        # exp(-D/lam) * receptivity^g, receptivity from TRAINING responses only
        r = np.ones_like(D) if recept is None else recept
        return np.exp(-D / p["lam"]) * np.power(np.maximum(r, 1e-12), p["g"])
    return _kernel_rest(name, D, p)


def _kernel_rest(name, D, p):
    if name == "gaussian":
        return np.exp(-(D ** 2) / (2 * p["s"] ** 2))
    if name == "exponential":
        return np.exp(-D / p["lam"])
    if name == "powerlaw":
        return (D + 1.0) ** (-p["g"])
    if name == "matern32":
        r = np.sqrt(3.0) * D / p["l"]
        return (1.0 + r) * np.exp(-r)
    if name == "twocomp":
        return p["a"] * np.exp(-D / p["l1"]) + (1 - p["a"]) * np.exp(-D / p["l2"])
    raise ValueError(name)


def _receptivity(cs, train_idx):
    """Absolute per-contact mean response over the training sites, normalized to mean 1."""
    R = np.asarray(cs.responses)[list(train_idx)]
    r = np.nansum(R, axis=0) / (np.sum(np.isfinite(R), axis=0) + 1e-9)
    r = np.where(np.isfinite(r), r, np.nan)
    m = np.nanmean(np.abs(r))
    return np.abs(r) / (m if m > 0 else 1.0)
