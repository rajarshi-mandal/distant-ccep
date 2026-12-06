"""Leave-one-site-out (LOSO) prediction of held-out N1 response maps within a subject.

Each predictor maps a held-out stimulation site to an N1 map over the subject's contacts, using
the training sites only:
  within_mean : site-invariant mean map over the training sites.
  distance    : Gaussian distance kernel exp(-D^2 / 2 sigma^2) from the stimulation coordinate.
  stim_knn    : Nadaraya-Watson average of training-site maps, weighted by a Gaussian (bandwidth
                tau) of the distance between stimulation sites; tau -> inf gives within_mean.
  combo       : neighbor interpolation, the z-scored distance kernel plus beta times the z-scored
                stim_knn residual after projecting out the distance kernel.
Hyperparameters (SIGMA_GRID, TAU_GRID, STEP_GRID, BETA_GRID) are tuned by inner leave-one-site-out
on the training sites. A prediction is scored by Pearson r with the measured map over all contacts
except the held-out stimulating pair (topo_r, _valid_mask). Sites enter when their split-half
reliability is >= REL_MIN.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Subject cache directory: CCEP_PROCESSED, default ROOT/data/processed.
PROCESSED = Path(os.environ.get("CCEP_PROCESSED", ROOT / "data" / "processed"))
DATASETS = ["ds004774", "ds004696", "ds004457", "ds003708", "ds004080"]


SIGMA_GRID = [5, 10, 15, 20, 30, 50]        # mm, distance locality
TAU_GRID = [8, 15, 25, 40, 70, 1e9]         # mm, stim-knn bandwidth (1e9 == within_mean)
STEP_GRID = [1, 2, 3]                        # operator propagation steps
BETA_GRID = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]  # weight of network residual added onto locality
REL_MIN = 0.3                               # keep sites with split-half reliability >= this


def _z(x, mask):
    """z-score x over masked finite contacts (NaN elsewhere)."""
    out = np.full_like(x, np.nan, dtype=float)
    ok = mask & np.isfinite(x)
    if ok.sum() < 2:
        return out
    mu, sd = x[ok].mean(), x[ok].std()
    out[ok] = (x[ok] - mu) / (sd + 1e-9)
    return out


def predict_combo(cs, test_i, train_idx, sigma, tau, beta, mask):
    """Neighbor interpolation: z(distance kernel) + beta * z(stim_knn residualized on it) over `mask`."""
    loc = predict_distance(cs, test_i, sigma)
    knn = predict_stim_knn(cs, test_i, train_idx, tau)
    net_resid = _resid(knn, loc, mask)
    return np.nan_to_num(_z(loc, mask)) + beta * np.nan_to_num(_z(net_resid, mask))


def topo_r(pred, meas, mask):
    """Pearson r over valid (mask) contacts; NaN-safe."""
    p, m = pred[mask], meas[mask]
    ok = np.isfinite(p) & np.isfinite(m)
    if ok.sum() < 4:
        return np.nan
    p, m = p[ok] - p[ok].mean(), m[ok] - m[ok].mean()
    den = np.linalg.norm(p) * np.linalg.norm(m)
    return float((p @ m) / den) if den > 1e-12 else np.nan


def _valid_mask(cs, test_i, train_idx):
    """Contacts scored in fold test_i: every contact except the held-out stimulating pair."""
    n_c = len(cs.contacts)
    mask = np.ones(n_c, bool)
    for e in cs.stim_idx[test_i]:
        if e >= 0:
            mask[e] = False
    return mask


# -------------------------------------------------------------------- predictors


def predict_distance(cs, test_i, sigma):
    D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[test_i][None], axis=1)
    return np.exp(-(D ** 2) / (2 * sigma ** 2))


def predict_stim_knn(cs, test_i, train_idx, tau):
    """Weighted avg of training site topographies, weighted by stim-location proximity."""
    d = np.linalg.norm(cs.stim_xyz[train_idx] - cs.stim_xyz[test_i][None], axis=1)
    w = np.exp(-(d ** 2) / (2 * tau ** 2))
    if w.sum() < 1e-9:
        w = np.ones_like(w)
    R = cs.responses[train_idx]                      # [n_train, n_c]
    return np.nansum(w[:, None] * R, axis=0) / (np.nansum(w[:, None] * np.isfinite(R), axis=0) + 1e-9)


# ---------------------------------------------------------------- nested-CV eval


def _score_param(cs, train_idx, predictor):
    """Inner LOO over training sites; return mean topo_r for a fully-specified predictor closure."""
    rs = []
    for j_local, j in enumerate(train_idx):
        inner_train = [t for t in train_idx if t != j]
        if len(inner_train) < 3:
            continue
        pred = predictor(j, inner_train)
        mask = _valid_mask(cs, j, inner_train)
        rs.append(topo_r(pred, cs.responses[j], mask))
    rs = [r for r in rs if np.isfinite(r)]
    return np.mean(rs) if rs else NO_INNER_FOLD


NO_INNER_FOLD = -1.0   # _score_param's sentinel for "no inner fold had >= 3 training sites"


def _tune(grid, scorer, default):
    """Grid search returning (value, tuned): the grid value with the highest `scorer` score.

    When every score is non-finite or <= NO_INNER_FOLD (no inner fold had >= 3 training sites, i.e.
    fewer than 4 training sites), returns (`default`, False); the caller supplies `default` and can
    count untuned fits.
    """
    scores = [scorer(g) for g in grid]
    if all((not np.isfinite(s)) or s <= NO_INNER_FOLD for s in scores):
        return default, False
    return grid[int(np.argmax(scores))], True


def _resid(x, basis, mask):
    """Residual of x after removing its projection on (centered) basis, over masked contacts."""
    xc = np.where(mask, np.nan_to_num(x), np.nan)
    b = np.where(mask, np.nan_to_num(basis), np.nan)
    ok = np.isfinite(xc) & np.isfinite(b)
    out = np.full_like(x, np.nan, dtype=float)
    bb = b[ok] - b[ok].mean(); nb = np.linalg.norm(bb)
    xx = xc[ok] - xc[ok].mean()
    out[ok] = xx if nb < 1e-9 else xx - (xx @ (bb / nb)) * (bb / nb)
    return out
