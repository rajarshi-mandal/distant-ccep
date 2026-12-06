"""Propagation operator: a distance-kernel seed diffused through the measured effective connectivity.

The prediction for a held-out stimulation site uses only its coordinate and the connectivity
measured from the training sites:

    seed = exp(-D(contact, stim)^2 / 2 sigma^2)            # distance kernel (t = 0)
    A    = forward W.T or symmetric (W + W.T)/2 from training sites, scaled to spectral norm 1
    y    = seed + alpha * sum_{t=1..T} A^t @ seed

T = 0 or alpha = 0 gives the distance kernel; T >= 1 adds propagation through the subject's
effective connectivity. sigma, alpha, T and mode are tuned by inner leave-one-site-out on the
training sites, and the held-out site's responses never enter A.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))
import loso as L  # noqa: E402

SIGMA_GRID = [5, 10, 15, 20, 30, 50]          # mm, locality seed width
ALPHA_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]      # propagation gain (0 == pure distance kernel)
STEP_GRID = [0, 1, 2, 3]                       # diffusion steps (0 == pure distance kernel)
MODE_GRID = ["symmetric", "forward"]          # connectivity direction
REL_MIN = L.REL_MIN


def _spec_norm(P, sym, iters=40):
    """Spectral radius (sym) or 2-norm (forward) of P by power iteration, O(iters * n^2).

    Used in the inner tuning loop; the final prediction uses exact eigvalsh / norm-2."""
    n = P.shape[0]
    if n == 0:
        return 0.0
    rng = np.random.default_rng(0)
    v = rng.standard_normal(n)
    v /= np.linalg.norm(v) + 1e-12
    M = P if sym else None
    for _ in range(iters):
        w = (P @ v) if sym else (P.T @ (P @ v))
        nv = np.linalg.norm(w)
        if nv < 1e-12:
            return 0.0
        v = w / nv
    return float(np.linalg.norm(P @ v))   # sym: |lambda|max ; forward: sigma_max


def _build_operator(cs, train_idx, mode="symmetric", fast=False):
    """Training-site connectivity operator, scaled to unit spectral norm (symmetric or forward).

    W[a, :] is the response map when contact a was a stimulating contact, averaged over the training
    sites that stimulated it. Forward P = W.T (P[c, c'] = response at c when c' is stimulated);
    symmetric P = (W + W.T)/2, through which contacts that were never stimulated also propagate.
    Scaling by the spectral norm rather than by row sums keeps response-amplitude ratios.
    """
    n_c = len(cs.contacts)
    W = np.zeros((n_c, n_c))
    cnt = np.zeros(n_c)
    for s in train_idx:
        r = np.nan_to_num(cs.responses[s])
        for a in cs.stim_idx[s]:
            if a >= 0:
                W[a] += r
                cnt[a] += 1
    nz = cnt > 0
    W[nz] /= cnt[nz, None]
    if mode == "forward":
        P = W.T
    elif mode == "symmetric":
        P = (W + W.T) / 2.0
    else:
        raise ValueError(mode)
    # Spectral normalization: exact eigvalsh / 2-norm by default, power iteration when `fast`
    # (inner tuning loop).
    if fast:
        sr = _spec_norm(P, sym=(mode == "symmetric"))
    elif mode == "symmetric":
        sr = np.abs(np.linalg.eigvalsh(P)).max() if n_c else 0.0
    else:
        sr = np.linalg.norm(P, 2) if n_c else 0.0
    if sr > 1e-9:
        P = P / sr
    return P


def predict_operator_v2(cs, test_i, train_idx, sigma, alpha, steps, mode="symmetric", P=None):
    """Prediction for `test_i`: distance-kernel seed plus `alpha` * sum of P^t @ seed, t = 1..`steps`."""
    if P is None:
        P = _build_operator(cs, train_idx, mode)
    D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[test_i][None], axis=1)
    seed = np.exp(-(D ** 2) / (2 * sigma ** 2))
    y = seed.astype(float).copy()
    cur = seed.astype(float).copy()
    for _ in range(int(steps)):
        cur = P @ cur
        y = y + alpha * cur
    return y


def _best_params(cs, train_idx):
    """Inner leave-one-site-out over the training sites; returns the best (sigma, alpha, steps, mode).

    For each inner fold and mode, P is built once without the inner held-out site and the powers
    P^t @ seed are precomputed, so each (alpha, steps) is a linear combination of them. Inner folds
    need >= 3 training sites; (15, 0.5, 1, "symmetric") is returned when none qualifies.
    """
    maxstep = max(STEP_GRID)
    agg = {}  # (sigma, alpha, steps, mode) -> [r over inner folds]
    for j in train_idx:
        inner = [t for t in train_idx if t != j]
        if len(inner) < 3:
            continue
        mask = L._valid_mask(cs, j, inner)
        tgt = cs.responses[j]
        D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[j][None], axis=1)
        for mode in MODE_GRID:
            P = _build_operator(cs, inner, mode, fast=True)
            for sigma in SIGMA_GRID:
                seed = np.exp(-(D ** 2) / (2 * sigma ** 2))
                powers = [seed]
                cur = seed.copy()
                for _ in range(maxstep):
                    cur = P @ cur
                    powers.append(cur)
                cum = np.cumsum(np.array(powers[1:]), axis=0) if maxstep else None  # sum_{1..t}
                for steps in STEP_GRID:
                    for alpha in (ALPHA_GRID if steps > 0 else [0.0]):
                        y = powers[0] + (alpha * cum[steps - 1] if steps > 0 else 0.0)
                        r = L.topo_r(y, tgt, mask)
                        agg.setdefault((sigma, alpha, steps, mode), []).append(r)
    best, best_r = (15, 0.5, 1, "symmetric"), -2.0
    for key, rs in agg.items():
        rs = [r for r in rs if np.isfinite(r)]
        m = np.mean(rs) if rs else -1.0
        if m > best_r:
            best_r, best = m, key
    return best


