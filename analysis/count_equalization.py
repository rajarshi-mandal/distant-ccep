#!/usr/bin/env python
"""Count-equalized subsampling of contacts for probe-template correlations.

For probe i, every probe-template correlation is computed on the same number of contacts: the
smallest finite support that probe shares with any template (count_equalised_floor). The correlation
is averaged over CCEP_CE_DRAWS random subsamples of that size (default 1; reproduce.sh uses 50).
With one draw, exactly one `rng.choice` call is made per pair.

Correlations are averaged in r, not in Fisher z: each draw is the same correlation computed on a
different subsample of the same contacts, and the average removes subsample noise.
"""
from __future__ import annotations

import os

import numpy as np

CE_DRAWS = max(1, int(os.environ.get("CCEP_CE_DRAWS", "1")))


def count_equalised_floor(i, masks, P, T, min_c, over=None):
    """Subsample size for probe `i`: the smallest support it shares with any template, at least `min_c`.

    The support of a probe-template pair counts contacts inside both masks and finite in both P[i]
    and T[j]. `over` is the template index set (default: every mask); `min_c` is set by the caller.
    """
    Mi = masks[i]
    js = range(len(masks)) if over is None else over
    inter = [int((Mi & masks[j] & np.isfinite(P[i]) & np.isfinite(T[j])).sum()) for j in js]
    return max(min_c, min(inter))


def averaged_pair_r(p, t, idx, floor_n, rng, corr, draws=None):
    """Mean correlation over `draws` count-equalized subsamples of `idx`, each of size `floor_n`.

    `corr` takes two masked vectors and returns a scalar r (NaN if unusable). NaN draws are left out
    of the average; the result is NaN only when every draw is NaN. `draws` defaults to CE_DRAWS.
    """
    d = CE_DRAWS if draws is None else max(1, int(draws))
    acc, k = 0.0, 0
    for _ in range(d):
        sel = rng.choice(idx, size=floor_n, replace=False)
        sub = np.zeros(p.size, bool)
        sub[sel] = True
        r = corr(np.where(sub, p, np.nan), np.where(sub, t, np.nan))
        if r is not None and np.isfinite(r):
            acc += float(r)
            k += 1
    return acc / k if k else np.nan
