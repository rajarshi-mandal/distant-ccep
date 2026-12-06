#!/usr/bin/env python
"""Propagation-operator builders for LOSO evaluation with distant (at-the-cut) inner tuning.

Library module. Builders have the model_comparison interface
builder(cs, test_i, train, cut, *, mask, equalised) -> (pred, tuned) and are evaluated through
scoring_harness.eval_generic (folds, cuts, scoring and equalized grids of model_comparison
--equalised 1). The operator prediction is a log-domain Gaussian distance seed of width sigma plus
alpha times the sum of its first `steps` propagation powers through the training-site operator
(mode symmetric or forward). `Arms(cs).op_farjoint` is the operator with all hyperparameters
(sigma in LENGTH_GRID x alpha x steps in 0..3 x mode) chosen jointly by `far_joint`, one inner loop over
all training sites scored at the cut; `op_predict` builds the prediction for given hyperparameters.

distant_tuning.py uses `op_predict` and `Arms.op_farjoint`; inner_blocked_cv.py uses `op_predict`.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import scoring_harness as K  # noqa: E402

CMP, L, OP = K.CMP, K.L, K.OP


def far_joint(cs, train, cut):
    """All operator hyperparameters chosen jointly, scored at the cut over all inner folds."""
    agg = {}
    maxstep = max(OP.STEP_GRID)
    for j in train:
        inner = [t for t in train if t != j]
        if len(inner) < 3:
            continue
        Dj = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[j][None], axis=1)
        mj = L._valid_mask(cs, j, inner) & np.isfinite(Dj) & (Dj >= cut)
        if mj.sum() < K.MIN_C:
            continue
        tgt = cs.responses[j]
        Ps = {md: OP._build_operator(cs, inner, md, fast=True) for md in OP.MODE_GRID}
        for sg in CMP.LENGTH_GRID:
            sd = np.nan_to_num(CMP._log_gauss(Dj, sg))
            if not CMP._usable(sd, mj):
                continue
            for md, Pi in Ps.items():
                powers, cur = [sd], sd.copy()
                for _ in range(maxstep):
                    cur = Pi @ cur
                    powers.append(cur)
                cum = np.cumsum(np.array(powers[1:]), axis=0)
                for stp in OP.STEP_GRID:
                    for al in (OP.ALPHA_GRID if stp > 0 else [0.0]):
                        y = powers[0] + (al * cum[stp - 1] if stp > 0 else 0.0)
                        r = L.topo_r(y, tgt, mj)
                        if np.isfinite(r):
                            agg.setdefault((sg, al, stp, md), []).append(r)
    if not agg:
        return (CMP.DEFAULT_SIGMA, 0.0, 0, "symmetric"), False
    return max(agg, key=lambda k: float(np.mean(agg[k]))), True


def op_predict(cs, test_i, train, sg, al, stp, md):
    """model_comparison.build_operator prediction (equalised branch) for given hyperparameters."""
    Pm = OP._build_operator(cs, train, md)
    D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[test_i][None], axis=1)
    seed = CMP._log_gauss(D, sg)
    y, cur = seed.astype(float).copy(), seed.astype(float).copy()
    for _ in range(int(stp)):
        cur = Pm @ np.nan_to_num(cur)
        y = y + al * cur
    return y


class Arms:
    def __init__(self, cs):
        self.cs = cs
        self.memo = {}
        self.log = []          # (cut, test, arm, params)

    def op_farjoint(self, cs, test_i, train, cut, *, mask, equalised):
        (sg, al, stp, md), tuned = far_joint(cs, train, cut)
        self.log.append((str(int(cut)), test_i, "op_farjoint", [sg, al, stp, md]))
        return op_predict(cs, test_i, train, sg, al, stp, md), tuned
