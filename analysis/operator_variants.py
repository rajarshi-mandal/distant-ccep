#!/usr/bin/env python
"""Restricted searches of the distant-tuned operator under contact-sharing + 20 mm blocking.

Condition: training sites that share a stimulating contact with the held-out pair, or whose
stimulating-pair midpoint is within 20 mm of it, are removed from the outer training set and,
around each inner held-out site, from every inner fold's training set (as distant_tuning.py's
contact_R20_inner). Every variant is the jointly distant-tuned operator of distant_tuning.py
(sigma in LENGTH_GRID x alpha x steps x direction, chosen by an inner loop over all training sites
scored at the evaluated cut, 40 / 60 mm) with its search restricted:

  fj               unrestricted (compared with distant_tuning.py's op_farjoint for the same folds)
  fj_K{0,1,2,3}    propagation steps held at K (direction tuned)
  fj_fwd, fj_sym   direction held (steps tuned); fj_K{1,2,3}_{fwd,sym} both held
  pool_fwd_K1      the pooling-only term W^T g_s: the one-step forward propagation of the seed
                   without the seed itself (sigma tuned the same way)

All restricted tuners are read off one table of inner-fold scores (every configuration is scored
on the same inner folds; a restricted tuner is the argmax over its subset), which equals running
each tuner separately. combo_farfit, within_mean and op_farjoint for the same folds are read from
DISTANT_TUNING_per_subject.json (same folds, filter and builders). Reported per group (pooled,
twin, non-twin patients): cohort means and paired contrasts of each variant against fj,
combo_farfit and within_mean, plus selected hyperparameters. An optional argument N limits the
run to the first N patients.

    python3 analysis/operator_variants.py
      -> reports/results/OPERATOR_VARIANTS.json, OPERATOR_VARIANTS_per_subject.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import shared_utils as C  # noqa: E402
import scoring_harness as K  # noqa: E402
import blocked_cv as BCV  # noqa: E402
from inner_blocked_cv import _inner_sets  # noqa: E402

CMP, L, OP = K.CMP, K.L, K.OP
CUTS = [40.0, 60.0]
FLT = BCV.make_filter(20.0)
OUT = C.RESULTS_DIR / "OPERATOR_VARIANTS.json"
VARIANTS = (["fj"] + [f"fj_K{k}" for k in OP.STEP_GRID] + ["fj_fwd", "fj_sym"]
            + [f"fj_K{k}_{m}" for k in OP.STEP_GRID if k for m in ("fwd", "sym")] + ["pool_fwd_K1"])
MODE = {"fwd": "forward", "sym": "symmetric"}


def table(cs, train, cut, inner_of):
    """Inner-fold r for every (sigma, alpha, steps, mode), plus ("pool", sigma) for pool_fwd_K1."""
    agg = {}
    maxstep = max(OP.STEP_GRID)
    for j in train:
        inner = inner_of[j]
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
                if md == "forward":
                    r = L.topo_r(powers[1], tgt, mj)
                    if np.isfinite(r):
                        agg.setdefault(("pool", sg), []).append(r)
    return agg


def select(agg, v):
    """Best configuration for variant `v` (argmax of the mean inner-fold r over its subset)."""
    if v == "pool_fwd_K1":
        keys = [k for k in agg if k[0] == "pool"]
    else:
        keys = [k for k in agg if k[0] != "pool"]
        if v.startswith("fj_K"):
            kk = int(v.split("_")[1][1:])
            keys = [k for k in keys if k[2] == kk]
        md = v.split("_")[-1]
        if md in MODE:
            keys = [k for k in keys if k[3] == MODE[md]]
    if not keys:
        return None
    return max(keys, key=lambda k: float(np.mean(agg[k])))


def job(args):
    ds, sub = args
    cs = K.load(ds, sub)
    memo, log = {}, []

    def arm(v):
        def b(cs_, test_i, train, cut, *, mask, equalised):
            k = (tuple(train), cut)
            if k not in memo:
                memo[k] = table(cs_, train, cut, _inner_sets(cs_, train, FLT))
            cfg = select(memo[k], v)
            tuned = cfg is not None
            D = np.linalg.norm(cs_.contact_xyz - cs_.stim_xyz[test_i][None], axis=1)
            pk = ("P", tuple(train))
            if pk not in memo:
                memo[pk] = {md: OP._build_operator(cs_, train, md) for md in OP.MODE_GRID}
            Pm = memo[pk]
            if v == "pool_fwd_K1":
                sg = cfg[1] if tuned else CMP.DEFAULT_SIGMA
                log.append((str(int(cut)), test_i, v, {"sigma": sg, "tuned": tuned}))
                return Pm["forward"] @ np.nan_to_num(CMP._log_gauss(D, sg)), tuned
            sg, al, stp, md = cfg if tuned else (CMP.DEFAULT_SIGMA, 0.0, 0, "symmetric")
            log.append((str(int(cut)), test_i, v, {"sigma": sg, "alpha": al, "steps": int(stp),
                                                    "mode": md, "tuned": tuned}))
            seed = CMP._log_gauss(D, sg)                 # = distant_operator.op_predict
            y, cur = seed.astype(float).copy(), seed.astype(float).copy()
            for _ in range(int(stp)):
                cur = Pm[md] @ np.nan_to_num(cur)
                y = y + al * cur
            return y, tuned
        return b
    res = K.eval_generic(cs, {v: arm(v) for v in VARIANTS}, train_filter=FLT, cuts=CUTS)
    return {"key": f"{ds[-4:]}/{sub}", "res": res, "log": log, "n_sites": len(cs.sites),
            "n_twin_pairs": len(C.twin_pairs(cs.sites))}


def main():
    t0 = time.time()
    jobs = K.cohort_jobs()
    if len(sys.argv) > 1:
        jobs = jobs[: int(sys.argv[1])]
    jobs.sort(key=lambda j: -(C.CACHES["cache_main"] / j[0] / f"{j[1]}.npz").stat().st_size)
    out = K.run_pool(job, jobs)
    rows = {r["key"]: r["res"] for r in out if r["res"]}
    logs = {r["key"]: r["log"] for r in out}
    m2 = json.loads((C.RESULTS_DIR / "DISTANT_TUNING_per_subject.json").read_text())["rows"]
    for k in rows:                                   # attach distant_tuning.py values, same folds
        for c in rows[k]:
            ref = ((m2.get(k) or {}).get("contact_R20_inner") or {}).get(c, {})
            rows[k][c]["combo_farfit"] = ref.get("combo_farfit")
            rows[k][c]["within_mean"] = ref.get("within_mean")
            rows[k][c]["distant_tuning_op_farjoint"] = ref.get("op_farjoint")
    ident = all(rows[k][c]["fj"] == rows[k][c]["distant_tuning_op_farjoint"] for k in rows for c in rows[k]
                if rows[k][c].get("distant_tuning_op_farjoint") is not None)
    twin = sorted(r["key"] for r in out if r["key"].startswith("4080")
                  and 2 * r["n_twin_pairs"] / max(r["n_sites"], 1) >= 0.5)
    allarms = VARIANTS + ["combo_farfit", "within_mean"]
    res = {}
    for g, keys in {"pooled": list(rows), "twin_patients": twin,
                    "non_twin_patients": [k for k in rows if k not in twin]}.items():
        sub = {k: rows[k] for k in keys if k in rows}
        coh = K.cohort(sub, allarms, cuts=CUTS, op="fj", ref="combo_farfit", keys=list(sub))
        for c in coh:
            per = {k: sub[k][c] for k in sub if c in sub[k]}
            g_ = lambda a: {k: v.get(a) for k, v in per.items()}  # noqa: E731
            ct = {}
            for v in VARIANTS[1:]:
                ct[f"{v}_minus_fj"] = C.paired_summary(g_(v), g_("fj"))
                ct[f"{v}_minus_combo_farfit"] = C.paired_summary(g_(v), g_("combo_farfit"))
                ct[f"{v}_minus_within_mean"] = C.paired_summary(g_(v), g_("within_mean"))
            for a, b in (("fj_K2", "fj_K1"), ("fj_K3", "fj_K1"), ("fj_K1", "fj_K0"), ("fj_fwd", "fj_sym"),
                         ("pool_fwd_K1", "fj_K0")):
                ct[f"{a}_minus_{b}"] = C.paired_summary(g_(a), g_(b))
            coh[c]["contrasts"] = ct
        res[g] = coh
    sel = {}
    for v in VARIANTS:
        for c in ("40", "60"):
            e = [x[3] for lg in logs.values() for x in lg if x[0] == c and x[2] == v]
            d = {"n_folds": len(e), "n_untuned": int(sum(1 for x in e if not x["tuned"]))}
            for p in ("sigma", "alpha", "steps", "mode"):
                cnt = {}
                for x in e:
                    if p in x:
                        cnt[str(x[p])] = cnt.get(str(x[p]), 0) + 1
                if cnt:
                    d[p] = cnt
            sel.setdefault(v, {})[c] = d
    doc = C.provenance(__file__, "restricted versions of the jointly distant-tuned "
                       "operator (steps held, direction held, pooling-only W^T g_s) under contact + "
                       "R20 exclusion in training and inner folds, vs combo_farfit and within_mean.",
                       [C.CACHES["cache_main"]], len(rows),
                       extra={"wall_s": round(time.time() - t0, 1),
                              "fj_identical_to_op_farjoint": bool(ident)})
    doc["results"] = res
    doc["selected"] = sel
    C.jdump(OUT, doc)
    C.jdump(C.RESULTS_DIR / "OPERATOR_VARIANTS_per_subject.json", {"_what": "per-patient values", "rows": rows})
    print(f"-> {OUT} ({time.time() - t0:.0f}s)  fj == distant_tuning op_farjoint: {ident}")


if __name__ == "__main__":
    main()
