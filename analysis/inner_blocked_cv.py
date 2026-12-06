#!/usr/bin/env python
"""Blocked LOSO model comparison with the blocking applied inside the inner tuning loops as well.

The outer training set is blocked as in blocked_cv.py (sites sharing a stimulating contact with
the held-out pair removed; for R10 / R20 also sites whose stimulating-pair midpoint is within
10 / 20 mm).
The same rule is applied to every inner fold: for inner-test site j, the inner training set is the
training set minus j minus every site that shares a stimulating contact with j (and, for R10 / R20,
every site whose midpoint is within R mm of j's). The four blocked_cv.py arms with that change:

  Gaussian distance kernel (distance_retuned): model_comparison.far_tune, inner sets blocked
  propagation operator: equalized budget, far_tune (sigma) + _best_prop (alpha, steps, mode; first
      8 inner folds), both blocked; CCEP_EQUALIZED=0, propagation_operator._best_params over the
      full valid mask, blocked
  neighbor interpolation (combo_oldmask): loso._tune over _score_param for tau, sigma, beta, inner
      sets blocked
  site-invariant mean map (within_mean): no tuning

With an identity block (no removal) these builders reproduce the model_comparison builders exactly;
main() checks this on one patient and stops if they differ. Folds, cuts (0 / 40 / 60 mm), scoring
and patients are those of blocked_cv.py; inner-loop hyperparameters are recorded per fold.
On cache_main each condition is also compared, paired over patients, with the outer-only blocked
values in BLOCKED_CV{TAG}_per_subject.json; on another cache (CCEP_CACHE) the operator and
combo_oldmask at 40 / 60 mm are compared with that cache's unblocked values in
bipolar_comparison_per_subject.json. CCEP_CONDS (comma-separated) restricts the conditions; an
optional argument N limits the run to the first N patients.

    python3 analysis/inner_blocked_cv.py
    CCEP_EQUALIZED=0 python3 analysis/inner_blocked_cv.py
    CCEP_EQUALIZED=0 CCEP_CACHE=cache_ref_bipolar python3 analysis/inner_blocked_cv.py
      -> reports/results/INNER_BLOCKED_CV{TAG}.json, INNER_BLOCKED_CV{TAG}_per_subject.json,
         inner_blocked_cv_hyperparams_per_fold{TAG}.json
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import shared_utils as C  # noqa: E402
import scoring_harness as K  # noqa: E402
import blocked_cv as BCV  # noqa: E402
from distant_operator import op_predict  # noqa: E402

CMP, L, OP = K.CMP, K.L, K.OP
ARMS = BCV.ARMS
EQ = BCV.EQ                     # CCEP_EQUALIZED=0 -> --equalised 0 tuning
import os  # noqa: E402
# CCEP_CACHE=cache_ref_bipolar -> the same analysis on the bipolar-referenced cache
CACHE_NAME = os.environ.get("CCEP_CACHE", "cache_main")
CACHE = C.DATA / CACHE_NAME
TAG = BCV.TAG + ("" if CACHE_NAME == "cache_main" else "_" + CACHE_NAME.replace("cache_ref_", ""))
COND_SEL = [c for c in os.environ.get("CCEP_CONDS", "").split(",") if c]
OUT = C.RESULTS_DIR / f"INNER_BLOCKED_CV{TAG}.json"
DIST_GRID_UNEQUALIZED = [5, 10, 15, 20, 30, 50, 75, 100, 125, 150]   # build_distance, equalised=False
IDENT = lambda cs, j, pool: pool  # noqa: E731


def _inner_sets(cs, train, blk):
    return {j: blk(cs, j, [t for t in train if t != j]) for j in train}


def far_tune_b(grid, build, cs, train, cut, default, usable, inner_of):
    """model_comparison.far_tune with the inner training set of site j taken from inner_of[j]."""
    best, best_s = None, -np.inf
    for p in grid:
        rs = []
        for j in train:
            inner = inner_of[j]
            if len(inner) < 3:
                continue
            Dj = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[j][None], axis=1)
            mj = L._valid_mask(cs, j, inner) & np.isfinite(Dj) & (Dj >= cut)
            if mj.sum() < CMP.MIN_C:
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


def best_prop_b(cs, train, cut, sigma, inner_of):
    """model_comparison._best_prop with the inner training set of site j taken from inner_of[j]."""
    agg = {}
    maxstep = max(OP.STEP_GRID)
    for j in list(train)[:8]:
        inner = inner_of[j]
        if len(inner) < 3:
            continue
        Dj = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[j][None], axis=1)
        mj = L._valid_mask(cs, j, inner) & np.isfinite(Dj) & (Dj >= cut)
        if mj.sum() < CMP.MIN_C:
            continue
        sd = np.nan_to_num(CMP._log_gauss(Dj, sigma))
        tgt = cs.responses[j]
        for md in OP.MODE_GRID:
            Pi = OP._build_operator(cs, inner, md, fast=True)
            powers, cur = [sd], sd.copy()
            for _ in range(maxstep):
                cur = Pi @ cur
                powers.append(cur)
            cum = np.cumsum(np.array(powers[1:]), axis=0) if maxstep else None
            for stp in OP.STEP_GRID:
                for al in (OP.ALPHA_GRID if stp > 0 else [0.0]):
                    y = powers[0] + (al * cum[stp - 1] if stp > 0 else 0.0)
                    r = L.topo_r(y, tgt, mj)
                    if np.isfinite(r):
                        agg.setdefault((al, stp, md), []).append(r)
    if not agg:
        return (0.0, 0, "symmetric")
    return max(agg, key=lambda k: float(np.mean(agg[k])))


def best_params_b(cs, train_idx, inner_of):
    """propagation_operator._best_params (operator tuning with equalised=False), inner sets from inner_of."""
    maxstep = max(OP.STEP_GRID)
    agg = {}
    for j in train_idx:
        inner = inner_of[j]
        if len(inner) < 3:
            continue
        mask = L._valid_mask(cs, j, inner)
        tgt = cs.responses[j]
        D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[j][None], axis=1)
        for mode in OP.MODE_GRID:
            P = OP._build_operator(cs, inner, mode, fast=True)
            for sigma in OP.SIGMA_GRID:
                seed = np.exp(-(D ** 2) / (2 * sigma ** 2))
                powers = [seed]
                cur = seed.copy()
                for _ in range(maxstep):
                    cur = P @ cur
                    powers.append(cur)
                cum = np.cumsum(np.array(powers[1:]), axis=0) if maxstep else None
                for steps in OP.STEP_GRID:
                    for alpha in (OP.ALPHA_GRID if steps > 0 else [0.0]):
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


def op_predict_unequalized(cs, test_i, train, sg, al, stp, md):
    """build_operator's equalised=False prediction (plain Gaussian seed)."""
    Pm = OP._build_operator(cs, train, md)
    D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[test_i][None], axis=1)
    seed = np.exp(-(D ** 2) / (2 * sg ** 2))
    y, cur = seed.astype(float).copy(), seed.astype(float).copy()
    for _ in range(int(stp)):
        cur = Pm @ np.nan_to_num(cur)
        y = y + al * cur
    return y


def score_param_b(cs, train, predictor, inner_of):
    """loso._score_param with the inner training set of site j taken from inner_of[j]."""
    rs = []
    for j in train:
        inner_train = inner_of[j]
        if len(inner_train) < 3:
            continue
        pred = predictor(j, inner_train)
        mask = L._valid_mask(cs, j, inner_train)
        rs.append(L.topo_r(pred, cs.responses[j], mask))
    rs = [r for r in rs if np.isfinite(r)]
    return np.mean(rs) if rs else L.NO_INNER_FOLD


def make_arms(blk, log):
    memo = {}

    def inner_of(cs, train):
        k = ("inner", tuple(train))
        if k not in memo:
            memo[k] = _inner_sets(cs, train, blk)
        return memo[k]

    def distance(cs, test_i, train, cut, *, mask, equalised):
        io = inner_of(cs, train)
        s, tuned = far_tune_b(CMP.LENGTH_GRID if EQ else DIST_GRID_UNEQUALIZED,
                              lambda Dj, p, inner: CMP._log_gauss(Dj, p), cs, train,
                              cut, CMP.DEFAULT_SIGMA, CMP._usable, io)
        log.append((str(int(cut)), test_i, "distance_retuned", {"sigma": s, "tuned": tuned}))
        D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[test_i][None], axis=1)
        return CMP._log_gauss(D, s), tuned

    def operator(cs, test_i, train, cut, *, mask, equalised):
        if not EQ:
            k = ("opL", tuple(train))
            if k not in memo:
                memo[k] = best_params_b(cs, train, inner_of(cs, train))
            sg, al, stp, md = memo[k]
            log.append((str(int(cut)), test_i, "operator_v2",
                        {"sigma": sg, "alpha": al, "steps": int(stp), "mode": md}))
            return op_predict_unequalized(cs, test_i, train, sg, al, stp, md), True
        k = ("op", tuple(train), cut)
        if k not in memo:
            io = inner_of(cs, train)
            sg, tuned = far_tune_b(CMP.LENGTH_GRID, lambda Dj, s, inner: CMP._log_gauss(Dj, s), cs,
                                   train, cut, CMP.DEFAULT_SIGMA, CMP._usable, io)
            memo[k] = (sg, *best_prop_b(cs, train, cut, sg, io), tuned)
        sg, al, stp, md, tuned = memo[k]
        log.append((str(int(cut)), test_i, "operator_v2",
                    {"sigma": sg, "alpha": al, "steps": int(stp), "mode": md, "sigma_tuned": tuned}))
        return op_predict(cs, test_i, train, sg, al, stp, md), tuned

    def combo(cs, test_i, train, cut, *, mask, equalised):
        k = ("combo", tuple(train))
        if k not in memo:
            io = inner_of(cs, train)
            tau, _ = L._tune(L.TAU_GRID, lambda tt: score_param_b(
                cs, train, lambda j, t_, tt=tt: L.predict_stim_knn(cs, j, t_, tt), io), 25)
            sig, _ = L._tune(L.SIGMA_GRID, lambda s: score_param_b(
                cs, train, lambda j, t_, s=s: L.predict_distance(cs, j, s), io), 15)
            beta, _ = L._tune(L.BETA_GRID, lambda b: score_param_b(
                cs, train, lambda j, t_, b=b: L.predict_combo(
                    cs, j, t_, sig, tau, b, L._valid_mask(cs, j, t_)), io), 0.5)
            memo[k] = (sig, tau, beta)
        sig, tau, beta = memo[k]
        log.append((str(int(cut)), test_i, "combo_oldmask", {"sigma": sig, "tau": tau, "beta": beta}))
        return L.predict_combo(cs, test_i, train, sig, tau, beta,
                               L._valid_mask(cs, test_i, train)), True

    return {"operator_v2": operator, "combo_oldmask": combo,
            "within_mean": CMP.ARM_BUILDERS["within_mean"], "distance_retuned": distance}


CONDITIONS = {"contact_inner": BCV.make_filter(None), "contact_R10_inner": BCV.make_filter(10.0),
              "contact_R20_inner": BCV.make_filter(20.0)}
if COND_SEL:
    CONDITIONS = {k: v for k, v in CONDITIONS.items() if k in COND_SEL}


def check_identity(ds="ds004696", sub="sub-06"):
    cs = K.load(ds, sub)
    pub = K.eval_generic(cs, {a: CMP.ARM_BUILDERS[a] for a in ARMS}, equalised=EQ)
    mine = K.eval_generic(cs, make_arms(IDENT, []), equalised=EQ)
    return {"subject": f"{ds}/{sub}",
            "identical": all(pub[c][a] == mine[c][a] for c in pub for a in ARMS)}


def job(args):
    ds, sub = args
    cs = K.load(ds, sub, CACHE)
    out = {"key": f"{ds[-4:]}/{sub}", "n_sites": len(cs.sites),
           "n_twin_pairs": len(C.twin_pairs(cs.sites)), "_hyper": {}}
    for name, flt in CONDITIONS.items():
        log = []
        out[name] = K.eval_generic(cs, make_arms(flt, log), train_filter=flt, equalised=EQ)
        out["_hyper"][name] = log
    return out


def main():
    t0 = time.time()
    ident = check_identity()
    print("identity:", ident, flush=True)
    if not ident["identical"]:
        raise SystemExit("blocked-inner builders with an identity block differ from the "
                         "model_comparison builders; stopping")
    jobs = K.cohort_jobs()
    if len(sys.argv) > 1:
        jobs = jobs[: int(sys.argv[1])]
    jobs.sort(key=lambda j: -(CACHE / j[0] / f"{j[1]}.npz").stat().st_size)
    rows = {r["key"]: r for r in K.run_pool(job, jobs)}
    if CACHE_NAME != "cache_main":
        # reference: this cache's unblocked values from bipolar_comparison.py, same tuning
        import json
        p7 = json.loads((C.RESULTS_DIR / "bipolar_comparison_per_subject.json").read_text())["rows"]
        ref = p7.get(f"{CACHE_NAME}::{'equalised' if EQ else 'unequalized'}", {})
        for k, r in rows.items():
            r["standard_unblocked"] = ref.get(k)
    p1 = {}
    p1f = C.RESULTS_DIR / f"BLOCKED_CV{BCV.TAG}_per_subject.json"
    if CACHE_NAME != "cache_main":
        p1f = C.RESULTS_DIR / "__none__"
    if p1f.exists():
        import json
        p1 = json.loads(p1f.read_text())["rows"]
    twin = sorted(k for k, r in rows.items()
                  if k.startswith("4080") and r["n_sites"] and 2 * r["n_twin_pairs"] / r["n_sites"] >= 0.5)
    groups = {"pooled": list(rows), "twin_patients": twin,
              "non_twin_patients": [k for k in rows if k not in twin]}
    res = {}
    for g, keys in groups.items():
        res[g] = {}
        for cond in CONDITIONS:
            sub = {k: rows[k][cond] for k in keys if rows[k][cond] is not None}
            res[g][cond] = K.cohort(sub, ARMS, keys=list(sub))
            if CACHE_NAME != "cache_main":
                std = {k: rows[k].get("standard_unblocked") for k in keys if rows[k].get("standard_unblocked")}
                res[g]["standard_unblocked"] = K.cohort(std, ARMS, keys=list(std))
                for c in ("40", "60"):
                    for a in ("operator_v2", "combo_oldmask"):
                        res[g].setdefault(f"{cond}_minus_standard", {}).setdefault(c, {})[a] = \
                            C.paired_summary({k: (rows[k][cond] or {}).get(c, {}).get(a) for k in keys},
                                             {k: (std.get(k) or {}).get(c, {}).get(a) for k in keys})
            outer = cond.replace("_inner", "")
            if p1:
                dd = {}
                for c in ("0", "40", "60"):
                    dd[c] = {a: C.paired_summary(
                        {k: (rows[k][cond] or {}).get(c, {}).get(a) for k in keys},
                        {k: ((p1.get(k) or {}).get(outer) or {}).get(c, {}).get(a) for k in keys})
                        for a in ARMS}
                res[g][f"{cond}_minus_outer_only_{outer}"] = dd
    hyper = {k: r.pop("_hyper") for k, r in rows.items()}
    doc = C.provenance(__file__, "blocked leave-one-site-out evaluation with the same blocking rule "
                       "applied to the outer training set and to every inner tuning fold (operator_v2, "
                       "combo_oldmask, within_mean, distance_retuned)" + ("" if CACHE_NAME == "cache_main" else
                       f" -- on {CACHE_NAME}"), [CACHE], len(rows),
                       extra={"wall_s": round(time.time() - t0, 1), "identity_check": ident})
    doc["twin_patients"] = twin
    doc["results"] = res
    doc["tuning"] = ("equalised (--equalised 1)" if EQ else "ORIGINAL (--equalised 0)")
    doc["hyperparameters"] = {cond: K.param_distributions({k: h[cond] for k, h in hyper.items()},
                                                             EQ, ARMS) for cond in CONDITIONS}
    C.jdump(OUT, doc)
    C.jdump(C.RESULTS_DIR / f"INNER_BLOCKED_CV{TAG}_per_subject.json",
            {"_what": "per-patient values (per condition, per cut, per arm mean r over folds)", "rows": rows})
    C.jdump(C.RESULTS_DIR / f"inner_blocked_cv_hyperparams_per_fold{TAG}.json",
            {"_what": "inner-loop-selected hyperparameters per outer fold [cut, test_site_index, arm, params]",
             "rows": hyper})
    print(f"-> {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
