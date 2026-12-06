#!/usr/bin/env python
"""Distant-tuned operator vs distant-tuned interpolation under train+tune blocking.

Arms, all tuned by inner loops scored at the evaluated cut (40 and 60 mm):
  op_farjoint    propagation operator with sigma in LENGTH_GRID x alpha x steps in 0..3 x mode
                 chosen jointly by an inner loop over all training sites
                 (distant_operator.far_joint)
  combo_farfit   neighbor interpolation (model_comparison.build_combo_farfit, equalized grid): sigma
                 by far_tune, then stim-knn tau and beta, each scored over all inner folds
  within_mean    site-invariant mean map
  gaussian       Gaussian distance kernel (far_tune over LENGTH_GRID); only for a non-default cache

Conditions: standard (no removal); contact_inner / contact_R10_inner / contact_R20_inner remove
training sites that share a stimulating contact with the held-out pair (and, for R10 / R20, sites
whose stimulating-pair midpoint is within 10 / 20 mm) from the outer training set and, around each
inner held-out site, from every inner fold's training set (as in inner_blocked_cv.py).

With an identity block these builders reproduce model_comparison.build_combo_farfit and
distant_operator's op_farjoint exactly; main() checks this on one patient and stops if they differ.
Folds where no inner score is usable take a declared default and are counted per arm. Outputs per
group (pooled, twin, non-twin patients) and condition: cohort means, op_farjoint - combo_farfit and
each arm - within_mean paired over patients; selected hyperparameters and grid-edge fractions.
CCEP_CACHE selects the cache (default cache_main); an optional argument N limits the run to the
first N patients.

    python3 analysis/distant_tuning.py
    CCEP_CACHE=cache_ref_bipolar python3 analysis/distant_tuning.py
      -> reports/results/DISTANT_TUNING{TAG}.json, DISTANT_TUNING{TAG}_per_subject.json,
         distant_tuning_hyperparams_per_fold{TAG}.json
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
import distant_operator as DOP  # noqa: E402
from inner_blocked_cv import _inner_sets, far_tune_b  # noqa: E402

CMP, L, OP = K.CMP, K.L, K.OP
import os  # noqa: E402
CUTS = [40.0, 60.0]
# CCEP_CACHE=cache_ref_bipolar -> same design on the bipolar cache, plus the Gaussian arm
CACHE_NAME = os.environ.get("CCEP_CACHE", "cache_main")
CACHE = C.DATA / CACHE_NAME
TAG = "" if CACHE_NAME == "cache_main" else "_" + CACHE_NAME.replace("cache_ref_", "")
ARMS = ["op_farjoint", "combo_farfit", "within_mean"] + (["gaussian"] if TAG else [])
IDENT = lambda cs, j, pool: pool  # noqa: E731
CONDS = {"standard": None, "contact_inner": BCV.make_filter(None),
         "contact_R10_inner": BCV.make_filter(10.0), "contact_R20_inner": BCV.make_filter(20.0)}
OUT = C.RESULTS_DIR / f"DISTANT_TUNING{TAG}.json"


def far_joint_b(cs, train, cut, inner_of):
    """distant_operator.far_joint with inner sets from `inner_of`."""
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
    if not agg:
        return (CMP.DEFAULT_SIGMA, 0.0, 0, "symmetric"), False
    return max(agg, key=lambda k: float(np.mean(agg[k]))), True


def combo_farfit_b(cs, test_i, train, cut, mask, inner_of):
    """model_comparison.build_combo_farfit (equalised) with inner sets from `inner_of`."""
    sig, t1 = far_tune_b(CMP.LENGTH_GRID, lambda Dj, p, inner: CMP._log_gauss(Dj, p),
                         cs, train, cut, CMP.DEFAULT_SIGMA, CMP._usable, inner_of)

    def tau_score(tt):
        rs = []
        for j in train:
            inner = inner_of[j]
            if len(inner) < 3:
                continue
            Dj = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[j][None], axis=1)
            mj = L._valid_mask(cs, j, inner) & np.isfinite(Dj) & (Dj >= cut)
            if mj.sum() < K.MIN_C:
                continue
            r = L.topo_r(L.predict_stim_knn(cs, j, inner, tt), cs.responses[j], mj)
            if np.isfinite(r):
                rs.append(r)
        return float(np.mean(rs)) if rs else -np.inf
    scores = [tau_score(tt) for tt in L.TAU_GRID]
    tau, t2 = ((L.TAU_GRID[int(np.argmax(scores))], True) if np.isfinite(max(scores))
               and max(scores) > -np.inf else (25.0, False))

    def beta_score(b):
        rs = []
        for j in train:
            inner = inner_of[j]
            if len(inner) < 3:
                continue
            Dj = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[j][None], axis=1)
            mj = L._valid_mask(cs, j, inner) & np.isfinite(Dj) & (Dj >= cut)
            if mj.sum() < K.MIN_C:
                continue
            pr = L.predict_combo(cs, j, inner, sig, tau, b, mj)
            r = L.topo_r(pr, cs.responses[j], mj)
            if np.isfinite(r):
                rs.append(r)
        return float(np.mean(rs)) if rs else -np.inf
    bs = [beta_score(b) for b in L.BETA_GRID]
    beta, t3 = ((L.BETA_GRID[int(np.argmax(bs))], True) if max(bs) > -np.inf else (0.5, False))
    return L.predict_combo(cs, test_i, train, sig, tau, beta, mask), bool(t1 and t2 and t3), \
        (sig, tau, beta)


def make_arms(blk, log):
    memo = {}

    def io(cs, train):
        k = tuple(train)
        if k not in memo:
            memo[k] = _inner_sets(cs, train, blk)
        return memo[k]

    def op(cs, test_i, train, cut, *, mask, equalised):
        k = ("op", tuple(train), cut)
        if k not in memo:
            memo[k] = far_joint_b(cs, train, cut, io(cs, train))
        (sg, al, stp, md), tuned = memo[k]
        log.append((str(int(cut)), test_i, "op_farjoint",
                    {"sigma": sg, "alpha": al, "steps": int(stp), "mode": md, "tuned": tuned}))
        return DOP.op_predict(cs, test_i, train, sg, al, stp, md), tuned

    def combo(cs, test_i, train, cut, *, mask, equalised):
        pred, tuned, (sg, tau, beta) = combo_farfit_b(cs, test_i, train, cut, mask, io(cs, train))
        log.append((str(int(cut)), test_i, "combo_farfit",
                    {"sigma": sg, "tau": tau, "beta": beta, "tuned": tuned}))
        return pred, tuned

    def gaussian(cs, test_i, train, cut, *, mask, equalised):
        """distance_retuned (equalised grid) with its far_tune inner sets blocked."""
        sg, tuned = far_tune_b(CMP.LENGTH_GRID, lambda Dj, p, inner: CMP._log_gauss(Dj, p), cs,
                               train, cut, CMP.DEFAULT_SIGMA, CMP._usable, io(cs, train))
        log.append((str(int(cut)), test_i, "gaussian", {"sigma": sg, "tuned": tuned}))
        D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[test_i][None], axis=1)
        return CMP._log_gauss(D, sg), tuned

    d = {"op_farjoint": op, "combo_farfit": combo, "within_mean": CMP.ARM_BUILDERS["within_mean"]}
    if "gaussian" in ARMS:
        d["gaussian"] = gaussian
    return d


def edges(logs, conds):
    """Per arm x parameter x cut: fraction of outer folds at each grid edge."""
    G = {("op_farjoint", "sigma"): CMP.LENGTH_GRID, ("op_farjoint", "alpha"): OP.ALPHA_GRID,
         ("op_farjoint", "steps"): OP.STEP_GRID, ("combo_farfit", "sigma"): CMP.LENGTH_GRID,
         ("combo_farfit", "tau"): L.TAU_GRID, ("combo_farfit", "beta"): L.BETA_GRID,
         ("gaussian", "sigma"): CMP.LENGTH_GRID}
    out = {}
    for cond in conds:
        for (arm, p), grid in G.items():
            for c in ("40", "60"):
                v = [float(e[3][p]) for lg in logs.values() for e in lg.get(cond, [])
                     if e[0] == c and e[2] == arm and p in e[3]]
                if not v:
                    continue
                lo, hi = min(grid), max(grid)
                out.setdefault(cond, {}).setdefault(arm, {}).setdefault(p, {})[c] = {
                    "n_folds": len(v), "frac_at_low_edge": float(np.mean([x == lo for x in v])),
                    "frac_at_high_edge": float(np.mean([x == hi for x in v])), "grid": list(grid)}
            if arm == "op_farjoint" and p == "sigma":
                for c in ("40", "60"):
                    md = [e[3]["mode"] for lg in logs.values() for e in lg.get(cond, [])
                          if e[0] == c and e[2] == arm]
                    if md:
                        out[cond][arm].setdefault("mode", {})[c] = {
                            "n_folds": len(md), "frac_forward": float(np.mean([m == "forward" for m in md]))}
    return out


def check_identity(ds="ds004774", sub="sub-MAYO02"):
    cs = K.load(ds, sub)
    pub = K.eval_generic(cs, {"combo_farfit": CMP.ARM_BUILDERS["combo_farfit"],
                              "op_farjoint": DOP.Arms(cs).op_farjoint}, cuts=CUTS)
    mine = K.eval_generic(cs, make_arms(IDENT, []), cuts=CUTS)
    return {"subject": f"{ds}/{sub}",
            "identical": all(pub[c][a] == mine[c][a] for c in pub for a in ("combo_farfit", "op_farjoint"))}


def job(args):
    ds, sub = args
    cs = K.load(ds, sub, CACHE)
    out = {"key": f"{ds[-4:]}/{sub}", "n_sites": len(cs.sites),
           "n_twin_pairs": len(C.twin_pairs(cs.sites)), "_log": {}}
    for name, flt in CONDS.items():
        log = []
        out[name] = K.eval_generic(cs, make_arms(flt or IDENT, log), train_filter=flt, cuts=CUTS)
        out["_log"][name] = log
    return out


def main():
    t0 = time.time()
    ident = check_identity()
    print("identity:", ident, flush=True)
    if not ident["identical"]:
        raise SystemExit("blocked-inner builders with an identity block differ from the reference "
                         "builders; stopping")
    jobs = K.cohort_jobs()
    if len(sys.argv) > 1:
        jobs = jobs[: int(sys.argv[1])]
    jobs.sort(key=lambda j: -(CACHE / j[0] / f"{j[1]}.npz").stat().st_size)
    rows = {r["key"]: r for r in K.run_pool(job, jobs)}
    twin = sorted(k for k, r in rows.items()
                  if k.startswith("4080") and 2 * r["n_twin_pairs"] / max(r["n_sites"], 1) >= 0.5)
    res = {}
    for g, keys in {"pooled": list(rows), "twin_patients": twin,
                    "non_twin_patients": [k for k in rows if k not in twin]}.items():
        res[g] = {}
        for cond in CONDS:
            sub = {k: rows[k][cond] for k in keys if rows[k][cond]}
            coh = K.cohort(sub, ARMS, cuts=CUTS, op="op_farjoint", ref="combo_farfit", keys=list(sub))
            for c in coh:
                per = {k: sub[k][c] for k in sub if c in sub[k]}
                for a in [x for x in ARMS if x != "within_mean"]:
                    coh[c][f"{a}_minus_within_mean"] = C.paired_summary(
                        {k: v.get(a) for k, v in per.items()}, {k: v.get("within_mean") for k, v in per.items()})
            res[g][cond] = coh
    logs = {k: r.pop("_log") for k, r in rows.items()}
    hyp = {}
    for cond in CONDS:
        for arm, ps in (("op_farjoint", ("sigma", "alpha", "steps")), ("combo_farfit", ("sigma", "tau", "beta"))):
            for c in ("40", "60"):
                ent = [e[3] for lg in logs.values() for e in lg[cond] if e[0] == c and e[2] == arm]
                d = {"n_folds": len(ent), "n_untuned_fallback": int(sum(1 for e in ent if not e["tuned"]))}
                for p in ps:
                    cnt = {}
                    for e in ent:
                        cnt[f"{e[p]:g}"] = cnt.get(f"{e[p]:g}", 0) + 1
                    d[p] = cnt
                if arm == "op_farjoint":
                    d["frac_forward"] = float(np.mean([e["mode"] == "forward" for e in ent])) if ent else None
                hyp.setdefault(cond, {}).setdefault(arm, {})[c] = d
    doc = C.provenance(__file__, "jointly distant-tuned operator vs distant-tuned interpolation "
                       "(combo_farfit), both tuned over all inner folds at the evaluated cut, with "
                       "contact-sharing (+R10/+R20) exclusion in training and inner folds; plus the "
                       "site-invariant mean map" + (f" -- on {CACHE_NAME}, with the Gaussian" if TAG else "")
                       + ".", [CACHE], len(rows),
                       extra={"wall_s": round(time.time() - t0, 1), "identity_check": ident,
                              "length_grid_mm": CMP.LENGTH_GRID})
    doc["results"] = res
    doc["hyperparameters"] = hyp
    doc["hyperparameter_grid_edges"] = edges(logs, list(CONDS))
    C.jdump(OUT, doc)
    C.jdump(C.RESULTS_DIR / f"DISTANT_TUNING{TAG}_per_subject.json", {"_what": "per-patient values", "rows": rows})
    C.jdump(C.RESULTS_DIR / f"distant_tuning_hyperparams_per_fold{TAG}.json", {"_what": "per fold [cut, test, arm, params]",
                                                         "rows": logs})
    print(f"-> {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
