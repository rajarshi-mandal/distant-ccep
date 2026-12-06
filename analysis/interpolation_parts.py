#!/usr/bin/env python
"""Components of distant-tuned neighbor interpolation under contact-sharing + 20 mm blocking.

Condition: training sites that share a stimulating contact with the held-out pair, or whose
stimulating-pair midpoint is within 20 mm of it, are removed from the outer training set and from
every inner fold's training set (distant_tuning.py's contact_R20_inner); cuts 40 / 60 mm; inner
loops over all inner folds scored at the evaluated cut (the combo_farfit procedure).

  combo_tauinf   combo_farfit with tau = 1e9 (the stim-knn average becomes the plain mean of the
                 training maps): z(distance kernel) + beta * z(mean map residualized on the distance
                 kernel); sigma (far_tune) and beta tuned as in combo_farfit
  stim_knn_far   interpolation's average term alone: predict_stim_knn with tau tuned as in
                 combo_farfit (all inner folds, scored at the cut)

Values for the same folds are read for op_farjoint, combo_farfit and within_mean from
DISTANT_TUNING_per_subject.json and for pool_fwd_K1 (W^T g_s) from
OPERATOR_VARIANTS_per_subject.json. Reported per group (pooled, twin, non-twin patients) and cut:
arm means, paired differences between arms, fallback folds, and selected tau / beta counts.

    python3 analysis/interpolation_parts.py
      -> reports/results/INTERPOLATION_PARTS.json, INTERPOLATION_PARTS_per_subject.json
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
from inner_blocked_cv import _inner_sets, far_tune_b  # noqa: E402

CMP, L = K.CMP, K.L
CUTS = [40.0, 60.0]
FLT = BCV.make_filter(20.0)
OUT = C.RESULTS_DIR / "INTERPOLATION_PARTS.json"
TAU_INF = 1e9


def _inner_score(cs, train, cut, inner_of, pred_fn):
    """Mean inner-fold r of pred_fn(j, inner, mask) at the cut; -inf if no inner fold is usable."""
    rs = []
    for j in train:
        inner = inner_of[j]
        if len(inner) < 3:
            continue
        Dj = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[j][None], axis=1)
        mj = L._valid_mask(cs, j, inner) & np.isfinite(Dj) & (Dj >= cut)
        if mj.sum() < K.MIN_C:
            continue
        r = L.topo_r(pred_fn(j, inner, mj), cs.responses[j], mj)
        if np.isfinite(r):
            rs.append(r)
    return float(np.mean(rs)) if rs else -np.inf


def job(args):
    ds, sub = args
    cs = K.load(ds, sub)
    memo, log = {}, []

    def io(train):
        k = tuple(train)
        if k not in memo:
            memo[k] = _inner_sets(cs, train, FLT)
        return memo[k]

    def combo_tauinf(cs_, test_i, train, cut, *, mask, equalised):
        inner_of = io(train)
        sig, t1 = far_tune_b(CMP.LENGTH_GRID, lambda Dj, p, inner: CMP._log_gauss(Dj, p),
                             cs_, train, cut, CMP.DEFAULT_SIGMA, CMP._usable, inner_of)
        bs = [_inner_score(cs_, train, cut, inner_of,
                           lambda j, inner, mj, b=b: L.predict_combo(cs_, j, inner, sig, TAU_INF, b, mj))
              for b in L.BETA_GRID]
        beta, t3 = ((L.BETA_GRID[int(np.argmax(bs))], True) if max(bs) > -np.inf else (0.5, False))
        log.append((str(int(cut)), test_i, "combo_tauinf", {"sigma": sig, "beta": beta}))
        return L.predict_combo(cs_, test_i, train, sig, TAU_INF, beta, mask), bool(t1 and t3)

    def stim_knn_far(cs_, test_i, train, cut, *, mask, equalised):
        inner_of = io(train)
        sc = [_inner_score(cs_, train, cut, inner_of,
                           lambda j, inner, mj, tt=tt: L.predict_stim_knn(cs_, j, inner, tt))
              for tt in L.TAU_GRID]
        ok = np.isfinite(max(sc)) and max(sc) > -np.inf
        tau = L.TAU_GRID[int(np.argmax(sc))] if ok else 25.0
        log.append((str(int(cut)), test_i, "stim_knn_far", {"tau": tau}))
        return L.predict_stim_knn(cs_, test_i, train, tau), bool(ok)

    res = K.eval_generic(cs, {"combo_tauinf": combo_tauinf, "stim_knn_far": stim_knn_far},
                         train_filter=FLT, cuts=CUTS)
    return {"key": f"{ds[-4:]}/{sub}", "res": res, "log": log, "n_sites": len(cs.sites),
            "n_twin_pairs": len(C.twin_pairs(cs.sites))}


def main():
    t0 = time.time()
    jobs = K.cohort_jobs()
    jobs.sort(key=lambda j: -(C.CACHES["cache_main"] / j[0] / f"{j[1]}.npz").stat().st_size)
    out = K.run_pool(job, jobs)
    m2 = json.loads((C.RESULTS_DIR / "DISTANT_TUNING_per_subject.json").read_text())["rows"]
    m3 = json.loads((C.RESULTS_DIR / "OPERATOR_VARIANTS_per_subject.json").read_text())["rows"]
    rows = {}
    for r in out:
        k = r["key"]
        if not r["res"]:
            continue
        rows[k] = {}
        for c, v in r["res"].items():
            ref = ((m2.get(k) or {}).get("contact_R20_inner") or {}).get(c, {})
            rows[k][c] = {"combo_tauinf": v.get("combo_tauinf"), "stim_knn_far": v.get("stim_knn_far"),
                          "op_farjoint": ref.get("op_farjoint"), "combo_farfit": ref.get("combo_farfit"),
                          "within_mean": ref.get("within_mean"),
                          "pool_fwd_K1": ((m3.get(k) or {}).get(c) or {}).get("pool_fwd_K1"),
                          "_fallback": v.get("_tuner_fallback_folds"), "_n_folds": v.get("_n_folds")}
    twin = sorted(r["key"] for r in out if r["key"].startswith("4080")
                  and 2 * r["n_twin_pairs"] / max(r["n_sites"], 1) >= 0.5)
    arms = ["combo_tauinf", "stim_knn_far", "op_farjoint", "combo_farfit", "within_mean", "pool_fwd_K1"]
    pairs = [("combo_tauinf", "within_mean"), ("combo_farfit", "combo_tauinf"),
             ("combo_farfit", "within_mean"), ("stim_knn_far", "within_mean"),
             ("op_farjoint", "stim_knn_far"), ("pool_fwd_K1", "stim_knn_far"),
             ("combo_farfit", "stim_knn_far"), ("op_farjoint", "combo_tauinf")]
    res = {}
    for g, keys in {"pooled": list(rows), "twin_patients": twin,
                    "non_twin_patients": [k for k in rows if k not in twin]}.items():
        res[g] = {}
        for c in ("40", "60"):
            per = {k: rows[k][c] for k in keys if k in rows and c in rows[k]}
            d = {"n_subjects": len(per),
                 "arm_means": {a: C.nanmean([v.get(a) for v in per.values()]) for a in arms},
                 "n_per_arm": {a: int(sum(1 for v in per.values() if v.get(a) is not None)) for a in arms}}
            for a, b in pairs:
                d[f"{a}_minus_{b}"] = C.paired_summary({k: v.get(a) for k, v in per.items()},
                                                       {k: v.get(b) for k, v in per.items()})
            fb = {}
            for v in per.values():
                for a, n in (v.get("_fallback") or {}).items():
                    fb[a] = fb.get(a, 0) + n
            d["tuner_fallback_folds"] = fb
            res[g][c] = d
    sel = {}
    for c in ("40", "60"):
        tau = [e[3]["tau"] for r in out for e in r["log"] if e[0] == c and e[2] == "stim_knn_far"]
        beta = [e[3]["beta"] for r in out for e in r["log"] if e[0] == c and e[2] == "combo_tauinf"]
        sel[c] = {"stim_knn_far_tau": {f"{t:g}": tau.count(t) for t in L.TAU_GRID},
                  "combo_tauinf_beta": {f"{b:g}": beta.count(b) for b in L.BETA_GRID}}
    doc = C.provenance(__file__, "interpolation with tau set to infinity (mean map + distance "
                       "kernel, sigma/beta tuned as combo_farfit) vs within_mean and full combo_farfit; "
                       "the stim-knn average alone (tau tuned at the cut over all inner folds) vs "
                       "op_farjoint, W^T g_s and combo_farfit; contact-sharing + R20 exclusion in "
                       "training and inner folds.",
                       [C.CACHES["cache_main"]], len(rows), extra={"wall_s": round(time.time() - t0, 1)})
    doc["results"] = res
    doc["selected"] = sel
    C.jdump(OUT, doc)
    C.jdump(C.RESULTS_DIR / "INTERPOLATION_PARTS_per_subject.json", {"_what": "per-patient values", "rows": rows})
    print(f"-> {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
