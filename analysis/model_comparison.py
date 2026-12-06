#!/usr/bin/env python
"""Leave-one-site-out comparison of the propagation operator with baselines at D0 = 0 / 40 / 60 mm.

For each subject, every site with split-half reliability >= propagation_operator.REL_MIN (at least 6)
is held out in turn; each arm predicts its map from the remaining training sites and is scored by
Pearson r (`loso.topo_r`) on contacts >= D0 mm from the held-out pair. Besides the propagation
operator, the arms (ARM_BUILDERS) are:
  distance_retuned  Gaussian distance kernel        exponential   exponential distance kernel
  binned_distance   mean training response in 12 distance-quantile bins, fitted at >= D0
  within_mean       site-invariant mean map; `receptivity` and `rank1` return the same prediction
  combo_oldmask     neighbor interpolation tuned and standardized on all valid contacts
                    (all-contact tuning)
  combo_farfit      neighbor interpolation with sigma, tau and beta tuned at the scoring cut and
                    standardized on the scoring mask (scored-contact tuning)
Inner tuning is leave-one-out over the training sites, scored on each inner fold's contacts at
>= D0 (`far_tune`). Kernels are computed in the log domain. A prediction with fewer than MIN_C finite
values or no spread on the scoring mask is counted as a dropped fold; a tuner that cannot score any
grid value returns its default (DEFAULT_SIGMA, DEFAULT_LAM) and is counted in tuner_fallback_folds.

--equalised 1 (equalized tuning budget): every length-scale grid is LENGTH_GRID, read from
reports/results/TUNING_BUDGET.json (5-150 mm), and the operator's seed width and (alpha, steps, mode)
are tuned at the scoring cut. --equalised 0: the operator's four parameters are tuned by
propagation_operator._best_params on all valid contacts (plain Gaussian seed), and the distance,
exponential and combo_farfit arms use their own grids.

Per cut the output gives arm means, the best non-operator arm (highest cohort mean), operator_minus_best,
the fraction of patients in which the operator beats every non-operator arm, and fallback counts. With
fewer than MIN_COHORT scored subjects nothing is written, unless --subjects N limits the run to the first N
caches. Writes reports/results/MODEL_COMPARISON.json (--equalised 1) or MODEL_COMPARISON_unequalized.json
(--equalised 0).

    python3 analysis/model_comparison.py --equalised 0
    python3 analysis/model_comparison.py --equalised 1
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

import loso as L  # noqa: E402
import propagation_operator as OP  # noqa: E402
import provenance_stamp as P  # noqa: E402
from data.ccep_pipeline import CCEPSubject  # noqa: E402
from cache_contract import declare  # noqa: E402
from distance_tuner import LAM_FAR, MIN_C, SIGMA_FAR, far_tune  # noqa: E402

OUT = ROOT / "reports" / "results"
DUP = {"4457/sub-1", "4457/sub-2", "4457/sub-4", "3708/sub-01"}
CUTS = [0.0, 40.0, 60.0]
MIN_COHORT = 80

# Equalized length grid, read from TUNING_BUDGET.json (written by tuning_budget.py).
_AUDIT = OUT / "TUNING_BUDGET.json"
if _AUDIT.exists():
    LENGTH_GRID = json.loads(_AUDIT.read_text())["equalised_budget"]["length_grid_mm"]
else:                                                    # required input
    raise SystemExit(f"{_AUDIT} is missing; run analysis/tuning_budget.py first, which writes the "
                     f"equalized length grid.")

DEFAULT_SIGMA, DEFAULT_LAM = 50.0, 40.0          # returned when no grid value can be scored

ARMS = ["operator_v2", "distance_retuned", "exponential", "binned_distance",
                   "within_mean", "receptivity", "rank1", "combo_oldmask", "combo_farfit"]
NON_OPERATOR = [a for a in ARMS if a != "operator_v2"]


# ------------------------------------------------------------------ shared far-field tuner


def _usable(pred, mask):
    """True if the prediction has >= MIN_C finite values on the mask and an SD above 1e-12 x its
    largest absolute value (or 1e-12 if that is below 1)."""
    v = np.asarray(pred, float)[mask]
    v = v[np.isfinite(v)]
    if v.size < MIN_C:
        return False
    return float(np.std(v)) > 1e-12 * max(float(np.max(np.abs(v))), 1.0)


def _log_gauss(D, s):
    """Gaussian kernel computed in the log domain and scaled to a maximum of 1, so that small widths
    do not underflow at large distances; topo_r depends only on the shape."""
    lg = -(D ** 2) / (2.0 * s ** 2)
    fin = np.isfinite(lg)
    if not fin.any():
        return np.full_like(D, np.nan)
    return np.where(fin, np.exp(lg - np.nanmax(lg[fin])), np.nan)


def _log_exp(D, lam):
    lg = -D / lam
    fin = np.isfinite(lg)
    if not fin.any():
        return np.full_like(D, np.nan)
    return np.where(fin, np.exp(lg - np.nanmax(lg[fin])), np.nan)


def _binned(cs, train, D_test, cut, n_bins=12):
    """Mean training response in n_bins distance-quantile bins, fitted on training-site contacts at
    >= cut and evaluated at the held-out distances D_test."""
    d_all, y_all = [], []
    for j in train:
        d = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[j][None], axis=1)
        y = np.asarray(cs.responses[j], float)
        ok = np.isfinite(d) & np.isfinite(y) & (d >= cut)
        d_all.append(d[ok])
        y_all.append(y[ok])
    d_all = np.concatenate(d_all) if d_all else np.array([])
    y_all = np.concatenate(y_all) if y_all else np.array([])
    if d_all.size < 20:
        return np.full_like(D_test, np.nan, dtype=float)
    edges = np.quantile(d_all, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    idx = np.digitize(d_all, edges[1:-1])
    means = np.array([np.nanmean(y_all[idx == b]) if (idx == b).any() else np.nan
                      for b in range(n_bins)])
    out = np.full_like(D_test, np.nan, dtype=float)
    fin = np.isfinite(D_test)
    out[fin] = means[np.digitize(D_test[fin], edges[1:-1])]
    return out


# ------------------------------------------------------------------ arm builders
# Every builder takes the scoring mask as a required keyword-only argument (checked by
# _check_contract) and returns (prediction, tuned).


def build_operator(cs, test_i, train, cut, *, mask, equalised):
    if equalised:
        sg, tuned = far_tune(LENGTH_GRID,
                             lambda Dj, s, inner: _log_gauss(Dj, s),
                             cs, train, cut, DEFAULT_SIGMA, _usable)
        al, stp, md = _best_prop(cs, train, cut, sg)
    else:
        sg, al, stp, md = OP._best_params(cs, train)
        tuned = True
    Pm = OP._build_operator(cs, train, md)
    D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[test_i][None], axis=1)
    seed = _log_gauss(D, sg) if equalised else np.exp(-(D ** 2) / (2 * sg ** 2))
    y, cur = seed.astype(float).copy(), seed.astype(float).copy()
    for _ in range(int(stp)):
        cur = Pm @ np.nan_to_num(cur)
        y = y + al * cur
    return y, tuned


def _best_prop(cs, train, cut, sigma):
    """Choose (alpha, steps, mode) for a given seed width by inner leave-one-out at the scoring cut.

    Uses the first 8 training sites as inner folds. For each inner fold and mode the operator is
    built once and its powers precomputed, so every (alpha, steps) is a linear combination of them.
    Returns (0.0, 0, "symmetric") if nothing could be scored.
    """
    agg = {}
    maxstep = max(OP.STEP_GRID)
    for j in list(train)[:8]:                      # at most 8 inner folds
        inner = [t for t in train if t != j]
        if len(inner) < 3:
            continue
        Dj = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[j][None], axis=1)
        mj = L._valid_mask(cs, j, inner) & np.isfinite(Dj) & (Dj >= cut)
        if mj.sum() < MIN_C:
            continue
        sd = np.nan_to_num(_log_gauss(Dj, sigma))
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


def build_distance(cs, test_i, train, cut, *, mask, equalised):
    grid = LENGTH_GRID if equalised else SIGMA_FAR
    s, tuned = far_tune(grid, lambda Dj, p, inner: _log_gauss(Dj, p),
                        cs, train, cut, DEFAULT_SIGMA, _usable)
    D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[test_i][None], axis=1)
    return _log_gauss(D, s), tuned


def build_exponential(cs, test_i, train, cut, *, mask, equalised):
    grid = LENGTH_GRID if equalised else LAM_FAR
    lam, tuned = far_tune(grid, lambda Dj, p, inner: _log_exp(Dj, p),
                          cs, train, cut, DEFAULT_LAM, _usable)
    D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[test_i][None], axis=1)
    return _log_exp(D, lam), tuned


def build_binned(cs, test_i, train, cut, *, mask, equalised):
    D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[test_i][None], axis=1)
    return _binned(cs, train, D, cut), True


def build_within_mean(cs, test_i, train, cut, *, mask, equalised):
    return np.nanmean(np.asarray(cs.responses, float)[list(train)], axis=0), True


def build_receptivity(cs, test_i, train, cut, *, mask, equalised):
    return build_within_mean(cs, test_i, train, cut, mask=mask, equalised=equalised)


def build_rank1(cs, test_i, train, cut, *, mask, equalised):
    return build_within_mean(cs, test_i, train, cut, mask=mask, equalised=equalised)


def build_combo_oldmask(cs, test_i, train, cut, *, mask, equalised):
    """Neighbor interpolation with tau, sigma and beta tuned (in that order) on all valid contacts and
    standardized on all valid contacts; scored on the cut mask by the caller."""
    base = L._valid_mask(cs, test_i, train)
    tau, _ = L._tune(L.TAU_GRID, lambda tt: L._score_param(
        cs, train, lambda j, t_, tt=tt: L.predict_stim_knn(cs, j, t_, tt)), 25)
    sig, _ = L._tune(L.SIGMA_GRID, lambda s: L._score_param(
        cs, train, lambda j, t_, s=s: L.predict_distance(cs, j, s)), 15)
    beta, _ = L._tune(L.BETA_GRID, lambda b: L._score_param(
        cs, train, lambda j, t_, b=b: L.predict_combo(
            cs, j, t_, sig, tau, b, L._valid_mask(cs, j, t_))), 0.5)
    return L.predict_combo(cs, test_i, train, sig, tau, beta, base), True


def build_combo_farfit(cs, test_i, train, cut, *, mask, equalised):
    """Neighbor interpolation with sigma, tau and beta each tuned by inner leave-one-out scored at the
    cut, then standardized and residualized on the scoring mask."""
    grid = LENGTH_GRID if equalised else L.SIGMA_GRID
    sig, t1 = far_tune(grid, lambda Dj, p, inner: _log_gauss(Dj, p),
                       cs, train, cut, DEFAULT_SIGMA, _usable)
    tau, t2 = far_tune(L.TAU_GRID,
                       lambda Dj, p, inner: None, cs, train, cut, 25.0, lambda a, b: False)
    # tau and beta need the training index set, so they tune through a closure over predict_*
    def tau_score(tt):
        rs = []
        for j in train:
            inner = [t for t in train if t != j]
            if len(inner) < 3:
                continue
            Dj = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[j][None], axis=1)
            mj = L._valid_mask(cs, j, inner) & np.isfinite(Dj) & (Dj >= cut)
            if mj.sum() < MIN_C:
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
            inner = [t for t in train if t != j]
            if len(inner) < 3:
                continue
            Dj = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[j][None], axis=1)
            mj = L._valid_mask(cs, j, inner) & np.isfinite(Dj) & (Dj >= cut)
            if mj.sum() < MIN_C:
                continue
            pr = L.predict_combo(cs, j, inner, sig, tau, b, mj)     # standardized on the cut mask
            r = L.topo_r(pr, cs.responses[j], mj)
            if np.isfinite(r):
                rs.append(r)
        return float(np.mean(rs)) if rs else -np.inf
    bs = [beta_score(b) for b in L.BETA_GRID]
    beta, t3 = ((L.BETA_GRID[int(np.argmax(bs))], True) if max(bs) > -np.inf else (0.5, False))
    return L.predict_combo(cs, test_i, train, sig, tau, beta, mask), bool(t1 and t2 and t3)


ARM_BUILDERS = {
    "operator_v2": build_operator,
    "distance_retuned": build_distance,
    "exponential": build_exponential,
    "binned_distance": build_binned,
    "within_mean": build_within_mean,
    "receptivity": build_receptivity,
    "rank1": build_rank1,
    "combo_oldmask": build_combo_oldmask,
    "combo_farfit": build_combo_farfit,
}


def _check_contract():
    """Stop unless every builder takes `mask` as a keyword-only argument with no default."""
    bad = []
    for name, fn in ARM_BUILDERS.items():
        sig = inspect.signature(fn)
        p = sig.parameters.get("mask")
        if p is None or p.kind is not inspect.Parameter.KEYWORD_ONLY or \
                p.default is not inspect.Parameter.empty:
            bad.append(name)
    if bad:
        raise SystemExit(f"Builders without a keyword-only `mask` argument (no default): {bad}")
    return sorted(ARM_BUILDERS)


def eval_subject(cs, equalised):
    """Per-cut arm means over the subject's folds, with fold, contact, fallback and drop counts."""
    sites = np.arange(len(cs.sites))
    keep = sites[(np.isfinite(cs.reliability)) & (cs.reliability >= OP.REL_MIN)]
    if len(keep) < 6:
        return None
    res = {str(int(c)): {a: [] for a in ARMS} for c in CUTS}
    fb = {str(int(c)): {a: 0 for a in ARMS} for c in CUTS}
    drop = {str(int(c)): {a: 0 for a in ARMS} for c in CUTS}
    folds = {str(int(c)): 0 for c in CUTS}
    contacts = {str(int(c)): [] for c in CUTS}

    for test_i in keep:
        train = [int(t) for t in keep if t != test_i]
        tgt = np.asarray(cs.responses[test_i], float)
        base = L._valid_mask(cs, test_i, train)
        D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[test_i][None], axis=1)
        for cut in CUTS:
            c = str(int(cut))
            m = base & np.isfinite(D) & (D >= cut)
            if m.sum() < MIN_C:
                continue
            folds[c] += 1
            contacts[c].append(int(m.sum()))
            for a in ARMS:
                pred, tuned = ARM_BUILDERS[a](cs, int(test_i), train, cut,
                                              mask=m, equalised=equalised)
                if not tuned:
                    fb[c][a] += 1
                if not _usable(pred, m):
                    drop[c][a] += 1          # counted as a dropped fold, not scored
                    continue
                res[c][a].append(L.topo_r(pred, tgt, m))

    out = {}
    for cut in CUTS:
        c = str(int(cut))
        if folds[c] == 0:
            continue
        out[c] = {a: (float(np.nanmean(v)) if v else None) for a, v in res[c].items()}
        out[c]["_n_folds"] = folds[c]
        out[c]["_median_contacts"] = float(np.median(contacts[c]))
        out[c]["_tuner_fallback_folds"] = {a: n for a, n in fb[c].items() if n}
        out[c]["_dropped_folds"] = {a: n for a, n in drop[c].items() if n}
    return out


def main():
    declare("cache_main", script="model_comparison.py")  # records the cache this script's outputs come from
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, default=0)
    ap.add_argument("--equalised", type=int, default=1)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    arms_checked = _check_contract()

    caches = [(ds, p) for ds in L.DATASETS
              for p in sorted((L.PROCESSED / ds).glob("sub-*.npz"))]
    if args.subjects:
        caches = caches[:args.subjects]

    res, t0 = {}, time.time()
    for i, (ds, p) in enumerate(caches):
        key = f"{ds[-4:]}/{p.stem}"
        if key in DUP:
            continue
        res[key] = eval_subject(CCEPSubject.load(str(p)), bool(args.equalised))
        print(f"  [model_comparison] {i+1}/{len(caches)} {key} {time.time()-t0:.0f}s", flush=True)

    rows = {k: v for k, v in res.items() if v}
    if not args.subjects and len(rows) < MIN_COHORT:
        raise SystemExit(f"Only {len(rows)} subjects scored (expected >= {MIN_COHORT}); nothing written.")

    cuts = {}
    for cut in CUTS:
        c = str(int(cut))
        per = {k: v[c] for k, v in rows.items() if c in v}
        if not per:
            continue
        means = {a: float(np.nanmean([v[a] for v in per.values() if v.get(a) is not None]))
                 for a in ARMS
                 if any(v.get(a) is not None for v in per.values())}
        fb_tot = {}
        for v in per.values():
            for a, n in (v.get("_tuner_fallback_folds") or {}).items():
                fb_tot[a] = fb_tot.get(a, 0) + n
        # best non-operator arm: highest cohort mean among NON_OPERATOR
        avail = [a for a in NON_OPERATOR if a in means]
        best_arm = max(avail, key=lambda a: means[a]) if avail else None
        margin = (means["operator_v2"] - means[best_arm]) if best_arm and "operator_v2" in means \
            else None
        wins = []
        for v in per.values():
            o = v.get("operator_v2")
            comp = [v[a] for a in NON_OPERATOR if v.get(a) is not None]
            if o is not None and comp:
                wins.append(int(o > max(comp)))
        cuts[c] = {
            "n_subjects": len(per),
            "arm_means": means,
            "best_non_operator": best_arm,
            "operator_minus_best": margin,
            "frac_patients_operator_wins": float(np.mean(wins)) if wins else None,
            "n_patients_operator_wins": int(np.sum(wins)) if wins else 0,
            "tuner_fallback_folds": fb_tot,
            "median_contacts": float(np.median([v["_median_contacts"] for v in per.values()])),
        }


    doc = {
        "_design": {
            "arms": ARMS,
            "best_non_operator_rule": "arm-agnostic max over the named non-operator set",
            "grid_source": "TUNING_BUDGET.json::equalised_budget.length_grid_mm",
        },
        "equalised_budget": bool(args.equalised),
        "length_grid_mm": LENGTH_GRID,
        "arm_mask_contract_checked": arms_checked,
        "cuts": cuts,
        "per_subject": rows,
        "provenance": P.provenance(__file__, n_loaded=len(caches), n_scored=len(rows),
                                   cache=L.PROCESSED),
    }
    tag = "" if args.equalised else "_unequalized"
    (OUT / f"MODEL_COMPARISON{tag}.json").write_text(json.dumps(doc, indent=2))

    print(f"\n  equalised budget: {bool(args.equalised)}   grid {LENGTH_GRID}")
    for c, v in cuts.items():
        print(f"\n  --- cut {c} mm, n = {v['n_subjects']}, median {v['median_contacts']:.0f} "
              f"contacts ---")
        for a, x in sorted(v["arm_means"].items(), key=lambda kv: -kv[1]):
            star = " <- operator" if a == "operator_v2" else (
                " <- best non-op" if a == v["best_non_operator"] else "")
            print(f"    {a:20s} {x:+.4f}{star}")
        print(f"    margin {v['operator_minus_best']:+.4f}   wins "
              f"{v['frac_patients_operator_wins']:.3f} ({v['n_patients_operator_wins']}/"
              f"{v['n_subjects']})   fallback {sum(v['tuner_fallback_folds'].values())}")
    print(f"\n-> {OUT / f'MODEL_COMPARISON{tag}.json'}")


if __name__ == "__main__":
    main()
