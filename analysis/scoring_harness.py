"""Leave-one-site-out evaluation loop of model_comparison, with hooks, plus parallel helpers.

`eval_generic` follows `model_comparison.eval_subject`: sites with reliability >= REL_MIN, one
fold per held-out site, cuts D0 = 0 / 40 / 60 mm, folds with < MIN_C scored contacts skipped,
scoring set `_valid_mask` & D >= cut, predictions failing `_usable` dropped, and the per-subject
score is the mean Pearson r over folds. Hooks:

  arms          {name: builder(cs, test_i, train, cut, *, mask, equalised) -> (pred, tuned)}
  train_filter  f(cs, test_i, train) -> reduced training list, applied to the outer training set,
                so every arm and all of its inner-loop tuning see the reduced set
  cs            may be a view whose `responses` were replaced

`instrumented` wraps the model_comparison builders to record the hyperparameters their inner
loops select; `param_distributions` summarizes them per arm, cut and parameter.
"""
from __future__ import annotations

import os
import time
from multiprocessing import Pool

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np  # noqa: E402

import shared_utils as C  # noqa: E402
import model_comparison as CMP  # noqa: E402
import loso as L  # noqa: E402
import propagation_operator as OP  # noqa: E402

CUTS = CMP.CUTS
MIN_C = CMP.MIN_C


def eval_generic(cs, arms, train_filter=None, cuts=CUTS, equalised=True, fold_log=None):
    sites = np.arange(len(cs.sites))
    keep = sites[(np.isfinite(cs.reliability)) & (cs.reliability >= OP.REL_MIN)]
    if len(keep) < 6:
        return None
    names = list(arms)
    res = {str(int(c)): {a: [] for a in names} for c in cuts}
    fb = {str(int(c)): {a: 0 for a in names} for c in cuts}
    drop = {str(int(c)): {a: 0 for a in names} for c in cuts}
    folds = {str(int(c)): 0 for c in cuts}
    contacts = {str(int(c)): [] for c in cuts}
    ntrain = {str(int(c)): [] for c in cuts}
    for test_i in keep:
        train = [int(t) for t in keep if t != test_i]
        n_full = len(train)
        if train_filter is not None:
            train = train_filter(cs, int(test_i), train)
        tgt = np.asarray(cs.responses[test_i], float)
        base = L._valid_mask(cs, test_i, train)
        D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[test_i][None], axis=1)
        for cut in cuts:
            c = str(int(cut))
            m = base & np.isfinite(D) & (D >= cut)
            if m.sum() < MIN_C:
                continue
            folds[c] += 1
            contacts[c].append(int(m.sum()))
            ntrain[c].append((n_full, len(train)))
            for a in names:
                pred, tuned = arms[a](cs, int(test_i), train, cut, mask=m, equalised=equalised)
                if not tuned:
                    fb[c][a] += 1
                if not CMP._usable(pred, m):
                    drop[c][a] += 1
                    continue
                r = L.topo_r(pred, tgt, m)
                res[c][a].append(r)
                if fold_log is not None:
                    fold_log.append({"cut": c, "arm": a, "test": int(test_i), "r": r})
    out = {}
    for cut in cuts:
        c = str(int(cut))
        if folds[c] == 0:
            continue
        out[c] = {a: (float(np.nanmean(v)) if v else None) for a, v in res[c].items()}
        out[c]["_n_folds"] = folds[c]
        out[c]["_median_contacts"] = float(np.median(contacts[c]))
        out[c]["_tuner_fallback_folds"] = {a: n for a, n in fb[c].items() if n}
        out[c]["_dropped_folds"] = {a: n for a, n in drop[c].items() if n}
        nt = np.array(ntrain[c], float)
        out[c]["_median_train_sites"] = float(np.median(nt[:, 1]))
        out[c]["_median_train_sites_removed"] = float(np.median(nt[:, 0] - nt[:, 1]))
    return out


def cohort(rows, arms, cuts=CUTS, op="operator_v2", ref="combo_oldmask", keys=None):
    """Per cut: per-arm cohort mean (nanmean over patients) and the paired operator - reference
    difference (t-based 90% CI, wins/losses)."""
    keys = [k for k in (keys if keys is not None else rows) if rows.get(k)]
    out = {}
    for cut in cuts:
        c = str(int(cut))
        per = {k: rows[k][c] for k in keys if c in rows[k]}
        if not per:
            continue
        means = {a: float(np.nanmean([v[a] for v in per.values() if v.get(a) is not None]))
                 for a in arms if any(v.get(a) is not None for v in per.values())}
        n_arm = {a: int(sum(1 for v in per.values() if v.get(a) is not None)) for a in arms}
        d = {"n_subjects": len(per), "n_per_arm": n_arm, "arm_means": means}
        if op in arms and ref in arms:
            d[f"{op}_minus_{ref}"] = C.paired_summary(
                {k: v.get(op) for k, v in per.items()}, {k: v.get(ref) for k, v in per.items()})
        fbt = {}
        for v in per.values():
            for a, n in (v.get("_tuner_fallback_folds") or {}).items():
                fbt[a] = fbt.get(a, 0) + n
        d["tuner_fallback_folds"] = fbt
        d["median_train_sites_removed"] = C.nanmed([v.get("_median_train_sites_removed")
                                                    for v in per.values()])
        out[c] = d
    return out


def run_pool(fn, jobs, procs=None):
    procs = procs or int(os.environ.get("CCEP_PROCS", "16"))
    t0 = time.time()
    with Pool(procs) as pool:
        out = []
        for i, r in enumerate(pool.imap_unordered(fn, jobs, chunksize=1)):
            out.append(r)
            if (i + 1) % 10 == 0:
                print(f"  [{i+1}/{len(jobs)}] {time.time()-t0:.0f}s", flush=True)
    return out


def cohort_jobs(cache=None):
    cache = cache or C.CACHES["cache_main"]
    return [(ds, p.stem) for ds, p in C.cache_files(cache) if C.key_of(ds, p) not in C.DUP]


def load(ds, sub, cache=None):
    cache = cache or C.CACHES["cache_main"]
    return C.CCEPSubject.load(str(cache / ds / f"{sub}.npz"))


# ------------------------------------------------------------------ hyperparameter recording
#
# The model_comparison builders are called unchanged. Their selections are recorded by wrapping
# the four functions they select through -- MCMP.far_tune, MCMP._best_prop, OP._best_params and
# L.predict_combo -- with pass-through recorders that return what the wrapped functions return.
# The last L.predict_combo call a combo builder makes is its final prediction, so its
# (sigma, tau, beta) are the selected ones. OP._best_params (the operator's 192-point inner loop
# when `equalised` is False, recomputed identically at every cut) is memoized per subject and
# training set, which changes run time only.

_CALLS = []
_ORIG = {}
_BP_MEMO = {}


def _install():
    if _ORIG:
        return
    _ORIG.update(far_tune=CMP.far_tune, best_prop=CMP._best_prop, best_params=OP._best_params,
                 predict_combo=L.predict_combo)

    def far_tune(*a, **k):
        r = _ORIG["far_tune"](*a, **k)
        _CALLS.append(("far_tune", r))
        return r

    def best_prop(*a, **k):
        r = _ORIG["best_prop"](*a, **k)
        _CALLS.append(("best_prop", r))
        return r

    def best_params(cs, train_idx):
        key = (id(cs), tuple(int(t) for t in train_idx))
        if key not in _BP_MEMO:
            _BP_MEMO[key] = _ORIG["best_params"](cs, train_idx)
        r = _BP_MEMO[key]
        _CALLS.append(("best_params", r))
        return r

    def predict_combo(cs, test_i, train_idx, sigma, tau, beta, mask):
        _CALLS.append(("predict_combo", (sigma, tau, beta)))
        return _ORIG["predict_combo"](cs, test_i, train_idx, sigma, tau, beta, mask)

    CMP.far_tune, CMP._best_prop = far_tune, best_prop
    OP._best_params, L.predict_combo = best_params, predict_combo


def reset_memo():
    _BP_MEMO.clear()
    del _CALLS[:]


def _parse(name, equalised, calls):
    def first(kind):
        return next((v for k, v in calls if k == kind), None)

    def last(kind):
        return next((v for k, v in reversed(calls) if k == kind), None)
    if name == "operator_v2":
        if equalised:
            sg, tuned = first("far_tune")
            al, stp, md = first("best_prop")
            return {"sigma": sg, "alpha": al, "steps": int(stp), "mode": md, "sigma_tuned": tuned}
        sg, al, stp, md = first("best_params")
        return {"sigma": sg, "alpha": al, "steps": int(stp), "mode": md}
    if name in ("combo_oldmask", "combo_farfit"):
        sg, tau, beta = last("predict_combo")
        return {"sigma": sg, "tau": tau, "beta": beta}
    if name in ("distance_retuned", "exponential"):
        v, tuned = first("far_tune")
        return {"sigma" if name == "distance_retuned" else "lambda": v, "tuned": tuned}
    return {}


def instrumented(names, equalised, log):
    """model_comparison builders for `names`, each wrapped to append (cut, test, arm, params) to `log`."""
    _install()
    out = {}
    for name in names:
        b = CMP.ARM_BUILDERS[name]

        def w(cs, test_i, train, cut, *, mask, equalised, _b=b, _n=name):
            del _CALLS[:]
            pred, tuned = _b(cs, test_i, train, cut, mask=mask, equalised=equalised)
            log.append((str(int(cut)), int(test_i), _n, _parse(_n, equalised, list(_CALLS))))
            return pred, tuned
        out[name] = w
    return out


def grids(equalised):
    LG = CMP.LENGTH_GRID
    return {
        ("operator_v2", "sigma"): LG if equalised else OP.SIGMA_GRID,
        ("operator_v2", "alpha"): OP.ALPHA_GRID, ("operator_v2", "steps"): OP.STEP_GRID,
        ("combo_oldmask", "sigma"): L.SIGMA_GRID, ("combo_oldmask", "tau"): L.TAU_GRID,
        ("combo_oldmask", "beta"): L.BETA_GRID,
        ("combo_farfit", "sigma"): LG if equalised else L.SIGMA_GRID,
        ("combo_farfit", "tau"): L.TAU_GRID, ("combo_farfit", "beta"): L.BETA_GRID,
        ("distance_retuned", "sigma"): LG if equalised else [5, 10, 15, 20, 30, 50, 75, 100, 125, 150],
        ("exponential", "lambda"): LG if equalised else [3, 6, 10, 20, 40, 60, 100],
    }


def param_distributions(logs, equalised, arms=None):
    """Per arm x cut x hyperparameter: value counts and the fraction of outer folds at each grid edge.
    `logs` = {subject: [(cut, test, arm, params), ...]}."""
    G = grids(equalised)
    out = {}
    for (arm, p), grid in G.items():
        if arms is not None and arm not in arms:
            continue
        for c in ("0", "40", "60"):
            vals = [e[3][p] for lg in logs.values() for e in lg
                    if e[0] == c and e[2] == arm and p in e[3]]
            if not vals:
                continue
            vals = [float(v) for v in vals]
            lo, hi = min(grid), max(grid)
            cnt = {}
            for v in vals:
                kk = f"{v:g}"
                cnt[kk] = cnt.get(kk, 0) + 1
            out.setdefault(arm, {}).setdefault(p, {})[c] = {
                "n_folds": len(vals), "grid": list(grid), "counts": cnt,
                "frac_at_low_edge": float(np.mean([v == lo for v in vals])),
                "frac_at_high_edge": float(np.mean([v == hi for v in vals])),
                "frac_at_either_edge": float(np.mean([v in (lo, hi) for v in vals])),
                "median": float(np.median(vals)),
                "off_grid_values": sorted({v for v in vals if v not in [float(g) for g in grid]})}
        if arm == "operator_v2":
            for c in ("0", "40", "60"):
                md = [e[3]["mode"] for lg in logs.values() for e in lg
                      if e[0] == c and e[2] == arm and "mode" in e[3]]
                if md:
                    out.setdefault(arm, {}).setdefault("mode", {})[c] = {
                        "n_folds": len(md), "frac_forward": float(np.mean([m == "forward" for m in md]))}
    return out
