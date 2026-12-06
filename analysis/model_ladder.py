#!/usr/bin/env python
"""Comparator ladder: leave-one-site-out prediction of held-out maps at cuts D0 = 0 / 40 / 60 mm.

For each subject, sites with split-half reliability >= propagation_operator.REL_MIN (at least 6) are
held out one at a time. Each arm predicts the held-out map from the remaining training sites and is
scored by Pearson r (`loso.topo_r`) on contacts >= D0 mm from the held-out pair, excluding the
stimulated contacts. ARMS holds the propagation operator (parameters from
propagation_operator._best_params) and:
  combo           neighbor interpolation (standardized distance kernel plus beta x the standardized
                  stimulation-kNN residual; sigma, tau and beta tuned by inner leave-one-out on all
                  valid contacts), standardized on the scoring mask
  combo_oldmask   the same prediction standardized on all valid contacts (reported, not compared)
  within_mean     site-invariant mean map (mean of the training-site maps)
  rank1_svd       column mean of the training site x contact matrix plus its first singular component
  family_*        Gaussian, exponential and Matern-3/2 distance kernels and a gravity kernel
                  (exp(-D/lam) x training-set receptivity**g), each tuned per cut on training sites
Kernels are evaluated in the log domain. A prediction with fewer than MIN_C finite values, or SD <=
1e-12, on the scoring mask is not scored and is counted in `_dropped_folds`. Duplicate recordings
(DUP) are left out of the summary.

Input: per-subject caches in $CCEP_PROCESSED. Output: reports/results/MODEL_LADDER.json (per cut: arm
means, best non-operator arm other than combo_oldmask, operator minus that arm, fraction of patients
in which the operator is higher, and combo_mask_effect = combo - combo_oldmask) and
reports/results/model_ladder_per_subject.json; with --reuse, subjects already in the per-subject file
are not recomputed.

    CCEP_PROCESSED=data/cache_main CCEP_CE_DRAWS=50 python3 analysis/model_ladder.py
"""
from __future__ import annotations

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
import distance_family as DF  # noqa: E402
from data.ccep_pipeline import CCEPSubject  # noqa: E402
from provenance_stamp import provenance  # noqa: E402
from cache_contract import declare  # noqa: E402

OUT = ROOT / "reports" / "results"
DUP = {"4457/sub-1", "4457/sub-2", "4457/sub-4", "3708/sub-01"}
CUTS = [0.0, 40.0, 60.0]
MIN_C = 8
FAMILIES = ["gaussian", "exponential", "matern32", "gravity"]
ARMS = (["operator_v2", "combo", "combo_oldmask", "within_mean", "rank1_svd"]
        + [f"family_{f}" for f in FAMILIES])


def _usable(pred, mask):
    """True if the prediction has >= MIN_C finite values on the mask and SD > 1e-12; arms failing
    this are not scored for the fold."""
    v = pred[mask]
    v = v[np.isfinite(v)]
    return v.size >= MIN_C and float(np.std(v)) > 1e-12


def _log_kernel(name, D, p, recept=None):
    """Kernel computed in the log domain and exponentiated relative to its maximum, so that large
    distances do not underflow to a constant (topo_r is scale-free). Other families fall back to
    distance_family.kernel."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if name == "gaussian":
            lg = -(D ** 2) / (2 * p["s"] ** 2)
        elif name == "exponential":
            lg = -D / p["lam"]
        elif name == "matern32":
            r = np.sqrt(3.0) * D / p["l"]
            lg = np.log1p(r) - r
        elif name == "gravity":
            rc = np.ones_like(D) if recept is None else np.maximum(recept, 1e-12)
            lg = -D / p["lam"] + p["g"] * np.log(rc)
        else:
            return DF.kernel(name, D, p, recept)
        fin = np.isfinite(lg)
        if not fin.any():
            return np.full_like(D, np.nan)
        lg = lg - np.nanmax(lg[fin])
        return np.where(fin, np.exp(lg), np.nan)


MAX_INNER = 8      # cap on inner held-out sites for tuning each family; they are taken at evenly
                   # spaced positions in the training list, so the subset is deterministic


def _tune_family(cs, train, name, cut, recept):
    """Grid search over distance_family.GRIDS[name], each parameter scored by the mean topo_r over
    inner held-out training sites (at most MAX_INNER) at this cut. Unusable predictions are skipped;
    returns None if no parameter could be scored."""
    best, best_s = None, -np.inf
    inner_sites = list(train)
    if len(inner_sites) > MAX_INNER:
        step = len(inner_sites) / MAX_INNER
        inner_sites = [inner_sites[int(i * step)] for i in range(MAX_INNER)]
    for p in DF.GRIDS[name]:
        rs = []
        for j in inner_sites:
            inner = [t for t in train if t != j]
            if len(inner) < 3:
                continue
            Dj = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[j][None], axis=1)
            mj = L._valid_mask(cs, j, inner) & np.isfinite(Dj) & (Dj >= cut)
            if mj.sum() < MIN_C:
                continue
            pr = _log_kernel(name, Dj, p, recept)
            if not _usable(pr, mj):
                continue
            rs.append(L.topo_r(pr, cs.responses[j], mj))
        rs = [r for r in rs if np.isfinite(r)]
        if not rs:
            continue
        s = float(np.mean(rs))
        if s > best_s:
            best, best_s = p, s
    return best


def _rank1_svd(cs, train):
    """Column mean of the training site x contact matrix plus S[0] * Vt[0] of its centered SVD.
    Missing entries are filled with the column mean first; returns (prediction, fraction missing)."""
    R = np.asarray(cs.responses, float)[list(train)]
    col = np.nanmean(R, axis=0)
    M = np.where(np.isfinite(R), R, col[None, :])
    ok = np.isfinite(col)
    if ok.sum() < MIN_C or not np.isfinite(M[:, ok]).all():
        return np.full(R.shape[1], np.nan), 1.0
    Msub = M[:, ok]
    mu = Msub.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Msub - mu, full_matrices=False)
    out = np.full(R.shape[1], np.nan)
    out[ok] = mu.ravel() + S[0] * Vt[0]
    return out, float(np.mean(~np.isfinite(R)))


def eval_subject(cs):
    """Per-cut mean topo_r of every arm over the subject's folds, with fold, contact and drop counts."""
    sites = np.arange(len(cs.sites))
    keep = sites[(np.isfinite(cs.reliability)) & (cs.reliability >= OP.REL_MIN)]
    if len(keep) < 6:
        return None
    res = {c: {a: [] for a in ARMS} for c in CUTS}
    counts = {c: {"folds": 0, "contacts": [], "dropped": {}} for c in CUTS}

    for test_i in keep:
        train = [int(t) for t in keep if t != test_i]
        tgt = np.asarray(cs.responses[test_i], float)
        base = L._valid_mask(cs, test_i, train)
        D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[test_i][None], axis=1)
        recept = DF._receptivity(cs, train)
        wmean = np.nanmean(np.asarray(cs.responses, float)[train], axis=0)
        r1, _ = _rank1_svd(cs, train)
        sg, al, stp, md = OP._best_params(cs, train)
        P = OP._build_operator(cs, train, md)
        op = OP.predict_operator_v2(cs, test_i, train, sg, al, stp, md, P=P)
        tau, _ = L._tune(L.TAU_GRID, lambda tt: L._score_param(
            cs, train, lambda j, t_, tt=tt: L.predict_stim_knn(cs, j, t_, tt)), 25)
        sig_full, _ = L._tune(L.SIGMA_GRID, lambda s: L._score_param(
            cs, train, lambda j, t_, s=s: L.predict_distance(cs, j, s)), 15)

        for cut in CUTS:
            m = base & np.isfinite(D) & (D >= cut)
            if m.sum() < MIN_C:
                continue
            counts[cut]["folds"] += 1
            counts[cut]["contacts"].append(int(m.sum()))
            beta, _ = L._tune(L.BETA_GRID, lambda b: L._score_param(
                cs, train, lambda j, t_, b=b: L.predict_combo(
                    cs, j, t_, sig_full, tau, b, L._valid_mask(cs, j, t_))), 0.5)

            preds = {
                "operator_v2": op,
                # combo is standardized on the scoring mask, combo_oldmask on all valid contacts
                "combo": L.predict_combo(cs, test_i, train, sig_full, tau, beta, m),
                "combo_oldmask": L.predict_combo(cs, test_i, train, sig_full, tau, beta, base),
                "within_mean": wmean,
                "rank1_svd": r1,
            }
            for f in FAMILIES:
                p = _tune_family(cs, train, f, cut, recept)
                preds[f"family_{f}"] = (_log_kernel(f, D, p, recept) if p is not None
                                        else np.full_like(D, np.nan))
            for a, pr in preds.items():
                if not _usable(pr, m):
                    counts[cut]["dropped"][a] = counts[cut]["dropped"].get(a, 0) + 1
                    continue
                res[cut][a].append(L.topo_r(pr, tgt, m))

    out = {}
    for cut in CUTS:
        if counts[cut]["folds"] == 0:
            continue
        c = str(int(cut))
        out[c] = {a: float(np.nanmean(v)) for a, v in res[cut].items() if v}
        out[c]["_n_folds"] = counts[cut]["folds"]
        out[c]["_median_contacts"] = float(np.median(counts[cut]["contacts"]))
        out[c]["_dropped_folds"] = counts[cut]["dropped"]
    return out or None


def main():
    declare("cache_main", script="model_ladder.py")  # records the cache this script's outputs come from
    OUT.mkdir(parents=True, exist_ok=True)
    ck = OUT / ".model_ladder.ckpt.json"
    res = json.loads(ck.read_text()) if ck.exists() else {}
    keep_f = OUT / "model_ladder_per_subject.json"
    if not res and "--reuse" in sys.argv and keep_f.exists():
        res = json.loads(keep_f.read_text())
    caches = [(ds, p) for ds in L.DATASETS
              for p in sorted((L.PROCESSED / ds).glob("sub-*.npz"))]
    t0 = time.time()
    for i, (ds, p) in enumerate(caches):
        key = f"{ds[-4:]}/{p.stem}"
        if key in res:
            continue
        res[key] = eval_subject(CCEPSubject.load(str(p)))
        ck.write_text(json.dumps(res))
        if (i + 1) % 5 == 0:
            print(f"  [model_ladder] {i+1}/{len(caches)} {time.time()-t0:.0f}s", flush=True)

    rows = {k: v for k, v in res.items() if v and k not in DUP}
    summary = {"n_subjects": len(rows), "cuts": {}}
    for cut in CUTS:
        c = str(int(cut))
        sub = [v[c] for v in rows.values() if c in v]
        if not sub:
            continue
        means = {a: float(np.nanmean([s[a] for s in sub if a in s]))
                 for a in ARMS if any(a in s for s in sub)}
        op = np.array([s.get("operator_v2", np.nan) for s in sub], float)
        usable = [a for a in means if a != "operator_v2" and np.isfinite(means[a])
                  and a != "combo_oldmask"]
        best = max(usable, key=lambda a: means[a]) if usable else None
        d = op - np.array([s.get(best, np.nan) for s in sub], float) if best else None
        summary["cuts"][c] = {
            "n_subjects": len(sub),
            "median_contacts_per_fold": float(np.median([s["_median_contacts"] for s in sub])),
            "arm_means": means,
            "best_non_operator": best,
            "operator_minus_best": float(np.nanmean(d)) if d is not None else None,
            "frac_patients_operator_wins": float(np.nanmean(d[np.isfinite(d)] > 0))
            if d is not None else None,
            "combo_mask_effect": (means.get("combo", np.nan) - means.get("combo_oldmask", np.nan)),
            "arms_with_dropped_folds": sorted({a for s in sub for a in s.get("_dropped_folds", {})}),
        }
    summary["_provenance"] = provenance(__file__, n_loaded=len(res), n_scored=len(rows),
                                        cache=L.PROCESSED)
    (OUT / "MODEL_LADDER.json").write_text(json.dumps(summary, indent=1))

    for c, s in summary["cuts"].items():
        print(f"\n=== beyond {c} mm, n={s['n_subjects']}, ~{s['median_contacts_per_fold']:.0f} "
              f"contacts/fold ===")
        for a, m in sorted(s["arm_means"].items(), key=lambda kv: -kv[1]):
            star = "  <-- operator" if a == "operator_v2" else ""
            print(f"  {a:20s} {m:+.4f}{star}")
        print(f"  best non-operator: {s['best_non_operator']} | operator - best = "
              f"{s['operator_minus_best']:+.4f} in {s['frac_patients_operator_wins']*100:.1f}%")
        print(f"  combo mask effect (combo - combo_oldmask): {s['combo_mask_effect']:+.4f}"
              f"   arms with any dropped fold: {s['arms_with_dropped_folds']}")
    ck.replace(keep_f)


if __name__ == "__main__":
    main()
