#!/usr/bin/env python
"""Prediction of held-out maps vs number of stimulated training sites (site-budget curve).

Per subject the site set is every site with split-half reliability >= propagation_operator.REL_MIN
(with --no-preselect: every site with finite coordinates and >= 8 valid contacts); at least 10 sites
are required. In each of N_PART = 3 partitions up to N_HELD = 10 sites are held out and the rest form
the pool. For each of R_DRAWS = 8 draws the pool is permuted once and its first k sites (k in KS,
1-48) are the training set, so training sets are nested across k. Two traces are scored on the
held-out maps by Pearson r (`loso.topo_r`) on valid contacts (with --farfield, contacts >= 40 mm from
the held-out pair):
  combo           neighbor interpolation, sigma, tau and beta tuned on the k training sites
  distance_only   Gaussian distance kernel with the same tuned sigma (beta = 0)
Two k = 0 anchors use no stimulation data: Gaussian kernels with sigma = SIGMA_PRIOR (15 mm) and with
sigma = 5 mm. `ceiling` is the Spearman-Brown corrected split-half correlation of the held-out maps.
Each subject's curve is fitted with r(k) = r0 + (r_inf - r0) k / (k + kappa), r0 set to the 15 mm
anchor, by grid search over kappa (0.1-398 sites; fits at the upper end are flagged). k90 is the first
k reaching 90% of an asymptote, taken as the curve maximum and as the fitted r_inf, and is also
expressed as a fraction of the pool and of all available sites. Draws are seeded by
crc32(subject|partition|draw).

Writes reports/results/SITE_BUDGET.json and site_budget_per_subject.json (suffixes _farfield /
_nopreselect for the flags; upper case in the summary file name). With --reuse, subjects already in
the per-subject file are not recomputed.

    CCEP_PROCESSED=data/cache_long_epoch CCEP_CE_DRAWS=50 python3 analysis/site_budget.py
"""
from __future__ import annotations

import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

import loso as L  # noqa: E402
import propagation_operator as OP  # noqa: E402
from data.ccep_pipeline import CCEPSubject  # noqa: E402
from provenance_stamp import provenance  # noqa: E402
from cache_contract import declare  # noqa: E402

OUT = ROOT / "reports" / "results"
DUP = {"4457/sub-1", "4457/sub-2", "4457/sub-4", "3708/sub-01"}
KS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48]
R_DRAWS, N_PART, N_HELD = 8, 3, 10
SIGMA_PRIOR = 15.0          # Gaussian width (mm) of the k = 0 anchor, and the default when sigma
                            # cannot be tuned
FARFIELD = "--farfield" in sys.argv
# --no-preselect: the site set is every site with finite coordinates and >= 8 valid contacts,
# instead of only the sites that pass the split-half reliability threshold.
NO_PRESELECT = "--no-preselect" in sys.argv
CUT = 40.0
TRACES = ["combo", "distance_only"]


def _ceiling(cs, s, mask):
    if cs.responses_h1 is None:
        return np.nan
    a, b = np.asarray(cs.responses_h1[s], float), np.asarray(cs.responses_h2[s], float)
    ok = mask & np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 8 or np.std(a[ok]) < 1e-12 or np.std(b[ok]) < 1e-12:
        return np.nan
    r = float(np.corrcoef(a[ok], b[ok])[0, 1])
    return float(2 * r / (1 + r)) if r > -1 else np.nan


def _mask(cs, s, train):
    m = L._valid_mask(cs, s, train)
    if FARFIELD:
        D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[s][None], axis=1)
        m = m & np.isfinite(D) & (D >= CUT)
    return m


def _fit_kappa(ks, rs, r0):
    """Fit r(k) = r0 + (r_inf - r0) * k/(k+kappa) with r0 given: grid search over kappa, with
    r_inf - r0 solved by least squares at each kappa. Returns None with < 4 finite points (k > 0)
    or a non-finite r0."""
    ks, rs = np.asarray(ks, float), np.asarray(rs, float)
    ok = np.isfinite(rs) & (ks > 0)
    if ok.sum() < 4 or not np.isfinite(r0):
        return None
    k, y = ks[ok], rs[ok] - r0
    best = None
    # kappa grid: 0.1-5 (step 0.1), 5-60 (0.5), 60-398 (2); a fit at 398 is flagged in
    # kappa_at_grid_max.
    for kap in np.concatenate([np.arange(0.1, 5, 0.1), np.arange(5, 60, 0.5),
                               np.arange(60, 400, 2.0)]):
        x = k / (k + kap)
        denom = float(x @ x)
        if denom < 1e-12:
            continue
        amp = float(x @ y) / denom                      # profiled r_inf - r0
        ss = float(np.sum((y - amp * x) ** 2))
        if best is None or ss < best[0]:
            best = (ss, kap, amp)
    if best is None:
        return None
    ss, kap, amp = best
    tot = float(np.sum((y - y.mean()) ** 2))
    return {"kappa": float(kap), "r_inf": float(r0 + amp), "r0": float(r0),
            "kappa_at_grid_max": bool(kap >= 398.0),
            "fit_r2": float(1 - ss / tot) if tot > 1e-12 else None}


def subject(cs, key):
    sites = np.arange(len(cs.sites))
    if NO_PRESELECT:
        keep = np.array([s for s in sites
                         if np.isfinite(cs.stim_xyz[s]).all() and _mask(cs, s, []).sum() >= 8], int)
    else:
        keep = sites[(np.isfinite(cs.reliability)) & (cs.reliability >= OP.REL_MIN)]
    if len(keep) < 10:
        return None
    rng0 = np.random.default_rng(zlib.crc32(key.encode()))
    curves = {t: {str(k): [] for k in KS} for t in TRACES}
    anchors = {"geometry_fixed": [], "sigma5_untuned": []}
    ceil = []
    n_pool_seen = []

    for part in range(N_PART):
        held = list(rng0.choice(keep, size=min(N_HELD, len(keep) // 2), replace=False))
        pool = [int(t) for t in keep if t not in held]
        if len(pool) < 4:
            continue
        n_pool_seen.append(len(pool))
        for s in held:
            m0 = _mask(cs, s, pool)
            if m0.sum() >= 8:
                ceil.append(_ceiling(cs, s, m0))
                D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[s][None], axis=1)
                anchors["geometry_fixed"].append(L.topo_r(
                    np.exp(-(D ** 2) / (2 * SIGMA_PRIOR ** 2)), cs.responses[s], m0))
                anchors["sigma5_untuned"].append(L.topo_r(
                    np.exp(-(D ** 2) / (2 * 5.0 ** 2)), cs.responses[s], m0))

        for d in range(R_DRAWS):
            perm = np.random.default_rng(zlib.crc32(f"{key}|{part}|{d}".encode())).permutation(pool)
            for k in [k for k in KS if k <= len(pool)]:
                tr = [int(x) for x in perm[:k]]          # prefix: training sets are nested across k
                sig, tuned_s = L._tune(L.SIGMA_GRID, lambda g: L._score_param(
                    cs, tr, lambda j, t_, g=g: L.predict_distance(cs, j, g)), SIGMA_PRIOR)
                tau, _ = L._tune(L.TAU_GRID, lambda tt: L._score_param(
                    cs, tr, lambda j, t_, tt=tt: L.predict_stim_knn(cs, j, t_, tt)), 25)
                beta, _ = L._tune(L.BETA_GRID, lambda b: L._score_param(
                    cs, tr, lambda j, t_, b=b: L.predict_combo(cs, j, t_, sig, tau, b,
                                                               L._valid_mask(cs, j, t_))), 0.5)
                for s in held:
                    m = _mask(cs, s, tr)
                    if m.sum() < 8:
                        continue
                    curves["combo"][str(k)].append(
                        L.topo_r(L.predict_combo(cs, s, tr, sig, tau, beta, m), cs.responses[s], m))
                    # same draws, held-out sites and sigma, with beta = 0
                    curves["distance_only"][str(k)].append(
                        L.topo_r(L.predict_distance(cs, s, sig), cs.responses[s], m))

    out = {"n_available_sites": int(len(keep)),
           "n_pool": int(np.median(n_pool_seen)) if n_pool_seen else None,
           "ceiling": float(np.nanmedian(ceil)) if ceil else None,
           "anchors": {a: (float(np.nanmean(v)) if v else None) for a, v in anchors.items()},
           "curves": {}}
    for t in TRACES:
        c = {k: float(np.nanmean(v)) for k, v in curves[t].items() if v}
        if len(c) < 4:
            return None
        out["curves"][t] = c
        r0 = out["anchors"]["geometry_fixed"]
        out.setdefault("fits", {})[t] = _fit_kappa([int(k) for k in c], list(c.values()), r0)
    return out


def _k90(curve, asym):
    ks = sorted(int(k) for k in curve)
    if not np.isfinite(asym) or asym <= 0:
        return None
    for k in ks:
        if curve[str(k)] >= 0.90 * asym:
            return k
    return ks[-1]


def main():
    declare("cache_main", "cache_long_epoch", script="site_budget.py")  # records the caches this script's outputs come from
    OUT.mkdir(parents=True, exist_ok=True)
    tag = ("_farfield" if FARFIELD else "") + ("_nopreselect" if NO_PRESELECT else "")
    ck = OUT / f".budget{tag}.ckpt.json"
    res = json.loads(ck.read_text()) if ck.exists() else {}
    keep_f = OUT / f"site_budget{tag}_per_subject.json"
    if not res and "--reuse" in sys.argv and keep_f.exists():
        res = json.loads(keep_f.read_text())
    caches = [(ds, p) for ds in L.DATASETS
              for p in sorted((L.PROCESSED / ds).glob("sub-*.npz"))]
    t0 = time.time()
    for i, (ds, p) in enumerate(caches):
        key = f"{ds[-4:]}/{p.stem}"
        if key in res:
            continue
        res[key] = subject(CCEPSubject.load(str(p)), key)
        ck.write_text(json.dumps(res))
        if (i + 1) % 5 == 0:
            print(f"  [budget{tag}] {i+1}/{len(caches)} {time.time()-t0:.0f}s", flush=True)

    rows = {k: v for k, v in res.items() if v and k not in DUP}
    summary = {"_estimand": "contacts >= 40 mm from the held-out pair"
                            if FARFIELD else "all valid contacts",
               "_compute_reduction": f"R={R_DRAWS} draws, {N_PART} held-out partitions, "
                                     f"{len(KS)}-point k grid",
               "n_subjects": len(rows),
               "median_ceiling": float(np.nanmedian([v["ceiling"] for v in rows.values()
                                                     if v.get("ceiling") is not None])),
               "anchors": {}, "traces": {}}
    for a in ("geometry_fixed", "sigma5_untuned"):
        vals = [v["anchors"][a] for v in rows.values() if v["anchors"].get(a) is not None]
        summary["anchors"][a] = float(np.nanmean(vals)) if vals else None
    for t in TRACES:
        pts = {}
        for k in KS:
            vv = [v["curves"][t][str(k)] for v in rows.values() if str(k) in v["curves"].get(t, {})]
            if vv:
                pts[str(k)] = float(np.nanmean(vv))
        kap = [v["fits"][t]["kappa"] for v in rows.values()
               if v.get("fits", {}).get(t)]
        rinf = [v["fits"][t]["r_inf"] for v in rows.values() if v.get("fits", {}).get(t)]
        fr2 = [v["fits"][t]["fit_r2"] for v in rows.values()
               if v.get("fits", {}).get(t) and v["fits"][t]["fit_r2"] is not None]
        k90_old, k90_new, frac_pool, frac_avail = [], [], [], []
        for v in rows.values():
            c = v["curves"].get(t)
            if not c:
                continue
            old = _k90(c, max(c.values()))                       # asymptote = curve maximum
            f = v.get("fits", {}).get(t)
            new = _k90(c, f["r_inf"]) if f else None
            if old:
                k90_old.append(old)
            if new:
                k90_new.append(new)
                if v.get("n_pool"):
                    frac_pool.append(new / v["n_pool"])
                frac_avail.append(new / v["n_available_sites"])
        summary["traces"][t] = {
            "curve": pts,
            "median_kappa": float(np.median(kap)) if kap else None,
            "median_r_inf": float(np.median(rinf)) if rinf else None,
            "median_fit_r2": float(np.median(fr2)) if fr2 else None,
            "n_fits_failed": len(rows) - len(kap),
            "median_k90_curve_max": float(np.median(k90_old)) if k90_old else None,
            "median_k90_fitted_asymptote": float(np.median(k90_new)) if k90_new else None,
            "k90_as_frac_of_POOL": float(np.median(frac_pool)) if frac_pool else None,
            "k90_as_frac_of_AVAILABLE": float(np.median(frac_avail)) if frac_avail else None,
        }
    c, d = summary["traces"]["combo"], summary["traces"]["distance_only"]
    summary["saturation_comparison"] = {
        "combo_kappa": c["median_kappa"], "distance_only_kappa": d["median_kappa"],
        "combo_k90": c["median_k90_fitted_asymptote"],
        "distance_only_k90": d["median_k90_fitted_asymptote"],
        "_reading": "if the distance-only curve saturates at a similar k, the curve reflects the "
                    "smoothness of the response field and the electrode layout rather than "
                    "connectome redundancy."}
    summary["_provenance"] = provenance(__file__, n_loaded=len(res), n_scored=len(rows),
                                        seeds={"per_subject": "crc32(subject|partition|draw)"},
                                        cache=L.PROCESSED)
    (OUT / f"SITE_BUDGET{tag.upper()}.json").write_text(json.dumps(summary, indent=1))

    print(f"\n=== site budget{tag}, n={summary['n_subjects']} ===")
    print(f"  ceiling {summary['median_ceiling']:.4f}   "
          f"k=0 prior sigma {summary['anchors']['geometry_fixed']:.4f}   "
          f"k=0 sigma5 {summary['anchors']['sigma5_untuned']:.4f}")
    print(f"\n  {'k':>4s} " + "  ".join(f"{t:>14s}" for t in TRACES))
    for k in KS:
        row = "  ".join(f"{summary['traces'][t]['curve'].get(str(k), float('nan')):14.4f}"
                        for t in TRACES)
        print(f"  {k:>4d} {row}")
    print(f"\n  {'trace':15s} {'kappa':>7s} {'r_inf':>7s} {'fitR2':>7s} {'k90 max':>8s} "
          f"{'k90 fit':>8s} {'/pool':>7s} {'/avail':>7s}")
    for t in TRACES:
        s = summary["traces"][t]
        print(f"  {t:15s} {s['median_kappa']:7.2f} {s['median_r_inf']:7.4f} "
              f"{s['median_fit_r2']:7.3f} {s['median_k90_curve_max']:8.1f} "
              f"{s['median_k90_fitted_asymptote']:8.1f} "
              f"{s['k90_as_frac_of_POOL']*100:6.1f}% {s['k90_as_frac_of_AVAILABLE']*100:6.1f}%")
    ck.replace(keep_f)


if __name__ == "__main__":
    main()
