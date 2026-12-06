#!/usr/bin/env python
"""Split-half reliability of distant maps, raw and residualized on receptivity and on distance.

For each held-out reliable site, its maps from the two trial halves (first vs second half of trials)
are compared over distant contacts (>= 40 mm from the stimulated pair, at least 10 contacts) in three
forms, each fitted within one half from the other sites of that half only:
  raw           the measured N1 amplitudes;
  receptivity   residual on [1, receptivity], receptivity = mean map over the other sites;
  distance      residual on [1, receptivity, ghat(D)], ghat = binned mean response vs distance
                (12 quantile bins).
Correlations are Spearman-Brown corrected, 2r / (1 + r).

Per-site estimands are the median over sites within a patient. Pooled estimands correlate residuals
concatenated over sites, optionally z-scored within site (zscored, zscored_distance). `decomposition`
holds the differences between the pooled / per-site and receptivity / distance estimands. Per distance
bin (0-20, ..., >= 70 mm), the per-patient paired difference between receptivity-residualized and raw
reliability is summarized by its median, a bootstrap 95% CI and a sign test. Per-dataset medians are
also reported. Cohort values are medians over patients, re-released duplicate recordings excluded.

Output: reports/results/RELIABILITY.json and reliability_per_subject.json (with --reuse, the latter
is re-aggregated without recomputing).

    CCEP_PROCESSED=data/cache_main CCEP_CE_DRAWS=50 python3 analysis/split_half_reliability.py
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
from data.ccep_pipeline import CCEPSubject  # noqa: E402
from provenance_stamp import provenance  # noqa: E402
from cache_contract import declare  # noqa: E402

OUT = ROOT / "reports" / "results"
DUP = {"4457/sub-1", "4457/sub-2", "4457/sub-4", "3708/sub-01"}
FAR, N_BINS, MIN_N = 40.0, 12, 10
BINS = [(0, 20), (20, 30), (30, 40), (40, 50), (50, 60), (60, 70), (70, 1e9)]


def _sb(r):
    return float(2 * r / (1 + r)) if np.isfinite(r) and r > -1 else np.nan


def _r(a, b, floor=MIN_N):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < floor:
        return np.nan
    x, y = a[ok], b[ok]
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def _resid(y, X):
    """Residual of y on [1, *X]. Columns of X may contain NaN; rows with any NaN are dropped."""
    cols = [np.asarray(c, float) for c in X]
    ok = np.isfinite(y)
    for c in cols:
        ok &= np.isfinite(c)
    out = np.full_like(y, np.nan, dtype=float)
    if ok.sum() < 5:
        return out
    A = np.column_stack([np.ones(ok.sum())] + [c[ok] for c in cols])
    beta, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
    out[ok] = y[ok] - A @ beta
    return out


def _ghat(cs, train, H, D_test):
    """Binned mean response vs distance (N_BINS quantile bins) from one half's training sites."""
    d, v = [], []
    for j in train:
        dj = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[j][None], axis=1)
        yj = H[j]
        ok = np.isfinite(dj) & np.isfinite(yj)
        d.append(dj[ok]); v.append(yj[ok])
    if not d:
        return np.full_like(D_test, np.nan, dtype=float)
    d, v = np.concatenate(d), np.concatenate(v)
    if len(d) < 20:
        return np.full_like(D_test, np.nan, dtype=float)
    edges = np.quantile(d, np.linspace(0, 1, N_BINS + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    means = np.array([np.nanmean(v[np.digitize(d, edges[1:-1]) == b])
                      if (np.digitize(d, edges[1:-1]) == b).any() else np.nan
                      for b in range(N_BINS)])
    out = np.full_like(D_test, np.nan, dtype=float)
    fin = np.isfinite(D_test)
    out[fin] = means[np.digitize(D_test[fin], edges[1:-1])]
    return out


def subject(cs):
    """Per-patient split-half reliability estimands (None if no site can be scored)."""
    if cs.responses_h1 is None or cs.responses_h2 is None:
        return None
    sites = np.arange(len(cs.sites))
    keep = sites[(np.isfinite(cs.reliability)) & (cs.reliability >= OP.REL_MIN)]
    if len(keep) < 6:
        return None
    H1, H2 = np.asarray(cs.responses_h1, float), np.asarray(cs.responses_h2, float)

    per_site = {"receptivity": [], "distance": [], "raw": []}
    # Pooled estimands: residuals concatenated over held-out sites, then correlated once. With the
    # per-site estimands they form a 2x2 (aggregation x residualization), so the effect of pooling and
    # the effect of the distance regressor can be read separately; the z-scored variants standardize
    # each site's residuals before concatenation.
    pooled = {"receptivity": {"a": [], "b": []}, "zscored": {"a": [], "b": []},
              "distance": {"a": [], "b": []}, "zscored_distance": {"a": [], "b": []},
              "raw": {"a": [], "b": []}}
    bin_paired = {f"{lo}-{hi}": {"res": [], "raw": []} for lo, hi in BINS}

    for s in keep:
        train = [int(t) for t in keep if t != s]
        mask = L._valid_mask(cs, s, train)
        D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[s][None], axis=1)
        m = mask & np.isfinite(D) & (D >= FAR)
        rec1, rec2 = np.nanmean(H1[train], axis=0), np.nanmean(H2[train], axis=0)
        y1, y2 = H1[s], H2[s]
        r1, r2 = _resid(y1, [rec1]), _resid(y2, [rec2])
        g1, g2 = _ghat(cs, train, H1, D), _ghat(cs, train, H2, D)
        d1, d2 = _resid(y1, [rec1, g1]), _resid(y2, [rec2, g2])

        if m.sum() >= MIN_N:
            per_site["receptivity"].append(_sb(_r(r1[m], r2[m])))
            per_site["distance"].append(_sb(_r(d1[m], d2[m])))
            per_site["raw"].append(_sb(_r(y1[m], y2[m])))
            pooled["receptivity"]["a"].append(r1[m]); pooled["receptivity"]["b"].append(r2[m])
            pooled["raw"]["a"].append(y1[m]); pooled["raw"]["b"].append(y2[m])
            pooled["distance"]["a"].append(d1[m]); pooled["distance"]["b"].append(d2[m])
            for src, dst in ((r1[m], "a"), (r2[m], "b")):
                z = (src - np.nanmean(src)) / (np.nanstd(src) + 1e-12)
                pooled["zscored"][dst].append(z)
            for src, dst in ((d1[m], "a"), (d2[m], "b")):
                z = (src - np.nanmean(src)) / (np.nanstd(src) + 1e-12)
                pooled["zscored_distance"][dst].append(z)

        for lo, hi in BINS:
            b = mask & np.isfinite(D) & (D >= lo) & (D < hi)
            if b.sum() < 5:
                continue
            k = f"{lo}-{hi}"
            bin_paired[k]["res"].append((r1[b], r2[b]))
            bin_paired[k]["raw"].append((y1[b], y2[b]))

    if not per_site["receptivity"]:
        return None
    out = {"n_sites_scored": len(per_site["receptivity"])}
    for k, v in per_site.items():
        a = np.array([x for x in v if np.isfinite(x)], float)
        out[f"per_site_{k}_median"] = float(np.median(a)) if a.size else None
        out[f"per_site_{k}_q25"] = float(np.percentile(a, 25)) if a.size else None
        out[f"per_site_{k}_q75"] = float(np.percentile(a, 75)) if a.size else None
    for k, v in pooled.items():
        if not v["a"]:
            continue
        out[f"pooled_{k}_SB"] = _sb(_r(np.concatenate(v["a"]), np.concatenate(v["b"])))
    out["bins"] = {}
    for k, v in bin_paired.items():
        if not v["res"]:
            continue
        rr = _sb(_r(np.concatenate([x[0] for x in v["res"]]),
                    np.concatenate([x[1] for x in v["res"]])))
        rw = _sb(_r(np.concatenate([x[0] for x in v["raw"]]),
                    np.concatenate([x[1] for x in v["raw"]])))
        out["bins"][k] = {"resid_SB": rr, "raw_SB": rw,
                          "paired_diff": (rr - rw) if np.isfinite(rr) and np.isfinite(rw) else None}
    return out


def boot_ci(x, n=5000, seed=20260806):
    """Percentile 95% bootstrap CI of the median of the finite values (None if fewer than 5)."""
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    if x.size < 5:
        return None
    rng = np.random.default_rng(seed)
    m = [np.median(rng.choice(x, size=x.size, replace=True)) for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def sign_test(x):
    x = np.asarray([v for v in x if np.isfinite(v) and v != 0], float)
    if not x.size:
        return None
    # Exact binomial sign test on the nonzero values: p_one_sided = P(K >= k | n, 1/2), and
    # p_two_sided = 2 * p_one_sided, both capped at 1.
    from math import comb
    k, n = int((x > 0).sum()), int(x.size)
    p1 = sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return {"n": n, "n_positive": k,
            "p_one_sided": float(min(1.0, p1)),
            "p_two_sided": float(min(1.0, 2 * p1))}


def main():
    declare("cache_main", script="split_half_reliability.py")  # cache these results are valid for
    OUT.mkdir(parents=True, exist_ok=True)
    ck = OUT / ".reliability.ckpt.json"
    res = json.loads(ck.read_text()) if ck.exists() else {}
    keep_f = OUT / "reliability_per_subject.json"
    if not res and "--reuse" in sys.argv and keep_f.exists():
        res = json.loads(keep_f.read_text())
    caches = [(ds, p) for ds in L.DATASETS
              for p in sorted((L.PROCESSED / ds).glob("sub-*.npz"))]
    t0 = time.time()
    for i, (ds, p) in enumerate(caches):
        key = f"{ds[-4:]}/{p.stem}"
        if key in res:
            continue
        res[key] = subject(CCEPSubject.load(str(p)))
        ck.write_text(json.dumps(res))
        if (i + 1) % 20 == 0:
            print(f"  [reliability] {i+1}/{len(caches)} {time.time()-t0:.0f}s", flush=True)

    rows = {k: v for k, v in res.items() if v and k not in DUP}

    def med(key):
        a = np.array([v[key] for v in rows.values() if v.get(key) is not None], float)
        a = a[np.isfinite(a)]
        return float(np.median(a)) if a.size else None

    summary = {"n_subjects": len(rows),
               "estimands": {
                   "pooled_receptivity_SB": med("pooled_receptivity_SB"),
                   "pooled_zscored_SB": med("pooled_zscored_SB"),
                   "pooled_distance_SB": med("pooled_distance_SB"),
                   "pooled_zscored_distance_SB": med("pooled_zscored_distance_SB"),
                   "pooled_raw_SB": med("pooled_raw_SB"),
                   "per_site_receptivity_SB": med("per_site_receptivity_median"),
                   "per_site_distance_SB": med("per_site_distance_median"),
                   "per_site_raw_SB": med("per_site_raw_median"),
               },
               "per_site_IQR": {
                   "receptivity": [med("per_site_receptivity_q25"), med("per_site_receptivity_q75")],
                   "distance": [med("per_site_distance_q25"), med("per_site_distance_q75")]},
               "paired_bin_differences": {},
               "by_dataset": {}}

    # 2x2 decomposition: aggregation (pooled vs per-site) x residualization (receptivity vs
    # receptivity + distance). Each difference changes one factor with the other held constant.
    e = summary["estimands"]
    def _d(a, b):
        return float(a - b) if (a is not None and b is not None) else None
    summary["decomposition"] = {
        "_reading": "effect_of_distance_* = receptivity minus distance estimand, same aggregation; "
                    "effect_of_pooling_* = pooled minus per-site estimand, same residualization; "
                    "effect_of_zscoring_alone = pooled minus pooled z-scored (receptivity); the last "
                    "entry = pooled receptivity minus per-site distance.",
        "effect_of_distance_when_pooled": _d(e["pooled_receptivity_SB"], e["pooled_distance_SB"]),
        "effect_of_distance_when_per_site": _d(e["per_site_receptivity_SB"],
                                               e["per_site_distance_SB"]),
        "effect_of_pooling_at_receptivity": _d(e["pooled_receptivity_SB"],
                                               e["per_site_receptivity_SB"]),
        "effect_of_pooling_at_distance": _d(e["pooled_distance_SB"], e["per_site_distance_SB"]),
        "effect_of_zscoring_alone": _d(e["pooled_receptivity_SB"], e["pooled_zscored_SB"]),
        "pooled_receptivity_minus_per_site_distance": _d(e["pooled_receptivity_SB"], e["per_site_distance_SB"]),
    }

    for lo, hi in BINS:
        k = f"{lo}-{hi}"
        d = [v["bins"][k]["paired_diff"] for v in rows.values()
             if v.get("bins", {}).get(k, {}).get("paired_diff") is not None]
        if not d:
            continue
        summary["paired_bin_differences"][f"{lo}-{'inf' if hi > 1e8 else int(hi)}mm"] = {
            "n_subjects": len(d),
            "median_paired_diff": float(np.median(d)),
            "ci95_bootstrap": boot_ci(d),
            "sign_test": sign_test(d),
            "median_resid_SB": float(np.nanmedian(
                [v["bins"][k]["resid_SB"] for v in rows.values() if v.get("bins", {}).get(k)])),
            "median_raw_SB": float(np.nanmedian(
                [v["bins"][k]["raw_SB"] for v in rows.values() if v.get("bins", {}).get(k)])),
        }

    for ds in L.DATASETS:
        sel = [v for k, v in rows.items() if k.startswith(ds[-4:])]
        if not sel:
            continue
        a = np.array([v["per_site_receptivity_median"] for v in sel
                      if v.get("per_site_receptivity_median") is not None], float)
        b = np.array([v["pooled_receptivity_SB"] for v in sel
                      if v.get("pooled_receptivity_SB") is not None], float)
        summary["by_dataset"][ds] = {
            "n_subjects": len(sel),
            "per_site_SB_median": float(np.median(a)) if a.size else None,
            "pooled_SB_median": float(np.median(b)) if b.size else None,
            "n_at_or_above_0.20_per_site": int((a >= 0.20).sum()) if a.size else 0,
        }
    summary["_by_dataset_note"] = (
        "per dataset: medians over patients of the per-site and pooled receptivity-residualized "
        "reliability, and the number of patients with per-site reliability >= 0.20.")
    summary["_provenance"] = provenance(__file__, n_loaded=len(res), n_scored=len(rows),
                                        cache=L.PROCESSED)
    (OUT / "RELIABILITY.json").write_text(json.dumps(summary, indent=1))

    e = summary["estimands"]
    print(f"\n=== split-half reliability of distant maps, n={summary['n_subjects']} patients ===")
    print("  estimand                        SB")
    for k, v in e.items():
        print(f"    {k:30s} {v:+.4f}" if v is not None else f"    {k:30s}  n/a")
    print("\n  paired resid-minus-raw difference per distance bin:")
    for k, v in summary["paired_bin_differences"].items():
        ci = v["ci95_bootstrap"]
        st = v["sign_test"]
        print(f"    {k:10s} n={v['n_subjects']:3d}  diff {v['median_paired_diff']:+.4f} "
              f"CI [{ci[0]:+.4f}, {ci[1]:+.4f}]  {st['n_positive']}/{st['n']} positive "
              f"p(2-sided)={st['p_two_sided']:.2g}")
    print("\n  by dataset:")
    for k, v in summary["by_dataset"].items():
        print(f"    {k:10s} n={v['n_subjects']:3d}  per-site {v['per_site_SB_median']}  "
              f"pooled {v['pooled_SB_median']}  >=0.20: {v['n_at_or_above_0.20_per_site']}")
    ck.replace(keep_f)


if __name__ == "__main__":
    main()
