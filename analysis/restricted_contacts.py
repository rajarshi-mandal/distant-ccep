#!/usr/bin/env python
"""Reliability and decoding restricted to detected or undetected distant contacts; window-edge checks.

Detection (SUBTHRESHOLD). A distant (>= 40 mm) contact of a site is "detected" if
|N1 peak of the trial average| / SD_avg >= 3, where SD_avg is the SD over the pre-stimulus baseline
window (-0.50..-0.05 s) of the trial-averaged, baseline-corrected signal at that contact
(data/trial_extract_bsd, written by extract_trials.py --avgbsd). Both estimands are computed on
undetected distant contacts only and on detected distant contacts only, vs all distant contacts.
Window edges (WINDOW_EDGES). (a) Distant contact-site pairs whose N1 peak falls on the first
post-blank sample or in the last 10 ms of the window (>= 90 ms) excluded. (b) N1 window 15-50 ms,
computed from the per-trial store (data/trial_extract); the store's 15-100 ms maps are compared bit
for bit with data/cache_n1_15ms.

Estimands: REL = split_half_reliability's per-site Spearman-Brown reliability residualized on distance
and receptivity, with the held-out site's scored contacts restricted (residualization regressors
unchanged), median over patients; RANK = count-equalized decoder (50 draws) with the PROBE's scored
contacts restricted (templates unchanged; a symmetric variant also restricts each template to its own
site's allowed contacts), under the plan and the excluded convention.

An optional integer argument limits the run to the first N subjects. Outputs: reports/results/
SUBTHRESHOLD.json, WINDOW_EDGES.json and restricted_contacts_per_subject.json.

    python3 analysis/restricted_contacts.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CCEP_CE_DRAWS", "50")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import shared_utils as C  # noqa: E402
import scoring_harness as K  # noqa: E402
import split_half_reliability as SHR  # noqa: E402
from residualized_decoder import excluded_score, run_dr  # noqa: E402

L, OP = K.L, K.OP
BSD = C.DATA / "trial_extract_bsd"
OUT14 = C.RESULTS_DIR / "SUBTHRESHOLD.json"
OUT16 = C.RESULTS_DIR / "WINDOW_EDGES.json"
Z_THR = 3.0


def r3_masked(cs, allow):
    """split_half_reliability.subject's per-site estimands with the held-out site's scoring set m further
    restricted to allow[s] (regressors, receptivity and ghat untouched)."""
    if cs.responses_h1 is None or cs.responses_h2 is None:
        return None
    sites = np.arange(len(cs.sites))
    keep = sites[(np.isfinite(cs.reliability)) & (cs.reliability >= OP.REL_MIN)]
    if len(keep) < 6:
        return None
    H1, H2 = np.asarray(cs.responses_h1, float), np.asarray(cs.responses_h2, float)
    per = {"receptivity": [], "distance": [], "raw": []}
    for s in keep:
        train = [int(t) for t in keep if t != s]
        mask = L._valid_mask(cs, s, train)
        D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[s][None], axis=1)
        m = mask & np.isfinite(D) & (D >= SHR.FAR) & allow[s]
        if m.sum() < SHR.MIN_N:
            continue
        rec1, rec2 = np.nanmean(H1[train], axis=0), np.nanmean(H2[train], axis=0)
        y1, y2 = H1[s], H2[s]
        r1, r2 = SHR._resid(y1, [rec1]), SHR._resid(y2, [rec2])
        g1, g2 = SHR._ghat(cs, train, H1, D), SHR._ghat(cs, train, H2, D)
        d1, d2 = SHR._resid(y1, [rec1, g1]), SHR._resid(y2, [rec2, g2])
        per["receptivity"].append(SHR._sb(SHR._r(r1[m], r2[m])))
        per["distance"].append(SHR._sb(SHR._r(d1[m], d2[m])))
        per["raw"].append(SHR._sb(SHR._r(y1[m], y2[m])))
    if not per["receptivity"]:
        return None
    out = {"n_sites_scored": len(per["receptivity"])}
    for k, v in per.items():
        a = np.array([x for x in v if np.isfinite(x)], float)
        out[f"per_site_{k}_median"] = float(np.median(a)) if a.size else None
    return out


def decode(cs, key, allow, symmetric=False):
    H2 = np.where(allow, np.asarray(cs.responses_h2, float), np.nan)
    H1 = np.where(allow, np.asarray(cs.responses_h1, float), np.nan) if symmetric else cs.responses_h1
    o, S = run_dr(C.view(cs, responses_h1=H1, responses_h2=H2), key)
    ce = (o or {}).get("count_equalised")
    return {"ranked_last": {k: ce[k] for k in ("mean_norm_rank", "top1", "top1_over_chance")} if ce else None,
            "excluded": excluded_score(S) if S is not None else None}


def far(cs):
    return np.array([L._valid_mask(cs, s, []) & np.isfinite(D) & (D >= 40.0)
                     for s, D in ((s, np.linalg.norm(cs.contact_xyz - cs.stim_xyz[s][None], axis=1))
                                  for s in range(len(cs.sites)))])


def window_view(cs, ex, lo, hi):
    """Abs-peak maps (full, halves) and reliability for an N1 sub-window [lo, hi] s, exactly the
    pipeline's _amp / _sb_pair on the stored per-trial window samples."""
    tm = (ex.t >= lo) & (ex.t <= hi)
    n_c = len(cs.contacts)
    F, A1, A2, REL = [], [], [], []
    for s in range(len(ex.sites)):
        E = ex.trials(s)
        n = E.shape[0]
        k = C.keep_mask(n_c, ex.stim_idx[s])
        f = np.abs(C.peak_signed(E, tm)[0])
        a1 = np.abs(C.peak_signed(E[: n // 2], tm)[0])
        a2 = np.abs(C.peak_signed(E[n // 2:], tm)[0])
        for a in (f, a1, a2):
            a[~k] = np.nan
        F.append(f); A1.append(a1); A2.append(a2)
        REL.append(C.sb_pair(a1[k], a2[k]))
    return C.view(cs, responses=np.array(F), responses_h1=np.array(A1), responses_h2=np.array(A2),
                  reliability=np.array(REL, float))


def job(args):
    ds, sub = args
    key = f"{ds[-4:]}/{sub}"
    cs = K.load(ds, sub)
    res = {"key": key}
    FM = far(cs)
    rel_ok = np.isfinite(cs.reliability) & (cs.reliability >= OP.REL_MIN)
    # ---- detection: |N1| / SD of the averaged baseline
    d = BSD / ds / sub
    meta = json.loads((d / "meta.json").read_text())
    assert meta["sites"] == list(cs.sites)
    sd = np.load(d / "avg_baseline_sd.npy")
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.asarray(cs.responses, float) / sd
    det = FM & np.isfinite(z) & (z >= Z_THR)
    und = FM & np.isfinite(z) & (z < Z_THR)
    pairs = FM[rel_ok] & np.isfinite(z[rel_ok])
    res["detected_counts"] = {"n_distant_pairs": int(pairs.sum()), "n_detected": int(det[rel_ok].sum()),
                         "n_undetected": int(und[rel_ok].sum()),
                         "median_z_distant": float(np.nanmedian(z[rel_ok][pairs])) if pairs.any() else None}
    allow_all = np.ones_like(FM)
    res["base_rel"] = r3_masked(cs, allow_all)
    res["base_dec"] = decode(cs, key, allow_all)
    for nm, A in (("undetected", ~det), ("detected_only", ~und)):
        # ~det keeps every non-detected contact (incl. near field, which no estimand scores at 40 mm)
        res[f"p14_{nm}_rel"] = r3_masked(cs, A)
        res[f"p14_{nm}_dec"] = decode(cs, key, A)
        res[f"p14_{nm}_dec_symmetric"] = decode(cs, key, A, symmetric=True)
    # ---- window edges (a): edge exclusion
    lat = np.asarray(cs.latency, float)
    ex = C.Extract(ds, sub)
    first_ms = float(ex.t[int(np.flatnonzero(np.isfinite(ex.trials(0)).any(axis=(0, 1)))[0])] * 1000)
    edge = FM & np.isfinite(lat) & (np.isclose(lat, first_ms) | (lat >= 90.0))
    res["edge_counts"] = {"n_distant_pairs": int((FM[rel_ok] & np.isfinite(lat[rel_ok])).sum()),
                         "n_edge": int(edge[rel_ok].sum()),
                         "n_first_sample": int((FM & np.isclose(lat, first_ms))[rel_ok].sum()),
                         "n_last_10ms": int((FM & (lat >= 90.0))[rel_ok].sum()),
                         "first_sample_ms": first_ms, "fs": float(cs.fs),
                         "n_window_samples": int(np.isfinite(ex.trials(0)).any(axis=(0, 1)).sum())}
    res["edge_excluded_rel"] = r3_masked(cs, ~edge)
    res["edge_excluded_dec"] = decode(cs, key, ~edge)
    # ---- window edges (b): 15-50 ms window from the per-trial store; its 15-100 ms maps are
    # compared with the cache built with CCEP_N1_WIN=0.015,0.100
    v15 = window_view(cs, ex, 0.015, 0.100)
    off = K.load(ds, sub, C.CACHES["cache_n1_15ms"])
    res["edge_store_equals_cache_n1_15ms"] = bool(
        np.array_equal(v15.responses_h1, off.responses_h1, equal_nan=True)
        and np.array_equal(v15.responses_h2, off.responses_h2, equal_nan=True)
        and np.array_equal(v15.reliability, off.reliability, equal_nan=True))
    v1550 = window_view(cs, ex, 0.015, 0.050)
    res["edge_w15_50_rel"] = r3_masked(v1550, np.ones_like(FM))
    res["edge_w15_50_dec"] = decode(v1550, key, np.ones_like(FM))
    return res


def med(rows, *path):
    vals = []
    for r in rows.values():
        x = r
        for p in path:
            x = x.get(p) if isinstance(x, dict) else None
        if x is not None and np.isfinite(x):
            vals.append(x)
    return {"n": len(vals), "median": float(np.median(vals)) if vals else None}


def block(rows, rk, dk):
    return {"REL_per_site_distance": med(rows, rk, "per_site_distance_median"),
            "REL_per_site_receptivity": med(rows, rk, "per_site_receptivity_median"),
            "REL_per_site_raw": med(rows, rk, "per_site_raw_median"),
            "RANK_ranked_last": med(rows, dk, "ranked_last", "mean_norm_rank"),
            "TOP1xCHANCE_ranked_last": med(rows, dk, "ranked_last", "top1_over_chance"),
            "RANK_excluded": med(rows, dk, "excluded", "mean_norm_rank"),
            "TOP1xCHANCE_excluded": med(rows, dk, "excluded", "top1_over_chance_adjusted")}


def main():
    t0 = time.time()
    jobs = K.cohort_jobs()
    if len(sys.argv) > 1:
        jobs = jobs[: int(sys.argv[1])]
    jobs.sort(key=lambda j: -(C.CACHES["cache_main"] / j[0] / f"{j[1]}.npz").stat().st_size)
    rows = {r["key"]: r for r in K.run_pool(job, jobs) if r["key"] not in C.DUP}
    tot = {k: sum(r["detected_counts"][k] for r in rows.values()) for k in ("n_distant_pairs", "n_detected", "n_undetected")}
    d14 = C.provenance(__file__, "Residualized split-half reliability and count-equalized decoder "
                       "restricted to undetected distant contacts (|N1| / SD of the averaged baseline "
                       "< 3), and to detected-only, vs all distant contacts.",
                       [C.CACHES["cache_main"], BSD], len(rows),
                       extra={"wall_s": round(time.time() - t0, 1), "z_threshold": Z_THR,
                              "detection_rule": "z = |N1 abs peak of the trial average| / SD over "
                                                "-0.50..-0.05 s of the trial-averaged baseline-"
                                                "corrected signal; detected if z >= 3"})
    d14["counts"] = {**tot, "frac_undetected": tot["n_undetected"] / tot["n_distant_pairs"],
                     "patient_median_frac_undetected": C.nanmed(
                         [r["detected_counts"]["n_undetected"] / max(r["detected_counts"]["n_distant_pairs"], 1)
                          for r in rows.values()]),
                     "patient_median_z": C.nanmed([r["detected_counts"]["median_z_distant"] for r in rows.values()])}
    d14["all_distant"] = block(rows, "base_rel", "base_dec")
    for nm in ("undetected", "detected_only"):
        d14[nm] = block(rows, f"p14_{nm}_rel", f"p14_{nm}_dec")
        d14[f"{nm}_symmetric_template_restriction"] = {
            k: v for k, v in block(rows, f"p14_{nm}_rel", f"p14_{nm}_dec_symmetric").items() if k.startswith(("RANK", "TOP1"))}
    C.jdump(OUT14, d14)
    t16 = {k: sum(r["edge_counts"][k] for r in rows.values()) for k in ("n_distant_pairs", "n_edge", "n_first_sample", "n_last_10ms")}
    d16 = C.provenance(__file__, "Window-edge checks: residualized reliability and count-equalized "
                       "decoder with distant pairs whose peak is on the first post-blank sample or in "
                       "the last 10 ms excluded, and with a 15-50 ms N1 window; sampling rates and the "
                       "expected first-sample share.", [C.CACHES["cache_main"], C.EXTRACT,
                                                         C.CACHES["cache_n1_15ms"]], len(rows),
                       extra={"wall_s": round(time.time() - t0, 1)})
    fs_by_ds = {}
    for k, r in rows.items():
        fs_by_ds.setdefault(k[:4], set()).add(round(r["edge_counts"]["fs"], 7))
    nws = sorted({r["edge_counts"]["n_window_samples"] for r in rows.values()})
    d16["sampling"] = {"fs_by_dataset": {k: sorted(v) for k, v in fs_by_ds.items()},
                       "first_post_blank_sample_ms": sorted({round(r["edge_counts"]["first_sample_ms"], 4) for r in rows.values()}),
                       "n_samples_in_10_100ms_window": nws,
                       "expected_first_sample_share_if_uniform": [1.0 / n for n in nws],
                       "expected_last_10ms_share_if_uniform": 10.0 / 90.0}
    d16["counts"] = {**t16, "frac_first_sample": t16["n_first_sample"] / t16["n_distant_pairs"],
                     "frac_last_10ms": t16["n_last_10ms"] / t16["n_distant_pairs"],
                     "frac_excluded": t16["n_edge"] / t16["n_distant_pairs"]}
    d16["all_distant"] = d14["all_distant"]
    d16["edge_excluded"] = block(rows, "edge_excluded_rel", "edge_excluded_dec")
    d16["window_15_50ms"] = block(rows, "edge_w15_50_rel", "edge_w15_50_dec")
    d16["store_vs_official_15_100ms_bit_identical_in_all"] = all(r["edge_store_equals_cache_n1_15ms"] for r in rows.values())
    C.jdump(OUT16, d16)
    C.jdump(C.RESULTS_DIR / "restricted_contacts_per_subject.json", {"_what": "per-patient values", "rows": rows})
    print(f"-> {OUT14}, {OUT16} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
