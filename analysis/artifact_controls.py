#!/usr/bin/env python
"""Stimulus-artifact controls for distant-map reliability and site decoding.

ds004080 pulses are monophasic (1 ms), the split halves are temporal, and the feature is the
polarity-blind |peak| in 10-100 ms, with the window opening where blanking ends (+10 ms). Each
control is reported as
  REL  = median over patients of the per-site split-half reliability at >= 40 mm, residualized on
         distance and receptivity (split_half_reliability.subject -> per_site_distance_median)
  RANK = median over patients of the count-equalized decoder's mean normalized rank at >= 40 mm
         (site_decoding.subject -> count_equalised.mean_norm_rank, CCEP_CE_DRAWS = 50;
         0 = perfect, 0.5 = chance)

  (a) N1 peak-latency distribution at distant (>= 40 mm) contacts: fraction within 10-12 ms, at the
      first and last window samples, and near the window edges
  (b) REL and RANK with the N1 window starting at 15 / 20 ms (caches built with CCEP_N1_WIN)
  (c) REL and RANK on the amplitude with its sign kept (value at the |peak|)
  (d) polarity: sign-kept distant maps of opposite-polarity twin sites X-Y vs Y-X, against the same
      statistic within one polarity; trial polarity within each label, read from the artifact
  (e) REL and RANK for the non-Utrecht patients (ds004696, ds004774, ds004457)
  (+) each twin pair merged into one ~10-trial site (temporal halves then split across polarities)

Inputs: data/cache_main, data/cache_n1_15ms, data/cache_n1_20ms, data/trial_extract. CCEP_PROCS sets
the number of worker processes (default 14); an optional integer argument limits the run to the
first N subjects. Outputs: reports/results/ARTIFACT_CONTROLS.json and
ARTIFACT_CONTROLS_per_subject.json.

    python3 analysis/artifact_controls.py
"""
from __future__ import annotations

import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("CCEP_CE_DRAWS", "50")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shared_utils as C  # noqa: E402
import split_half_reliability as SHR  # noqa: E402
import site_decoding as SD  # noqa: E402
import count_equalization as MK  # noqa: E402
import loso as L  # noqa: E402
import propagation_operator as OP  # noqa: E402

FAR = 40.0
OUT = C.RESULTS_DIR / "ARTIFACT_CONTROLS.json"
OUT_PS = C.RESULTS_DIR / "ARTIFACT_CONTROLS_per_subject.json"
WINDOWS = {"w10": 0.010, "w15": 0.015, "w20": 0.020}


def rel_rank(cs, key):
    r = SHR.subject(cs)
    d = SD.subject(cs, key)
    out = {"REL": (r or {}).get("per_site_distance_median"),
           "REL_receptivity": (r or {}).get("per_site_receptivity_median"),
           "REL_raw": (r or {}).get("per_site_raw_median"),
           "RANK": ((d or {}).get("count_equalised") or {}).get("mean_norm_rank"),
           "TOP1": ((d or {}).get("count_equalised") or {}).get("top1"),
           "n_sites_rel": (r or {}).get("n_sites_scored"),
           "n_sites_dec": (d or {}).get("_n_sites")}
    return out


def far_mask(cs, s):
    D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[s][None], axis=1)
    return L._valid_mask(cs, s, []) & np.isfinite(D) & (D >= FAR)


def _r(a, b, m, floor=10):
    ok = m & np.isfinite(a) & np.isfinite(b)
    if ok.sum() < floor or np.std(a[ok]) < 1e-12 or np.std(b[ok]) < 1e-12:
        return np.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def latency_block(cs, keep_sites):
    """Peak latencies (ms) at distant contacts of the given sites, pooled."""
    lat = np.asarray(cs.latency, float)
    vals = []
    for s in keep_sites:
        m = far_mask(cs, s)
        v = lat[s][m]
        vals.append(v[np.isfinite(v)])
    v = np.concatenate(vals) if vals else np.array([])
    return v


def subject_job(args):
    ds, sub = args
    key = f"{ds[-4:]}/{sub}"
    t0 = time.time()
    res = {"key": key, "dataset": ds}
    p2 = C.CACHES["cache_main"] / ds / f"{sub}.npz"
    cs = C.CCEPSubject.load(str(p2))
    n_c = len(cs.contacts)
    keep_sites = [int(s) for s in np.arange(len(cs.sites))
                  if np.isfinite(cs.reliability[s]) and cs.reliability[s] >= OP.REL_MIN]

    # ---------------- baseline: the cache_main maps as built
    res["base"] = rel_rank(cs, key)

    # ---------------- (a) latencies
    lat = latency_block(cs, keep_sites)
    fs = float(cs.fs)
    first = np.ceil(0.010 * fs) / fs * 1000.0            # first sample at/after 10 ms
    res["lat"] = {"n": int(lat.size),
                  "frac_10_12ms": float(np.mean((lat >= 10) & (lat <= 12))) if lat.size else None,
                  "min_latency_ms": float(lat.min()) if lat.size else None,
                  "median_ms": float(np.median(lat)) if lat.size else None,
                  "hist_2ms": np.histogram(lat, bins=np.arange(10, 102, 2))[0].tolist() if lat.size
                  else None,
                  "fs": fs}
    # near field, for contrast
    nl = []
    for s in keep_sites:
        D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[s][None], axis=1)
        m = L._valid_mask(cs, s, []) & np.isfinite(D) & (D < FAR)
        v = np.asarray(cs.latency, float)[s][m]
        nl.append(v[np.isfinite(v)])
    nl = np.concatenate(nl) if nl else np.array([])
    res["lat_near"] = {"n": int(nl.size),
                       "frac_10_12ms": float(np.mean((nl >= 10) & (nl <= 12))) if nl.size else None}
    res["_lat_values_far"] = lat.tolist()

    # ---------------- (b) later N1 window starts: caches built with CCEP_N1_WIN
    for tag, cname in (("w15", "cache_n1_15ms"), ("w20", "cache_n1_20ms")):
        pw = C.CACHES[cname] / ds / f"{sub}.npz"
        if pw.exists():
            csw = C.CCEPSubject.load(str(pw))
            res[tag] = rel_rank(csw, key)
            ks = [int(s) for s in np.arange(len(csw.sites))
                  if np.isfinite(csw.reliability[s]) and csw.reliability[s] >= OP.REL_MIN]
            lw = latency_block(csw, ks)
            st = WINDOWS[tag]
            res[f"lat_{tag}"] = {"n": int(lw.size),
                                 "frac_within_2ms_of_start": float(np.mean(lw <= st * 1000 + 2))
                                 if lw.size else None}
        else:
            res[tag] = None

    # ---------------- extraction-based variants
    ex = C.Extract(ds, sub)
    E0 = ex.trials(0)
    first_idx = int(np.flatnonzero(np.isfinite(E0).any(axis=(0, 1)))[0])
    first_ms = float(ex.t[first_idx] * 1000.0)
    res["lat"]["first_window_sample_ms"] = first_ms
    res["lat"]["n_at_first_sample"] = int(np.isclose(lat, first_ms).sum())
    res["lat"]["frac_first_sample"] = float(np.mean(np.isclose(lat, first_ms))) if lat.size else None
    assert ex.sites == list(cs.sites), f"{key}: extraction/cache site order differs"
    ver = {"responses": True, "h1": True, "h2": True, "reliability": True, "signed": True}
    S_full, S_h1, S_h2, rel_signed = [], [], [], []
    for s in range(len(ex.sites)):
        E = ex.trials(s)
        n = E.shape[0]
        k = C.keep_mask(n_c, ex.stim_idx[s])
        f, _ = C.peak_signed(E)
        a1, _ = C.peak_signed(E[: n // 2])
        a2, _ = C.peak_signed(E[n // 2:])
        for arr in (f, a1, a2):
            arr[~k] = np.nan
        ver["responses"] &= np.array_equal(np.abs(f), cs.responses[s], equal_nan=True)
        ver["signed"] &= np.array_equal(f, cs.responses_signed[s], equal_nan=True)
        ver["h1"] &= np.array_equal(np.abs(a1), cs.responses_h1[s], equal_nan=True)
        ver["h2"] &= np.array_equal(np.abs(a2), cs.responses_h2[s], equal_nan=True)
        rr = C.sb_pair(np.abs(a1[k]), np.abs(a2[k]))
        ver["reliability"] &= bool((rr == cs.reliability[s]) or
                                   (np.isnan(rr) and np.isnan(cs.reliability[s])))
        S_full.append(f); S_h1.append(a1); S_h2.append(a2)
        rel_signed.append(C.sb_pair(a1[k], a2[k]))
    res["extract_bit_exact_vs_cache"] = ver
    S_full, S_h1, S_h2 = np.array(S_full), np.array(S_h1), np.array(S_h2)
    rel_signed = np.array(rel_signed, float)

    # (c) sign-kept amplitude; signed_relsigned: reliability (site filter) recomputed on sign-kept halves,
    #     signed_relabs: the cache's |.|-based site filter kept
    res["signed_relsigned"] = rel_rank(C.view(cs, responses=S_full, responses_h1=S_h1,
                                              responses_h2=S_h2, reliability=rel_signed), key)
    res["signed_relabs"] = rel_rank(C.view(cs, responses=S_full, responses_h1=S_h1,
                                           responses_h2=S_h2), key)

    # ---------------- twins
    tw = C.twin_pairs(ex.sites)
    res["n_twin_pairs"] = len(tw)
    res["n_sites"] = len(ex.sites)
    res["twin_patient"] = bool(ds == "ds004080" and len(ex.sites)
                               and 2 * len(tw) / len(ex.sites) >= 0.5)
    # ---- polarity delivered, read from the stimulus artifact itself (0 < t <= 2 ms, all contacts):
    # within one polarity the per-trial artifact vectors correlate ~ +1, across a polarity flip
    # ~ -0.85 (calibrated on the reversed-label twins). A label whose trials contain BOTH signs had
    # its polarity switched inside the label, which the events files do not record.
    am = (ex.t_art > 0) & (ex.t_art <= 0.002)
    sw = []
    for s in range(len(ex.sites)):
        A = ex.art(s)
        V = np.nan_to_num(A[:, :, am].reshape(A.shape[0], -1))
        if V.shape[0] < 2 or not np.all(np.std(V, axis=1) > 0):
            sw.append(None)
            continue
        Rm = np.corrcoef(V)
        off_d = Rm[~np.eye(len(Rm), dtype=bool)]
        rec = {"min_r": float(off_d.min()), "n_neg_pairs": int((off_d < 0).sum()),
               "n_trials": int(V.shape[0]), "site": ex.sites[s]}
        if off_d.min() < -0.5:
            # polarity groups by the sign of each trial's projection on the first principal
            # artifact direction; sign-kept distant maps per group, own peak, as above
            u = np.linalg.svd(V - 0.0, full_matrices=False)[2][0]
            g = (V @ u) > 0
            if g.sum() >= 2 and (~g).sum() >= 2:
                E = ex.trials(s)
                m = far_mask(cs, s)
                k = C.keep_mask(n_c, ex.stim_idx[s])
                fa, _ = C.peak_signed(E[g]); fb, _ = C.peak_signed(E[~g])
                fa[~k] = np.nan; fb[~k] = np.nan
                rec["n_per_polarity"] = [int(g.sum()), int((~g).sum())]
                rec["r_cross_polarity_signed"] = _r(fa, fb, m)
                rec["r_cross_polarity_abs"] = _r(np.abs(fa), np.abs(fb), m)
                rec["groups_temporally_ordered"] = bool(
                    np.all(np.diff(g[np.argsort(ex.onsets(s))].astype(int)) <= 0) or
                    np.all(np.diff(g[np.argsort(ex.onsets(s))].astype(int)) >= 0))
        sw.append(rec)
    okk = [x for x in sw if x is not None]
    res["artefact_polarity_within_label"] = {
        "n_sites_checked": len(okk),
        "n_sites_with_mixed_polarity": int(sum(1 for x in okk if x["min_r"] < -0.5)),
        "n_sites_with_any_negative_trial_pair": int(sum(1 for x in okk if x["min_r"] < 0)),
        "median_min_trial_pair_r": C.nanmed([x["min_r"] for x in okk]),
        "mixed_sites": [x for x in okk if x["min_r"] < -0.5]}
    res["n_trials_median"] = float(np.median(np.diff(ex.off)))
    if tw:
        pol = []
        for i, j in tw:
            Ei, Ej = ex.trials(i), ex.trials(j)
            ni, nj = Ei.shape[0], Ej.shape[0]
            m = far_mask(cs, i) & far_mask(cs, j)
            fi, fj = S_full[i], S_full[j]
            hi1, hi2, hj1, hj2 = S_h1[i], S_h2[i], S_h1[j], S_h2[j]
            row = {"pair": [ex.sites[i], ex.sites[j]], "n_trials": [ni, nj], "n_far": int(m.sum()),
                   # cross-polarity, full 2 x ~5-trial averages
                   "r_cross_full_signed": _r(fi, fj, m),
                   "r_cross_full_abs": _r(np.abs(fi), np.abs(fj), m),
                   # within one polarity: the cache's temporal halves of ONE site (2 vs 3 trials)
                   "r_within_signed": np.nanmean([_r(hi1, hi2, m), _r(hj1, hj2, m)]),
                   "r_within_abs": np.nanmean([_r(np.abs(hi1), np.abs(hi2), m),
                                               _r(np.abs(hj1), np.abs(hj2), m)]),
                   # cross-polarity at MATCHED trial counts (first half of one vs second of other)
                   "r_cross_matched_signed": np.nanmean([_r(hi1, hj2, m), _r(hj1, hi2, m)]),
                   "r_cross_matched_abs": np.nanmean([_r(np.abs(hi1), np.abs(hj2), m),
                                                      _r(np.abs(hj1), np.abs(hi2), m)]),
                   # artifact sign check: mean artifact (-2..10 ms) correlation between the twins
                   }
            Ai, Aj = ex.art(i).mean(axis=0), ex.art(j).mean(axis=0)
            okA = np.isfinite(Ai) & np.isfinite(Aj)
            row["r_artefact_twins"] = (float(np.corrcoef(Ai[okA], Aj[okA])[0, 1])
                                       if okA.sum() > 10 else None)
            pol.append(row)
        res["twin_polarity"] = pol

        # ---- merge each twin pair into one site, trials in onset order
        merged_of = {}
        for i, j in tw:
            merged_of[i] = (i, j)
            merged_of[j] = None
        sites_m, resp_m, h1_m, h2_m, rel_m, si_m, sx_m, nt_m = [], [], [], [], [], [], [], []
        for s in range(len(ex.sites)):
            if s in merged_of and merged_of[s] is None:
                continue
            k = C.keep_mask(n_c, ex.stim_idx[s])
            if s in merged_of:
                i, j = merged_of[s]
                E = np.concatenate([ex.trials(i), ex.trials(j)], axis=0)
                on = np.concatenate([ex.onsets(i), ex.onsets(j)])
                E = E[np.argsort(on, kind="stable")]
                k &= C.keep_mask(n_c, ex.stim_idx[j])
                lab = f"{ex.sites[i]}+{ex.sites[j]}"
            else:
                E = ex.trials(s)
                lab = ex.sites[s]
            n = E.shape[0]
            f, _ = C.peak_signed(E)
            a1, _ = C.peak_signed(E[: n // 2])
            a2, _ = C.peak_signed(E[n // 2:])
            f, a1, a2 = np.abs(f), np.abs(a1), np.abs(a2)
            for arr in (f, a1, a2):
                arr[~k] = np.nan
            sites_m.append(lab); resp_m.append(f); h1_m.append(a1); h2_m.append(a2)
            rel_m.append(C.sb_pair(a1[k], a2[k]))
            si_m.append(cs.stim_idx[s]); sx_m.append(cs.stim_xyz[s]); nt_m.append(n)
        res["twin_merged"] = rel_rank(C.view(
            cs, sites=sites_m, responses=np.array(resp_m), responses_h1=np.array(h1_m),
            responses_h2=np.array(h2_m), reliability=np.array(rel_m, float),
            stim_idx=np.array(si_m, int), stim_xyz=np.array(sx_m, float),
            n_trials=np.array(nt_m, int)), key)
    res["events_columns"] = ex.meta["events_columns"]
    res["polarity_fields_in_events"] = sorted(
        c for c in ex.meta["events_columns"] if "polar" in c.lower())
    res["_wall_s"] = round(time.time() - t0, 1)
    return res


def summarise(rows, sel=None):
    """Cohort medians of REL / RANK per variant over the 88-patient set (DUP removed)."""
    out = {}
    keys = [k for k in rows if k not in C.DUP and (sel is None or sel(rows[k]))]
    for var in ("base", "w15", "w20", "signed_relsigned", "signed_relabs", "twin_merged"):
        vals = [rows[k][var] for k in keys if rows[k].get(var)]
        rel = [v["REL"] for v in vals if v["REL"] is not None and np.isfinite(v["REL"])]
        rk = [v["RANK"] for v in vals if v["RANK"] is not None and np.isfinite(v["RANK"])]
        out[var] = {"n_rel": len(rel), "REL_median": C.nanmed(rel),
                    "n_rank": len(rk), "RANK_median": C.nanmed(rk),
                    "REL_receptivity_median": C.nanmed([v["REL_receptivity"] for v in vals]),
                    "REL_raw_median": C.nanmed([v["REL_raw"] for v in vals]),
                    "TOP1_median": C.nanmed([v["TOP1"] for v in vals])}
        if var != "base":
            pr = {k: rows[k][var]["REL"] for k in keys if rows[k].get(var)}
            pb = {k: rows[k]["base"]["REL"] for k in keys if rows[k].get("base")}
            out[var]["REL_paired_vs_base"] = C.paired_summary(pr, pb)
            qr = {k: rows[k][var]["RANK"] for k in keys if rows[k].get(var)}
            qb = {k: rows[k]["base"]["RANK"] for k in keys if rows[k].get("base")}
            out[var]["RANK_paired_vs_base"] = C.paired_summary(qr, qb)
    return out


def main():
    t0 = time.time()
    jobs = [(ds, p.stem) for ds, p in C.cache_files(C.CACHES["cache_main"])]
    if len(sys.argv) > 1:
        jobs = jobs[: int(sys.argv[1])]
    with Pool(int(os.environ.get("CCEP_PROCS", "14"))) as pool:
        out = pool.map(subject_job, jobs, chunksize=1)
    rows = {r["key"]: r for r in out}
    cohort = [k for k in rows if k not in C.DUP and rows[k]["base"]["REL"] is not None]

    # (a) latency, cohort and per dataset
    def lat_summary(keys):
        v = np.concatenate([np.asarray(rows[k]["_lat_values_far"], float) for k in keys]) \
            if keys else np.array([])
        per = [rows[k]["lat"]["frac_10_12ms"] for k in keys if rows[k]["lat"]["n"]]
        def pp(lo, hi):
            return [float(np.mean((np.asarray(rows[k]["_lat_values_far"]) >= lo) &
                                  (np.asarray(rows[k]["_lat_values_far"]) <= hi)))
                    for k in keys if rows[k]["lat"]["n"]]
        return {"n_patients": len(keys), "n_contact_site_pairs": int(v.size),
                "pooled_frac_10_12ms": float(np.mean((v >= 10) & (v <= 12))) if v.size else None,
                "pooled_frac_10_15ms_early_edge": float(np.mean((v >= 10) & (v <= 15))) if v.size else None,
                "pooled_frac_90_100ms_late_edge": float(np.mean((v >= 90) & (v <= 100))) if v.size else None,
                "patient_median_frac_10_15ms": C.nanmed(pp(10, 15)),
                "patient_median_frac_90_100ms": C.nanmed(pp(90, 100)),
                "uniform_expectation_10_15ms": 5.0 / 90.0,
                "uniform_expectation_90_100ms": 10.0 / 90.0,
                "pooled_deciles_ms": [float(x) for x in np.percentile(v, np.arange(10, 100, 10))]
                if v.size else None,
                "pooled_hist_5ms_bins_10_to_100": np.histogram(v, bins=np.arange(10, 105, 5))[0]
                .tolist() if v.size else None,
                "pooled_frac_at_last_window_sample": (
                    float(np.mean(v >= 99.5)) if v.size else None),
                "pooled_frac_at_first_window_sample": (
                    float(sum(rows[k]["lat"]["n_at_first_sample"] for k in keys) / v.size)
                    if v.size else None),
                "patient_median_frac_at_first_window_sample": C.nanmed(
                    [rows[k]["lat"]["frac_first_sample"] for k in keys]),
                "first_window_sample_ms_by_patient_unique": sorted(
                    {round(rows[k]["lat"]["first_window_sample_ms"], 3) for k in keys}),
                "patient_median_frac_10_12ms": C.nanmed(per),
                "patient_q25_q75_frac_10_12ms": [float(np.percentile(per, 25)),
                                                 float(np.percentile(per, 75))] if per else None,
                "uniform_expectation_10_12ms": 2.0 / 90.0,
                "pooled_median_latency_ms": float(np.median(v)) if v.size else None,
                "pooled_hist_2ms_bins_10_to_100": np.histogram(v, bins=np.arange(10, 102, 2))[0]
                .tolist() if v.size else None,
                "near_field_lt40mm_patient_median_frac_10_12ms":
                    C.nanmed([rows[k]["lat_near"]["frac_10_12ms"] for k in keys])}
    lat = {"cohort": lat_summary(cohort)}
    for ds in C.DATASETS:
        ks = [k for k in cohort if k.startswith(ds[-4:])]
        if ks:
            lat[ds] = lat_summary(ks)
    for tag in ("w15", "w20"):
        lat[f"{tag}_patient_median_frac_within_2ms_of_window_start"] = C.nanmed(
            [rows[k][f"lat_{tag}"]["frac_within_2ms_of_start"] for k in cohort
             if rows[k].get(f"lat_{tag}")])

    twin_keys = sorted(k for k in cohort if rows[k]["twin_patient"])
    summary = {
        "a_latency_distant_contacts": lat,
        "b_c_e_rel_rank": {
            "all_88": summarise(rows, None),
            "non_utrecht": summarise(rows, lambda r: r["key"].startswith(C.NON_UTRECHT)),
            "utrecht_ds004080": summarise(rows, lambda r: r["key"].startswith("4080")),
            "twin_patients": summarise(rows, lambda r: r["twin_patient"]),
            "non_twin_ds004080": summarise(rows, lambda r: r["key"].startswith("4080")
                                           and not r["twin_patient"]),
            "twin_all_runs_list": summarise(rows, lambda r: r["key"] in C.ALL_RUN_TWINS),
            "non_twin_ds004080_all_runs_list": summarise(
                rows, lambda r: r["key"].startswith("4080") and r["key"] not in C.ALL_RUN_TWINS),
        },
    }
    # (d) polarity on twins
    per_pat = {}
    for k in twin_keys:
        pol = rows[k].get("twin_polarity") or []
        if not pol:
            continue
        def med(f):
            return C.nanmed([p[f] for p in pol])
        per_pat[k] = {f: med(f) for f in ("r_cross_full_signed", "r_cross_full_abs",
                                          "r_within_signed", "r_within_abs",
                                          "r_cross_matched_signed", "r_cross_matched_abs",
                                          "r_artefact_twins")}
        per_pat[k]["n_pairs"] = len(pol)
        per_pat[k]["frac_pairs_cross_signed_negative"] = float(np.mean(
            [p["r_cross_full_signed"] < 0 for p in pol if np.isfinite(p["r_cross_full_signed"])]))
    d = {"n_twin_patients": len(per_pat), "twin_patients": sorted(per_pat),
         "cohort_median": {f: C.nanmed([v[f] for v in per_pat.values()])
                           for f in ("r_cross_full_signed", "r_cross_full_abs", "r_within_signed",
                                     "r_within_abs", "r_cross_matched_signed",
                                     "r_cross_matched_abs", "r_artefact_twins",
                                     "frac_pairs_cross_signed_negative")},
         "within_minus_cross_matched_signed": {
             "per_patient_median": C.nanmed([v["r_within_signed"] - v["r_cross_matched_signed"]
                                             for v in per_pat.values()]),
             "sign_test": C.sign_test([v["r_within_signed"] - v["r_cross_matched_signed"]
                                       for v in per_pat.values()])},
         "per_patient": per_pat}
    d["twin_rule"] = ("ds004080 patient whose analyzed run has >= 50% of its sites in a "
                      "reversed-label pair (X-Y and Y-X)")
    d["all_runs_list_comparison"] = {
        "analysed_run_twin_patients": twin_keys,
        "all_runs_list": sorted(C.ALL_RUN_TWINS),
        "in_all_runs_list_not_twin_in_analysed_run": sorted(C.ALL_RUN_TWINS - set(twin_keys)),
        "twin_in_analysed_run_not_in_all_runs_list": sorted(set(twin_keys) - C.ALL_RUN_TWINS),
        "n_twin_pairs_in_analysed_run": {k: rows[k]["n_twin_pairs"] for k in sorted(C.ALL_RUN_TWINS)
                                         if k in rows},
        "n_sites_in_analysed_run": {k: rows[k]["n_sites"] for k in sorted(C.ALL_RUN_TWINS) if k in rows}}
    summary["d_polarity_twins"] = d
    apl = {k: rows[k]["artefact_polarity_within_label"] for k in rows}
    summary["d_polarity_within_label_from_artefact"] = {
        "_method": "per site, correlation between trials of the stimulus-artifact vector "
                   "(baseline-corrected samples 0 < t <= 2 ms at every contact, before blanking); "
                   "calibrated on the reversed-label twins (within polarity r ~ +0.9, across a "
                   "flip r ~ -0.85), a label with any trial pair at r < -0.5 is counted as "
                   "stimulated in both polarities under one label",
        "n_patients": len(apl),
        "n_patients_with_any_mixed_label": int(sum(1 for v in apl.values()
                                                   if v["n_sites_with_mixed_polarity"] > 0)),
        "total_sites_checked": int(sum(v["n_sites_checked"] for v in apl.values())),
        "total_sites_mixed": int(sum(v["n_sites_with_mixed_polarity"] for v in apl.values())),
        "mixed_label_sites_cross_polarity_signed_r_median": C.nanmed(
            [x.get("r_cross_polarity_signed") for v in apl.values() for x in v["mixed_sites"]]),
        "mixed_label_sites_cross_polarity_abs_r_median": C.nanmed(
            [x.get("r_cross_polarity_abs") for v in apl.values() for x in v["mixed_sites"]]),
        "per_patient": apl}
    ver = {k: rows[k]["extract_bit_exact_vs_cache"] for k in rows}
    summary["extract_verification"] = {
        "all_bit_exact": all(all(v.values()) for v in ver.values()),
        "failures": {k: v for k, v in ver.items() if not all(v.values())}}
    summary["polarity_fields_recorded"] = sorted({c for r in rows.values()
                                                  for c in r["polarity_fields_in_events"]})
    doc = C.provenance(__file__, "Stimulus-artifact controls: peak-latency pile-up at the "
                       "window edges, later N1 window starts, sign-kept amplitude, opposite-polarity "
                       "twin sites, twin merging, and the non-Utrecht subset, each as residualized "
                       "split-half reliability (REL) and count-equalized decoder rank (RANK).",
                       [C.CACHES[c] for c in ("cache_main", "cache_n1_15ms", "cache_n1_20ms")]
                       + [C.EXTRACT], len(cohort),
                       extra={"ce_draws": MK.CE_DRAWS, "wall_s": round(time.time() - t0, 1)})
    doc.update(summary)
    C.jdump(OUT, doc)
    C.jdump(OUT_PS, {"_what": "per-patient values behind ARTIFACT_CONTROLS.json",
                     "rows": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_lat")}
                              for k, v in rows.items()}})
    print(f"-> {OUT}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
