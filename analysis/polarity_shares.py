#!/usr/bin/env python
"""Separate-site vs merged-twin results and polarity shares in the 27 ds004080 twin patients.

Twin patients: ds004080 patients whose analyzed run has >= 50% of its sites in an opposite-polarity
twin pair (X-Y and Y-X).
(1) Separate-site vs merged-twin reliability (REL: per-site split-half reliability residualized on
    distance and receptivity, median) and decoder rank (RANK: count-equalized decoder, 50 draws,
    plan and excluded conventions), within the twin patients; merged = each X-Y / Y-X pair as one
    site with trials in onset order (as in artifact_controls.py), everything else unchanged.
(2) Spearman-Brown prediction of the merged reliability from the separate-site value: merging two
    5-trial sites doubles the trials, so R_pred = 2 R / (1 + R) (patient level, applied to REL).
(3) Polarity decomposition of the reproducible sign-kept distant map. For each twin pair, A = the
    polarity-1 site (X-Y), B = polarity-2 (Y-X). Per contact, the value is read at ONE common sample:
    the |peak| (10-100 ms) of the merged 10-trial average, so A and B are compared at the same
    latency. Halves are the pipeline's temporal halves of each site (first n//2 trials vs the rest).
    Reproducible variance of the invariant part S = (A+B)/2 is cov(S_h1, S_h2); of the
    polarity-dependent part Dp = (A-B)/2 it is cov(Dp_h1, Dp_h2), over distant (>= 40 mm) contacts.
    Share invariant = sum cov_S / (sum cov_S + sum cov_Dp) over a patient's pairs; cohort median with
    a bootstrap 95% CI over patients (5000 resamples).

Inputs: data/cache_main, data/trial_extract. Outputs: reports/results/POLARITY_SHARES.json and
POLARITY_SHARES_per_subject.json.

    python3 analysis/polarity_shares.py
"""
from __future__ import annotations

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

L = K.L
OUT = C.RESULTS_DIR / "POLARITY_SHARES.json"


def far_mask(cs, s):
    D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[s][None], axis=1)
    return L._valid_mask(cs, s, []) & np.isfinite(D) & (D >= 40.0)


def merged_view(cs, ex, tw):
    n_c = len(cs.contacts)
    merged_of = {}
    for i, j in tw:
        merged_of[i] = (i, j)
        merged_of[j] = None
    S_, R_, H1_, H2_, REL_, SI_, SX_ = [], [], [], [], [], [], []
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
            E, lab = ex.trials(s), ex.sites[s]
        n = E.shape[0]
        f, a1, a2 = (np.abs(C.peak_signed(x)[0]) for x in (E, E[: n // 2], E[n // 2:]))
        for a in (f, a1, a2):
            a[~k] = np.nan
        S_.append(lab); R_.append(f); H1_.append(a1); H2_.append(a2)
        REL_.append(C.sb_pair(a1[k], a2[k])); SI_.append(cs.stim_idx[s]); SX_.append(cs.stim_xyz[s])
    return C.view(cs, sites=S_, responses=np.array(R_), responses_h1=np.array(H1_),
                  responses_h2=np.array(H2_), reliability=np.array(REL_, float),
                  stim_idx=np.array(SI_, int), stim_xyz=np.array(SX_, float))


def both(cs, key):
    o, S = run_dr(cs, key)
    ce = (o or {}).get("count_equalised")
    return {"ranked_last": ce.get("mean_norm_rank") if ce else None,
            "excluded": (excluded_score(S) or {}).get("mean_norm_rank") if S is not None else None}


def job(args):
    ds, sub = args
    key = f"{ds[-4:]}/{sub}"
    cs = K.load(ds, sub)
    ex = C.Extract(ds, sub)
    tw = C.twin_pairs(ex.sites)
    if not (ds == "ds004080" and len(ex.sites) and 2 * len(tw) / len(ex.sites) >= 0.5):
        return key, None
    out = {"n_pairs": len(tw)}
    out["REL_separate"] = (SHR.subject(cs) or {}).get("per_site_distance_median")
    mv = merged_view(cs, ex, tw)
    out["REL_merged"] = (SHR.subject(mv) or {}).get("per_site_distance_median")
    out["RANK_separate"] = both(cs, key)
    out["RANK_merged"] = both(mv, key)
    r = out["REL_separate"]
    out["REL_merged_SB_predicted"] = (2 * r / (1 + r)) if r is not None and r > -1 else None
    covS, covD, varA, varB, rows = 0.0, 0.0, 0.0, 0.0, []
    for i, j in tw:
        Ei, Ej = ex.trials(i), ex.trials(j)
        M = np.nanmean(np.concatenate([Ei, Ej], axis=0), axis=0)          # [n_c, n_w]
        ok = np.isfinite(M).any(axis=1)
        idx = np.zeros(M.shape[0], int)
        idx[ok] = np.nanargmax(np.abs(M[ok]), axis=1)
        cols = np.arange(M.shape[0])

        def at(E):
            return np.nanmean(E, axis=0)[cols, idx]
        ni, nj = Ei.shape[0], Ej.shape[0]
        A1, A2 = at(Ei[: ni // 2]), at(Ei[ni // 2:])
        B1, B2 = at(Ej[: nj // 2]), at(Ej[nj // 2:])
        m = far_mask(cs, i) & far_mask(cs, j) & ok
        for v in (A1, A2, B1, B2):
            m &= np.isfinite(v)
        if m.sum() < 10:
            continue
        S1, S2 = (A1 + B1)[m] / 2, (A2 + B2)[m] / 2
        D1, D2 = (A1 - B1)[m] / 2, (A2 - B2)[m] / 2
        cs_ = float(np.cov(S1, S2)[0, 1])
        cd_ = float(np.cov(D1, D2)[0, 1])
        covS += cs_
        covD += cd_
        rows.append({"pair": [ex.sites[i], ex.sites[j]], "n_far": int(m.sum()), "cov_invariant": cs_,
                     "cov_polarity_dependent": cd_,
                     "r_invariant_halves": float(np.corrcoef(S1, S2)[0, 1]),
                     "r_dependent_halves": float(np.corrcoef(D1, D2)[0, 1])})
    out["pairs_scored"] = len(rows)
    out["sum_cov_invariant"] = covS
    out["sum_cov_polarity_dependent"] = covD
    out["share_invariant"] = covS / (covS + covD) if (covS + covD) != 0 else None
    out["median_r_invariant_halves"] = C.nanmed([x["r_invariant_halves"] for x in rows])
    out["median_r_dependent_halves"] = C.nanmed([x["r_dependent_halves"] for x in rows])
    out["_pairs"] = rows
    return key, out


def main():
    t0 = time.time()
    jobs = [(ds, s) for ds, s in K.cohort_jobs() if ds == "ds004080"]
    rows = {k: v for k, v in K.run_pool(job, jobs) if v}
    keys = sorted(rows)
    sh = [rows[k]["share_invariant"] for k in keys if rows[k]["share_invariant"] is not None]
    rng = np.random.default_rng(20261106)
    boot = [float(np.median(rng.choice(sh, len(sh)))) for _ in range(5000)] if sh else []
    res = {"n_twin_patients": len(keys),
           "REL_separate_median": C.nanmed([rows[k]["REL_separate"] for k in keys]),
           "REL_merged_median": C.nanmed([rows[k]["REL_merged"] for k in keys]),
           "REL_merged_SB_predicted_median": C.nanmed([rows[k]["REL_merged_SB_predicted"] for k in keys]),
           "REL_merged_minus_predicted": C.paired_summary({k: rows[k]["REL_merged"] for k in keys},
                                                          {k: rows[k]["REL_merged_SB_predicted"] for k in keys}),
           "RANK_separate_median_ranked_last": C.nanmed([rows[k]["RANK_separate"]["ranked_last"] for k in keys]),
           "RANK_merged_median_ranked_last": C.nanmed([rows[k]["RANK_merged"]["ranked_last"] for k in keys]),
           "RANK_separate_median_excluded": C.nanmed([rows[k]["RANK_separate"]["excluded"] for k in keys]),
           "RANK_merged_median_excluded": C.nanmed([rows[k]["RANK_merged"]["excluded"] for k in keys]),
           "share_invariant_median": C.nanmed(sh),
           "share_invariant_ci95_bootstrap_median": [float(np.percentile(boot, 2.5)),
                                                     float(np.percentile(boot, 97.5))] if boot else None,
           "share_invariant_pooled": float(sum(rows[k]["sum_cov_invariant"] for k in keys) /
                                           sum(rows[k]["sum_cov_invariant"] + rows[k]["sum_cov_polarity_dependent"] for k in keys)),
           "median_r_invariant_halves": C.nanmed([rows[k]["median_r_invariant_halves"] for k in keys]),
           "median_r_dependent_halves": C.nanmed([rows[k]["median_r_dependent_halves"] for k in keys])}
    doc = C.provenance(__file__, "In the 27 twin patients, separate-site vs merged-twin reliability "
                       "and decoding, the Spearman-Brown-predicted merged reliability, and the share of "
                       "the reproducible sign-kept distant map that is polarity-invariant (A+B)/2 vs "
                       "polarity-dependent (A-B)/2.", [C.CACHES["cache_main"], C.EXTRACT], len(keys),
                       extra={"wall_s": round(time.time() - t0, 1)})
    doc["results"] = res
    C.jdump(OUT, doc)
    C.jdump(C.RESULTS_DIR / "POLARITY_SHARES_per_subject.json", {"_what": "per-patient values", "rows": rows})
    print(f"-> {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
