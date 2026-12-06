#!/usr/bin/env python
"""Count-matched control for decoding on detected distant contacts only.

For every probe site, n_det = its number of detected distant contacts (|N1| / SD of the
trial-averaged baseline >= 3, >= 40 mm; the rule of restricted_contacts.py). The probe is decoded on a
random subset of n_det of its distant contacts (drawn from all of its distant contacts with a finite
z), 50 independent draws; templates unchanged (probe-side restriction). Decoder: count-equalized,
50 subsampling draws (site_decoding's count-equalized similarity: same keep set, masks, floor_n, RNG
stream), scored under the plan and the excluded convention. The detected-only and all-contacts
results are recomputed through the same code; the detected-only result is compared with
reports/results/restricted_contacts_per_subject.json (restricted_contacts.py).

Inputs: data/cache_main, data/trial_extract_bsd. Outputs: reports/results/COUNT_MATCHED.json and
COUNT_MATCHED_per_subject.json.

    python3 analysis/count_matched.py
"""
from __future__ import annotations

import json
import os
import sys
import time
import zlib
from pathlib import Path

os.environ.setdefault("CCEP_CE_DRAWS", "50")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import shared_utils as C  # noqa: E402
import scoring_harness as K  # noqa: E402
import site_decoding as SD  # noqa: E402
import count_equalization as MK  # noqa: E402
from residualized_decoder import excluded_score  # noqa: E402
from controls_unscored_excluded import pub_rank  # noqa: E402

L, OP = K.L, K.OP
BSD = C.DATA / "trial_extract_bsd"
N_DRAWS = 50
OUT = C.RESULTS_DIR / "COUNT_MATCHED.json"


def ce_matrix(cs, key, H2):
    """site_decoding.subject's count_equalised similarity matrix (templates cs.responses_h1,
    probes H2), identical RNG stream and order."""
    sites = np.arange(len(cs.sites))
    rel = sites[(np.isfinite(cs.reliability)) & (cs.reliability >= OP.REL_MIN)]
    H1 = np.asarray(cs.responses_h1, float)
    keep, masks = [], []
    for s in rel:
        D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[s][None], axis=1)
        m = L._valid_mask(cs, s, []) & np.isfinite(D) & (D >= SD.CUT)
        if m.sum() < SD.MIN_C:
            continue
        keep.append(int(s)); masks.append(m)
    if len(keep) < 6:
        return None, keep
    n = len(keep)
    T = np.array([np.where(L._valid_mask(cs, s, []), H1[s], np.nan) for s in keep])
    P = np.array([np.where(L._valid_mask(cs, s, []), H2[s], np.nan) for s in keep])
    rng = np.random.default_rng(zlib.crc32((key + SD.SEED_SALT).encode()))
    S = np.full((n, n), np.nan)
    for i in range(n):
        fl = MK.count_equalised_floor(i, masks, P, T, SD.MIN_C)
        for j in range(n):
            idx = np.flatnonzero(masks[i] & masks[j] & np.isfinite(P[i]) & np.isfinite(T[j]))
            if len(idx) >= fl:
                S[i, j] = MK.averaged_pair_r(P[i], T[j], idx, fl, rng, lambda a, b: SD._r(a, b)[0])
    return S, keep


def both(S):
    return {"ranked_last": (pub_rank(S) or {}).get("mean_norm_rank"),
            "excluded": (excluded_score(S) or {}).get("mean_norm_rank"),
            "top1xchance_excluded": (excluded_score(S) or {}).get("top1_over_chance_adjusted")}


def job(args):
    ds, sub = args
    key = f"{ds[-4:]}/{sub}"
    cs = K.load(ds, sub)
    d = BSD / ds / sub
    assert json.loads((d / "meta.json").read_text())["sites"] == list(cs.sites)
    sd = np.load(d / "avg_baseline_sd.npy")
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.asarray(cs.responses, float) / sd
    FM = np.array([L._valid_mask(cs, s, []) & np.isfinite(np.linalg.norm(cs.contact_xyz - cs.stim_xyz[s][None], axis=1))
                   & (np.linalg.norm(cs.contact_xyz - cs.stim_xyz[s][None], axis=1) >= 40.0)
                   for s in range(len(cs.sites))])
    pool = FM & np.isfinite(z)
    det = pool & (z >= 3.0)
    und = pool & (z < 3.0)
    H2 = np.asarray(cs.responses_h2, float)
    S_all, keep = ce_matrix(cs, key, H2)
    if S_all is None:
        return key, None
    out = {"all": both(S_all), "detected_only": both(ce_matrix(cs, key, np.where(~und, H2, np.nan))[0]),
           "n_det_median_per_probe": float(np.median(det[keep].sum(axis=1))),
           "n_pool_median_per_probe": float(np.median(pool[keep].sum(axis=1)))}
    draws = []
    for dd in range(N_DRAWS):
        rs = np.random.default_rng(zlib.crc32(f"{key}::f1::{dd}".encode()))
        allow = ~pool.copy()                     # near-field / non-finite contacts untouched
        for s in range(len(cs.sites)):
            cand = np.flatnonzero(pool[s])
            k = int(det[s].sum())
            if k and len(cand):
                allow[s, rs.choice(cand, size=min(k, len(cand)), replace=False)] = True
        draws.append(both(ce_matrix(cs, key, np.where(allow, H2, np.nan))[0]))
    out["random_count_matched"] = {
        "ranked_last_mean_over_draws": C.nanmean([x["ranked_last"] for x in draws]),
        "excluded_mean_over_draws": C.nanmean([x["excluded"] for x in draws]),
        "top1xchance_excluded_mean_over_draws": C.nanmean([x["top1xchance_excluded"] for x in draws]),
        "excluded_per_draw": [x["excluded"] for x in draws],
        "ranked_last_per_draw": [x["ranked_last"] for x in draws]}
    return key, out


def main():
    t0 = time.time()
    jobs = K.cohort_jobs()
    jobs.sort(key=lambda j: -(C.CACHES["cache_main"] / j[0] / f"{j[1]}.npz").stat().st_size)
    rows = {k: v for k, v in K.run_pool(job, jobs) if v and k not in C.DUP}
    p14 = json.loads((C.RESULTS_DIR / "restricted_contacts_per_subject.json").read_text())["rows"]
    chk_det = all(abs((rows[k]["detected_only"]["excluded"] or 0) -
                      (((p14[k].get("detected_only_dec") or {}).get("excluded") or {}).get("mean_norm_rank") or 0)) < 1e-12
                  for k in rows if k in p14)
    res = {}
    for conv, fld in (("ranked_last", "ranked_last"), ("excluded", "excluded")):
        allv = {k: r["all"][fld] for k, r in rows.items()}
        detv = {k: r["detected_only"][fld] for k, r in rows.items()}
        rndv = {k: r["random_count_matched"][f"{fld}_mean_over_draws"] for k, r in rows.items()}
        per_draw = [C.nanmed([r["random_count_matched"][f"{fld}_per_draw"][d] for r in rows.values()])
                    for d in range(N_DRAWS)]
        res[conv] = {"n": len(rows), "median_all_contacts": C.nanmed(allv.values()),
                     "median_detected_only": C.nanmed(detv.values()),
                     "median_random_count_matched": C.nanmed(rndv.values()),
                     "random_cohort_median_across_draws": {"median": float(np.median(per_draw)),
                                                           "p05": float(np.percentile(per_draw, 5)),
                                                           "p95": float(np.percentile(per_draw, 95))},
                     "detected_minus_random_paired": C.paired_summary(detv, rndv),
                     "detected_minus_random_sign_test": C.sign_test(
                         [detv[k] - rndv[k] for k in rows if detv[k] is not None and rndv[k] is not None]),
                     "random_minus_all_paired": C.paired_summary(rndv, allv)}
    res["median_detected_contacts_per_probe"] = C.nanmed([r["n_det_median_per_probe"] for r in rows.values()])
    res["median_distant_contacts_per_probe"] = C.nanmed([r["n_pool_median_per_probe"] for r in rows.values()])
    doc = C.provenance(__file__, "Count-matched control: each probe decoded on a random subset of "
                       "its distant contacts of the same size as its detected set (50 draws), vs "
                       "detected-only and all contacts; count-equalized decoder (50 draws), plan and "
                       "excluded conventions.", [C.CACHES["cache_main"], BSD], len(rows),
                       extra={"wall_s": round(time.time() - t0, 1), "ce_draws": MK.CE_DRAWS,
                              "subset_draws": N_DRAWS,
                              "detected_only_matches_restricted": bool(chk_det)})
    doc["results"] = res
    C.jdump(OUT, doc)
    C.jdump(C.RESULTS_DIR / "COUNT_MATCHED_per_subject.json", {"_what": "per-patient values", "rows": rows})
    print(f"-> {OUT} ({time.time() - t0:.0f}s) detected-only matches restricted_contacts: {chk_det}")


if __name__ == "__main__":
    main()
