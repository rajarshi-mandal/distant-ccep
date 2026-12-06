#!/usr/bin/env python
"""Residualized count-equalized decoder with leave-two-out regressors.

residualized_decoder.py residualizes each site's half-maps with leave-one-out regressors
(receptivity = mean of the OTHER reliable sites' maps in that half; ghat = that half's binned
response-vs-distance fit from them; split_half_reliability._resid / _ghat). With leave-one-out
regressors, a wrong template t has the probe site s's own map in its regressors (s is in t's training
set), which lowers the probe-template residual correlation for t != s and so favors the true
template, by an amount ~ reliability / N. Here, for every probe s and candidate template t, BOTH
residuals are computed with regressors fitted on the reliable sites excluding s AND t:

    P_s|t = resid(H2[s], [1, mean H2[R \\ {s,t}], ghat2_{R \\ {s,t}}(D_s)])
    T_t|s = resid(H1[t], [1, mean H1[R \\ {s,t}], ghat1_{R \\ {s,t}}(D_t)])

(the diagonal s = t uses R \\ {s}, the leave-one-out residual). The regressors are recomputed exactly
for every unordered pair with split_half_reliability's `_ghat` binning and `_resid`. Decoder:
site_decoding's count-equalized similarity (CCEP_CE_DRAWS = 50 draws), same masks (>= 40 mm), same
per-probe floor_n definition (computed on the pair-specific finite patterns), same RNG stream and draw
order; scored under the plan convention (site_decoding's `_score`, unscorable ranked last) and the
excluded convention. Controls in the same configuration: geometry templates (-distance profile) and
baseline-noise templates (baseline_sd), against the same leave-two-out probes. A `loo` mode
reproduces residualized_decoder.py and is compared with RESIDUALIZED_DECODER.json on one subject
before the cohort run.

Inputs: data/cache_main, reports/results/RESIDUALIZED_DECODER.json. An optional integer argument
limits the run to the first N subjects. Outputs: reports/results/LEAVE_TWO_OUT_DECODER.json and
LEAVE_TWO_OUT_DECODER_per_subject.json.

    python3 analysis/leave_two_out_decoder.py
"""
from __future__ import annotations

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
import split_half_reliability as SHR  # noqa: E402
import count_equalization as MK  # noqa: E402
from residualized_decoder import excluded_score, _ORIG_SCORE  # noqa: E402

L, OP = K.L, K.OP
OUT = C.RESULTS_DIR / "LEAVE_TWO_OUT_DECODER.json"


def ghat_fit(cs, train, H):
    """split_half_reliability._ghat split into fit and evaluate (identical arithmetic)."""
    d, v = [], []
    for j in train:
        dj = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[j][None], axis=1)
        yj = H[j]
        ok = np.isfinite(dj) & np.isfinite(yj)
        d.append(dj[ok]); v.append(yj[ok])
    if not d:
        return None
    d, v = np.concatenate(d), np.concatenate(v)
    if len(d) < 20:
        return None
    edges = np.quantile(d, np.linspace(0, 1, SHR.N_BINS + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    means = np.array([np.nanmean(v[np.digitize(d, edges[1:-1]) == b])
                      if (np.digitize(d, edges[1:-1]) == b).any() else np.nan
                      for b in range(SHR.N_BINS)])
    return edges, means


def ghat_eval(fit, D_test):
    out = np.full_like(D_test, np.nan, dtype=float)
    if fit is None:
        return out
    edges, means = fit
    fin = np.isfinite(D_test)
    out[fin] = means[np.digitize(D_test[fin], edges[1:-1])]
    return out


def subject(cs, key, mode="lto"):
    if cs.responses_h1 is None:
        return None
    sites = np.arange(len(cs.sites))
    rel = [int(s) for s in sites[(np.isfinite(cs.reliability)) & (cs.reliability >= OP.REL_MIN)]]
    if len(rel) < 6:
        return None
    H1, H2 = np.asarray(cs.responses_h1, float), np.asarray(cs.responses_h2, float)
    keep, masks = [], []
    for s in rel:
        D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[s][None], axis=1)
        m = L._valid_mask(cs, s, []) & np.isfinite(D) & (D >= SD.CUT)
        if m.sum() < SD.MIN_C:
            continue
        keep.append(s)
        masks.append(m)
    if len(keep) < 6:
        return None
    n = len(keep)
    Dk = {s: np.linalg.norm(cs.contact_xyz - cs.stim_xyz[s][None], axis=1) for s in rel}
    vm = {s: L._valid_mask(cs, s, []) for s in rel}
    cache = {}

    def regs(excl):
        k = tuple(sorted(excl))
        if k not in cache:
            tr = [t for t in rel if t not in excl]
            cache[k] = (np.nanmean(H1[tr], axis=0), np.nanmean(H2[tr], axis=0),
                        ghat_fit(cs, tr, H1), ghat_fit(cs, tr, H2))
        return cache[k]

    def probe(s, t):
        r1, r2, g1, g2 = regs({s, t} if mode == "lto" else {s})
        return np.where(vm[s], SHR._resid(H2[s], [r2, ghat_eval(g2, Dk[s])]), np.nan)

    def templ(t, s):
        r1, r2, g1, g2 = regs({s, t} if mode == "lto" else {t})
        return np.where(vm[t], SHR._resid(H1[t], [r1, ghat_eval(g1, Dk[t])]), np.nan)

    G = {t: np.where(vm[t], -Dk[t], np.nan) for t in keep}
    BSD = np.asarray(cs.baseline_sd, float)
    Bt = {t: np.where(vm[t], BSD[t], np.nan) for t in keep}
    # one stream per variant; `neural` uses exactly site_decoding's stream, so loo mode
    # reproduces residualized_decoder.py's matrix draw for draw
    rngs = {"neural": np.random.default_rng(zlib.crc32((key + SD.SEED_SALT).encode())),
            "geometry": np.random.default_rng(zlib.crc32((key + SD.SEED_SALT + "::p15geo").encode())),
            "baseline_sd": np.random.default_rng(zlib.crc32((key + SD.SEED_SALT + "::p15bsd").encode()))}
    S = {v: np.full((n, n), np.nan) for v in ("neural", "geometry", "baseline_sd")}
    for i in range(n):
        s = keep[i]
        Pi = [probe(s, keep[j]) for j in range(n)]
        Tj = [templ(keep[j], s) for j in range(n)]
        for var in ("neural", "geometry", "baseline_sd"):
            Tv = Tj if var == "neural" else [G[keep[j]] if var == "geometry" else Bt[keep[j]]
                                              for j in range(n)]
            inter = [int((masks[i] & masks[j] & np.isfinite(Pi[j]) & np.isfinite(Tv[j])).sum())
                     for j in range(n)]
            floor_n = max(SD.MIN_C, min(inter))
            for j in range(n):
                both = masks[i] & masks[j] & np.isfinite(Pi[j]) & np.isfinite(Tv[j])
                idx = np.flatnonzero(both)
                if len(idx) >= floor_n:
                    S[var][i, j] = MK.averaged_pair_r(Pi[j], Tv[j], idx, floor_n, rngs[var],
                                                      lambda a, b: SD._r(a, b)[0])
    out = {"_n_sites": n}
    for var, M in S.items():
        pub = _ORIG_SCORE(M, np.random.default_rng(zlib.crc32((key + var).encode())))
        out[var] = {"plan_scoring": {k: pub[k] for k in ("mean_norm_rank", "top1",
                                                              "top1_over_chance")} if pub else None,
                    "unscored_excluded": excluded_score(M)}
    return out


def job(args):
    ds, sub = args
    key = f"{ds[-4:]}/{sub}"
    cs = K.load(ds, sub)
    return key, subject(cs, key, "lto")


def check_loo(ds="ds004774", sub="sub-MAYO01"):
    """loo mode vs residualized_decoder.py's count_equalised mean_norm_rank for one subject."""
    import json
    key = f"{ds[-4:]}/{sub}"
    mine = subject(K.load(ds, sub), key, "loo")["neural"]["plan_scoring"]["mean_norm_rank"]
    p8 = json.loads((C.RESULTS_DIR / "RESIDUALIZED_DECODER.json").read_text())["per_subject"][key]
    ref = p8["resid_dr"]["mean_norm_rank"]
    return {"subject": key, "loo_mean_norm_rank": mine, "residualized_mean_norm_rank": ref,
            "abs_diff": abs(mine - ref)}


def main():
    t0 = time.time()
    chk = check_loo()
    print("loo check:", chk, flush=True)
    jobs = K.cohort_jobs()
    if len(sys.argv) > 1:
        jobs = jobs[: int(sys.argv[1])]
    jobs.sort(key=lambda j: -(C.CACHES["cache_main"] / j[0] / f"{j[1]}.npz").stat().st_size)
    rows = {k: v for k, v in K.run_pool(job, jobs) if v and k not in C.DUP}
    summ = {}
    for var in ("neural", "geometry", "baseline_sd"):
        pub = [r[var]["plan_scoring"] for r in rows.values() if r[var]["plan_scoring"]]
        fx = [r[var]["unscored_excluded"] for r in rows.values() if r[var]["unscored_excluded"]]
        summ[var] = {
            "unscored_ranked_last": {"n": len(pub),
                                     "median_norm_rank": C.nanmed([x["mean_norm_rank"] for x in pub]),
                                     "median_top1": C.nanmed([x["top1"] for x in pub]),
                                     "median_top1_over_chance": C.nanmed([x["top1_over_chance"] for x in pub])},
            "unscored_excluded": {"n": len(fx),
                                  "median_norm_rank": C.nanmed([x["mean_norm_rank"] for x in fx]),
                                  "median_top1": C.nanmed([x["top1"] for x in fx]),
                                  "median_top1_over_chance_adjusted": C.nanmed(
                                      [x["top1_over_chance_adjusted"] for x in fx]),
                                  "median_frac_offdiag_unscorable": C.nanmed(
                                      [x["frac_offdiag_pairs_unscorable"] for x in fx])}}
    doc = C.provenance(__file__, "Count-equalized decoder (50 draws, >= 40 mm) on half-maps "
                       "residualized with leave-two-out regressors (receptivity and binned distance "
                       "fit from reliable sites excluding both the probe and the candidate "
                       "template), plan and excluded conventions; geometry and baseline-noise "
                       "controls in the same configuration.", [C.CACHES["cache_main"]], len(rows),
                       extra={"wall_s": round(time.time() - t0, 1), "ce_draws": MK.CE_DRAWS,
                              "loo_matches_residualized": chk, "exact": True})
    doc["results"] = summ
    doc["loo_reference"] = {"median_norm_rank_ranked_last": 0.1300750038481452,
                               "median_norm_rank_excluded": 0.14663785079958236,
                               "source": "reports/results/RESIDUALIZED_DECODER.json"}
    C.jdump(OUT, doc)
    C.jdump(C.RESULTS_DIR / "LEAVE_TWO_OUT_DECODER_per_subject.json", {"_what": "per-patient values", "rows": rows})
    print(f"-> {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
