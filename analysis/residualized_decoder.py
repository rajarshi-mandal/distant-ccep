#!/usr/bin/env python
"""Count-equalized decoder (50 draws) on residualized maps, and with unscorable templates excluded.

Excluded convention (DECODER_UNSCORED_EXCLUDED). site_decoding.subject leaves the count-equalized
similarity NaN for a probe-template pair whose finite intersection is below the probe's floor_n
(= max(MIN_C, smallest intersection the probe faces)); its _score maps NaN to -inf, so an unscorable
template ranks below the true one and still counts in the n-1 denominator (plan convention). The
similarity matrices are captured from site_decoding.subject (only its _score is wrapped) and rescored
with unscorable templates excluded: per probe, rank among the scored candidates only, normalized by
(n_scored - 1); chance top-1 = 1/n_scored per probe. Also reported: the fraction of probe-template
pairs that are unscorable, on and off the diagonal.

Residualized maps (RESIDUALIZED_DECODER). The same decoder on maps residualized within each half, per
site, on [1, receptivity, ghat(D)], with receptivity = mean of the OTHER reliable sites' maps in that
half and ghat = that half's binned response-vs-distance fit from those sites (split_half_reliability's
_resid / _ghat, the residualization used for split-half reliability). Distant contacts (>= 40 mm).
Controls on the residualized maps: geometry-only (templates = -distance profile of each site, probes =
residualized second-half maps, through the same count-equalized decoder), the decoding floors
(decoding_floors.subject) and the frozen-field null (mask_composition.subject, 200 draws).

Input: data/cache_main. CCEP_CE_DRAWS sets the number of subsampling draws (default 50); an optional
integer argument limits the run to the first N subjects. Outputs: reports/results/
DECODER_UNSCORED_EXCLUDED.json and RESIDUALIZED_DECODER.json (each with per-subject values).

    python3 analysis/residualized_decoder.py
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
import site_decoding as SD  # noqa: E402
import split_half_reliability as SHR  # noqa: E402
import decoding_floors as FL  # noqa: E402
import mask_composition as MC  # noqa: E402
import rng_streams as RNG  # noqa: E402
import count_equalization as MK  # noqa: E402

L, OP = K.L, K.OP
OUT11 = C.RESULTS_DIR / "DECODER_UNSCORED_EXCLUDED.json"
OUT8 = C.RESULTS_DIR / "RESIDUALIZED_DECODER.json"
_CAPTURE = []
_ORIG_SCORE = SD._score


def _score_capture(S, rng):
    _CAPTURE.append(np.array(S, copy=True))
    return _ORIG_SCORE(S, rng)


SD._score = _score_capture          # pass-through: SD._score's value is returned unchanged


def run_dr(cs, key):
    """site_decoding.subject; returns its output and the count_equalised similarity matrix."""
    del _CAPTURE[:]
    out = SD.subject(cs, key)
    S = _CAPTURE[SD.VARIANTS.index("count_equalised")] if out and len(_CAPTURE) == 3 else None
    return out, S


def excluded_score(S):
    """Excluded convention: rank among SCORED candidates only; per-probe stats aggregated per subject."""
    n = S.shape[0]
    ranks, hits, chance, n_unsc_off, n_off, n_diag_unsc = [], 0, [], 0, 0, 0
    for i in range(n):
        row = S[i]
        fin = np.isfinite(row)
        n_off += n - 1
        n_unsc_off += int((~fin).sum() - (0 if fin[i] else 1))
        if not fin[i]:
            n_diag_unsc += 1
            continue
        cand = np.flatnonzero(fin)
        if len(cand) < 2:
            continue
        order = cand[np.argsort(-row[cand])]
        pos = int(np.where(order == i)[0][0])
        ranks.append(pos / (len(cand) - 1))
        hits += int(pos == 0)
        chance.append(1.0 / len(cand))
    if not ranks:
        return None
    top1 = hits / len(ranks)
    return {"n_sites": n, "n_probes_scored": len(ranks), "mean_norm_rank": float(np.mean(ranks)),
            "top1": top1, "chance_top1_adjusted": float(np.mean(chance)),
            "top1_over_chance_adjusted": top1 / float(np.mean(chance)),
            "frac_offdiag_pairs_unscorable": n_unsc_off / n_off if n_off else None,
            "n_diag_unscorable": n_diag_unsc}


def residualised_halves(cs):
    sites = np.arange(len(cs.sites))
    keep = sites[(np.isfinite(cs.reliability)) & (cs.reliability >= OP.REL_MIN)]
    H1, H2 = np.asarray(cs.responses_h1, float), np.asarray(cs.responses_h2, float)
    R1, R2 = np.full_like(H1, np.nan), np.full_like(H2, np.nan)
    for s in keep:
        train = [int(t) for t in keep if t != s]
        D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[s][None], axis=1)
        rec1, rec2 = np.nanmean(H1[train], axis=0), np.nanmean(H2[train], axis=0)
        g1, g2 = SHR._ghat(cs, train, H1, D), SHR._ghat(cs, train, H2, D)
        R1[s] = SHR._resid(H1[s], [rec1, g1])
        R2[s] = SHR._resid(H2[s], [rec2, g2])
    return R1, R2


def job(args):
    ds, sub = args
    key = f"{ds[-4:]}/{sub}"
    cs = K.load(ds, sub)
    res = {"key": key}
    # ---- excluded convention on the unresidualized maps
    out, S = run_dr(cs, key)
    res["plan_dr"] = (out or {}).get("count_equalised")
    res["unscored_excluded"] = excluded_score(S) if S is not None else None
    # ---- residualized maps
    if cs.responses_h1 is None:
        return res
    R1, R2 = residualised_halves(cs)
    vr = C.view(cs, responses_h1=R1, responses_h2=R2)
    o8, S8 = run_dr(vr, key)
    res["resid_dr"] = (o8 or {}).get("count_equalised")
    res["resid_unscored_excluded"] = excluded_score(S8) if S8 is not None else None
    # geometry-only templates through the same count-equalized decoder
    G = np.array([-np.linalg.norm(cs.contact_xyz - cs.stim_xyz[s][None], axis=1)
                  for s in range(len(cs.sites))])
    og, _ = run_dr(C.view(cs, responses_h1=G, responses_h2=R2), key)
    res["resid_geometry_ce"] = (og or {}).get("count_equalised")
    og2, _ = run_dr(C.view(cs, responses_h1=G, responses_h2=np.asarray(cs.responses_h2, float)), key)
    res["raw_geometry_ce"] = (og2 or {}).get("count_equalised")
    # decoding floors (plain correlation, subject-level exclusion) on residualized maps
    fl = FL.subject(vr, key)
    res["resid_floors"] = {a: fl.get(a) for a in ("neural", "geometry", "baseline_sd")} if fl else None
    # frozen-field null on residualized maps (mask_composition.subject, 200 draws)
    mc = MC.subject(vr, key, 200, RNG.streams(key))
    res["resid_mask_composition"] = ({"neural": mc["neural"], "frozen_field": mc["frozen_field"],
                                      "pool_matched": mc.get("pool_matched")} if mc else None)
    return res


def med(rows, path):
    vals = []
    for r in rows:
        x = r
        for p in path:
            x = x.get(p) if isinstance(x, dict) else None
        if x is not None and np.isfinite(x):
            vals.append(float(x))
    return {"n": len(vals), "median": float(np.median(vals)) if vals else None}


def main():
    t0 = time.time()
    jobs = K.cohort_jobs()
    if len(sys.argv) > 1:
        jobs = jobs[: int(sys.argv[1])]
    jobs.sort(key=lambda j: -(C.CACHES["cache_main"] / j[0] / f"{j[1]}.npz").stat().st_size)
    rows = K.run_pool(job, jobs)
    R = [r for r in rows if r["key"] not in C.DUP]
    pub = [r for r in R if r.get("plan_dr")]
    fx = [r for r in R if r.get("unscored_excluded")]
    d11 = C.provenance(__file__, "Count-equalized decoder (50 draws) on unresidualized maps, rescored "
                       "with unscorable templates excluded from each probe's candidate set (rank over "
                       "scored candidates, chance adjusted per probe)", [C.CACHES["cache_main"]],
                       len(pub), extra={"ce_draws": MK.CE_DRAWS, "wall_s": round(time.time() - t0, 1)})
    d11["plan_scoring_unresidualized"] = {
        "median_norm_rank": med(pub, ["plan_dr", "mean_norm_rank"]),
        "median_top1": med(pub, ["plan_dr", "top1"]),
        "median_top1_over_chance": med(pub, ["plan_dr", "top1_over_chance"]),
        "reference_values": {"median_norm_rank": 0.17392566782810687, "median_top1": 0.17857142857142858,
                             "median_top1_over_chance": 9.5}}
    d11["unscored_excluded"] = {
        "median_norm_rank": med(fx, ["unscored_excluded", "mean_norm_rank"]),
        "median_top1": med(fx, ["unscored_excluded", "top1"]),
        "median_top1_over_chance_adjusted": med(fx, ["unscored_excluded", "top1_over_chance_adjusted"]),
        "median_frac_offdiag_pairs_unscorable": med(fx, ["unscored_excluded", "frac_offdiag_pairs_unscorable"]),
        "pooled_frac_offdiag_pairs_unscorable": float(
            sum(r["unscored_excluded"]["frac_offdiag_pairs_unscorable"] * r["unscored_excluded"]["n_sites"] * (r["unscored_excluded"]["n_sites"] - 1)
                for r in fx) / sum(r["unscored_excluded"]["n_sites"] * (r["unscored_excluded"]["n_sites"] - 1) for r in fx)),
        "n_patients_with_any_unscorable_pair": int(sum(r["unscored_excluded"]["frac_offdiag_pairs_unscorable"] > 0
                                                       for r in fx)),
        "total_diag_unscorable": int(sum(r["unscored_excluded"]["n_diag_unscorable"] for r in fx))}
    d11["support_explanation"] = (
        "count_equalised_floor(i) = max(MIN_C, min_j |m_i & m_j & finite(P_i) & finite(T_j)|). Every "
        "pair (i, j) whose own finite intersection is >= floor_n is scored on exactly floor_n "
        "contacts; a pair whose intersection is < floor_n (possible only when the minimum is below "
        "MIN_C = 8, so floor_n = 8) is left NaN and its support is recorded as 0. Within a probe "
        "row the diagonal and off-diagonal supports are therefore identical (floor_n) except for "
        "these zero-support off-diagonal pairs; the diagonal itself (m_i with itself) is almost "
        "never below floor_n. mean_off_support averages floor_n over off-diagonal pairs INCLUDING "
        "the zeros, mean_diag_support over the diagonal, so the gap between them is exactly the "
        "unscorable-pair rate times the mean floor_n of the rows they occur in.")
    d11["per_subject"] = {r["key"]: {"plan_convention": r.get("plan_dr"), "unscored_excluded": r.get("unscored_excluded")}
                          for r in R}
    C.jdump(OUT11, d11)

    d8 = C.provenance(__file__, "Count-equalized decoder (50 draws, >= 40 mm) on maps residualized "
                      "within each half on receptivity and the binned distance fit "
                      "(split_half_reliability's residualization), with geometry-only, decoding-floor "
                      "and frozen-field controls on the same residualized maps", [C.CACHES["cache_main"]],
                      len([r for r in R if r.get("resid_dr")]),
                      extra={"ce_draws": MK.CE_DRAWS, "wall_s": round(time.time() - t0, 1)})
    d8["raw_maps"] = d11["plan_scoring_unresidualized"]
    d8["residualised"] = {
        "median_norm_rank": med(R, ["resid_dr", "mean_norm_rank"]),
        "median_top1": med(R, ["resid_dr", "top1"]),
        "median_top1_over_chance": med(R, ["resid_dr", "top1_over_chance"]),
        "unscored_excluded_median_norm_rank": med(R, ["resid_unscored_excluded", "mean_norm_rank"]),
        "unscored_excluded_median_top1_over_chance_adjusted": med(R, ["resid_unscored_excluded", "top1_over_chance_adjusted"])}
    d8["controls_on_residualised_maps"] = {
        "geometry_only_count_equalised_R50": {
            "median_norm_rank": med(R, ["resid_geometry_ce", "mean_norm_rank"]),
            "median_top1_over_chance": med(R, ["resid_geometry_ce", "top1_over_chance"])},
        "geometry_only_count_equalised_R50_on_RAW_maps_for_reference": {
            "median_norm_rank": med(R, ["raw_geometry_ce", "mean_norm_rank"]),
            "median_top1_over_chance": med(R, ["raw_geometry_ce", "top1_over_chance"])},
        "decoding_floors_on_residualised": {
            a: {"median_norm_rank": med(R, ["resid_floors", a, "mean_norm_rank"]),
                "median_top1_over_chance": med(R, ["resid_floors", a, "top1_over_chance"])}
            for a in ("neural", "geometry", "baseline_sd")},
        "frozen_field_null_on_residualised_200_draws": {
            "median_neural_displacement_single_draw": med(R, ["resid_mask_composition", "neural", "displacement"]),
            "median_frozen_field_displacement": med(R, ["resid_mask_composition", "frozen_field", "mean_displacement"]),
            "median_frozen_field_top1_over_chance": med(R, ["resid_mask_composition", "frozen_field", "mean_top1_over_chance"]),
            "median_pool_matched_displacement": med(R, ["resid_mask_composition", "pool_matched", "displacement"]),
            "_displacement": "0.5 - normalized rank (chance 0)"}}
    d8["per_subject"] = {r["key"]: {k: v for k, v in r.items() if k not in ("key",)} for r in R}
    C.jdump(OUT8, d8)
    print(f"-> {OUT11}, {OUT8} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
