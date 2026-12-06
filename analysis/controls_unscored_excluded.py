#!/usr/bin/env python
"""Decoding controls rescored under the excluded convention (unscorable templates removed).

Each control is computed by its own function, unchanged; only the scoring of the resulting
probe x template similarity matrix is repeated under the excluded convention (rank among scored
candidates, normalized by n_scored - 1; chance = mean 1/n_scored), next to the plan convention
(unscorable ranked last). The matrices are captured by pass-through wrappers around each script's
own scorer.

  noise / geometry (plain r)    decoding_floors.subject on data/cache_main (subject-level
                                exclusion): baseline_sd and -distance templates vs neural
                                second-half probes, plain correlation
  noise / geometry (count-eq.)  the same templates through site_decoding's count-equalized
                                decoder, 50 draws (site-level exclusion)
  pre-stimulus                  prestimulus_decoding.subject (50 draws) on data/cache_long_epoch_trials
                                (post_stim, PRE_STIM, post_interleaved arms)
  frozen field, pool-matched    mask_composition.subject (200 frozen-field draws); pool-matched
                                re-ranked over scored competitors only
  cross-subject                 cross_patient_floor's pairing (same seed) and similarity (with and
                                without count equalization), rescored

Outputs: reports/results/CONTROLS_UNSCORED_EXCLUDED.json and
CONTROLS_UNSCORED_EXCLUDED_per_subject.json.

    python3 analysis/controls_unscored_excluded.py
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
import decoding_floors as FL  # noqa: E402
import prestimulus_decoding as PRE  # noqa: E402
import mask_composition as MC  # noqa: E402
import cross_patient_floor as CS  # noqa: E402
import rng_streams as RNG  # noqa: E402
import count_equalization as MK  # noqa: E402
from residualized_decoder import excluded_score, run_dr  # noqa: E402

OUT = C.RESULTS_DIR / "CONTROLS_UNSCORED_EXCLUDED.json"
CAP = {"fl": [], "c1": [], "mc": [], "pool": []}

_fl0, _c10, _mc0, _pm0 = FL._top1_from_sim, PRE.score, MC._score, MC._pool_matched_score


def _fl(S):
    CAP["fl"].append(np.array(S, copy=True))
    return _fl0(S)


def _c1(S, blk, rng):
    CAP["c1"].append(np.array(S, copy=True))
    return _c10(S, blk, rng)


def _mc(S, rng):
    CAP["mc"].append(np.array(S, copy=True))
    return _mc0(S, rng)


def _pm(P, T, sel, n, rng):
    CAP["pool"].append((np.array(P, copy=True), np.array(T, copy=True), dict(sel), n))
    return _pm0(P, T, sel, n, rng)


FL._top1_from_sim, PRE.score, MC._score, MC._pool_matched_score = _fl, _c1, _mc, _pm


def pool_matched_excluded(P, T, sel, n):
    """mask_composition._pool_matched_score, rank over SCORED competitors only."""
    ranks, tops, chance = [], [], []
    for i in range(n):
        losses, scored = 0, 0
        for j in range(n):
            if j == i or sel[(i, j)] is None:
                continue
            sub = np.zeros(P.shape[1], bool)
            sub[sel[(i, j)]] = True
            pj = np.where(sub, P[i], np.nan)
            r_true = MC._r(pj, np.where(sub, T[i], np.nan))
            r_comp = MC._r(pj, np.where(sub, T[j], np.nan))
            if not (np.isfinite(r_true) and np.isfinite(r_comp)):
                continue
            scored += 1
            losses += int(r_comp >= r_true)
        if not scored:
            continue
        ranks.append(losses / scored)
        tops.append(losses == 0)
        chance.append(1.0 / (scored + 1))
    if not ranks:
        return None
    t1 = float(np.mean(tops))
    return {"mean_norm_rank": float(np.mean(ranks)), "top1": t1,
            "top1_over_chance_adjusted": t1 / float(np.mean(chance))}


def pub_rank(S):
    """site_decoding._score's rank/top-1 (unscorable ranked last), without permutations."""
    n = S.shape[0]
    hits, ranks = 0, []
    for i in range(n):
        row = S[i]
        if not np.isfinite(row).any():
            continue
        order = np.argsort(-np.where(np.isfinite(row), row, -np.inf))
        pos = int(np.where(order == i)[0][0])
        hits += int(pos == 0)
        ranks.append(pos / (n - 1) if n > 1 else np.nan)
    if not ranks:
        return None
    return {"mean_norm_rank": float(np.mean(ranks)), "top1": hits / len(ranks),
            "top1_over_chance": hits / len(ranks) * n}


def both(S):
    return {"ranked_last": pub_rank(S), "excluded": excluded_score(S)}


def job(args):
    ds, sub = args
    key = f"{ds[-4:]}/{sub}"
    for v in CAP.values():
        del v[:]
    cs = K.load(ds, sub)
    out = {"key": key}
    # decoding floors (decoding_floors.subject)
    fl = FL.subject(cs, key)
    if fl:
        names = ["neural", "baseline_sd", "geometry", "geometry_trivial_selfmatch", "mask_jaccard"]
        out["floors"] = {nm: both(S) for nm, S in zip(names, CAP["fl"])}
    # count-equalized decoder with control templates
    G = np.array([-np.linalg.norm(cs.contact_xyz - cs.stim_xyz[s][None], axis=1)
                  for s in range(len(cs.sites))])
    H2 = np.asarray(cs.responses_h2, float)
    for nm, T in (("geometry", G), ("baseline_sd", np.asarray(cs.baseline_sd, float))):
        o, S = run_dr(C.view(cs, responses_h1=T, responses_h2=H2), key)
        out[f"ce_{nm}"] = both(S) if S is not None else None
    # pre-stimulus (prestimulus_decoding.subject on cache_long_epoch_trials)
    cs5 = K.load(ds, sub, C.CACHES["cache_long_epoch_trials"])
    c1 = PRE.subject(cs5, key)
    if c1:
        arms = ["post_stim", "PRE_STIM"] + (["post_interleaved"] if len(CAP["c1"]) == 3 else [])
        out["c1"] = {a: both(S) for a, S in zip(arms, CAP["c1"])}
    # frozen field / pool-matched (mask_composition.subject, 200 draws)
    mc = MC.subject(cs, key, 200, RNG.streams(key))
    if mc and CAP["mc"]:
        neural = both(CAP["mc"][0])
        fz = [excluded_score(S) for S in CAP["mc"][1:-1]]
        fz = [f for f in fz if f]
        fzp = [pub_rank(S) for S in CAP["mc"][1:-1]]
        fzp = [f for f in fzp if f]
        out["mask_composition"] = {
            "neural_single_draw": neural,
            "frozen_field": {"ranked_last": {"mean_norm_rank": float(np.mean([f["mean_norm_rank"] for f in fzp])),
                                             "top1_over_chance": float(np.mean([f["top1_over_chance"] for f in fzp]))},
                             "excluded": {"mean_norm_rank": float(np.mean([f["mean_norm_rank"] for f in fz])),
                                          "top1_over_chance_adjusted": float(np.mean(
                                              [f["top1_over_chance_adjusted"] for f in fz]))},
                             "n_draws": len(fz)},
            "pool_matched": {"ranked_last": mc.get("pool_matched"),
                             "excluded": pool_matched_excluded(*CAP["pool"][0]) if CAP["pool"] else None},
            "mask_jaccard": both(CAP["mc"][-1])}
    return out


def cross_subject():
    """cross_patient_floor.main's pairing and score_pair similarity, both conventions."""
    caches = [(C.key_of(ds, p), p) for ds, p in C.cache_files(C.CACHES["cache_main"])]
    caches = [(k, p) for k, p in caches if k not in C.DUP]
    prepped = {k: d for k, p in caches if (d := CS.prep(C.CCEPSubject.load(str(p)))) is not None}
    keys = sorted(prepped)
    order = list(np.random.default_rng(CS.SEED).permutation(keys))
    pairs = [(order[i], order[i + 1]) for i in range(0, len(order) - 1, 2)]
    out = {"original": [], "count_equalised": []}
    for a, b in pairs:
        for v in out:
            A, B = prepped[a], prepped[b]
            rng = np.random.default_rng(zlib.crc32(f"{a}|{b}|{v}".encode()))
            n = min(len(A["keep"]), len(B["keep"]))
            c = min(A["h1"].shape[1], B["h1"].shape[1])
            if n < 6:
                continue
            floor_n = None
            if v == "count_equalised":
                sizes = [int((A["masks"][i][:c] & B["masks"][j][:c]).sum()) for i in range(n) for j in range(n)]
                sizes = [s for s in sizes if s >= CS.MIN_C]
                if not sizes:
                    continue
                floor_n = min(sizes)
            S = np.full((n, n), np.nan)
            for i in range(n):
                pa = A["h2"][A["keep"][i]][:c]
                mi = A["masks"][i][:c]
                for j in range(n):
                    tb = B["h1"][B["keep"][j]][:c]
                    idx = np.flatnonzero(mi & B["masks"][j][:c])
                    if idx.size < CS.MIN_C:
                        continue
                    if floor_n is not None and idx.size > floor_n:
                        idx = rng.choice(idx, floor_n, replace=False)
                    S[i, j] = CS._r(pa[idx], tb[idx])
            out[v].append({"pair": [a, b], **both(S)})
    return out


def summarise(rows, path):
    def get(r):
        x = r
        for p in path:
            x = x.get(p) if isinstance(x, dict) else None
        return x
    vals = [get(r) for r in rows]
    vals = [v for v in vals if v]
    keys = set().union(*[v.keys() for v in vals]) if vals else set()
    return {"n": len(vals), **{f"median_{k}": C.nanmed([v.get(k) for v in vals]) for k in sorted(keys)
                               if all(isinstance(v.get(k), (int, float)) or v.get(k) is None for v in vals)}}


def main():
    t0 = time.time()
    jobs = K.cohort_jobs()
    jobs.sort(key=lambda j: -(C.CACHES["cache_main"] / j[0] / f"{j[1]}.npz").stat().st_size)
    rows = [r for r in K.run_pool(job, jobs) if r["key"] not in C.DUP]
    xs = cross_subject()
    res = {}
    for ctl, path in {"floors_neural": ["floors", "neural"], "floors_noise_baseline_sd": ["floors", "baseline_sd"],
                      "floors_geometry": ["floors", "geometry"], "floors_mask_jaccard": ["floors", "mask_jaccard"],
                      "ce_R50_noise_baseline_sd": ["ce_baseline_sd"], "ce_R50_geometry": ["ce_geometry"],
                      "mirror_post_stim": ["c1", "post_stim"], "mirror_pre_stim": ["c1", "PRE_STIM"],
                      "mirror_post_interleaved": ["c1", "post_interleaved"],
                      "mc_neural_single_draw": ["mask_composition", "neural_single_draw"],
                      "mc_frozen_field": ["mask_composition", "frozen_field"],
                      "mc_pool_matched": ["mask_composition", "pool_matched"],
                      "mc_mask_jaccard": ["mask_composition", "mask_jaccard"]}.items():
        res[ctl] = {conv: summarise(rows, path + [conv]) for conv in ("ranked_last", "excluded")}
    for v, lst in xs.items():
        res[f"cross_subject_{v}"] = {conv: summarise(lst, [conv]) for conv in ("ranked_last", "excluded")}
    doc = C.provenance(__file__, "Decoding controls (noise, pre-stimulus, frozen field, "
                       "pool-matched, cross-subject, geometry, mask) rescored with unscorable "
                       "templates excluded, next to the plan (ranked-last) convention.",
                       [C.CACHES["cache_main"], C.CACHES["cache_long_epoch_trials"]], len(rows),
                       extra={"wall_s": round(time.time() - t0, 1), "ce_draws": MK.CE_DRAWS,
                              "n_cross_subject_pairs": len(xs["count_equalised"])})
    doc["results"] = res
    doc["reference_decoder"] = {"ranked_last": {"median_norm_rank": 0.17392566782810687, "top1_over_chance": 9.5},
                                     "excluded": {"median_norm_rank": 0.2066121087297645, "top1_over_chance_adjusted": 8.0}}
    C.jdump(OUT, doc)
    C.jdump(C.RESULTS_DIR / "CONTROLS_UNSCORED_EXCLUDED_per_subject.json",
            {"_what": "per-patient control values, both conventions", "rows": {r["key"]: r for r in rows},
             "cross_subject": xs})
    print(f"-> {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
