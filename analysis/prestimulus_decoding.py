#!/usr/bin/env python
"""Pre-stimulus decoding: the site decoder applied to the pre-stimulus mirror window.

The mirror window repeats the post-stimulus N1 measurement around a pseudo-onset at -0.5 s: baseline
(-1.00, -0.55) s and measurement window (-0.490, -0.400) s, i.e. the same 450 ms baseline ending 50 ms
before onset and the same 10-100 ms window as the N1. It lies 400-490 ms before the pulse (at 0.2 Hz
stimulation the preceding pulse is about 5 s away), so it contains no evoked response; the mirror is
corrected with its own baseline. The amplitudes come from the long-epoch cache (epoch -1..1 s).

Arms, each a template (first-half) and probe (second-half) map per site, from the same cache:
  post_stim         post-stimulus N1, temporal halves (first vs second half of trials);
  PRE_STIM          pre-stimulus mirror window, temporal halves;
  post_interleaved  post-stimulus N1, interleaved halves (even- vs odd-indexed trials), when present.
Decoding follows the count_equalised variant of site_decoding.py: reliable sites with at least 8
contacts >= 40 mm from the stimulated pair, r averaged over CCEP_CE_DRAWS subsamples, top-1 (argmax),
normalized rank, and p = (1 + c) / (1 + 1000) under a label-only null and a block-preserving null
(labels permuted within blocks of 5 sites in acquisition order; a single block if any onset is
missing), with Benjamini-Hochberg FDR across patients. Each arm also reports the median over sites of
the split-half reliability (Spearman-Brown) of its distant maps. The ratio of pre- to post-stimulus
top-1 / chance is written only when all arms score the same patients; otherwise the mismatch is
recorded under _COHORT_MISMATCH.

Seeds: crc32(subject + arm + CCEP_SEED_SALT) for the subsamples, crc32(subject + arm + "n" +
CCEP_SEED_SALT) for the nulls. Output: reports/results/PRESTIMULUS.json and
prestimulus_per_subject.json (with --reuse, the latter is re-aggregated without recomputing).

    CCEP_PROCESSED=data/cache_long_epoch CCEP_CE_DRAWS=50 python3 analysis/prestimulus_decoding.py
"""
from __future__ import annotations

import json
import os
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
from count_equalization import averaged_pair_r, count_equalised_floor  # noqa: E402
from provenance_stamp import provenance  # noqa: E402
from cache_contract import declare  # noqa: E402

OUT = ROOT / "reports" / "results"
DUP = {"4457/sub-1", "4457/sub-2", "4457/sub-4", "3708/sub-01"}
CUT, MIN_C, N_PERM, BLOCK = 40.0, 8, 1000, 5
ARMS = ["post_stim", "PRE_STIM", "post_interleaved"]


# Appended to every seed (empty by default); a different value re-draws subsamples and permutations.
SEED_SALT = os.environ.get("CCEP_SEED_SALT", "")


def _r(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < MIN_C:
        return np.nan
    x, y = a[ok], b[ok]
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def similarity(cs, keep, masks, A, B, rng):
    """Count-equalized probe (B) x template (A) similarity matrix."""
    n = len(keep)
    T = np.array([np.where(L._valid_mask(cs, s, []), A[s], np.nan) for s in keep])
    P = np.array([np.where(L._valid_mask(cs, s, []), B[s], np.nan) for s in keep])
    S = np.full((n, n), np.nan)
    for i in range(n):
        Mi = masks[i]
        floor_n = count_equalised_floor(i, masks, P, T, MIN_C)
        for j in range(n):
            idx = np.flatnonzero(Mi & masks[j] & np.isfinite(P[i]) & np.isfinite(T[j]))
            if len(idx) < floor_n:
                continue
            # mean r over CE_DRAWS count-equalized subsamples
            S[i, j] = averaged_pair_r(P[i], T[j], idx, floor_n, rng, _r)
    return S


def score(S, blk, rng):
    """Top-1 (argmax), normalized rank, and p-values under the label-only and within-block nulls."""
    n = S.shape[0]
    am = np.array([np.argmax(np.where(np.isfinite(S[i]), S[i], -np.inf))
                   if np.isfinite(S[i]).any() else -1 for i in range(n)])
    ok = am >= 0
    if ok.sum() < 6:
        return None
    top1 = float(np.mean(am[ok] == np.arange(n)[ok]))
    ranks = []
    for i in range(n):
        if not np.isfinite(S[i]).any():
            continue
        o = np.argsort(-np.where(np.isfinite(S[i]), S[i], -np.inf))
        ranks.append(int(np.where(o == i)[0][0]) / max(n - 1, 1))
    out = {"n_sites": n, "top1": top1, "chance": 1.0 / n, "top1_over_chance": top1 * n,
           "norm_rank": float(np.mean(ranks))}
    for name, b in (("p_label", None), ("p_block", blk)):
        cnt = 0
        for _ in range(N_PERM):
            if b is None:
                p = rng.permutation(n)
            else:
                p = np.arange(n)
                for u in np.unique(b):
                    m = np.flatnonzero(b == u)
                    p[m] = rng.permutation(m)
            if np.mean(am[ok] == p[ok]) >= top1:
                cnt += 1
        out[name] = (1 + cnt) / (1 + N_PERM)
    return out


def subject(cs, key):
    need = ["responses_h1", "responses_h2", "responses_pre_h1", "responses_pre_h2"]
    if any(getattr(cs, f, None) is None for f in need):
        return None
    onsets = np.asarray(getattr(cs, "site_onset_s", None), float) \
        if getattr(cs, "site_onset_s", None) is not None else None
    sites = np.arange(len(cs.sites))
    rel = sites[(np.isfinite(cs.reliability)) & (cs.reliability >= OP.REL_MIN)]
    keep, masks = [], []
    for s in rel:
        D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[s][None], axis=1)
        m = L._valid_mask(cs, s, []) & np.isfinite(D) & (D >= CUT)
        if m.sum() >= MIN_C:
            keep.append(int(s)); masks.append(m)
    if len(keep) < 6:
        return None
    n = len(keep)
    blk = np.zeros(n, int)
    if onsets is not None and np.isfinite(onsets[keep]).all():
        for pos, idx in enumerate(np.argsort(onsets[keep])):
            blk[idx] = pos // BLOCK

    pairs = {"post_stim": (cs.responses_h1, cs.responses_h2),
             "PRE_STIM": (cs.responses_pre_h1, cs.responses_pre_h2)}
    if getattr(cs, "responses_i1", None) is not None:
        pairs["post_interleaved"] = (cs.responses_i1, cs.responses_i2)

    out = {"_n_sites": n}
    for arm, (a, b) in pairs.items():
        rng = np.random.default_rng(zlib.crc32((key + arm + SEED_SALT).encode()))
        S = similarity(cs, keep, masks, np.asarray(a, float), np.asarray(b, float), rng)
        out[arm] = score(S, blk, np.random.default_rng(zlib.crc32((key + arm + "n" + SEED_SALT).encode())))
    # split-half reliability of each arm's distant maps: Spearman-Brown r per site, median over sites
    for arm, (a, b) in pairs.items():
        A, B = np.asarray(a, float), np.asarray(b, float)
        rs = []
        for ii, s in enumerate(keep):
            m = masks[ii]
            r = _r(A[s][m], B[s][m])
            if np.isfinite(r) and r > -1:
                rs.append(2 * r / (1 + r))
        out[f"{arm}__far_field_SB"] = float(np.median(rs)) if rs else None
    return out


def bh(ps):
    p = np.asarray(ps, float)
    o = np.argsort(p)
    m, q, prev = len(p), np.empty(len(p)), 1.0
    for r in range(m - 1, -1, -1):
        prev = min(prev, p[o[r]] * m / (r + 1))
        q[o[r]] = prev
    return q


def main():
    declare("cache_long_epoch", script="prestimulus_decoding.py")  # valid cache
    OUT.mkdir(parents=True, exist_ok=True)
    ck = OUT / ".prestimulus.ckpt.json"
    res = json.loads(ck.read_text()) if ck.exists() else {}
    keep_f = OUT / "prestimulus_per_subject.json"
    if not res and "--reuse" in sys.argv and keep_f.exists():
        res = json.loads(keep_f.read_text())
    caches = [(ds, p) for ds in L.DATASETS
              for p in sorted((L.PROCESSED / ds).glob("sub-*.npz"))]
    if not caches:
        print(f"no subject caches under {L.PROCESSED}")
        sys.exit(1)
    t0 = time.time()
    for i, (ds, p) in enumerate(caches):
        key = f"{ds[-4:]}/{p.stem}"
        if key in res:
            continue
        res[key] = subject(CCEPSubject.load(str(p)), key)
        ck.write_text(json.dumps(res))
        if (i + 1) % 10 == 0:
            print(f"  [prestimulus] {i+1}/{len(caches)} {time.time()-t0:.0f}s", flush=True)

    rows = {k: v for k, v in res.items() if v and k not in DUP}
    summary = {"_design": f"pseudo-onset -0.5 s, baseline (-1.00,-0.55), window (-0.490,-0.400); "
                          f"same offsets and lengths as the post-stimulus N1. cut {CUT} mm, "
                          f"count-equalized mask, {N_PERM} permutations.",
               "n_subjects": len(rows), "arms": {}}
    for arm in ARMS:
        vals = [r[arm] for r in rows.values() if r.get(arm)]
        if not vals:
            continue
        d = {"n_subjects": len(vals),
             "median_top1": float(np.median([v["top1"] for v in vals])),
             "median_chance": float(np.median([v["chance"] for v in vals])),
             "median_top1_over_chance": float(np.median([v["top1_over_chance"] for v in vals])),
             "median_norm_rank": float(np.median([v["norm_rank"] for v in vals]))}
        for nm in ("p_label", "p_block"):
            d[f"frac_BH_q_lt_0.05__{nm}"] = float(np.mean(bh([v[nm] for v in vals]) < 0.05))
        sb = [r[f"{arm}__far_field_SB"] for r in rows.values()
              if r.get(f"{arm}__far_field_SB") is not None]
        d["median_far_field_SB"] = float(np.median(sb)) if sb else None
        summary["arms"][arm] = d
    # Cohort check: an arm that scores a different number of patients from post_stim is listed under
    # _COHORT_MISMATCH, and the pre/post ratio is then not written.
    _post_n = (summary["arms"].get("post_stim") or {}).get("n_subjects")
    for _a, _v in summary["arms"].items():
        if _post_n and _v.get("n_subjects") != _post_n:
            summary.setdefault("_COHORT_MISMATCH", {})[_a] = {
                "n_subjects": _v["n_subjects"], "reference_arm_n": _post_n,
                "consequence": "cross-arm ratios involving this arm would compare different "
                               "cohorts, so none is written."}
    pre, post = summary["arms"].get("PRE_STIM"), summary["arms"].get("post_stim")
    if pre and post and not summary.get("_COHORT_MISMATCH"):
        summary["_pre_post_ratio"] = {
            "pre_stim_top1_over_chance": pre["median_top1_over_chance"],
            "post_stim_top1_over_chance": post["median_top1_over_chance"],
            "ratio_pre_over_post": pre["median_top1_over_chance"]
            / max(post["median_top1_over_chance"], 1e-9)}
    summary["_provenance"] = provenance(__file__, n_loaded=len(res), n_scored=len(rows),
                                        seeds={"per_subject": "crc32(subject+arm)"},
                                        cache=L.PROCESSED)
    (OUT / "PRESTIMULUS.json").write_text(json.dumps(summary, indent=1))

    print(f"\n=== pre-stimulus decoding, n={summary['n_subjects']} patients, >={CUT:.0f} mm ===")
    print(f"  {'arm':18s} {'top1':>7s} {'xchance':>8s} {'normrank':>9s} {'BH label':>9s} "
          f"{'BH block':>9s} {'far-field SB':>13s}")
    for arm in ARMS:
        a = summary["arms"].get(arm)
        if not a:
            continue
        sb = a["median_far_field_SB"]
        print(f"  {arm:18s} {a['median_top1']:7.3f} {a['median_top1_over_chance']:8.1f} "
              f"{a['median_norm_rank']:9.3f} {a['frac_BH_q_lt_0.05__p_label']*100:8.1f}% "
              f"{a['frac_BH_q_lt_0.05__p_block']*100:8.1f}% "
              f"{(f'{sb:+.4f}' if sb is not None else 'n/a'):>13s}")
    if summary.get("_COHORT_MISMATCH"):
        print("\n  *** COHORT MISMATCH — no ratio emitted ***")
        for _a, _d in summary["_COHORT_MISMATCH"].items():
            print(f"      {_a}: n={_d['n_subjects']} against reference n={_d['reference_arm_n']}")
    elif "_pre_post_ratio" in summary:
        m = summary["_pre_post_ratio"]
        print(f"\n  pre-stim is {m['ratio_pre_over_post']*100:.1f}% of post-stim decoding "
              f"(matched cohort, n={summary['arms']['post_stim']['n_subjects']})")
    ck.replace(keep_f)


if __name__ == "__main__":
    main()
