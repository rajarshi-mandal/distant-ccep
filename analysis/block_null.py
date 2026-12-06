#!/usr/bin/env python
"""Block-preserving null and temporal-adjacency diagnostics for site decoding.

Sites (reliable, at least 8 contacts >= 40 mm from the stimulated pair, finite acquisition onset
`site_onset_s`) are ordered by onset. The probe (second-half map) x template (first-half map)
similarity matrix is built under two masks, as in site_decoding.py: count_equalised (r averaged over
CCEP_CE_DRAWS subsamples) and original (probe on m_i, template on m_j). Top-1 (argmax) is tested
against:
  label_only        all site labels permuted;
  block_3/5/10      labels permuted only within contiguous blocks of 3, 5 or 10 sites in acquisition
                    order, so nuisance shared by temporally adjacent sites is kept under the null;
  block_gap         as above, with blocks split where the onset gap exceeds 3x the median gap.
p = (1 + c) / (1 + 1000), with Benjamini-Hochberg FDR across patients.

Descriptive statistics per patient: the Spearman correlation between off-diagonal similarity and
|onset_i - onset_j|, and the acquisition-order distance between each probe and its best wrong
template, normalized by n - 1 (0 = adjacent, ~1/3 for a random choice).

Seeds: crc32(subject + mask + CCEP_SEED_SALT) for the subsamples; crc32(subject [+ block size or
"g"] + CCEP_SEED_SALT) for the nulls. Output: reports/results/BLOCK_NULL.json and
block_null_per_subject.json (with --reuse, the latter is re-aggregated without recomputing).

    CCEP_PROCESSED=data/cache_main CCEP_CE_DRAWS=50 python3 analysis/block_null.py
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
CUT, MIN_C, N_PERM = 40.0, 8, 1000
BLOCK_SIZES = [3, 5, 10]
MASKS = ["count_equalised", "original"]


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


def build_similarity(cs, keep, masks, H1, H2, rng, kind):
    """Probe (H2) x template (H1) similarity under the mask variant `kind`."""
    n = len(keep)
    T = np.array([np.where(L._valid_mask(cs, s, []), H1[s], np.nan) for s in keep])
    P = np.array([np.where(L._valid_mask(cs, s, []), H2[s], np.nan) for s in keep])
    S = np.full((n, n), np.nan)
    for i in range(n):
        Mi = masks[i]
        if kind == "original":
            for j in range(n):
                S[i, j] = _r(np.where(Mi, P[i], np.nan), np.where(masks[j], T[j], np.nan))
            continue
        floor_n = count_equalised_floor(i, masks, P, T, MIN_C)
        for j in range(n):
            both = Mi & masks[j] & np.isfinite(P[i]) & np.isfinite(T[j])
            idx = np.flatnonzero(both)
            if len(idx) < floor_n:
                continue
            # mean r over CE_DRAWS count-equalized subsamples
            S[i, j] = averaged_pair_r(P[i], T[j], idx, floor_n, rng, _r)
    return S


def blocks_fixed(order, size):
    """Contiguous blocks of `size` in acquisition order. Returns a block id per site index."""
    blk = np.empty(len(order), int)
    for pos, idx in enumerate(order):
        blk[idx] = pos // size
    return blk


def blocks_by_gap(onsets, order, k=3.0):
    """Block id per site index; a new block starts where the onset gap exceeds k x the median gap."""
    d = np.diff(onsets[order])
    d = d[np.isfinite(d)]
    if not d.size:
        return None
    thr = k * np.median(d) if np.median(d) > 0 else np.inf
    blk = np.empty(len(order), int)
    b = 0
    prev = None
    for pos, idx in enumerate(order):
        if prev is not None and np.isfinite(onsets[idx] - onsets[prev]) \
                and (onsets[idx] - onsets[prev]) > thr:
            b += 1
        blk[idx] = b
        prev = idx
    return blk


def perm_within(blk, rng):
    p = np.arange(len(blk))
    for b in np.unique(blk):
        m = np.flatnonzero(blk == b)
        p[m] = rng.permutation(m)
    return p


def top1_and_p(S, blk, rng):
    """Top-1 (argmax) and its permutation p; labels permuted within `blk`, or all if blk is None."""
    n = S.shape[0]
    am = np.array([np.argmax(np.where(np.isfinite(S[i]), S[i], -np.inf))
                   if np.isfinite(S[i]).any() else -1 for i in range(n)])
    ok = am >= 0
    if ok.sum() < 6:
        return None
    obs = float(np.mean(am[ok] == np.arange(n)[ok]))
    cnt = 0
    for _ in range(N_PERM):
        p = perm_within(blk, rng) if blk is not None else rng.permutation(n)
        if np.mean(am[ok] == p[ok]) >= obs:
            cnt += 1
    return {"top1": obs, "p": (1 + cnt) / (1 + N_PERM),
            "mean_block_size": float(np.mean(np.bincount(blk))) if blk is not None else float(n)}


def subject(cs, key):
    if cs.responses_h1 is None or cs.responses_h2 is None:
        return None
    onsets = np.asarray(getattr(cs, "site_onset_s", None), float) \
        if getattr(cs, "site_onset_s", None) is not None else None
    if onsets is None or not np.isfinite(onsets).any():
        return None
    sites = np.arange(len(cs.sites))
    rel = sites[(np.isfinite(cs.reliability)) & (cs.reliability >= OP.REL_MIN)]
    H1, H2 = np.asarray(cs.responses_h1, float), np.asarray(cs.responses_h2, float)
    keep, masks = [], []
    for s in rel:
        D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[s][None], axis=1)
        m = L._valid_mask(cs, s, []) & np.isfinite(D) & (D >= CUT)
        if m.sum() >= MIN_C and np.isfinite(onsets[s]):
            keep.append(int(s))
            masks.append(m)
    if len(keep) < 6:
        return None
    n = len(keep)
    ons = onsets[keep]
    order = np.argsort(ons)

    out = {"_n_sites": n, "_onset_span_s": float(np.nanmax(ons) - np.nanmin(ons))}
    for kind in MASKS:
        rng = np.random.default_rng(zlib.crc32((key + kind + SEED_SALT).encode()))
        S = build_similarity(cs, keep, masks, H1, H2, rng, kind)
        res = {"label_only": top1_and_p(S, None,
                                        np.random.default_rng(zlib.crc32((key + SEED_SALT).encode())))}
        for b in BLOCK_SIZES:
            res[f"block_{b}"] = top1_and_p(
                S, blocks_fixed(order, b),
                np.random.default_rng(zlib.crc32((key + str(b) + SEED_SALT).encode())))
        g = blocks_by_gap(ons, order)
        if g is not None:
            res["block_gap"] = top1_and_p(S, g,
                                          np.random.default_rng(zlib.crc32((key + "g" + SEED_SALT).encode())))

        # --- descriptive: similarity vs acquisition time
        dt = np.abs(ons[:, None] - ons[None, :])
        offd = ~np.eye(n, dtype=bool)
        fin = np.isfinite(S) & offd & np.isfinite(dt)
        if fin.sum() > 20:
            x, y = dt[fin], S[fin]
            rx = np.argsort(np.argsort(x)).astype(float)
            ry = np.argsort(np.argsort(y)).astype(float)
            res["spearman_similarity_vs_onset_gap"] = float(np.corrcoef(rx, ry)[0, 1])
        # acquisition-order distance to the best wrong template, / (n - 1): 0 = adjacent, ~1/3 random
        pos_in_order = np.empty(n, int)
        pos_in_order[order] = np.arange(n)
        best_wrong_gap = []
        for i in range(n):
            row = np.where(np.isfinite(S[i]), S[i], -np.inf).copy()
            row[i] = -np.inf
            j = int(np.argmax(row))
            if np.isfinite(S[i, j]):
                best_wrong_gap.append(abs(pos_in_order[i] - pos_in_order[j]) / max(n - 1, 1))
        if best_wrong_gap:
            res["mean_norm_acq_gap_to_best_wrong"] = float(np.mean(best_wrong_gap))
        out[kind] = res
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
    declare("cache_main", script="block_null.py")  # cache these results are valid for
    OUT.mkdir(parents=True, exist_ok=True)
    ck = OUT / ".block_null.ckpt.json"
    res = json.loads(ck.read_text()) if ck.exists() else {}
    keep_f = OUT / "block_null_per_subject.json"
    if not res and "--reuse" in sys.argv and keep_f.exists():
        res = json.loads(keep_f.read_text())
        print(f"  [reuse] {len(res)} subjects")
    caches = [(ds, p) for ds in L.DATASETS
              for p in sorted((L.PROCESSED / ds).glob("sub-*.npz"))]
    t0 = time.time()
    for i, (ds, p) in enumerate(caches):
        key = f"{ds[-4:]}/{p.stem}"
        if key in res:
            continue
        res[key] = subject(CCEPSubject.load(str(p)), key)
        ck.write_text(json.dumps(res))
        if (i + 1) % 10 == 0:
            print(f"  [block null] {i+1}/{len(caches)} {time.time()-t0:.0f}s", flush=True)

    rows = {k: v for k, v in res.items() if v and k not in DUP}
    summary = {"_why": "block nulls permute site labels only within contiguous acquisition blocks, so "
                       "nuisance shared by temporally adjacent sites is preserved under the null; "
                       "label_only permutes all labels.",
               "n_subjects": len(rows), "n_perm": N_PERM, "masks": {}}
    for kind in MASKS:
        vals = [r[kind] for r in rows.values() if r.get(kind)]
        if not vals:
            continue
        d = {"n_subjects": len(vals)}
        for nullname in ["label_only"] + [f"block_{b}" for b in BLOCK_SIZES] + ["block_gap"]:
            got = [v[nullname] for v in vals if v.get(nullname)]
            if not got:
                continue
            ps = [g["p"] for g in got]
            q = bh(ps)
            d[nullname] = {
                "n": len(got),
                "median_top1": float(np.median([g["top1"] for g in got])),
                "mean_block_size": float(np.mean([g["mean_block_size"] for g in got])),
                "frac_patients_p_lt_0.05": float(np.mean(np.array(ps) < 0.05)),
                "frac_patients_BH_q_lt_0.05": float(np.mean(q < 0.05)),
                "median_p": float(np.median(ps)),
            }
        sp = [v["spearman_similarity_vs_onset_gap"] for v in vals
              if v.get("spearman_similarity_vs_onset_gap") is not None]
        ag = [v["mean_norm_acq_gap_to_best_wrong"] for v in vals
              if v.get("mean_norm_acq_gap_to_best_wrong") is not None]
        d["spearman_similarity_vs_onset_gap_median"] = float(np.median(sp)) if sp else None
        d["mean_norm_acq_gap_to_best_wrong_median"] = float(np.median(ag)) if ag else None
        d["_adjacency_reading"] = (
            "a negative Spearman correlation means similarity falls as acquisition times separate; "
            "~0 means similarity does not depend on when a site was recorded. The normalized "
            "acquisition gap to the best wrong template is ~0.33 for a random choice under a "
            "uniform ordering; lower values mean temporally adjacent sites are confused.")
        summary["masks"][kind] = d
    summary["_provenance"] = provenance(__file__, n_loaded=len(res), n_scored=len(rows),
                                        seeds={"per_subject": "crc32(subject+variant)"},
                                        cache=L.PROCESSED)
    (OUT / "BLOCK_NULL.json").write_text(json.dumps(summary, indent=1))

    for kind, d in summary["masks"].items():
        print(f"\n=== block-preserving null, similarity with the {kind} mask, n={d['n_subjects']} ===")
        print(f"  {'null':14s} {'blk':>5s} {'median top1':>12s} {'median p':>9s} "
              f"{'p<.05':>7s} {'BH q<.05':>9s}")
        for nm in ["label_only"] + [f"block_{b}" for b in BLOCK_SIZES] + ["block_gap"]:
            if nm not in d:
                continue
            s = d[nm]
            print(f"  {nm:14s} {s['mean_block_size']:5.1f} {s['median_top1']:12.3f} "
                  f"{s['median_p']:9.4f} {s['frac_patients_p_lt_0.05']*100:6.1f}% "
                  f"{s['frac_patients_BH_q_lt_0.05']*100:8.1f}%")
        print(f"  Spearman(similarity, |onset gap|)      "
              f"{d['spearman_similarity_vs_onset_gap_median']:+.4f}")
        print(f"  mean normalized acquisition gap to the best wrong template  "
              f"{d['mean_norm_acq_gap_to_best_wrong_median']:.4f}  (~0.33 if unrelated)")
    ck.replace(keep_f)


if __name__ == "__main__":
    main()
