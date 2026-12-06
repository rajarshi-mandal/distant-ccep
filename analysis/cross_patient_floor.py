#!/usr/bin/env python
"""Cross-patient floor: site decoding with probes and templates from different patients.

Each patient's sites are selected as in site_decoding.py: reliable sites with at least 8 contacts
>= 40 mm from the stimulated pair (stimulating contacts excluded), at least 6 sites. Eligible patients
(re-released duplicates excluded) are put in a seeded random order (seed 20260809) and paired
consecutively, so each patient is used at most once. For a pair (A, B), probe i is A's second-half map
at its i-th site and template j is B's first-half map at its j-th site, truncated to the smaller site
and contact counts and aligned by index; similarity is Pearson r over the contacts in both masks (at
least 8). Index alignment carries no correspondence across patients, so the expected top-1 is chance.

Mask variants:
  original         all contacts in the two masks' intersection.
  count_equalised  a random subsample of each intersection (one draw, seed crc32("A|B|variant")), of
                   size equal to the smallest intersection of at least 8 contacts over all
                   probe-template combinations of the pair.
Reported per variant: medians over pairs of top-1, chance, top-1 / chance and normalized rank, and the
site counts of the scored pairs.

Output: reports/results/FLOORS_CROSS_SUBJECT.json.

    CCEP_PROCESSED=data/cache_main CCEP_CE_DRAWS=50 python3 analysis/cross_patient_floor.py
"""
from __future__ import annotations

import json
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
from provenance_stamp import provenance  # noqa: E402
from cache_contract import declare  # noqa: E402

OUT = ROOT / "reports" / "results"
DUP = {"4457/sub-1", "4457/sub-2", "4457/sub-4", "3708/sub-01"}
CUT = 40.0
MIN_C = 8
SEED = 20260809


def _r(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < MIN_C:
        return np.nan
    x, y = a[ok], b[ok]
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def prep(cs):
    """Reliable sites with >= 8 contacts at >= 40 mm and their masks; None if fewer than 6 sites."""
    sites = np.arange(len(cs.sites))
    rel = sites[(np.isfinite(cs.reliability)) & (cs.reliability >= OP.REL_MIN)]
    keep, masks = [], []
    for s in rel:
        D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[s][None], axis=1)
        m = L._valid_mask(cs, s, []) & np.isfinite(D) & (D >= CUT)
        if m.sum() >= MIN_C:
            keep.append(int(s))
            masks.append(m)
    if len(keep) < 6:
        return None
    return {"keep": keep, "masks": masks,
            "h1": np.asarray(cs.responses_h1, float),
            "h2": np.asarray(cs.responses_h2, float)}


def score_pair(A, B, variant, rng):
    """Probes = A's second-half maps, templates = B's first-half maps, aligned by index."""
    n = min(len(A["keep"]), len(B["keep"]))
    c = min(A["h1"].shape[1], B["h1"].shape[1])
    if n < 6:
        return None
    # count_equalised subsample size: the smallest mask intersection (>= MIN_C) over all (i, j)
    floor_n = None
    if variant == "count_equalised":
        sizes = []
        for i in range(n):
            for j in range(n):
                sizes.append(int((A["masks"][i][:c] & B["masks"][j][:c]).sum()))
        sizes = [s for s in sizes if s >= MIN_C]
        if not sizes:
            return None
        floor_n = min(sizes)

    S = np.full((n, n), np.nan)
    for i in range(n):
        pa = A["h2"][A["keep"][i]][:c]
        mi = A["masks"][i][:c]
        for j in range(n):
            tb = B["h1"][B["keep"][j]][:c]
            m = mi & B["masks"][j][:c]
            idx = np.flatnonzero(m)
            if idx.size < MIN_C:
                continue
            if floor_n is not None and idx.size > floor_n:
                idx = rng.choice(idx, floor_n, replace=False)
            S[i, j] = _r(pa[idx], tb[idx])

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
    return {"n_sites": n, "top1": hits / len(ranks), "chance_top1": 1.0 / n,
            "top1_over_chance": (hits / len(ranks)) * n,
            "mean_norm_rank": float(np.nanmean(ranks)),
            "n_scored": len(ranks)}


def main():
    declare("cache_main", script="cross_patient_floor.py")  # cache these results are valid for
    OUT.mkdir(parents=True, exist_ok=True)
    caches = [(f"{ds[-4:]}/{p.stem}", p) for ds in L.DATASETS
              for p in sorted((L.PROCESSED / ds).glob("sub-*.npz"))]
    caches = [(k, p) for k, p in caches if k not in DUP]
    t0 = time.time()
    prepped = {}
    for k, p in caches:
        d = prep(CCEPSubject.load(str(p)))
        if d is not None:
            prepped[k] = d
    keys = sorted(prepped)
    print(f"  eligible subjects: {len(keys)}  ({time.time()-t0:.0f}s)", flush=True)

    rng = np.random.default_rng(SEED)
    order = list(rng.permutation(keys))
    pairs = [(order[i], order[i + 1]) for i in range(0, len(order) - 1, 2)]

    out = {"original": [], "count_equalised": []}
    for a, b in pairs:
        for v in out:
            r = score_pair(prepped[a], prepped[b], v,
                           np.random.default_rng(zlib.crc32(f"{a}|{b}|{v}".encode())))
            if r:
                r["pair"] = [a, b]
                out[v].append(r)

    summary = {"_alignment": "probes and templates come from different patients and are aligned by "
                             "site and contact index; template i is probe i's match only by "
                             "position, so the expected top-1 is chance",
               "n_eligible_subjects": len(keys), "n_pairs": len(pairs), "arms": {}}
    for v, rows in out.items():
        if not rows:
            continue
        summary["arms"][v] = {
            "n_pairs_scored": len(rows),
            "median_top1": float(np.median([r["top1"] for r in rows])),
            "median_chance": float(np.median([r["chance_top1"] for r in rows])),
            "median_top1_over_chance": float(np.median([r["top1_over_chance"] for r in rows])),
            "median_norm_rank": float(np.median([r["mean_norm_rank"] for r in rows])),
            "median_n_sites": float(np.median([r["n_sites"] for r in rows])),
            "site_count_range": [int(min(r["n_sites"] for r in rows)),
                                 int(max(r["n_sites"] for r in rows))],
        }
    summary["per_pair"] = out
    summary["_provenance"] = provenance(__file__, n_loaded=len(caches), n_scored=len(pairs),
                                        seeds={"pairing": SEED,
                                               "subsample": "crc32(a|b|variant)"},
                                        cache=L.PROCESSED)
    (OUT / "FLOORS_CROSS_SUBJECT.json").write_text(json.dumps(summary, indent=1))

    print(f"\n=== cross-subject floor ===")
    print(f"  {len(keys)} eligible subjects, {len(pairs)} disjoint random pairs")
    print(f"  {'variant':17s} {'top1':>7s} {'chance':>8s} {'xchance':>8s} {'normrank':>9s} "
          f"{'sites':>6s}  range")
    for v, s in summary["arms"].items():
        print(f"  {v:17s} {s['median_top1']:7.4f} {s['median_chance']:8.4f} "
              f"{s['median_top1_over_chance']:8.2f} {s['median_norm_rank']:9.3f} "
              f"{s['median_n_sites']:6.0f}  {s['site_count_range']}")


if __name__ == "__main__":
    main()
