#!/usr/bin/env python
"""Site decoding from distant maps: probe (second-half map) vs template (first-half map).

For each reliable site i, the scoring mask m_i holds the contacts >= 40 mm from the stimulated pair,
excluding its stimulating contacts. A site with fewer than 8 such contacts is dropped (the patient is
kept while at least 6 sites remain). Probes and templates have the site's own stimulating contacts set
to NaN. Probe i is correlated (Pearson r, at least 8 contacts) with every template j under three mask
variants:
  original         probe on m_i, template on m_j; r over the contacts in both.
  per_probe        probe and every template on the probe's mask m_i.
  count_equalised  r on a random subsample of the contacts in m_i & m_j that are finite in both maps,
                   of size equal to the smallest such support over all templates of probe i (at least
                   8); averaged over CCEP_CE_DRAWS subsamples.
For each probe, templates are ranked by similarity (non-finite similarities rank last). Normalized
rank = position of the true template / (n - 1) (0 perfect, 0.5 chance); top-1 = fraction of probes
whose best template is their own (chance 1/n). The per-patient p-value is (1 + c) / (1 + 1000) over
1000 label permutations, with Benjamini-Hochberg FDR across patients. Mean contact support on and off
the diagonal, and their ratio minus 1 (diag_excess), are reported per variant.

Seeds: crc32(subject + CCEP_SEED_SALT) for the subsamples, crc32(subject + variant) for the
permutations. Output: reports/results/SITE_DECODING.json and site_decoding_per_subject.json (with
--reuse, the latter is re-aggregated without recomputing).

    CCEP_PROCESSED=data/cache_main CCEP_CE_DRAWS=50 python3 analysis/site_decoding.py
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
from count_equalization import CE_DRAWS, averaged_pair_r, count_equalised_floor  # noqa: E402
from provenance_stamp import provenance  # noqa: E402
from cache_contract import declare  # noqa: E402

OUT = ROOT / "reports" / "results"
DUP = {"4457/sub-1", "4457/sub-2", "4457/sub-4", "3708/sub-01"}
CUT = 40.0
MIN_C = 8
N_PERM = 1000
VARIANTS = ["original", "per_probe", "count_equalised"]
SEED_SALT = os.environ.get("CCEP_SEED_SALT", "")


def _r(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < MIN_C:
        return np.nan, 0
    x, y = a[ok], b[ok]
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.nan, int(ok.sum())
    return float(np.corrcoef(x, y)[0, 1]), int(ok.sum())


def _score(S, rng):
    """Top-1, chance, mean normalized rank and label-permutation p for a probe x template matrix."""
    n = S.shape[0]
    hits, ranks, argmax = 0, [], []
    for i in range(n):
        row = S[i]
        if not np.isfinite(row).any():
            argmax.append(-1)
            continue
        order = np.argsort(-np.where(np.isfinite(row), row, -np.inf))
        pos = int(np.where(order == i)[0][0])
        hits += int(pos == 0)
        ranks.append(pos / (n - 1) if n > 1 else np.nan)
        argmax.append(int(order[0]))
    if not ranks:
        return None
    argmax = np.array(argmax)
    scored = argmax >= 0
    top1 = hits / scored.sum()                      # same denominator (scored probes) as the null
    cnt = 0
    for _ in range(N_PERM):
        perm = rng.permutation(n)
        if np.mean(argmax[scored] == perm[scored]) >= top1:
            cnt += 1
    return {"n_sites": n, "top1": top1, "chance_top1": 1.0 / n,
            "top1_over_chance": top1 * n,
            "mean_norm_rank": float(np.mean(ranks)),
            "p": (1 + cnt) / (1 + N_PERM)}


def subject(cs, key):
    if cs.responses_h1 is None or cs.responses_h2 is None:
        return None
    sites = np.arange(len(cs.sites))
    rel = sites[(np.isfinite(cs.reliability)) & (cs.reliability >= OP.REL_MIN)]
    if len(rel) < 6:
        return None
    H1 = np.asarray(cs.responses_h1, float)
    H2 = np.asarray(cs.responses_h2, float)

    keep, masks = [], []
    for s in rel:
        D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[s][None], axis=1)
        m = L._valid_mask(cs, s, []) & np.isfinite(D) & (D >= CUT)
        if m.sum() < MIN_C:
            continue                                # drop the site, not the subject
        keep.append(int(s))
        masks.append(m)
    if len(keep) < 6:
        return None
    n = len(keep)

    # unmasked maps exclude only the site's own stimulating contacts
    T_raw = np.array([np.where(L._valid_mask(cs, s, []), H1[s], np.nan) for s in keep])
    P_raw = np.array([np.where(L._valid_mask(cs, s, []), H2[s], np.nan) for s in keep])
    T_msk = np.array([np.where(masks[a], T_raw[a], np.nan) for a in range(n)])
    P_msk = np.array([np.where(masks[a], P_raw[a], np.nan) for a in range(n)])

    # rng for the count_equalised subsamples, the only stochastic step in the similarity matrices;
    # CCEP_SEED_SALT (default empty) re-seeds it.
    rng = np.random.default_rng(zlib.crc32((key + SEED_SALT).encode()))
    S = {v: np.full((n, n), np.nan) for v in VARIANTS}
    supp = {v: {"diag": [], "off": []} for v in VARIANTS}
    for i in range(n):
        Mi = masks[i]
        # count_equalised subsample size: the smallest support (contacts in both masks and finite in
        # both maps) this probe shares with any template, at least MIN_C
        floor_n = count_equalised_floor(i, masks, P_raw, T_raw, MIN_C)
        for j in range(n):
            r_o, k_o = _r(P_msk[i], T_msk[j])
            S["original"][i, j] = r_o

            pj = np.where(Mi, P_raw[i], np.nan)
            tj = np.where(Mi, T_raw[j], np.nan)          # template on the probe's mask
            r_p, k_p = _r(pj, tj)
            S["per_probe"][i, j] = r_p

            both = Mi & masks[j] & np.isfinite(P_raw[i]) & np.isfinite(T_raw[j])
            idx = np.flatnonzero(both)
            if len(idx) >= floor_n:
                # mean r over CE_DRAWS count-equalized subsamples
                r_c = averaged_pair_r(P_raw[i], T_raw[j], idx, floor_n, rng,
                                      lambda a, b: _r(a, b)[0])
                k_c = floor_n
            else:
                r_c, k_c = np.nan, 0
            S["count_equalised"][i, j] = r_c

            for v, k in (("original", k_o), ("per_probe", k_p), ("count_equalised", k_c)):
                (supp[v]["diag"] if i == j else supp[v]["off"]).append(k)

    out = {"_n_sites": n, "_n_sites_dropped": int(len(rel) - n)}
    for v in VARIANTS:
        sc = _score(S[v], np.random.default_rng(zlib.crc32((key + v).encode())))
        if sc:
            d, o = np.mean(supp[v]["diag"]), np.mean(supp[v]["off"])
            sc["mean_diag_support"] = float(d)
            sc["mean_off_support"] = float(o)
            sc["diag_excess"] = float(d / max(o, 1e-9) - 1)
        out[v] = sc
    return out


def bh_fdr(ps):
    """Benjamini-Hochberg q-values."""
    p = np.asarray(ps, float)
    o = np.argsort(p)
    m = len(p)
    q = np.empty(m)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        prev = min(prev, p[o[rank]] * m / (rank + 1))
        q[o[rank]] = prev
    return q


def main():
    declare("cache_main", script="site_decoding.py")  # cache these results are valid for
    OUT.mkdir(parents=True, exist_ok=True)
    ck = OUT / ".site_decoding.ckpt.json"
    res = json.loads(ck.read_text()) if ck.exists() else {}
    keep_f = OUT / "site_decoding_per_subject.json"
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
            print(f"  [site decoding] {i+1}/{len(caches)} {time.time()-t0:.0f}s", flush=True)

    rows = {k: v for k, v in res.items() if v and k not in DUP}
    summary = {"_primary_effect_size": "median normalized rank. top1_over_chance = top-1 x number "
                                       "of sites, so it scales with the per-patient site count.",
               "n_subjects": len(rows),
               "median_sites_dropped_per_subject": float(np.median(
                   [v["_n_sites_dropped"] for v in rows.values()])),
               "variants": {}}
    for v in VARIANTS:
        vals = [r[v] for r in rows.values() if r.get(v)]
        if not vals:
            continue
        ps = [x["p"] for x in vals]
        q = bh_fdr(ps)
        summary["variants"][v] = {
            "n_subjects": len(vals),
            "median_norm_rank": float(np.median([x["mean_norm_rank"] for x in vals])),
            "median_top1": float(np.median([x["top1"] for x in vals])),
            "median_chance": float(np.median([x["chance_top1"] for x in vals])),
            "median_top1_over_chance": float(np.median([x["top1_over_chance"] for x in vals])),
            "frac_patients_p_lt_0.05": float(np.mean(np.array(ps) < 0.05)),
            "frac_patients_BH_q_lt_0.05": float(np.mean(q < 0.05)),
            "mean_diag_support": float(np.mean([x["mean_diag_support"] for x in vals])),
            "mean_off_support": float(np.mean([x["mean_off_support"] for x in vals])),
            "median_diag_excess": float(np.median([x["diag_excess"] for x in vals])),
        }
    o, pp = summary["variants"].get("original"), summary["variants"].get("per_probe")
    if o and pp:
        summary["_variant_comparison"] = {
            "top1_over_chance": [o["median_top1_over_chance"], pp["median_top1_over_chance"]],
            "norm_rank": [o["median_norm_rank"], pp["median_norm_rank"]],
            "diag_excess": [o["median_diag_excess"], pp["median_diag_excess"]],
            "n_subjects": [o["n_subjects"], pp["n_subjects"]],
        }
    summary["_count_equalised_draws"] = CE_DRAWS
    summary["_provenance"] = provenance(__file__, n_loaded=len(res), n_scored=len(rows),
                                        seeds={"per_subject": "crc32(subject+variant)",
                                               "ce_draws": CE_DRAWS},
                                        cache=L.PROCESSED)
    (OUT / "SITE_DECODING.json").write_text(json.dumps(summary, indent=1))

    print(f"\n=== site decoding, n={summary['n_subjects']} patients (site-level exclusion) ===")
    print(f"  median sites dropped per subject: {summary['median_sites_dropped_per_subject']:.0f}")
    print(f"\n  {'variant':17s} {'normrank':>9s} {'top1':>7s} {'xchance':>8s} {'diag':>7s} "
          f"{'off':>7s} {'excess':>8s} {'q<.05':>7s}  n")
    for v in VARIANTS:
        s = summary["variants"].get(v)
        if not s:
            continue
        print(f"  {v:17s} {s['median_norm_rank']:9.3f} {s['median_top1']:7.3f} "
              f"{s['median_top1_over_chance']:8.1f} {s['mean_diag_support']:7.1f} "
              f"{s['mean_off_support']:7.1f} {s['median_diag_excess']*100:+7.1f}% "
              f"{s['frac_patients_BH_q_lt_0.05']*100:6.1f}% {s['n_subjects']:3d}")
    ck.replace(keep_f)


if __name__ == "__main__":
    main()
