#!/usr/bin/env python
"""Pool composition in count-equalized decoding: frozen-field null, pool-matched decoder, mask floor.

Count-equalized decoding (site_decoding) correlates probe i (second-half map) with template j
(first-half map) on floor_n = max(MIN_C, min_j |m_i ∩ m_j ∩ finite|) subsampled contacts. The diagonal
pair draws them from m_i and an off-diagonal pair from m_i ∩ m_j, so the two pools can differ in
spatial spread. Only distant contacts (>= CUT = 40 mm) are used; a site with fewer than MIN_C of them
is excluded (at least 6 sites per subject). The subsample index sets sel(i, j) are drawn once per
subject and shared by every arm and null draw. Arms:
  neural         count-equalized decoder on the measured maps
  pool_matched   probe i is compared with competitor j on sel(i, j) for both its own template and j's;
                 its rank is the number of competitors with r >= own-template r, over n - 1
  frozen_field   null without site identity: probe_i = v + e_i, template_j = v + f_j, v = mean
                 template over sites, iid Gaussian noise whose SD (a multiple of SD(v)) brings the
                 median off-diagonal r closest to the measured one; scored as `neural`, --draws times
  mask_jaccard   similarity = Jaccard index of the two contact masks (no response data)
Composition descriptors compare the diagonal and off-diagonal pools (distance mean and SD, centroid,
baseline SD). Each arm reports top-1, normalized rank and displacement = 0.5 - normalized rank
(0 = chance) with a p value from N_PERM = 500 permutations (simulated uniform ranks for
pool_matched). The summary gives cohort medians,
displacement ratios to `neural` and the composition descriptors (diagonal minus off-diagonal).
With fewer than MIN_COHORT scored subjects nothing is written, unless --subjects N is given.

    python3 analysis/mask_composition.py --draws 200

Writes reports/results/MASK_COMPOSITION.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

import loso as L  # noqa: E402
import propagation_operator as OP  # noqa: E402
import provenance_stamp as P  # noqa: E402
import rng_streams as RNG  # noqa: E402
from data.ccep_pipeline import CCEPSubject  # noqa: E402
from count_equalization import count_equalised_floor  # noqa: E402
from cache_contract import declare  # noqa: E402

OUT = ROOT / "reports" / "results"
DUP = {"4457/sub-1", "4457/sub-2", "4457/sub-4", "3708/sub-01"}
CUT, MIN_C, N_PERM = 40.0, 8, 500
MIN_COHORT = 80


def _r(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 4:
        return np.nan
    x, y = a[ok], b[ok]
    x, y = x - x.mean(), y - y.mean()
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    # relative guard: a vector whose centered norm is <= 1e-10 x its raw norm counts as constant
    if nx <= 1e-10 * max(np.linalg.norm(a[ok]), 1.0) or ny <= 1e-10 * max(np.linalg.norm(b[ok]), 1.0):
        return np.nan
    return float((x @ y) / (nx * ny))


def _score(S, rng):
    """Top-1, normalized rank, displacement and permutation p of a probe x template similarity
    matrix, computed as in site_decoding._score."""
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
    top1 = hits / scored.sum()
    cnt = 0
    for _ in range(N_PERM):
        perm = rng.permutation(n)
        if np.mean(argmax[scored] == perm[scored]) >= top1:
            cnt += 1
    nr = float(np.mean(ranks))
    return {"n_sites": n, "top1": top1, "top1_over_chance": top1 * n,
            "norm_rank": nr, "displacement": 0.5 - nr,
            "p": (1 + cnt) / (1 + N_PERM)}


def _frozen_sel(masks, P_raw, T_raw, rng, n):
    """Count-equalized subsample index sets sel(i, j), drawn once and reused by every arm and null draw.

    sel(i, j) has floor_n(i) contacts and depends only on the masks, which no null changes, so the
    observation and the nulls share the same subsampling. Returns (sel, floors).
    """
    sel, floors = {}, {}
    for i in range(n):
        fl = count_equalised_floor(i, masks, P_raw, T_raw, MIN_C)
        floors[i] = fl
        for j in range(n):
            both = masks[i] & masks[j] & np.isfinite(P_raw[i]) & np.isfinite(T_raw[j])
            idx = np.flatnonzero(both)
            sel[(i, j)] = rng.choice(idx, size=fl, replace=False) if len(idx) >= fl else None
    return sel, floors


def _matrix(P, T, sel, n):
    """Count-equalized similarity matrix: Pearson r of every probe-template pair on its frozen index set."""
    S = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            s = sel[(i, j)]
            if s is None:
                continue
            sub = np.zeros(P.shape[1], bool)
            sub[s] = True
            S[i, j] = _r(np.where(sub, P[i], np.nan), np.where(sub, T[j], np.nan))
    return S


def _pool_matched_score(P, T, sel, n, rng):
    """Pool-matched decoder: probe i against competitor j scores both templates on sel(i, j).

        i beats j   iff   r(P_i, T_i | sel(i,j))  >  r(P_i, T_j | sel(i,j))

    The rank of probe i is the number of competitors with r(P_i, T_j) >= r(P_i, T_i), over n - 1;
    `top1` is the fraction of probes that beat every competitor. p compares top1 with N_PERM
    simulations of uniform ranks. Costs n^2 diagonal evaluations instead of n.
    """
    ranks, beaten_by, scored_i = [], [], []
    for i in range(n):
        losses, ok_any = 0, False
        for j in range(n):
            if j == i:
                continue
            s = sel[(i, j)]
            if s is None:
                continue
            sub = np.zeros(P.shape[1], bool)
            sub[s] = True
            pj = np.where(sub, P[i], np.nan)
            r_true = _r(pj, np.where(sub, T[i], np.nan))     # diagonal on the COMPETITOR's pool
            r_comp = _r(pj, np.where(sub, T[j], np.nan))
            if not (np.isfinite(r_true) and np.isfinite(r_comp)):
                continue
            ok_any = True
            losses += int(r_comp >= r_true)
        if not ok_any:
            continue
        scored_i.append(i)
        beaten_by.append(losses)
        ranks.append(losses / (n - 1) if n > 1 else np.nan)
    if not ranks:
        return None
    beaten_by = np.array(beaten_by)
    top1 = float(np.mean(beaten_by == 0))
    # null: under exchangeable labels a probe's rank is uniform, so simulate the same statistic
    cnt = 0
    for _ in range(N_PERM):
        sim = rng.integers(0, n, size=len(beaten_by))
        if float(np.mean(sim == 0)) >= top1:
            cnt += 1
    nr = float(np.mean(ranks))
    return {"n_sites": n, "n_scored": len(ranks), "top1": top1, "top1_over_chance": top1 * n,
            "norm_rank": nr, "displacement": 0.5 - nr, "p": (1 + cnt) / (1 + N_PERM)}


def _descriptors(cs, keep, masks, sel, n):
    """Per probe, diagonal minus off-diagonal pool: distance mean and SD (also in off-diagonal SD
    units and as an SD ratio), centroid displacement and baseline SD."""
    rows = []
    for i in range(n):
        D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[keep[i]][None], axis=1)
        bsd = np.asarray(cs.baseline_sd[keep[i]], float) if cs.baseline_sd is not None else None
        d_ii = sel[(i, i)]
        if d_ii is None:
            continue
        off = [sel[(i, j)] for j in range(n) if j != i and sel[(i, j)] is not None]
        if not off:
            continue
        off_idx = np.concatenate(off)
        def stat(idx):
            dd = D[idx]
            c = cs.contact_xyz[idx].mean(axis=0)
            return (float(np.mean(dd)), float(np.std(dd)), c,
                    float(np.nanmean(bsd[idx])) if bsd is not None else np.nan)
        m_d, s_d, c_d, b_d = stat(d_ii)
        m_o, s_o, c_o, b_o = stat(off_idx)
        sd_ref = s_o if s_o > 1e-9 else 1.0
        rows.append({
            "mean_dist_diag_minus_off_mm": m_d - m_o,
            "sd_dist_diag_minus_off_mm": s_d - s_o,
            "sd_dist_ratio": s_d / sd_ref,
            "mean_dist_diff_in_off_sd": (m_d - m_o) / sd_ref,
            "centroid_displacement_mm": float(np.linalg.norm(c_d - c_o)),
            "baseline_sd_diag_minus_off": b_d - b_o,
        })
    return rows


def subject(cs, key, draws, rng_pack):
    if cs.responses_h1 is None or cs.responses_h2 is None:
        return None
    sites = np.arange(len(cs.sites))
    rel = sites[(np.isfinite(cs.reliability)) & (cs.reliability >= OP.REL_MIN)]
    if len(rel) < 6:
        return None
    H1, H2 = np.asarray(cs.responses_h1, float), np.asarray(cs.responses_h2, float)

    keep, masks = [], []
    for s in rel:
        D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[s][None], axis=1)
        m = L._valid_mask(cs, s, []) & np.isfinite(D) & (D >= CUT)
        if m.sum() < MIN_C:
            continue                                # site-level exclusion, not subject-level
        keep.append(int(s))
        masks.append(m)
    if len(keep) < 6:
        return None
    n = len(keep)

    T_raw = np.array([np.where(L._valid_mask(cs, s, []), H1[s], np.nan) for s in keep])
    P_raw = np.array([np.where(L._valid_mask(cs, s, []), H2[s], np.nan) for s in keep])

    sel, floors = _frozen_sel(masks, P_raw, T_raw, rng_pack["subsample"], n)

    neural = _score(_matrix(P_raw, T_raw, sel, n), rng_pack["permute"])
    if neural is None:
        return None
    pooled = _pool_matched_score(P_raw, T_raw, sel, n, rng_pack["chance"])

    # ---- frozen-field null ------------------------------------------------------------------
    # v is the mean template over kept sites, so it carries no site identity. The noise SD is the
    # multiple of SD(v) whose synthetic median off-diagonal r is closest to the measured one.
    v = np.nanmean(T_raw, axis=0)
    real_off = np.array([_r(np.where(np.isin(np.arange(P_raw.shape[1]), sel[(i, j)]), P_raw[i], np.nan),
                            np.where(np.isin(np.arange(P_raw.shape[1]), sel[(i, j)]), T_raw[j], np.nan))
                         for i in range(n) for j in range(n)
                         if i != j and sel[(i, j)] is not None])
    target_off = float(np.nanmedian(real_off)) if np.isfinite(real_off).any() else 0.0
    vs = float(np.nanstd(v)) if np.isfinite(v).any() else 1.0

    def synth(sigma, rng):
        e = rng.normal(0, sigma, size=T_raw.shape)
        f = rng.normal(0, sigma, size=T_raw.shape)
        Pv = np.where(np.isfinite(P_raw), v[None, :] + e, np.nan)
        Tv = np.where(np.isfinite(T_raw), v[None, :] + f, np.nan)
        return Pv, Tv

    rngc = rng_pack["bootstrap"]
    best_s, best_gap = vs, np.inf
    for mult in (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5, 4.0):
        Pv, Tv = synth(vs * mult, rngc)
        Sv = _matrix(Pv, Tv, sel, n)
        off = Sv[~np.eye(n, dtype=bool)]
        med = float(np.nanmedian(off)) if np.isfinite(off).any() else 0.0
        if abs(med - target_off) < best_gap:
            best_gap, best_s = abs(med - target_off), vs * mult

    fz = []
    for d in range(draws):
        Pv, Tv = synth(best_s, rngc)
        sc = _score(_matrix(Pv, Tv, sel, n), rng_pack["permute"])
        if sc:
            fz.append(sc)
    if not fz:
        return None

    # ---- mask-only floor -----------------------------------------------------------------
    # Jaccard index of the two masks: no response data; the diagonal is 1 by construction.
    Sj = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            inter = float((masks[i] & masks[j]).sum())
            union = float((masks[i] | masks[j]).sum())
            Sj[i, j] = inter / union if union > 0 else np.nan
    jac = _score(Sj, rng_pack["chance"])

    return {
        "n_sites": n,
        "floor_n_median": float(np.median(list(floors.values()))),
        "neural": neural,
        "pool_matched": pooled,
        "frozen_field": {
            "sigma_calibrated": best_s,
            "target_median_off_diagonal_r": target_off,
            "draws": len(fz),
            "mean_top1_over_chance": float(np.mean([x["top1_over_chance"] for x in fz])),
            "mean_displacement": float(np.mean([x["displacement"] for x in fz])),
            "p95_displacement": float(np.percentile([x["displacement"] for x in fz], 95)),
        },
        "mask_jaccard": jac,
        "descriptors": _descriptors(cs, keep, masks, sel, n),
    }


def main():
    declare("cache_main", script="mask_composition.py")  # records the cache this script's outputs come from
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--subjects", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    caches = [(ds, p) for ds in L.DATASETS
              for p in sorted((L.PROCESSED / ds).glob("sub-*.npz"))]
    if args.subjects:
        caches = caches[:args.subjects]

    res, t0 = {}, time.time()
    for i, (ds, p) in enumerate(caches):
        key = f"{ds[-4:]}/{p.stem}"
        if key in DUP:
            continue
        res[key] = subject(CCEPSubject.load(str(p)), key, args.draws, RNG.streams(key))
        if (i + 1) % 5 == 0:
            print(f"  [comp] {i+1}/{len(caches)} {time.time()-t0:.0f}s", flush=True)

    rows = {k: v for k, v in res.items() if v}
    if not args.subjects and len(rows) < MIN_COHORT:
        raise SystemExit(f"Only {len(rows)} subjects scored (expected >= {MIN_COHORT}), "
                         f"cache={L.PROCESSED}; nothing written.")

    def med(f):
        v = [f(r) for r in rows.values()]
        v = [x for x in v if x is not None and np.isfinite(x)]
        return float(np.median(v)) if v else None

    neural_disp = med(lambda r: r["neural"]["displacement"])
    fz_disp = med(lambda r: r["frozen_field"]["mean_displacement"])
    jac_disp = med(lambda r: r["mask_jaccard"]["displacement"] if r["mask_jaccard"] else None)
    pm_disp = med(lambda r: r["pool_matched"]["displacement"] if r["pool_matched"] else None)

    def ratio(x):
        return (x / neural_disp) if (x is not None and neural_disp not in (None, 0)) else None

    fz_ratio, jac_ratio = ratio(fz_disp), ratio(jac_disp)

    desc = [d for r in rows.values() for d in r["descriptors"]]
    dsum = {}
    if desc:
        for k in desc[0]:
            v = np.array([d[k] for d in desc], float)
            v = v[np.isfinite(v)]
            dsum[k] = {"median": float(np.median(v)), "q25": float(np.percentile(v, 25)),
                       "q75": float(np.percentile(v, 75)), "n": int(v.size)}


    doc = {
        "_design": {
            "metric": "displacement_ratio_to_neural",
            "_displacement_convention": "displacement = 0.5 - normalized rank; 0 is chance and "
                                        "larger is better decoding. A ratio is an arm's "
                                        "displacement divided by the neural decoder's.",
            "frozen_field_design": "v = mean template over kept sites (site-invariant); probe = "
                                   "v + iid noise, template = v + iid noise; the scorer, the masks, "
                                   "floor_n and the frozen sel(i,j) index sets are unchanged, so "
                                   "the only site-specific information is which contacts were drawn.",
            "frozen_sel_rationale": "sel(i,j) depends only on the masks, which no null changes, so "
                                    "it is drawn once and shared; the null and the observation "
                                    "carry the same subsampling noise.",
        },
        "n_subjects": len(rows),
        "draws": args.draws,
        "cut_mm": CUT,
        "medians": {
            "neural_displacement": neural_disp,
            "frozen_field_displacement": fz_disp,
            "mask_jaccard_displacement": jac_disp,
            "pool_matched_displacement": pm_disp,
            "neural_top1_over_chance": med(lambda r: r["neural"]["top1_over_chance"]),
            "pool_matched_top1_over_chance": med(
                lambda r: r["pool_matched"]["top1_over_chance"] if r["pool_matched"] else None),
            "frozen_field_top1_over_chance": med(
                lambda r: r["frozen_field"]["mean_top1_over_chance"]),
            "mask_jaccard_top1_over_chance": med(
                lambda r: r["mask_jaccard"]["top1_over_chance"] if r["mask_jaccard"] else None),
        },
        "displacement_ratio_to_neural": {
            "frozen_field_composition": fz_ratio,
            "mask_jaccard": jac_ratio,
            "pool_matched": ratio(pm_disp),
        },
        "composition_descriptors": dsum,
        "per_subject": rows,
        "provenance": P.provenance(__file__, n_loaded=len(caches), n_scored=len(rows),
                                   cache=L.PROCESSED),
    }
    (OUT / "MASK_COMPOSITION.json").write_text(json.dumps(doc, indent=2))

    print(f"\n  n = {len(rows)} subjects, {args.draws} frozen-field draws, cut {CUT:.0f} mm\n")
    print(f"  {'arm':26s} {'displacement':>13s} {'xchance':>9s} {'ratio to neural':>16s}")
    for nm, dsp, ch in (("neural (count-equalised)", neural_disp,
                         doc['medians']['neural_top1_over_chance']),
                        ("pool-matched", pm_disp, doc['medians']['pool_matched_top1_over_chance']),
                        ("FROZEN-FIELD null", fz_disp,
                         doc['medians']['frozen_field_top1_over_chance']),
                        ("mask_jaccard floor", jac_disp,
                         doc['medians']['mask_jaccard_top1_over_chance'])):
        rr = ratio(dsp)
        print(f"  {nm:26s} {(dsp if dsp is not None else float('nan')):>13.4f} "
              f"{(ch if ch is not None else float('nan')):>9.2f} "
              f"{(rr if rr is not None else float('nan')):>16.4f}")
    print(f"\n  composition descriptors (diagonal minus off-diagonal):")
    for k, v in dsum.items():
        print(f"    {k:34s} {v['median']:+9.4f}  [{v['q25']:+.3f}, {v['q75']:+.3f}]")
    print(f"\n-> {OUT / 'MASK_COMPOSITION.json'}")


if __name__ == "__main__":
    main()
