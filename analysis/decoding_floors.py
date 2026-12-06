#!/usr/bin/env python
"""Decoding floors: site decoding with templates that carry no site-specific neural response.

Every arm uses the same sites (reliable sites; a patient is used only if each has at least 8 contacts
>= 40 mm from the stimulated pair), the same per-site mask, the same probes (the neural second-half
maps) and the same scoring; only the template changes:
  neural                      first-half N1 map (the reference decoder).
  baseline_sd                 pre-stimulus baseline SD per site and contact (no evoked response).
  geometry                    -D, minus each contact's distance from the stimulated pair (response
                              amplitude falls with distance).
  geometry_trivial_selfmatch  geometry templates matched against geometry probes; trivially perfect,
                              shown for reference.
  mask_jaccard                similarity = Jaccard overlap of the two sites' masks, values unused
                              (Pearson r of a constant in-mask vector is undefined).
Similarity is Pearson r over contacts finite in both vectors (at least 8). Per arm: top-1, mean
normalized rank, chance (1/n), top-1 / chance, top-1 relative to the neural arm, and a
label-permutation p-value (1000 permutations; one rng per patient, seeded with crc32(subject +
CCEP_SEED_SALT)).
Cohort values are medians over patients, re-released duplicate recordings excluded.

The cross_subject entry sorts patients by site count, pairs them consecutively and scores the first
20 pairs (the smallest montages): probes from patient A (second half) against templates from patient B
(first half), truncated to the smaller site and contact counts and aligned by index, with no mask,
distance cut or reliability filter (cross_patient_floor.py computes the masked version).

Output: reports/results/FLOORS.json and floors_per_subject.json (with --reuse, the latter is
re-aggregated without recomputing).

    CCEP_PROCESSED=data/cache_main CCEP_CE_DRAWS=50 python3 analysis/decoding_floors.py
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
from provenance_stamp import provenance  # noqa: E402
from cache_contract import declare  # noqa: E402

# Appended to the per-patient seed (empty by default); a different value re-draws the permutations.
SEED_SALT = os.environ.get("CCEP_SEED_SALT", "")

OUT = ROOT / "reports" / "results"
DUP = {"4457/sub-1", "4457/sub-2", "4457/sub-4", "3708/sub-01"}
CUT = 40.0
N_PERM = 1000
MIN_CONTACTS = 8
ARMS = ["neural", "baseline_sd", "geometry", "geometry_trivial_selfmatch", "mask_jaccard"]


def _top1_from_sim(S):
    """Top-1 accuracy and mean normalized rank from a probe x template similarity matrix."""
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
    return {"top1": hits / len(ranks), "mean_norm_rank": float(np.mean(ranks)),
            "n_scored": len(ranks), "chance_top1": 1.0 / n}


def _corr_sim(P, T):
    """Probe x template Pearson similarity over contacts finite in both (at least MIN_CONTACTS)."""
    n, m = P.shape[0], T.shape[0]
    S = np.full((n, m), np.nan)
    for i in range(n):
        a = P[i]
        fa = np.isfinite(a)
        for j in range(m):
            b = T[j]
            ok = fa & np.isfinite(b)
            if ok.sum() < MIN_CONTACTS:
                continue
            x, y = a[ok], b[ok]
            if np.std(x) < 1e-12 or np.std(y) < 1e-12:
                continue
            S[i, j] = np.corrcoef(x, y)[0, 1]
    return S


def _jaccard_sim(masks):
    """Site x site Jaccard overlap of the masks."""
    n = len(masks)
    S = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            u = (masks[i] | masks[j]).sum()
            if u:
                S[i, j] = (masks[i] & masks[j]).sum() / u
    return S


def _perm_p(S, observed_top1, rng):
    """Label-permutation p-value for top-1, (1 + c) / (1 + N_PERM). All labels are permuted, so
    acquisition blocks are not preserved (block_null.py tests that)."""
    n = S.shape[0]
    cnt = 0
    argmax = np.array([np.argmax(np.where(np.isfinite(S[i]), S[i], -np.inf)) for i in range(n)])
    for _ in range(N_PERM):
        perm = rng.permutation(n)
        if np.mean(argmax == perm) >= observed_top1:
            cnt += 1
    return (1 + cnt) / (1 + N_PERM)          # never exactly zero


def subject(cs, key):
    if cs.responses_h1 is None or cs.responses_h2 is None:
        return None
    sites = np.arange(len(cs.sites))
    keep = sites[(np.isfinite(cs.reliability)) & (cs.reliability >= OP.REL_MIN)]
    if len(keep) < 6:
        return None
    H1 = np.asarray(cs.responses_h1, float)
    H2 = np.asarray(cs.responses_h2, float)
    BSD = np.asarray(cs.baseline_sd, float) if getattr(cs, "baseline_sd", None) is not None else None

    T_neu, T_bsd, T_geo, P_neu, masks = [], [], [], [], []
    for s in keep:
        train = [int(t) for t in keep if t != s]
        base = L._valid_mask(cs, s, train)
        D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[s][None], axis=1)
        m = base & np.isfinite(D) & (D >= CUT)
        if m.sum() < MIN_CONTACTS:
            return None                       # identical site set across every arm
        T_neu.append(np.where(m, H1[s], np.nan))
        P_neu.append(np.where(m, H2[s], np.nan))
        T_geo.append(np.where(m, -D, np.nan))          # amplitude falls with distance
        T_bsd.append(np.where(m, BSD[s], np.nan) if BSD is not None else np.full(m.shape, np.nan))
        masks.append(m)
    if len(T_neu) < 6:
        return None
    T_neu, P_neu = np.array(T_neu), np.array(P_neu)
    T_geo, T_bsd = np.array(T_geo), np.array(T_bsd)

    # One rng per patient, consumed by the five arms' permutation nulls in the order listed below.
    rng = np.random.default_rng(zlib.crc32((key + SEED_SALT).encode()))  # per patient
    out = {}
    for arm, S in (("neural", _corr_sim(P_neu, T_neu)),
                   ("baseline_sd", _corr_sim(P_neu, T_bsd)),
                   ("geometry", _corr_sim(P_neu, T_geo)),
                   ("geometry_trivial_selfmatch", _corr_sim(T_geo, T_geo)),
                   ("mask_jaccard", _jaccard_sim(masks))):
        r = _top1_from_sim(S)
        if r is None:
            out[arm] = None
            continue
        r["top1_over_chance"] = r["top1"] / r["chance_top1"]
        r["p_perm_label_only"] = _perm_p(S, r["top1"], rng)
        out[arm] = r
    if out.get("neural") and out["neural"]["top1"] > 0:
        for arm in ("baseline_sd", "geometry", "mask_jaccard"):
            if out.get(arm):
                out[arm]["ratio_to_neural"] = out[arm]["top1"] / out["neural"]["top1"]
    out["_n_sites"] = int(len(T_neu))
    return out


def main():
    declare("cache_main", script="decoding_floors.py")  # valid caches
    OUT.mkdir(parents=True, exist_ok=True)
    ck = OUT / ".floors.ckpt.json"
    res = json.loads(ck.read_text()) if ck.exists() else {}
    keep_f = OUT / "floors_per_subject.json"
    if not res and "--reuse" in sys.argv and keep_f.exists():
        res = json.loads(keep_f.read_text())
        print(f"  [reuse] {len(res)} subjects - re-aggregating, no recompute")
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
            print(f"  [floors] {i+1}/{len(caches)} {time.time()-t0:.0f}s", flush=True)

    rows = {k: v for k, v in res.items() if v and k not in DUP}

    # --- cross-subject arm: probes from A against templates from B; patients sorted by site count
    # and paired consecutively
    xs = []
    sized = sorted(rows, key=lambda k: rows[k]["_n_sites"])
    for a, b in zip(sized[::2], sized[1::2]):
        na, nb = rows[a]["_n_sites"], rows[b]["_n_sites"]
        n = min(na, nb)
        if n < 6:
            continue
        xs.append({"pair": [a, b], "n": n, "chance_top1": 1.0 / n})
    # per-patient matrices are not stored, so the paired patients are reloaded from the cache
    cross = []
    loaded = {}
    for rec in xs[:20]:                      # first 20 pairs (smallest site counts)
        a, b = rec["pair"]
        for k in (a, b):
            if k not in loaded:
                ds, st = k.split("/")
                loaded[k] = CCEPSubject.load(str(next((L.PROCESSED / f"ds00{ds}").glob(f"{st}.npz"))))
        A, B = loaded[a], loaded[b]
        n = rec["n"]
        PA = np.asarray(A.responses_h2, float)[:n]
        TB = np.asarray(B.responses_h1, float)[:n]
        c = min(PA.shape[1], TB.shape[1])
        S = _corr_sim(PA[:, :c], TB[:, :c])
        r = _top1_from_sim(S)
        if r:
            r["top1_over_chance"] = r["top1"] / r["chance_top1"]
            r["pair"] = [a, b]
            cross.append(r)

    def agg(arm, key):
        a = np.array([rows[k][arm][key] for k in rows
                      if rows[k].get(arm) and rows[k][arm].get(key) is not None], float)
        return float(np.median(a)) if a.size else None

    summary = {
        "_probe_is_always_neural": "every arm decodes the same neural second-half probes; only the "
                                   "template changes. geometry_trivial_selfmatch matches geometry "
                                   "templates against geometry probes and is trivially perfect.",
        "n_subjects": len(rows), "cut_mm": CUT, "n_perm": N_PERM,
        "arms": {}, "cross_subject": {},
    }
    for arm in ARMS:
        summary["arms"][arm] = {
            "n_subjects": sum(1 for k in rows if rows[k].get(arm)),
            "median_top1": agg(arm, "top1"),
            "median_chance": agg(arm, "chance_top1"),
            "median_top1_over_chance": agg(arm, "top1_over_chance"),
            "median_norm_rank": agg(arm, "mean_norm_rank"),
            "median_ratio_to_neural": agg(arm, "ratio_to_neural"),
            "frac_patients_p_lt_0.05": float(np.mean(
                [rows[k][arm]["p_perm_label_only"] < 0.05 for k in rows if rows[k].get(arm)])),
        }
    if cross:
        summary["cross_subject"] = {
            "n_pairs": len(cross),
            "median_top1": float(np.median([c["top1"] for c in cross])),
            "median_chance": float(np.median([c["chance_top1"] for c in cross])),
            "median_top1_over_chance": float(np.median([c["top1_over_chance"] for c in cross])),
            "_note": "first 20 pairs of patients sorted by site count; montages truncated to the "
                     "smaller site and contact count and aligned by index, which carries no "
                     "correspondence across patients. No mask, distance cut or reliability filter.",
        }
    summary["_provenance"] = provenance(__file__, n_loaded=len(res), n_scored=len(rows),
                                        seeds={"per_subject": "crc32(subject)"}, cache=L.PROCESSED)
    (OUT / "FLOORS.json").write_text(json.dumps(summary, indent=1))

    print(f"\n=== decoding floors, n={summary['n_subjects']} patients, >={CUT:.0f} mm ===")
    print(f"  {'arm':30s} {'top1':>7s} {'chance':>7s} {'xchance':>8s} {'ratio/neural':>13s} "
          f"{'normrank':>9s}")
    for arm in ARMS:
        a = summary["arms"][arm]
        if a["median_top1"] is None:
            print(f"  {arm:30s}  not evaluable")
            continue
        rr = a["median_ratio_to_neural"]
        print(f"  {arm:30s} {a['median_top1']:7.3f} {a['median_chance']:7.3f} "
              f"{a['median_top1_over_chance']:8.1f} "
              f"{(f'{rr:.3f}' if rr is not None else '  —'):>13s} {a['median_norm_rank']:9.3f}")
    if cross:
        c = summary["cross_subject"]
        print(f"\n  cross-subject ({c['n_pairs']} pairs): top1 {c['median_top1']:.3f} vs chance "
              f"{c['median_chance']:.3f} = {c['median_top1_over_chance']:.2f}x")
    ck.replace(keep_f)


if __name__ == "__main__":
    main()
