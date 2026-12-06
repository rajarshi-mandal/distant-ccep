#!/usr/bin/env python
"""Reliability ceiling for distant contacts, per distance bin.

For each reliable site, the first- and second-half maps are correlated over valid contacts
(stimulating pair excluded, at least 4 contacts finite in both halves) in three distance bins: 0-20,
20-40 and >= 40 mm. Correlations are averaged over sites within a patient and then over patients
(re-released duplicates excluded) to give r. Three ceiling conventions are reported per bin:
  half_split      r = corr(h1, h2): reliability of a half-length measurement.
  spearman_brown  2r / (1 + r): reliability of the full-length (all-trial) measurement.
  max_attainable  sqrt(spearman_brown): under y = t + e, corr(t, y) = sqrt(rho), so this is the
                  largest correlation any predictor can have with the observed full-length map.
mean_frac_contacts is the mean fraction of a site's valid contacts that falls in the bin.

The neighbor-interpolation score at D0 = 40 mm is read from MODEL_LADDER.json
(cuts.40.arm_means.combo_oldmask: both terms standardized on all valid contacts), recorded with that
file's sha256 and n_subjects, and divided by each far-bin ceiling (far_field_realised_fraction).
Run after model_ladder.py.

Output: reports/results/RELIABILITY_CEILING.json.

    CCEP_PROCESSED=data/cache_main CCEP_CE_DRAWS=50 python3 analysis/reliability_ceiling.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

import loso as L  # noqa: E402
from provenance_stamp import provenance  # noqa: E402
import propagation_operator as OP  # noqa: E402
from data.ccep_pipeline import CCEPSubject  # noqa: E402
from cache_contract import declare  # noqa: E402

OUT = ROOT / "reports" / "results"
DUP = {"4457/sub-1", "4457/sub-2", "4457/sub-4", "3708/sub-01"}
BINS = [(0, 20), (20, 40), (40, 1e9)]
NAMES = ["near(0-20)", "mid(20-40)", "far(40+)"]


def subject(cs):
    """Per bin: mean over reliable sites of corr(h1, h2) and of the bin's share of valid contacts."""
    if cs.responses_h1 is None or cs.responses_h2 is None:
        return None
    sites = np.arange(len(cs.sites))
    keep = sites[(np.isfinite(cs.reliability)) & (cs.reliability >= OP.REL_MIN)]
    if len(keep) < 6:
        return None
    H1, H2 = np.asarray(cs.responses_h1, float), np.asarray(cs.responses_h2, float)
    per_bin = {n: [] for n in NAMES}
    frac = {n: [] for n in NAMES}
    for s in keep:
        train = [int(t) for t in keep if t != s]
        m0 = L._valid_mask(cs, s, train)
        D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[s][None], axis=1)
        for (lo, hi), n in zip(BINS, NAMES):
            b = m0 & np.isfinite(D) & (D >= lo) & (D < hi) & np.isfinite(H1[s]) & np.isfinite(H2[s])
            if b.sum() < 4:
                continue
            a, c = H1[s][b], H2[s][b]
            if np.std(a) < 1e-12 or np.std(c) < 1e-12:
                continue
            per_bin[n].append(float(np.corrcoef(a, c)[0, 1]))
            frac[n].append(float(b.sum() / max(m0.sum(), 1)))
    out = {n: (float(np.nanmean(v)) if v else None) for n, v in per_bin.items()}
    out["_frac"] = {n: (float(np.nanmean(v)) if v else None) for n, v in frac.items()}
    return out


def main():
    declare("cache_main", script="reliability_ceiling.py")  # cache these results are valid for
    OUT.mkdir(parents=True, exist_ok=True)
    ck = OUT / ".ceiling.ckpt.json"
    res = json.loads(ck.read_text()) if ck.exists() else {}
    caches = [(ds, p) for ds in L.DATASETS
              for p in sorted((L.PROCESSED / ds).glob("sub-*.npz"))]
    t0 = time.time()
    for i, (ds, p) in enumerate(caches):
        key = f"{ds[-4:]}/{p.stem}"
        if key in res:
            continue
        res[key] = subject(CCEPSubject.load(str(p)))
        ck.write_text(json.dumps(res))
        if (i + 1) % 20 == 0:
            print(f"  [ceiling] {i+1}/{len(caches)} {time.time()-t0:.0f}s", flush=True)
    rows = {k: v for k, v in res.items() if v and k not in DUP}

    # Neighbor-interpolation cohort mean r at D0 = 40 mm from MODEL_LADDER.json. `combo_oldmask`
    # standardizes both terms on all valid contacts (`combo` in the same file standardizes them on the
    # scored >= 40 mm contacts). The file's sha256 and n_subjects are recorded with it.
    import hashlib
    combo_far, arm2_sha, arm2_n = None, None, None
    arm2 = ROOT / "reports" / "results" / "MODEL_LADDER.json"
    if arm2.exists():
        raw = arm2.read_bytes()
        arm2_sha = hashlib.sha256(raw).hexdigest()
        a = json.loads(raw)
        arm2_n = a.get("n_subjects")
        combo_far = a.get("cuts", {}).get("40", {}).get("arm_means", {}).get("combo_oldmask")

    out = {"n_subjects": len(rows),
           "combo_far_field": combo_far,
           "_numerator_source": {"artefact": "reports/results/MODEL_LADDER.json",
                                 "key": "cuts.40.arm_means.combo_oldmask",
                                 "sha256": arm2_sha, "n_subjects": arm2_n},
           "_cohorts_match": bool(arm2_n == len(rows)),
           "bins": {}}
    for n in NAMES:
        v = [r[n] for r in rows.values() if r.get(n) is not None]
        if not v:
            continue
        r = float(np.mean(v))
        sb = 2 * r / (1 + r) if r > -1 else np.nan
        out["bins"][n] = {
            "n_subjects": len(v),
            "mean_frac_contacts": float(np.mean([r_["_frac"][n] for r_ in rows.values()
                                                 if r_.get("_frac", {}).get(n) is not None])),
            "half_split": r,
            "spearman_brown": float(sb),
            "max_attainable": float(np.sqrt(sb)) if np.isfinite(sb) and sb > 0 else None,
        }
    far = out["bins"].get("far(40+)")
    if far and combo_far:
        out["far_field_realised_fraction"] = {
            "vs_half_split": combo_far / far["half_split"],
            "vs_spearman_brown": combo_far / far["spearman_brown"],
            "vs_max_attainable": combo_far / far["max_attainable"],
        }
        out["_recommendation"] = (
            "max_attainable = sqrt(2r/(1+r)) is the largest correlation any predictor can have with "
            "the observed full-length map, the target a held-out r is scored against; half_split is "
            "the reliability of a half-length measurement.")
    out["_provenance"] = provenance(__file__, n_loaded=len(rows), n_scored=len(rows),
                                    seeds={}, cache=L.PROCESSED)
    (OUT / "RELIABILITY_CEILING.json").write_text(json.dumps(out, indent=1))

    print(f"\n=== far-field ceiling, n={out['n_subjects']} patients ===")
    print(f"  {'bin':14s} {'%contacts':>10s} {'half_split':>11s} {'spearman_brown':>15s} "
          f"{'max_attainable':>15s}")
    for n, b in out["bins"].items():
        print(f"  {n:14s} {b['mean_frac_contacts']*100:9.0f}% {b['half_split']:11.3f} "
              f"{b['spearman_brown']:15.3f} {b['max_attainable']:15.3f}")
    if "far_field_realised_fraction" in out:
        f = out["far_field_realised_fraction"]
        print(f"\n  neighbor interpolation beyond 40 mm = {combo_far:.4f} (MODEL_LADDER.json)")
        print(f"    vs half_split      {f['vs_half_split']*100:5.0f}%")
        print(f"    vs spearman_brown  {f['vs_spearman_brown']*100:5.0f}%")
        print(f"    vs max_attainable  {f['vs_max_attainable']*100:5.0f}%")
    ck.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
