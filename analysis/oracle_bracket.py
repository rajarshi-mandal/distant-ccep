#!/usr/bin/env python
"""Oracle bracket: every configuration of each arm's grid scored, untuned, on the outer folds.

Condition: training sites that share a stimulating contact with the held-out pair, or whose
stimulating-pair midpoint is within 20 mm of it, are removed from the outer training set; cuts
0 / 40 / 60 mm. For each arm, every single configuration of its --equalised 0 grid is scored on
the outer folds. The best configuration chosen on the outer folds is an upper bound on what an
inner-loop tuner can reach with that grid:

  per-patient oracle   best configuration for each patient separately
  cohort oracle        one configuration for the whole cohort (best cohort mean over the
                       configurations scored in every patient)

Grids: operator sigma {5,10,15,20,30,50} x alpha {0,.25,.5,.75,1} x steps {0..3} x mode
{symmetric, forward} (192); combo_oldmask sigma {5..50} x tau {8,15,25,40,70,1e9} x beta {0..2}
(216); distance sigma {5,...,150} (10). Predictions follow the --equalised 0 builders
(propagation_operator._build_operator, plain Gaussian seed; neighbor interpolation standardized
and residualized on the full valid mask; log-domain Gaussian for distance); folds failing
model_comparison._usable are dropped. Compared, paired over patients, with the inner-loop-tuned
values of inner_blocked_cv.py (CCEP_EQUALIZED=0, contact_R20_inner). This script sets
CCEP_EQUALIZED=0 itself.

    python3 analysis/oracle_bracket.py
      -> reports/results/ORACLE_BRACKET.json, ORACLE_BRACKET_per_subject.json
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time
from pathlib import Path

os.environ["CCEP_EQUALIZED"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import shared_utils as C  # noqa: E402
import scoring_harness as K  # noqa: E402
import blocked_cv as BCV  # noqa: E402

CMP, L, OP = K.CMP, K.L, K.OP
CUTS = [0.0, 40.0, 60.0]
FLT = BCV.make_filter(20.0)
DIST_GRID = [5, 10, 15, 20, 30, 50, 75, 100, 125, 150]
OUT = C.RESULTS_DIR / "ORACLE_BRACKET.json"
OP_CFG = [(sg, al, k, md) for md in OP.MODE_GRID for sg in OP.SIGMA_GRID for k in OP.STEP_GRID
          for al in (OP.ALPHA_GRID if k else [0.0])]
CB_CFG = list(itertools.product(L.SIGMA_GRID, L.TAU_GRID, L.BETA_GRID))


def job(args):
    ds, sub = args
    cs = K.load(ds, sub)
    sites = np.arange(len(cs.sites))
    keep = sites[(np.isfinite(cs.reliability)) & (cs.reliability >= OP.REL_MIN)]
    if len(keep) < 6:
        return f"{ds[-4:]}/{sub}", None
    acc = {c: {"op": {k: [] for k in OP_CFG}, "combo": {k: [] for k in CB_CFG},
               "dist": {k: [] for k in DIST_GRID}, "wm": []} for c in ("0", "40", "60")}
    for test_i in keep:
        train = FLT(cs, int(test_i), [int(t) for t in keep if t != test_i])
        tgt = np.asarray(cs.responses[test_i], float)
        base = L._valid_mask(cs, test_i, train)
        D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[test_i][None], axis=1)
        ms = {str(int(c)): base & np.isfinite(D) & (D >= c) for c in CUTS}
        ms = {c: m for c, m in ms.items() if m.sum() >= K.MIN_C}
        if not ms:
            continue

        def score(pred, c):
            m = ms[c]
            return L.topo_r(pred, tgt, m) if CMP._usable(pred, m) else None
        # operator
        for md in OP.MODE_GRID:
            Pm = OP._build_operator(cs, train, md)
            for sg in OP.SIGMA_GRID:
                seed = np.exp(-(D ** 2) / (2 * sg ** 2))
                pw, cur = [], seed.astype(float).copy()
                for _ in range(max(OP.STEP_GRID)):
                    cur = Pm @ np.nan_to_num(cur)
                    pw.append(cur)
                for k in OP.STEP_GRID:
                    for al in (OP.ALPHA_GRID if k else [0.0]):
                        y = seed.astype(float).copy()
                        for t in range(k):
                            y = y + al * pw[t]
                        for c in ms:
                            r = score(y, c)
                            if r is not None:
                                acc[c]["op"][(sg, al, k, md)].append(r)
        # combo_oldmask
        for sg in L.SIGMA_GRID:
            loc = L.predict_distance(cs, test_i, sg)
            zl = np.nan_to_num(L._z(loc, base))
            for tau in L.TAU_GRID:
                knn = L.predict_stim_knn(cs, test_i, train, tau)
                zr = np.nan_to_num(L._z(L._resid(knn, loc, base), base))
                for b in L.BETA_GRID:
                    y = zl + b * zr
                    for c in ms:
                        r = score(y, c)
                        if r is not None:
                            acc[c]["combo"][(sg, tau, b)].append(r)
        for sg in DIST_GRID:
            y = CMP._log_gauss(D, sg)
            for c in ms:
                r = score(y, c)
                if r is not None:
                    acc[c]["dist"][sg].append(r)
        wm = np.nanmean(np.asarray(cs.responses, float)[list(train)], axis=0)
        for c in ms:
            r = score(wm, c)
            if r is not None:
                acc[c]["wm"].append(r)
    out = {}
    for c, a in acc.items():
        o = {}
        for m in ("op", "combo", "dist"):
            means = {str(k): float(np.nanmean(v)) for k, v in a[m].items() if v}
            o[m] = means
        o["wm"] = float(np.nanmean(a["wm"])) if a["wm"] else None
        out[c] = o
    return f"{ds[-4:]}/{sub}", out


def main():
    t0 = time.time()
    jobs = K.cohort_jobs()
    jobs.sort(key=lambda j: -(C.CACHES["cache_main"] / j[0] / f"{j[1]}.npz").stat().st_size)
    rows = {k: v for k, v in K.run_pool(job, jobs) if v}
    p1b = json.loads((C.RESULTS_DIR / "INNER_BLOCKED_CV_unequalized_per_subject.json").read_text())["rows"]
    res = {}
    for c in ("0", "40", "60"):
        per = {k: v[c] for k, v in rows.items() if v.get(c) and v[c]["op"]}
        d = {"n": len(per)}
        for m, arm in (("op", "operator_v2"), ("combo", "combo_oldmask"), ("dist", "distance_retuned")):
            pat = {k: max(v[m].values()) for k, v in per.items() if v[m]}
            cfgs = set.intersection(*[set(v[m]) for v in per.values() if v[m]])
            coh_means = {cf: float(np.mean([per[k][m][cf] for k in per])) for cf in cfgs}
            best = max(coh_means, key=coh_means.get) if coh_means else None
            tuned = {k: ((p1b.get(k) or {}).get("contact_R20_inner") or {}).get(c, {}).get(arm) for k in per}
            d[arm] = {"per_patient_oracle_mean": C.nanmean(pat.values()),
                      "cohort_oracle_config": best, "cohort_oracle_mean": coh_means.get(best),
                      "n_configs_common": len(cfgs),
                      "tuned_mean": C.nanmean(tuned.values()),
                      "per_patient_oracle_minus_tuned": C.paired_summary(pat, tuned),
                      "cohort_oracle_minus_tuned": C.paired_summary({k: per[k][m].get(best) for k in per}, tuned)}
        d["within_mean"] = {"mean": C.nanmean([v["wm"] for v in per.values()])}
        for a1, a2 in (("op", "combo"),):
            pa = {k: max(v[a1].values()) for k, v in per.items() if v[a1]}
            pb = {k: max(v[a2].values()) for k, v in per.items() if v[a2]}
            d["per_patient_oracle_operator_minus_combo"] = C.paired_summary(pa, pb)
        res[c] = d
    doc = C.provenance(__file__, "oracle bracket under contact + R20 exclusion -- each model's best "
                       "single configuration chosen on the outer folds (per patient, and one "
                       "for the cohort), against its inner-loop-tuned value (inner_blocked_cv.py, "
                       "unequalized budget).",
                       [C.CACHES["cache_main"]], len(rows), extra={"wall_s": round(time.time() - t0, 1),
                                                                    "n_operator_configs": len(OP_CFG),
                                                                    "n_combo_configs": len(CB_CFG)})
    doc["results"] = res
    C.jdump(OUT, doc)
    C.jdump(C.RESULTS_DIR / "ORACLE_BRACKET_per_subject.json", {"_what": "per-patient mean r per configuration",
                                                       "rows": rows})
    print(f"-> {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
