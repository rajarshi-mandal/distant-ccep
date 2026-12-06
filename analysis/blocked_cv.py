#!/usr/bin/env python
"""LOSO model comparison with contact-sharing and +R mm blocking of the outer training set.

For each held-out site, every training site that shares a stimulating contact with the held-out
pair is removed from the training set; the reduced set is what the arm builders receive as `train`,
so it applies to every arm and all of its inner-loop tuning. Conditions: standard (no removal),
contact (contact-sharing sites removed), contact_R10 / contact_R20 (also every training site whose
stimulating-pair midpoint lies within 10 / 20 mm of the held-out midpoint). Contact sharing is
judged by contact index or label, so the held-out site's opposite-polarity twin (X-Y vs Y-X) is
also removed.

Everything else follows model_comparison.py: same patients, folds, grids and inner loops, scored by
Pearson r over contacts at or beyond each cut (0 / 40 / 60 mm) with the held-out pair excluded.
Arms (model_comparison builders): propagation operator, combo_oldmask (neighbor interpolation),
within_mean (site-invariant mean map), distance_retuned (Gaussian distance kernel).
Inner folds are leave-one-out over the reduced training set; an inner-test site's own
contact-sharing sites are not removed (see inner_blocked_cv.py). Results are pooled and split by
twin status (ds004080 patients with >= 50% of sites in an X-Y / Y-X pair) and by the twin list in
shared_utils.COORD_TWINS; blocked minus standard is paired over patients per arm and cut.

CCEP_EQUALIZED=1 (default) uses the equalized tuning budget (model_comparison --equalised 1);
CCEP_EQUALIZED=0 uses the --equalised 0 builders, and output file names carry the TAG suffix.
An optional argument N limits the run to the first N patients.

    CCEP_EQUALIZED=1 python3 analysis/blocked_cv.py
    CCEP_EQUALIZED=0 python3 analysis/blocked_cv.py
      -> reports/results/BLOCKED_CV{TAG}.json, BLOCKED_CV{TAG}_per_subject.json,
         blocked_cv_hyperparams_per_fold{TAG}.json
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import shared_utils as C  # noqa: E402
import scoring_harness as K  # noqa: E402

ARMS = ["operator_v2", "combo_oldmask", "within_mean", "distance_retuned"]
# CCEP_EQUALIZED=0 -> model_comparison --equalised 0 builders (the operator's 192-point inner loop
# on the full valid mask, distance grid 5..150 mm), with TAG appended to output names.
import os  # noqa: E402
EQ = os.environ.get("CCEP_EQUALIZED", "1") != "0"
TAG = "" if EQ else "_unequalized"
OUT = C.RESULTS_DIR / f"BLOCKED_CV{TAG}.json"
OUT_PS = C.RESULTS_DIR / f"BLOCKED_CV{TAG}_per_subject.json"
# with CCEP_EQUALIZED=0 the standard condition runs all nine model_comparison arms; it is the
# as-acquired reference used by bipolar_comparison.py
STD_ARMS = ARMS if EQ else K.CMP.ARMS


def make_filter(R):
    def f(cs, test_i, train):
        keep = []
        for t in train:
            if C.shares_contact(cs, test_i, t):
                continue
            if R is not None:
                d = float(np.linalg.norm(cs.stim_xyz[t] - cs.stim_xyz[test_i]))
                if np.isfinite(d) and d < R:
                    continue
            keep.append(t)
        return keep
    return f


CONDITIONS = {"standard": None, "contact": make_filter(None),
              "contact_R10": make_filter(10.0), "contact_R20": make_filter(20.0)}


def job(args):
    ds, sub = args
    cs = K.load(ds, sub)
    out = {"key": f"{ds[-4:]}/{sub}"}
    tw = C.twin_pairs(cs.sites)
    out["n_sites"] = len(cs.sites)
    out["n_twin_pairs"] = len(tw)
    out["_hyper"] = {}
    for name, flt in CONDITIONS.items():
        log = []
        K.reset_memo()
        arms = STD_ARMS if name == "standard" else ARMS
        out[name] = K.eval_generic(cs, K.instrumented(arms, EQ, log), train_filter=flt,
                                   equalised=EQ)
        out["_hyper"][name] = log
    return out


def main():
    t0 = time.time()
    jobs = K.cohort_jobs()
    if len(sys.argv) > 1:
        jobs = jobs[: int(sys.argv[1])]
    jobs.sort(key=lambda j: -(C.CACHES["cache_main"] / j[0] / f"{j[1]}.npz").stat().st_size)
    rows = {r["key"]: r for r in K.run_pool(job, jobs)}
    twin = sorted(k for k, r in rows.items()
                  if k.startswith("4080") and r["n_sites"] and 2 * r["n_twin_pairs"] / r["n_sites"] >= 0.5)
    groups = {"pooled": None, "twin_patients": twin,
              "non_twin_patients": [k for k in rows if k not in twin],
              "non_twin_ds004080": [k for k in rows if k.startswith("4080") and k not in twin],
              "twin_all_runs_list": [k for k in rows if k in C.ALL_RUN_TWINS],
              "non_twin_all_runs_list": [k for k in rows if k not in C.ALL_RUN_TWINS]}
    res = {}
    for g, keys in groups.items():
        res[g] = {}
        for cond in CONDITIONS:
            sub = {k: rows[k][cond] for k in rows if rows[k][cond] is not None}
            res[g][cond] = K.cohort(sub, STD_ARMS if cond == "standard" else ARMS,
                                    keys=keys if keys is not None else list(sub))
        # blocked minus standard, per arm, paired over patients
        res[g]["blocked_minus_standard"] = {}
        for cond in ("contact", "contact_R10", "contact_R20"):
            dd = {}
            for c in ("0", "40", "60"):
                dd[c] = {}
                for a in ARMS:
                    ka = keys if keys is not None else list(rows)
                    x = {k: (rows[k][cond] or {}).get(c, {}).get(a) for k in ka}
                    y = {k: (rows[k]["standard"] or {}).get(c, {}).get(a) for k in ka}
                    dd[c][a] = C.paired_summary(x, y)
            res[g]["blocked_minus_standard"][cond] = dd
    doc = C.provenance(__file__, "operator_v2 vs combo_oldmask (and within_mean, "
                       "distance_retuned) under leave-one-site-out with training sites that share a "
                       "stimulating contact with the held-out pair removed, and additionally sites "
                       "whose pair midpoint is within 10 / 20 mm; per cut, pooled and split by "
                       "polarity-twin status.", [C.CACHES["cache_main"]], len(rows),
                       extra={"wall_s": round(time.time() - t0, 1),
                              "tuning": ("equalized budget (model_comparison --equalised 1)" if EQ
                                         else "unequalized budget (model_comparison --equalised 0)"),
                              "twin_rule": "ds004080 patient with >= 50% of its sites in a "
                                           "reversed-label pair (X-Y and Y-X both present)",
                              "length_grid_mm": K.CMP.LENGTH_GRID})
    doc["twin_patients"] = twin
    doc["results"] = res
    hyper = {k: r.pop("_hyper") for k, r in rows.items()}
    doc["hyperparameters"] = {
        cond: K.param_distributions({k: h[cond] for k, h in hyper.items()}, EQ,
                                    STD_ARMS if cond == "standard" else ARMS)
        for cond in CONDITIONS}
    C.jdump(OUT, doc)
    C.jdump(OUT_PS, {"_what": "per-patient values (per condition, per cut, per arm mean r over "
                              "folds)", "rows": rows})
    C.jdump(C.RESULTS_DIR / f"blocked_cv_hyperparams_per_fold{TAG}.json",
            {"_what": "inner-loop-selected hyperparameters per outer fold: "
                      "{subject: {condition: [[cut, test_site_index, arm, params], ...]}}",
             "rows": hyper})
    print(f"-> {OUT}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
