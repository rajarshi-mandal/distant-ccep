#!/usr/bin/env python
"""Model comparison (all arms, cuts 0 / 40 / 60 mm) on the bipolar-referenced cache.

The model_comparison builders (wrapped only to record their inner-loop selections) are run through
scoring_harness.eval_generic with the equalized tuning budget (--equalised 1) and with
--equalised 0, on

  cache_ref_bipolar   CCEP_REF=bipolar (adjacent-contact differences within a name-prefix group;
                      the last contact of a group has no partner and is NaN), other settings default
  cache_main          the as-acquired cache, equalized budget only (its --equalised 0 counterpart is
                      the standard condition of blocked_cv.py with CCEP_EQUALIZED=0)

Per cache, budget and cut: every arm's cohort mean r, operator minus combo_oldmask paired over
patients (mean, t-based 90% CI, wins), fallback folds, and per arm x hyperparameter the value counts
and the fraction of outer folds at a grid edge. Optional arguments name the caches to run (default
both); CCEP_LIMIT=N restricts the run to the first N ds004774 jobs.

    python3 analysis/bipolar_comparison.py
      -> reports/results/BIPOLAR_COMPARISON.json, bipolar_comparison_per_subject.json,
         bipolar_comparison_hyperparams_per_fold.json
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shared_utils as C  # noqa: E402
import scoring_harness as K  # noqa: E402

CMP = K.CMP
ARMS = CMP.ARMS
MAIN_ARMS = ["operator_v2", "combo_oldmask", "combo_farfit", "within_mean", "distance_retuned",
          "exponential", "binned_distance"]
OUT = C.RESULTS_DIR / "BIPOLAR_COMPARISON.json"
CACHES = {"cache_ref_bipolar": C.DATA / "cache_ref_bipolar",
          "cache_main": C.CACHES["cache_main"]}


def job(args):
    cname, ds, sub, eq = args
    cs = K.load(ds, sub, CACHES[cname])
    log = []
    K.reset_memo()
    res = K.eval_generic(cs, K.instrumented(ARMS, eq, log), equalised=eq)
    K.reset_memo()
    return cname, eq, f"{ds[-4:]}/{sub}", res, log


def main():
    t0 = time.time()
    names = sys.argv[1:] or list(CACHES)
    jobs = []
    # cache_main with --equalised 0 is the standard condition of blocked_cv.py (CCEP_EQUALIZED=0;
    # all nine arms, same wrapped builders), so it is not computed here
    combos = [(c, eq) for c in names for eq in (True, False)
              if not (c == "cache_main" and not eq)]
    for cname, eq in combos:
        jobs += [(cname, ds, p.stem, eq) for ds, p in C.cache_files(CACHES[cname])
                 if C.key_of(ds, p) not in C.DUP]
    lim = int(__import__("os").environ.get("CCEP_LIMIT", "0"))
    if lim:
        jobs = [j for j in jobs if j[1] == "ds004774"][:lim]
    # largest subjects first so the pool does not end on one long straggler
    jobs.sort(key=lambda j: -(CACHES[j[0]] / j[1] / f"{j[2]}.npz").stat().st_size)
    out = K.run_pool(job, jobs)
    doc = C.provenance(__file__, "model comparison (all arms, 0/40/60 mm, equalized "
                       "and unequalized budget) on the bipolar-referenced cache, with the as-acquired "
                       "cache as reference; operator_v2 - combo_oldmask paired per cut per budget; "
                       "inner-loop hyperparameter distributions.",
                       [CACHES[c] for c in names], None,
                       extra={"wall_s": round(time.time() - t0, 1), "length_grid_mm": CMP.LENGTH_GRID})
    res, per, hyp = {}, {}, {}
    for cname, eq in combos:
        if True:
            tag = f"{cname}::{'equalised' if eq else 'unequalized'}"
            rows = {k: r for c, e, k, r, _ in out if c == cname and e == eq and r}
            logs = {k: lg for c, e, k, _, lg in out if c == cname and e == eq}
            coh = K.cohort(rows, ARMS)
            res[tag] = {"n_subjects_scored": len(rows),
                        "cuts": {c: {"n_subjects": v["n_subjects"],
                                     "main_arm_means": {a: v["arm_means"].get(a) for a in MAIN_ARMS},
                                     "operator_v2_minus_combo_oldmask":
                                         v["operator_v2_minus_combo_oldmask"],
                                     "tuner_fallback_folds": v["tuner_fallback_folds"]}
                                 for c, v in coh.items()},
                        "hyperparameters": K.param_distributions(logs, eq)}
            per[tag] = rows
            hyp[tag] = logs
    doc["_provenance"]["n_subjects"] = {t: v["n_subjects_scored"] for t, v in res.items()}
    doc["results"] = res
    C.jdump(OUT, doc)
    C.jdump(C.RESULTS_DIR / "bipolar_comparison_per_subject.json", {"_what": "per-patient arm means per cut", "rows": per})
    C.jdump(C.RESULTS_DIR / "bipolar_comparison_hyperparams_per_fold.json",
            {"_what": "inner-loop-selected hyperparameters per outer fold [cut, test_site_index, arm, params]",
             "rows": hyp})
    print(f"-> {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
