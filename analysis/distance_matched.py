#!/usr/bin/env python
"""Distance-matched removal: drop the nearest non-contact-sharing training sites instead.

For each held-out site, the training sites that share a stimulating contact with it are kept, and
the same number of the nearest non-contact-sharing training sites is removed instead (by
stimulating-pair midpoint distance; ties broken by site index; sites with an undefined midpoint are
never chosen). Everything else matches blocked_cv.py with CCEP_EQUALIZED=0: the --equalised 0
model_comparison builders (wrapped only to record hyperparameters), standard LOSO folds, cuts
0 / 40 / 60 mm, outer training set reduced, inner folds not blocked. This script sets
CCEP_EQUALIZED=0 itself.

Reported per group (pooled, twin, non-twin patients): each arm's cohort mean and operator minus
combo_oldmask (90% t CI, n) for the distance-matched removal, the contact-sharing removal and the
standard run (the last two read from the CCEP_EQUALIZED=0 output of blocked_cv.py, same folds and
builders); distance-matched minus contact-sharing per arm; and the midpoint distances of the
removed sites under both schemes.

    python3 analysis/distance_matched.py
      -> reports/results/DISTANCE_MATCHED.json, DISTANCE_MATCHED_per_subject.json
"""
from __future__ import annotations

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

ARMS = ["operator_v2", "combo_oldmask", "within_mean", "distance_retuned"]
OUT = C.RESULTS_DIR / "DISTANCE_MATCHED.json"


def job(args):
    ds, sub = args
    cs = K.load(ds, sub)
    removed = {"contact": [], "matched": []}

    def matched(cs_, test_i, train):
        shared = [t for t in train if C.shares_contact(cs_, test_i, t)]
        other = [t for t in train if t not in shared]
        d = {t: float(np.linalg.norm(cs_.stim_xyz[t] - cs_.stim_xyz[test_i])) for t in train}
        removed["contact"].extend(d[t] for t in shared if np.isfinite(d[t]))
        cand = sorted([t for t in other if np.isfinite(d[t])], key=lambda t: (d[t], t))
        drop = set(cand[:len(shared)])
        removed["matched"].extend(d[t] for t in drop)
        removed.setdefault("n_short", 0)
        if len(cand) < len(shared):
            removed["n_short"] += 1
        return [t for t in train if t not in drop]

    log = []
    K.reset_memo()
    res = K.eval_generic(cs, K.instrumented(ARMS, False, log), train_filter=matched, equalised=False)
    K.reset_memo()
    return {"key": f"{ds[-4:]}/{sub}", "matched": res, "n_sites": len(cs.sites),
            "n_twin_pairs": len(C.twin_pairs(cs.sites)), "_removed": removed, "_log": log}


def main():
    t0 = time.time()
    jobs = K.cohort_jobs()
    jobs.sort(key=lambda j: -(C.CACHES["cache_main"] / j[0] / f"{j[1]}.npz").stat().st_size)
    rows = {r["key"]: r for r in K.run_pool(job, jobs)}
    p1 = json.loads((C.RESULTS_DIR / "BLOCKED_CV_unequalized_per_subject.json").read_text())["rows"]
    twin = sorted(k for k, r in rows.items()
                  if k.startswith("4080") and 2 * r["n_twin_pairs"] / max(r["n_sites"], 1) >= 0.5)
    # eval_generic calls the filter once per held-out site (independent of cut), so the
    # removed-set distances are per-fold lists
    rem = {k: r.pop("_removed") for k, r in rows.items()}
    logs = {k: r.pop("_log") for k, r in rows.items()}
    res = {}
    for g, keys in {"pooled": list(rows), "twin_patients": twin,
                    "non_twin_patients": [k for k in rows if k not in twin]}.items():
        res[g] = {}
        for scheme, src in (("standard", lambda k: (p1.get(k) or {}).get("standard")),
                            ("contact_sharing_removed", lambda k: (p1.get(k) or {}).get("contact")),
                            ("distance_matched_removed", lambda k: rows[k]["matched"])):
            sub = {k: src(k) for k in keys if src(k)}
            res[g][scheme] = K.cohort(sub, ARMS, keys=list(sub))
        for c in ("0", "40", "60"):
            for a in ARMS:
                x = {k: (rows[k]["matched"] or {}).get(c, {}).get(a) for k in keys}
                y = {k: ((p1.get(k) or {}).get("contact") or {}).get(c, {}).get(a) for k in keys}
                res[g].setdefault("matched_minus_contact_sharing", {}).setdefault(c, {})[a] = \
                    C.paired_summary(x, y)
    dist = {s: {"median_mm": C.nanmed([d for v in rem.values() for d in v[s]]),
                "q25_q75_mm": [float(np.percentile([d for v in rem.values() for d in v[s]], q))
                               for q in (25, 75)],
                "patient_median_of_medians_mm": C.nanmed([float(np.median(v[s])) for v in rem.values() if v[s]]),
                "n_removed_site_instances": int(sum(len(v[s]) for v in rem.values()))}
            for s in ("contact", "matched")}
    dist["n_folds_with_too_few_non_sharing_candidates"] = int(sum(v.get("n_short", 0) for v in rem.values()))
    doc = C.provenance(__file__, "distance-matched control -- keep contact-sharing training "
                       "sites and remove the same number of the nearest non-contact-sharing sites "
                       "instead (unequalized budget, --equalised 0; outer-only exclusion as in blocked_cv.py).",
                       [C.CACHES["cache_main"]], len(rows),
                       extra={"wall_s": round(time.time() - t0, 1),
                              "reference_source": "reports/results/BLOCKED_CV_unequalized_per_subject.json"})
    doc["results"] = res
    doc["removed_set_midpoint_distance"] = dist
    doc["hyperparameters"] = K.param_distributions(logs, False, ARMS)
    C.jdump(OUT, doc)
    C.jdump(C.RESULTS_DIR / "DISTANCE_MATCHED_per_subject.json",
            {"_what": "per-patient arm means per cut, distance-matched removal", "rows": rows})
    print(f"-> {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
