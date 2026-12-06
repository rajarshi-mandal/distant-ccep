#!/usr/bin/env python
"""Distance-matched removal in outer and inner training sets under distant tuning.

For every held-out site and every inner held-out site, the training sites that share a stimulating
contact with it are kept and the same number of its nearest non-contact-sharing training sites
(stimulating-pair midpoint distance, ties by site index, undefined midpoints never chosen) are
removed instead. Arms: op_farjoint, combo_farfit and within_mean from distant_tuning.py (inner loops
over all inner folds, scored at the cut), cuts 40 / 60 mm, cache_main. Reference: the standard and
contact_inner conditions of distant_tuning.py (contact-sharing sites removed in training and inner
folds; same builders), read from DISTANT_TUNING_per_subject.json. Reported per group (pooled, twin,
non-twin patients): cohort means, op_farjoint - combo_farfit, and distance-matched minus
contact-sharing per arm.

    python3 analysis/distance_matched_tuned.py
      -> reports/results/DISTANCE_MATCHED_TUNED.json, DISTANCE_MATCHED_TUNED_per_subject.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import shared_utils as C  # noqa: E402
import scoring_harness as K  # noqa: E402
import distant_tuning as DT  # noqa: E402

ARMS = ["op_farjoint", "combo_farfit", "within_mean"]
OUT = C.RESULTS_DIR / "DISTANCE_MATCHED_TUNED.json"


def matched(cs, test_i, pool):
    shared = [t for t in pool if C.shares_contact(cs, test_i, t)]
    d = {t: float(np.linalg.norm(cs.stim_xyz[t] - cs.stim_xyz[test_i])) for t in pool}
    cand = sorted([t for t in pool if t not in shared and np.isfinite(d[t])], key=lambda t: (d[t], t))
    drop = set(cand[:len(shared)])
    return [t for t in pool if t not in drop]


def job(args):
    ds, sub = args
    cs = K.load(ds, sub)
    log = []
    res = K.eval_generic(cs, DT.make_arms(matched, log), train_filter=matched, cuts=DT.CUTS)
    return {"key": f"{ds[-4:]}/{sub}", "res": res, "n_sites": len(cs.sites),
            "n_twin_pairs": len(C.twin_pairs(cs.sites))}


def main():
    t0 = time.time()
    jobs = K.cohort_jobs()
    jobs.sort(key=lambda j: -(C.CACHES["cache_main"] / j[0] / f"{j[1]}.npz").stat().st_size)
    out = K.run_pool(job, jobs)
    m2 = json.loads((C.RESULTS_DIR / "DISTANT_TUNING_per_subject.json").read_text())["rows"]
    rows = {r["key"]: r["res"] for r in out if r["res"]}
    twin = sorted(r["key"] for r in out if r["key"].startswith("4080")
                  and 2 * r["n_twin_pairs"] / max(r["n_sites"], 1) >= 0.5)
    res = {}
    for g, keys in {"pooled": list(rows), "twin_patients": twin,
                    "non_twin_patients": [k for k in rows if k not in twin]}.items():
        res[g] = {}
        for scheme, src in (("standard", lambda k: (m2.get(k) or {}).get("standard")),
                            ("contact_sharing_removed_inner", lambda k: (m2.get(k) or {}).get("contact_inner")),
                            ("distance_matched_removed_inner", lambda k: rows.get(k))):
            sub = {k: src(k) for k in keys if src(k)}
            res[g][scheme] = K.cohort(sub, ARMS, cuts=DT.CUTS, op="op_farjoint", ref="combo_farfit",
                                      keys=list(sub))
        for c in ("40", "60"):
            for a in ARMS:
                x = {k: (rows.get(k) or {}).get(c, {}).get(a) for k in keys}
                y = {k: (((m2.get(k) or {}).get("contact_inner")) or {}).get(c, {}).get(a) for k in keys}
                res[g].setdefault("matched_minus_contact_sharing", {}).setdefault(c, {})[a] = C.paired_summary(x, y)
    doc = C.provenance(__file__, "distance-matched removal (nearest non-contact-sharing sites, "
                       "same number as the contact-sharing ones) in training and inner folds, under "
                       "distant tuning (distant_tuning.py), vs contact-sharing removal.",
                       [C.CACHES["cache_main"]], len(rows), extra={"wall_s": round(time.time() - t0, 1)})
    doc["results"] = res
    C.jdump(OUT, doc)
    C.jdump(C.RESULTS_DIR / "DISTANCE_MATCHED_TUNED_per_subject.json", {"_what": "per-patient values", "rows": rows})
    print(f"-> {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
