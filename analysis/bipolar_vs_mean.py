#!/usr/bin/env python
"""Operator and interpolation minus the site-invariant mean map on the bipolar cache.

Reads the per-patient output of inner_blocked_cv.py run with CCEP_EQUALIZED=0 and
CCEP_CACHE=cache_ref_bipolar and computes, per group (pooled, twin, non-twin patients), condition
(unblocked reference from bipolar_comparison.py, contact_inner, contact_R20_inner) and cut
(40 / 60 mm), the paired differences over patients of the propagation operator and of
combo_oldmask (neighbor interpolation) each minus within_mean, and of operator minus combo_oldmask.
No new predictions are computed.

    python3 analysis/bipolar_vs_mean.py
      -> reports/results/BIPOLAR_VS_MEAN.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shared_utils as C  # noqa: E402

src = C.RESULTS_DIR / "INNER_BLOCKED_CV_unequalized_bipolar_per_subject.json"
rows = json.loads(src.read_text())["rows"]
twin = {k for k, r in rows.items() if k.startswith("4080") and 2 * r["n_twin_pairs"] / max(r["n_sites"], 1) >= 0.5}
out = {}
for g, keys in {"pooled": list(rows), "twin_patients": sorted(twin),
                "non_twin_patients": [k for k in rows if k not in twin]}.items():
    out[g] = {}
    for cond in ("standard_unblocked", "contact_inner", "contact_R20_inner"):
        out[g][cond] = {}
        for c in ("40", "60"):
            get = lambda a: {k: ((rows[k].get(cond) or {}).get(c) or {}).get(a) for k in keys}
            out[g][cond][c] = {
                "operator_v2_minus_within_mean": C.paired_summary(get("operator_v2"), get("within_mean")),
                "combo_oldmask_minus_within_mean": C.paired_summary(get("combo_oldmask"), get("within_mean")),
                "operator_v2_minus_combo_oldmask": C.paired_summary(get("operator_v2"), get("combo_oldmask"))}
doc = C.provenance(__file__, "on the bipolar cache, unequalized budget, with contact-sharing "
                   "(and +R20) exclusion in training and inner folds: operator_v2 and combo_oldmask "
                   "each against within_mean, paired over patients, with paired n.",
                   [C.DATA / "cache_ref_bipolar"], len(rows), extra={"source": str(src.relative_to(C.ROOT))})
doc["results"] = out
C.jdump(C.RESULTS_DIR / "BIPOLAR_VS_MEAN.json", doc)
for cond in ("standard_unblocked", "contact_inner", "contact_R20_inner"):
    for c in ("40", "60"):
        x = out["pooled"][cond][c]
        print(cond, c, {k: (round(v["mean_diff"], 4), [round(t, 4) for t in v["ci90_t"]], f"{v['wins']}/{v['n']}") for k, v in x.items()})
