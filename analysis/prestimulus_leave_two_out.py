#!/usr/bin/env python
"""Pre-stimulus mirror window through the leave-two-out residualized decoder.

Same code path as leave_two_out_decoder.subject (mode "lto": both residuals of every probe /
template pair fitted on the reliable sites excluding both), with the half-maps replaced by the
pre-stimulus halves of data/cache_long_epoch_trials (responses_pre_h1/h2). Sites are selected by the
post-stimulus reliability and the 40 mm masks are geometric, so sites and masks are the post-stimulus
ones. Displacement = 0.5 - median rank; ratio = pre / post against the post-stimulus result in
reports/results/LEAVE_TWO_OUT_DECODER.json (leave_two_out_decoder.py). Reported under both the plan
and the excluded convention. Outputs: reports/results/PRESTIMULUS_LEAVE_TWO_OUT.json and
PRESTIMULUS_LEAVE_TWO_OUT_per_subject.json.

    python3 analysis/prestimulus_leave_two_out.py
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CCEP_CE_DRAWS", "50")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import shared_utils as C  # noqa: E402
import scoring_harness as K  # noqa: E402
import leave_two_out_decoder as LTO  # noqa: E402
import count_equalization as MK  # noqa: E402

OUT = C.RESULTS_DIR / "PRESTIMULUS_LEAVE_TWO_OUT.json"


def job(args):
    ds, sub = args
    key = f"{ds[-4:]}/{sub}"
    cs5 = K.load(ds, sub, C.CACHES["cache_long_epoch_trials"])
    v = C.view(cs5, responses_h1=cs5.responses_pre_h1, responses_h2=cs5.responses_pre_h2)
    return key, LTO.subject(v, key, "lto")


def main():
    t0 = time.time()
    jobs = K.cohort_jobs()
    jobs.sort(key=lambda j: -(C.CACHES["cache_main"] / j[0] / f"{j[1]}.npz").stat().st_size)
    rows = {k: v for k, v in K.run_pool(job, jobs) if v and k not in C.DUP}
    post = json.loads((C.RESULTS_DIR / "LEAVE_TWO_OUT_DECODER.json").read_text())["results"]["neural"]
    res = {}
    for conv, rk, top in (("unscored_ranked_last", "plan_scoring", "top1_over_chance"),
                          ("unscored_excluded", "unscored_excluded", "top1_over_chance_adjusted")):
        vals = [r["neural"][rk] for r in rows.values() if r["neural"][rk]]
        med = C.nanmed([x["mean_norm_rank"] for x in vals])
        post_med = post[conv]["median_norm_rank"]
        res[conv] = {"n": len(vals), "pre_median_norm_rank": med,
                     "pre_median_top1": C.nanmed([x["top1"] for x in vals]),
                     "pre_median_top1_over_chance": C.nanmed([x[top] for x in vals]),
                     "post_median_norm_rank": post_med,
                     "displacement_pre": 0.5 - med, "displacement_post": 0.5 - post_med,
                     "displacement_ratio_pre_over_post": (0.5 - med) / (0.5 - post_med)}
    doc = C.provenance(__file__, "Pre-stimulus mirror window through the leave-two-out residualized "
                       "decoder (same code, sites and masks); rank under both conventions and the "
                       "displacement ratio against the post-stimulus leave-two-out result.",
                       [C.CACHES["cache_long_epoch_trials"]], len(rows),
                       extra={"wall_s": round(time.time() - t0, 1), "ce_draws": MK.CE_DRAWS})
    doc["results"] = res
    C.jdump(OUT, doc)
    C.jdump(C.RESULTS_DIR / "PRESTIMULUS_LEAVE_TWO_OUT_per_subject.json", {"_what": "per-patient values", "rows": rows})
    print(f"-> {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
