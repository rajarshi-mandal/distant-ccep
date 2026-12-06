"""Paired model differences in the blocked leave-one-site-out evaluation.

Inputs, in reports/results: BLOCKED_CV_unequalized_per_subject.json (unequalized budget, CCEP_EQUALIZED=0;
output key "original"), BLOCKED_CV_per_subject.json (equalized budget, inner loops scored at the
cut; key "distant_cut") and INNER_BLOCKED_CV_unequalized_per_subject.json (CCEP_EQUALIZED=0, blocking
also applied in the inner loops; key "original_inner"). For each exclusion scheme (standard;
contact-sharing training sites removed; + sites within 10 mm; + within 20 mm) and cut (0 / 40 /
60 mm): model means and the paired operator minus neighbor interpolation, minus mean map and minus
Gaussian kernel differences (mean, t-based 90% CI, number positive). Patients with any tuner
fallback fold at a cut are excluded at that cut. Output: reports/summaries/blocked_cv_summary.json.

    python3 summaries/blocked_cv_summary.py
"""
import json, pathlib
import numpy as np
from scipy import stats
ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "summaries"
OUT.mkdir(parents=True, exist_ok=True)
RES = ROOT / "reports" / "results"
SRC = {"original": "BLOCKED_CV_unequalized_per_subject.json", "distant_cut": "BLOCKED_CV_per_subject.json",
       "original_inner": "INNER_BLOCKED_CV_unequalized_per_subject.json"}
SCHEMES = ["standard", "contact", "contact_R10", "contact_R20"]
ARMS = ["operator_v2", "combo_oldmask", "within_mean", "distance_retuned"]


def paired(d):
    d = np.asarray(d, float); n = d.size; m = d.mean(); se = d.std(ddof=1) / np.sqrt(n); t = stats.t.ppf(0.95, n - 1)
    return {"n": int(n), "mean": float(m), "ci90": [float(m - t * se), float(m + t * se)], "n_pos": int((d > 0).sum())}
out = {"_what": __doc__.strip()}
for tun, f in SRC.items():
    rows = json.load(open(RES / f))["rows"]
    out[tun] = {}
    schemes = SCHEMES if tun != "original_inner" else ["contact_inner", "contact_R10_inner", "contact_R20_inner"]
    for sc in schemes:
        out[tun][sc] = {}
        for cut in ("0", "40", "60"):
            vals = [r[sc][cut] for r in rows.values() if sc in r and cut in r[sc]
                    and np.isfinite(r[sc][cut].get("operator_v2", np.nan))
                    and not r[sc][cut].get("_tuner_fallback_folds")]
            if not vals:
                continue
            o = {"n": len(vals), "means": {a: float(np.nanmean([v[a] for v in vals])) for a in ARMS},
                 "op_minus_interp": paired([v["operator_v2"] - v["combo_oldmask"] for v in vals]),
                 "op_minus_meanmap": paired([v["operator_v2"] - v["within_mean"] for v in vals]),
                 "op_minus_gaussian": paired([v["operator_v2"] - v["distance_retuned"] for v in vals]),
                 "median_train_sites_removed": float(np.median([v.get("_median_train_sites_removed", np.nan) for v in vals]))}
            out[tun][sc][cut] = o
(OUT / "blocked_cv_summary.json").write_text(json.dumps(out, indent=1))
for tun in SRC:
    for sc in out[tun]:
        for cut in ("0", "40", "60"):
            o = out[tun][sc].get(cut)
            if not o: continue
            d = o["op_minus_interp"]; w = o["op_minus_meanmap"]; g = o["op_minus_gaussian"]
            print(f"{tun:11s} {sc:12s} {cut:>2s} n={o['n']:2d} op-interp {d['mean']:+.3f} [{d['ci90'][0]:+.3f},{d['ci90'][1]:+.3f}] pos={d['n_pos']:2d} | op-WM {w['mean']:+.3f} [{w['ci90'][0]:+.3f},{w['ci90'][1]:+.3f}] | op-gauss {g['mean']:+.3f}")
