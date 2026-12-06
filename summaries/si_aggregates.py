"""Aggregates over per-patient result files that the paper reports and no single result key holds.

  contacts_from_CONTACT_AUDIT                contacts per dataset (Supplementary Table 1)
  reliability_from_reliability_per_subject   reliability medians per dataset and between-patient IQRs
  ladder_40mm_excluding_fallback_patient     model means at 40 mm without tuner-fallback patients,
                                             both tuning budgets
  r3_patients_without_60_70_bin              patients without a 60-70 mm reliability bin
  trial_exchange_shares                      null median and 99th percentile as shares of the
                                             observed displacement; trial-replacement shares
  lto_decoder_ratios, p19_ratios             displacement ratios of the decoding controls
  pvals                                      two-sided p of every stored paired difference, from its
                                             t-based 90% CI and n
Reads result files in reports/results and reports/summaries/blocked_cv_summary.json (run
summaries/blocked_cv_summary.py first); duplicates in dedup.json are excluded throughout. Writes
reports/summaries/si_aggregates.json. No randomness.

    python3 summaries/si_aggregates.py
"""
import json
import pathlib
import statistics as st

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "summaries"
OUT.mkdir(parents=True, exist_ok=True)
REP = ROOT / "reports"
J = lambda p: json.loads((REP / p).read_text())

dup = set(J("results/dedup.json")["dropped"])
out = {"_inputs": "see module docstring", "_duplicates": sorted(dup)}


# ---- contacts per dataset (cache contact count per record) -------------------------------
reid = J("results/CONTACT_AUDIT.json")["per_subject"]
by = {}
for k, v in reid.items():
    ds = "ds00" + k.split("/")[0]
    by.setdefault(ds, {"all": [], "cohort": []})
    by[ds]["all"].append(v["n_contacts"])
    if k not in dup:
        by[ds]["cohort"].append(v["n_contacts"])
A = {}
for ds, d in sorted(by.items()):
    c = d["cohort"]
    A[ds] = {"n_records_cached": len(d["all"]), "contacts_all_records": int(sum(d["all"])),
             "n_patients_analysed": len(c), "contacts_analysed_sum": int(sum(c)),
             "contacts_per_patient_median": (float(st.median(c)) if c else None),
             "contacts_per_patient_min": (int(min(c)) if c else None),
             "contacts_per_patient_max": (int(max(c)) if c else None)}
allc = [x for d in by.values() for x in d["cohort"]]
A["pooled_analysed"] = {"n": len(allc), "sum": int(sum(allc)), "median": float(st.median(allc)),
                        "min": int(min(allc)), "max": int(max(allc))}
out["contacts_per_dataset"] = A

# ---- reliability per dataset and between-patient IQRs ------------------------------------
rel = J("results/reliability_per_subject.json")
fields = ["per_site_raw_median", "per_site_receptivity_median", "per_site_distance_median",
          "pooled_raw_SB", "pooled_receptivity_SB", "pooled_distance_SB"]
rows = {k: v for k, v in rel.items() if k not in dup and isinstance(v, dict)
        and v.get("per_site_distance_median") is not None}
C = {"n_patients": len(rows), "cohort": {}, "by_dataset": {}}
for f in fields:
    vals = np.array([rows[k][f] for k in rows if rows[k].get(f) is not None], float)
    C["cohort"][f] = {"n": int(vals.size), "median": float(np.median(vals)),
                      "between_patient_q25": float(np.percentile(vals, 25)),
                      "between_patient_q75": float(np.percentile(vals, 75)),
                      "min_over_patients": float(vals.min()),
                      "n_patients_at_or_above_0.20": int((vals >= 0.20).sum())}
for ds in sorted({k.split("/")[0] for k in rows}):
    keys = [k for k in rows if k.split("/")[0] == ds]
    C["by_dataset"]["ds00" + ds] = {"n": len(keys)}
    for f in fields:
        vals = [rows[k][f] for k in keys if rows[k].get(f) is not None]
        C["by_dataset"]["ds00" + ds][f] = float(np.median(vals)) if vals else None
out["reliability_summary"] = C

# ---- model means at 40 mm without the patients whose inner folds fell back ------------------
G = {}
for tag, fname in (("original", "results/MODEL_COMPARISON_unequalized.json"),
                   ("equalised", "results/MODEL_COMPARISON.json")):
    ps = J(fname)["per_subject"]
    keys = [k for k in ps if k not in dup and "40" in ps[k]
            and not ps[k]["40"].get("_tuner_fallback_folds")]
    G[tag] = {"n": len(keys), "excluded": sorted(k for k in ps if k not in dup and "40" in ps[k]
                                                 and ps[k]["40"].get("_tuner_fallback_folds")),
              "arm_means": {a: float(np.mean([ps[k]["40"][a] for k in keys]))
                            for a in ps[keys[0]]["40"] if not a.startswith("_")}}
out["ladder_40mm_excluding_fallback_patient"] = G

# ---- reliability distance bins: patients without a 60-70 mm bin -----------------------------
rel = J("results/reliability_per_subject.json")
lack = [k for k, v in rel.items() if k not in dup and isinstance(v, dict) and v.get("bins")
        and "60-70" not in v["bins"]]
out["patients_without_60_70_bin"] = lack

# ---- trial-exchange nulls and decoding controls -------------------------------------------------
RES = REP / "results"
JR = lambda p: json.loads((RES / p).read_text())

# trial-exchange nulls: null median and 99th percentile as shares of the observed displacement;
# shares of trial draws without replacement, with replacement and with an expanded window
te = J("results/TRIAL_EXCHANGE.json")
te_no_self = JR("TRIAL_EXCHANGE_NO_SELF.json")
K5 = {"_from": "results/TRIAL_EXCHANGE.json::{d_obs,schemes.*.d_null_p50,d_null_p99}; "
               "TRIAL_EXCHANGE_NO_SELF.json::{d_obs,schemes.*.d_null_p50,d_null_p99,replacement_trial_counts}",
      "W20_p50_share": te["schemes"]["time_local_W2x"]["d_null_p50"] / te["d_obs"],
      "W20_p99_share": te["schemes"]["time_local_W2x"]["d_null_p99"] / te["d_obs"]}
for k, v in te_no_self["schemes"].items():
    rc = v["replacement_trial_counts"]
    tot = sum(rc.values())
    K5[k] = {"p50_share": v["d_null_p50"] / te_no_self["d_obs"], "p99_share": v["d_null_p99"] / te_no_self["d_obs"],
             "n_trial_draws": tot,
             "share_without_replacement": (rc["no_replacement"] / tot) if tot else None,
             "share_with_replacement": (rc["with_replacement"] / tot) if tot else None,
             "share_window_expanded": (rc["window_expanded"] / tot) if tot else None}
out["trial_exchange_shares"] = K5

# leave-two-out residualized decoder: displacement (0.5 - rank) of each control as a ratio to the
# neural decoder's, under both conventions
lto = JR("LEAVE_TWO_OUT_DECODER.json")["results"]
K9 = {"_from": "LEAVE_TWO_OUT_DECODER.json::results.<arm>.<convention>.median_norm_rank (ratio of 0.5 - rank)"}
for conv in ("unscored_excluded", "unscored_ranked_last"):
    dn = 0.5 - lto["neural"][conv]["median_norm_rank"]
    K9[conv] = {a: (0.5 - lto[a][conv]["median_norm_rank"]) / dn for a in ("baseline_sd", "geometry")}
out["lto_decoder_ratios"] = K9

# decoding controls under both conventions: displacement ratios to the reference of each control's run
ctl = JR("CONTROLS_UNSCORED_EXCLUDED.json")
r19 = ctl["results"]
hp = ctl["reference_decoder"]


def _rank(arm, conv):
    if arm == "main_decoder":
        return hp[conv]["median_norm_rank"]
    q = r19[arm][conv]
    return q.get("median_mean_norm_rank", q.get("median_norm_rank"))


REF = {"floors_noise_baseline_sd": "floors_neural", "floors_geometry": "floors_neural",
       "floors_mask_jaccard": "floors_neural", "ce_R50_noise_baseline_sd": "main_decoder",
       "ce_R50_geometry": "main_decoder", "cross_subject_count_equalised": "main_decoder",
       "cross_subject_original": "main_decoder", "mirror_pre_stim": "mirror_post_stim",
       "mirror_post_interleaved": "mirror_post_stim", "mc_pool_matched": "mc_neural_single_draw",
       "mc_frozen_field": "mc_neural_single_draw", "mc_mask_jaccard": "mc_neural_single_draw"}
K11 = {"_from": "CONTROLS_UNSCORED_EXCLUDED.json::results.<arm>.<convention>.median_(mean_)norm_rank "
                "and reference_decoder; ratio = (0.5 - arm rank) / (0.5 - reference rank) within the "
                "same convention; reference: the neural decoder of the arm's run (for the cross-subject "
                "and full-cohort substitution arms, the count-equalized site decoder)", "reference": REF}
for arm, ref in REF.items():
    K11[arm] = {conv: (0.5 - _rank(arm, conv)) / (0.5 - _rank(ref, conv)) for conv in ("ranked_last", "excluded")}
fl = r19
K11["geometry_top1_ratio_excluded"] = (fl["floors_geometry"]["excluded"]["median_top1_over_chance_adjusted"] /
                                       fl["floors_neural"]["excluded"]["median_top1_over_chance_adjusted"])
out["control_ratios"] = K11

# two-sided p for every stored paired difference with a t-based 90% CI:
#      se = (hi - lo) / (2 t_0.95,n-1); p = 2 sf(|mean / se|, n - 1)
from scipy import stats as _st


def _walk_p(o, path, acc):
    if isinstance(o, dict):
        m = o.get("mean_diff", o.get("mean"))
        ci = o.get("ci90_t", o.get("ci90"))
        n = o.get("n")
        if isinstance(m, (int, float)) and isinstance(ci, list) and len(ci) == 2 and isinstance(n, int) and n > 2:
            lo, hi = ci
            t95 = _st.t.ppf(0.95, n - 1)
            se = (hi - lo) / (2 * t95)
            acc["/".join(path)] = (float(2 * _st.t.sf(abs(m / se), n - 1)) if se > 0 else None)
        for k, v in o.items():
            _walk_p(v, path + [str(k)], acc)


PV = {"_from": "p from each stored t-based 90% CI and n (two-sided); keys are the JSON key paths joined by '/'"}
for f in ("DISTANT_TUNING.json", "DISTANT_TUNING_bipolar.json", "DISTANCE_MATCHED.json",
          "OPERATOR_VARIANTS.json", "ORACLE_BRACKET.json", "INTERPOLATION_PARTS.json",
          "BIPOLAR_VS_MEAN.json", "INNER_BLOCKED_CV.json",
          "INNER_BLOCKED_CV_unequalized_bipolar.json", "DISTANCE_MATCHED_TUNED.json"):
    acc = {}
    _walk_p({k: v for k, v in JR(f).items() if k != "_provenance"}, [], acc)
    PV[f] = acc
acc = {}
_walk_p(json.loads((OUT / "blocked_cv_summary.json").read_text()), [], acc)
PV["blocked_cv_summary.json"] = acc
out["pvals"] = PV

(OUT / "si_aggregates.json").write_text(json.dumps(out, indent=1))
print("wrote", OUT / "si_aggregates.json", len(out), "blocks")
