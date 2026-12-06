"""Operator minus neighbor interpolation at 60 mm and at 40 mm without fallback patients; results by protocol.

Input: per-subject values of reports/results/MODEL_COMPARISON.json (equalized budget, inner loops
scored at the cut), duplicates in dedup.json removed. For the operator minus combo_oldmask: mean
with paired t-based 90% CI, patients with the operator higher, wins_all_arms (patients in whom the
operator beats every other model) and the two arm means. "at_60mm": 60 mm, every patient;
"at_40mm_excluding_fallback": 40 mm, all patients and without the patients whose inner folds fell
back to untuned defaults. "protocol_subgroups" (Utrecht without and with opposite-polarity twin sites,
Mayo ds004774, stereo-EEG ds004696 + ds004457) and "by_dataset_group" (the datasets other than ds004080):
patients, distance-residualized reliability median (reliability_per_subject.json), count-equalized
decoder normalized-rank median (site_decoding_per_subject.json) and the 60 mm comparison above. Twin
patients come from reports/summaries/polarity_twins.json. Output: reports/summaries/sensitivity.json.

    python3 summaries/sensitivity.py
"""
import json, pathlib
import numpy as np
from scipy import stats
ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "summaries"
OUT.mkdir(parents=True, exist_ok=True)
REP = ROOT / "reports"
J = lambda p: json.load(open(REP / p))
rs = J("results/MODEL_COMPARISON.json")
drop = set(J("results/dedup.json")["dropped"])
out = {"_source": "reports/results/MODEL_COMPARISON.json::per_subject"}


def paired(diff):
    d = np.asarray(diff, float); n = d.size; m = d.mean(); se = d.std(ddof=1) / np.sqrt(n)
    t = stats.t.ppf(0.95, n - 1)
    return {"n": int(n), "mean_diff": float(m), "ci90": [float(m - t * se), float(m + t * se)],
            "n_operator_better": int((d > 0).sum())}


ARMS = [a for a in rs["_design"]["arms"] if a != "operator_v2"]


def cut_rows(cut, subs):
    rows = []
    for s in subs:
        v = rs["per_subject"].get(s, {}).get(cut)
        if not v or not np.isfinite(v.get("operator_v2", np.nan)):
            continue
        rows.append((s, v))
    return rows


def compare(cut, subs, ref="combo_oldmask"):
    rows = cut_rows(cut, subs)
    r = paired([v["operator_v2"] - v[ref] for _, v in rows])
    r["wins_all_arms"] = int(sum(v["operator_v2"] > max(v[a] for a in ARMS if np.isfinite(v.get(a, np.nan))) for _, v in rows))
    r["arm_means"] = {a: float(np.mean([v[a] for _, v in rows])) for a in ["operator_v2", ref]}
    return r


allsubs = [s for s in rs["per_subject"] if s not in drop]
out["at_60mm"] = {"recomputed": compare("60", allsubs)}
fb = [s for s in allsubs if rs["per_subject"][s].get("40", {}).get("_tuner_fallback_folds")]
out["at_40mm_excluding_fallback"] = {"excluded": fb, "all": compare("40", allsubs),
                                    "excluding": compare("40", [s for s in allsubs if s not in fb])}
REL = J("results/reliability_per_subject.json")
DEC = J("results/site_decoding_per_subject.json")
twins = {"4080/" + s for s in J("summaries/polarity_twins.json")["twin_subjects"]}
ds = lambda s: s.split("/")[0]


def subgroup(subs):
    rel = [REL[s]["per_site_distance_median"] for s in subs
           if (REL.get(s) or {}).get("per_site_distance_median") is not None]
    nr = [DEC[s]["count_equalised"]["mean_norm_rank"] for s in subs if (DEC.get(s) or {}).get("count_equalised")]
    return {"n": len(subs), "n_rel": len(rel), "reliability_median": float(np.median(rel)) if rel else None,
            "n_dec": len(nr), "decoder_norm_rank_median": float(np.median(nr)) if nr else None,
            "op_minus_interp_60": compare("60", subs)}


out["protocol_subgroups"] = {g: subgroup(subs) for g, subs in {
    "utrecht_no_twin": [s for s in allsubs if ds(s) == "4080" and s not in twins],
    "utrecht_twin": [s for s in allsubs if s in twins],
    "mayo_ds004774": [s for s in allsubs if ds(s) == "4774"],
    "seeg_ds004696_ds004457": [s for s in allsubs if ds(s) in ("4696", "4457")]}.items()}
other = subgroup([s for s in allsubs if ds(s) != "4080"])
out["by_dataset_group"] = {"other_three": {
    "decoder_norm_rank": {"n": other["n_dec"], "median": other["decoder_norm_rank_median"]},
    "reliability_distance_resid": {"n": other["n_rel"], "median": other["reliability_median"]},
    "operator_minus_interp_60mm": other["op_minus_interp_60"]}}
(OUT / "sensitivity.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
