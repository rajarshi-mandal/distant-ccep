"""Operator against neighbor interpolation under both tuning budgets, by patient group.

Inputs: reports/results/MODEL_COMPARISON_unequalized.json (unequalized budget, --equalised 0; output key
"unequalized") and MODEL_COMPARISON.json (equalized budget, --equalised 1; key "equalised"), dedup.json
and reports/summaries/polarity_twins.json. Per budget, patient group (all; Utrecht one-polarity;
Utrecht two-polarity; stereo-EEG ds004696 and ds004457) and cut (0 / 40 / 60 mm): the paired
operator minus combo_oldmask mean with t-based 90% CI, the patients with the operator higher, and
the patients in whom the operator beats every other model. Also per-model means under both
budgets, and the 40 mm unequalized-budget comparison without patients with tuner fallback folds.
Output: reports/summaries/unequalized_budget.json.

    python3 summaries/unequalized_budget.py
"""
import json, pathlib, sys
import numpy as np
from scipy import stats
ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "summaries"
OUT.mkdir(parents=True, exist_ok=True)
REP = ROOT / "reports"
leg = json.load(open(REP / "results/MODEL_COMPARISON_unequalized.json"))
eq = json.load(open(REP / "results/MODEL_COMPARISON.json"))
drop = set(json.load(open(REP / "results/dedup.json"))["dropped"])
tw = set("4080/" + s for s in json.load(open(OUT / "polarity_twins.json"))["twin_subjects"])
ARMS = [a for a in eq["_design"]["arms"] if a != "operator_v2"]


def paired(rs, cut, subs, ref="combo_oldmask"):
    rows = [rs["per_subject"][s][cut] for s in subs if cut in rs["per_subject"].get(s, {}) and np.isfinite(rs["per_subject"][s][cut].get("operator_v2", np.nan))]
    d = np.array([v["operator_v2"] - v[ref] for v in rows]); n = d.size
    se = d.std(ddof=1) / np.sqrt(n); t = stats.t.ppf(0.95, n - 1)
    wins = int(sum(v["operator_v2"] > max(v[a] for a in ARMS if np.isfinite(v.get(a, np.nan))) for v in rows))
    tl, tu = (d.mean() + 0.05) / se, (d.mean() - 0.05) / se   # TOST statistics at delta 0.05 (not returned)
    return {"n": int(n), "mean_diff": float(d.mean()), "ci90": [float(d.mean() - t * se), float(d.mean() + t * se)],
            "wins_all_arms": wins, "n_beats_ref": int((d > 0).sum())}
allsubs = [s for s in eq["per_subject"] if s not in drop]
groups = {"all": allsubs, "utrecht_no_twin": [s for s in allsubs if s.startswith("4080/") and s not in tw],
          "utrecht_twin": [s for s in allsubs if s in tw],
          "seeg": [s for s in allsubs if s.split("/")[0] in ("4696", "4457")]}
out = {"_what": __doc__, "per_model_means": {}, "unequalized": {}, "equalised": {}}
for c in ("0", "40", "60"):
    out["per_model_means"][c] = {a: {"unequalized": leg["cuts"][c]["arm_means"][a], "equalised": eq["cuts"][c]["arm_means"][a]}
                                 for a in eq["cuts"][c]["arm_means"] if a in leg["cuts"][c]["arm_means"]}
for name, rs in (("unequalized", leg), ("equalised", eq)):
    for g, subs in groups.items():
        out[name][g] = {c: paired(rs, c, subs) for c in ("0", "40", "60")}
fb = [s for s in allsubs if leg["per_subject"].get(s, {}).get("40", {}).get("_tuner_fallback_folds")]
out["unequalized_40_fallback_subjects"] = fb
out["unequalized"]["all_excl_fallback_40"] = paired(leg, "40", [s for s in allsubs if s not in fb])
(OUT / "unequalized_budget.json").write_text(json.dumps(out, indent=1))
for name in ("unequalized", "equalised"):
    for g in groups:
        print(name, g, {c: (round(v["mean_diff"], 3), [round(x, 3) for x in v["ci90"]], v["n"], v["wins_all_arms"], v["n_beats_ref"]) for c, v in out[name][g].items()})
print("unequalized 40 fallback", fb, out["unequalized"]["all_excl_fallback_40"])
