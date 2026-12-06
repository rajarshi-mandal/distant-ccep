"""Figure 4: held-out prediction with nearby training sites withheld.

  (a) mean held-out correlation at contacts >= 60 mm, with t-based 90% bands, of the operator,
      neighbor interpolation and the mean map (scored-contact tuning, training-and-tuning
      exclusion) and of the Gaussian kernel (tuned at the cut, training-only exclusion), as
      contact-sharing sites and then every site within 10 or 20 mm are removed
  (b) operator against interpolation per patient with every site within 20 mm removed

Data: in $CCEP_RESULTS (default reports/results), DISTANT_TUNING.json and its per-subject file
(operator, interpolation, mean map), BLOCKED_CV_unequalized_per_subject.json (Gaussian kernel, unequalized
budget), DISTANCE_MATCHED.json and INNER_BLOCKED_CV_unequalized.json (cross-checks only); and the
"original" block of reports/summaries/blocked_cv_summary.json (or the file given as argument).
Every source must cover the same 87 patients at 60 mm, DISTANCE_MATCHED's standard and
contact-sharing means must equal blocked_cv_summary's, and each per-patient series must reproduce
its stored mean.

    python3 figures/figure4.py [/path/to/blocked_cv_summary.json]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from figstyle import GREY, MODEL, NAVY, TEAL, SourceData, clean, figure, letter, mm_rect, save


HOME = Path(__file__).resolve().parents[1]
RES = Path(os.environ.get("CCEP_RESULTS",
                          str(HOME / "reports/results")))
SUMMARY = Path(sys.argv[1]) if len(sys.argv) > 1 else HOME / "reports/summaries/blocked_cv_summary.json"
DM = json.loads((RES / "DISTANCE_MATCHED.json").read_text())["results"]["pooled"]
DT = json.loads((RES / "DISTANT_TUNING.json").read_text())["results"]["pooled"]
DT_PS = json.loads((RES / "DISTANT_TUNING_per_subject.json").read_text())["rows"]
INNER_BCV = json.loads((RES / "INNER_BLOCKED_CV_unequalized.json").read_text())["results"]["pooled"]
S = json.loads(SUMMARY.read_text())["original"]
BCV_PS = json.loads((RES / "BLOCKED_CV_unequalized_per_subject.json").read_text())["rows"]
CUT = "60"
N_EXPECTED = 87
SRC = {"DM": "results/DISTANCE_MATCHED.json", "DT": "results/DISTANT_TUNING.json",
       "DT_PS": "results/DISTANT_TUNING_per_subject.json",
       "INNER_BCV": "results/INNER_BLOCKED_CV_unequalized.json",
       "BCV": "reports/summaries/blocked_cv_summary.json::original"}
LEVELS = ["none", "shared\ncontact", "+ within\n10 mm", "+ within\n20 mm"]
sd = SourceData("Figure 4")


def mean_ci90(vals):
    """Mean and t-based 90% CI across patients, as for every interval in this figure."""
    from scipy import stats
    v = np.asarray(vals, float)
    m, se = v.mean(), v.std(ddof=1) / np.sqrt(v.size)
    t = stats.t.ppf(0.95, v.size - 1)
    return float(m), float(m - t * se), float(m + t * se), int(v.size)


def check():
    """Every source must describe the same 87 patients, and the shared conditions must agree."""
    bad = []
    for c in ("standard", "contact_sharing_removed", "distance_matched_removed"):
        if DM[c][CUT]["n_subjects"] != N_EXPECTED:
            bad.append(f"DM {c} n={DM[c][CUT]['n_subjects']}")
    for c in ("standard", "contact_inner", "contact_R10_inner", "contact_R20_inner"):
        if DT[c][CUT]["n_subjects"] != N_EXPECTED:
            bad.append(f"DT {c} n={DT[c][CUT]['n_subjects']}")
    for c in ("contact_inner", "contact_R10_inner", "contact_R20_inner"):
        if INNER_BCV[c][CUT]["n_subjects"] != N_EXPECTED:
            bad.append(f"INNER_BCV {c} n={INNER_BCV[c][CUT]['n_subjects']}")
    for c in ("standard", "contact", "contact_R10", "contact_R20"):
        if S[c][CUT]["n"] != N_EXPECTED:
            bad.append(f"P1 {c} n={S[c][CUT]['n']}")
    # DISTANCE_MATCHED's standard and contact-sharing conditions repeat those of the blocked
    # evaluation summarized in blocked_cv_summary.json: their arm means must agree
    for p18, p1 in (("standard", "standard"), ("contact_sharing_removed", "contact")):
        for a in ("operator_v2", "combo_oldmask", "within_mean", "distance_retuned"):
            if abs(DM[p18][CUT]["arm_means"][a] - S[p1][CUT]["means"][a]) > 1e-9:
                bad.append(f"DM {p18}.{a} != P1 {p1}")
    if bad:
        raise SystemExit("Figure 4 inputs disagree:\n  " + "\n  ".join(bad))


LEVELS = ["none", "shared", "+10", "+20"]


def per_patient(rows, cond, a, b=None):
    out = {}
    for k, r in rows.items():
        try:
            x = r[cond][CUT]
            v = x[a] - x[b] if b else x[a]
        except (KeyError, TypeError):
            continue
        if v is not None and np.isfinite(v):
            out[k] = float(v)
    return out


def verify(vals, mean, lo=None, hi=None, n=None, what=""):
    m, a, b, nn = mean_ci90(list(vals.values()))
    if abs(m - mean) > 1e-9 or (n is not None and nn != n) or (lo is not None and abs(a - lo) > 1e-9) \
            or (hi is not None and abs(b - hi) > 1e-9):
        raise SystemExit(f"{what}: per-patient mean {m} [{a}, {b}] n={nn} does not reproduce "
                         f"{mean} [{lo}, {hi}] n={n}")
    return m, a, b, nn


def panel_c(ax):
    """Panel a: model means with t-based 90% bands at each level of site removal."""
    x = np.arange(len(LEVELS))
    conds = ("standard", "contact_inner", "contact_R10_inner", "contact_R20_inner")
    handles = []
    series = [(a, model, per_patient(DT_PS, c, a), DT[c][CUT]["arm_means"][a], SRC["DT_PS"], c)
              for a, model in (("op_farjoint", "operator"), ("combo_farfit", "interpolation"),
                               ("within_mean", "mean map")) for c in conds]
    series += [("distance_retuned", "distance", per_patient(BCV_PS, c, "distance_retuned"),
                S[c][CUT]["means"]["distance_retuned"], "results/BLOCKED_CV_unequalized_per_subject.json", c)
               for c in ("standard", "contact", "contact_R10", "contact_R20")]
    for model in ("operator", "interpolation", "mean map", "distance"):
        rows = [r for r in series if r[1] == model]
        st = MODEL[model]
        stats_ = [verify(v, pub, n=N_EXPECTED, what=f"panel a {a} {c}") for a, _, v, pub, _, c in rows]
        m = np.array([q[0] for q in stats_])
        ax.fill_between(x, [q[1] for q in stats_], [q[2] for q in stats_], color=st["color"],
                        alpha=0.22, lw=0, zorder=2)
        h, = ax.plot(x, m, color=st["color"], lw=1.4, zorder=3, label=st["label"],
                     ls=(0, (3, 1.6)) if model == "distance" else "-")
        handles.append(h)
        for lvl, (a, _, v, pub, src, c), (mv, lo, hi, nn) in zip(LEVELS, rows, stats_):
            sd.add("a", a, level=lvl, condition=c, mean_r=mv, ci90_low=lo, ci90_high=hi, n=nn,
                   source=src, tuning=("Gaussian kernel tuned at the cut; training-only exclusion"
                                       if model == "distance" else
                                       "scored-contact tuning; training-and-tuning exclusion"))
    ax.set_xticks(x)
    ax.set_xticklabels(LEVELS)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.25, len(LEVELS) - 0.75)
    ax.set_ylim(0.1, 0.5)
    ax.set_yticks([0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_ylabel("held-out $r$")
    ax.set_xlabel("sites removed near the held-out pair (mm)")
    clean(ax)
    return handles


def panel_d(ax):
    """Panel b: operator against interpolation per patient, sites within 20 mm removed."""
    c = "contact_R20_inner"
    op = per_patient(DT_PS, c, "op_farjoint")
    it = per_patient(DT_PS, c, "combo_farfit")
    keys = sorted(set(op) & set(it))
    verify(op, DT[c][CUT]["arm_means"]["op_farjoint"], n=N_EXPECTED, what="panel b operator")
    verify(it, DT[c][CUT]["arm_means"]["combo_farfit"], n=N_EXPECTED, what="panel b interpolation")
    a = np.array([it[k] for k in keys])
    b = np.array([op[k] for k in keys])
    lo = min(a.min(), b.min()) - 0.03
    hi = max(a.max(), b.max()) + 0.03
    lo, hi = min(lo, -0.05), max(hi, 0.75)
    ax.plot([lo, hi], [lo, hi], color=GREY, ls=(0, (2, 2)), lw=0.6, zorder=1)
    up = b > a
    ax.scatter(a[up], b[up], s=20, color=TEAL, edgecolor="white", lw=0.4, alpha=0.9, zorder=3)
    ax.scatter(a[~up], b[~up], s=20, color=NAVY, edgecolor="white", lw=0.4, alpha=0.9, zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xticks([0, 0.25, 0.5, 0.75])
    ax.set_yticks([0, 0.25, 0.5, 0.75])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75"])
    ax.set_yticklabels(["0", "0.25", "0.5", "0.75"])
    ax.set_xlabel("interpolation $r$")
    ax.set_ylabel("operator $r$")
    clean(ax)
    for k, u, v in zip(keys, a, b):
        sd.add("b", "per_patient", subject=k, interpolation_r=float(u), operator_r=float(v),
               operator_higher=bool(v > u), condition=c, source=SRC["DT_PS"],
               tuning="scored-contact tuning; training-and-tuning exclusion; 60 mm")
    return int(up.sum()), len(keys)


def main():
    check()
    fig = figure(150, 64)      # the text width
    # a and b the same height (b is square, equal aspect)
    H_AB = 46.0
    ax_a = fig.add_axes(mm_rect(fig, 13.0, 5.0, 72.0, H_AB))
    ha = panel_c(ax_a)
    # inside the axes, in the band between the mean map (> 0.25) and distance only (< 0.17)
    ax_a.legend(handles=ha, loc="center", bbox_to_anchor=(0.5, (0.212 - 0.1) / 0.4), ncol=2,
                handlelength=2.2, columnspacing=2.0, borderaxespad=0, labelspacing=0.3,
                frameon=False)
    ax_b = fig.add_axes(mm_rect(fig, 101.0, 5.0, H_AB, H_AB))
    n_up, n_b = panel_d(ax_b)
    for L, x, top in (("a", 1.0, 1.5), ("b", 89.0, 1.5)):
        letter(fig, x, top, L)
    print("Figure 4 -- model means and operator against interpolation (60 mm, n = 87)")
    print(f"  panel b operator higher in {n_up} of {n_b}")
    return save(fig, "Figure_4", sd, max_w_mm=150.0)


if __name__ == "__main__":
    main()
