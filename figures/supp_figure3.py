"""Supplementary Figure 3 -- tuning budgets and the model comparison under standard evaluation.

  (a) inner-loop evaluations per outer fold for each model under all-contact tuning, log scale,
      sorted bars (teal operator, navy interpolation, greys the distance models: darker with the
      full inner loop, lighter with the inner loop capped at 8 folds)
  (b) operator minus montage-tuned neighbor interpolation at contacts >= 60 mm under distant-cut
      tuning, one bar per patient, sorted (teal, operator higher; navy, interpolation higher),
      with the mean paired difference (dashed line; at the right, with its t-based 90% CI) and the
      +/-0.05 equivalence margin (band)

Data: reports/results/TUNING_BUDGET.json (a) and MODEL_COMPARISON.json (b); the plotted values
are written to Supp_Figure_3.csv next to the figure.

    python3 figures/supp_figure3.py
"""
from __future__ import annotations

import csv

import matplotlib as mpl
import numpy as np
from matplotlib.lines import Line2D
from scipy import stats

from figstyle import FIGS, INK, LGREY, MGREY, NAVY, TEAL, J, clean, figure, letter, mm_rect, save

LABEL = {"propagation operator": "operator", "neighbour interpolation": "interpolation",
         "distance, retuned": "distance kernel", "exponential, retuned": "exponential kernel",
         "two-component (family)": "two-component family", "gravity (family)": "gravity family",
         "power-law (family)": "power-law family", "matérn-3/2 (family)": "Matérn-3/2 family",
         "gaussian (family)": "Gaussian family", "exponential (family)": "exponential family"}
ARM_LABEL = {"operator_v2": "propagation operator", "combo": "neighbour interpolation",
             "distance_retuned": "distance, retuned", "exponential": "exponential, retuned",
             "family_gravity": "gravity (family)", "family_twocomp": "two-component (family)",
             "family_gaussian": "gaussian (family)", "family_matern32": "matérn-3/2 (family)",
             "family_exponential": "exponential (family)", "family_powerlaw": "power-law (family)"}
CUT, DELTA = "60", 0.05


def data():
    """The plotted values: (a) evaluations per outer fold per model; (b) per-patient operator minus
    interpolation at 60 mm, sorted, and their mean with its paired t-based 90% CI."""
    tb, rs = J("results/TUNING_BUDGET.json"), J("results/MODEL_COMPARISON.json")
    ev = tb["evaluations_per_outer_fold"]
    out = []
    for a in sorted(ev, key=lambda a: ev[a]["evaluations_per_outer_fold"]):
        out.append(dict(panel="a", series=ARM_LABEL.get(a, a), arm_key=a, grid_points=ev[a]["grid_points"],
                        inner_folds=ev[a]["inner_folds"],
                        evaluations_per_outer_fold=ev[a]["evaluations_per_outer_fold"],
                        inner_loop_capped=str(a not in ("operator_v2", "combo", "distance_retuned", "exponential"))))
    ps = rs["per_subject"]
    subs = [k for k, v in ps.items() if CUT in v and v[CUT].get("operator_v2") is not None]
    diff = np.array([ps[k][CUT]["operator_v2"] - ps[k][CUT]["combo_oldmask"] for k in subs])
    n, mean = diff.size, float(diff.mean())
    half = stats.t.ppf(0.95, n - 1) * diff.std(ddof=1) / np.sqrt(n)
    for i, xi in enumerate(np.argsort(diff)):
        out.append(dict(panel="b", series="operator_minus_combo", rank=i, subject=subs[xi],
                        operator_minus_combo=float(diff[xi])))
    out.append(dict(panel="b", series="summary", mean_operator_minus_combo=mean, ci90_low=mean - half,
                    ci90_high=mean + half, equivalence_delta=DELTA, n_subjects=n))
    return out


ROWS = data()


def rows(panel, series=None):
    return [{k: str(v) for k, v in r.items()} for r in ROWS
            if r["panel"] == panel and (series is None or r["series"] == series)]


def panel_a(ax):
    rs = [r for r in rows("a") if r["series"] in LABEL]
    rs.sort(key=lambda r: float(r["evaluations_per_outer_fold"]))
    y = np.arange(len(rs))
    for yi, r in zip(y, rs):
        v = float(r["evaluations_per_outer_fold"])
        name = r["series"]
        col = (TEAL if name == "propagation operator" else NAVY if name == "neighbour interpolation"
               else LGREY if r["inner_loop_capped"] == "True" else MGREY)
        ax.barh(yi, v - 10, left=10, height=0.66, color=col, edgecolor="none", zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(10, 2e4)
    ax.set_xticks([10, 100, 1000, 10000])
    ax.set_xticklabels(["10", "100", "1,000", "10,000"])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[r["series"]] for r in rs])
    ax.set_ylim(-0.6, len(rs) - 0.4)
    ax.set_xlabel("inner-loop evaluations\nper outer fold")
    clean(ax, left=False)
    ax.tick_params(axis="y", length=0, pad=2)


def panel_b(ax):
    pr = sorted(rows("b", "operator_minus_combo"), key=lambda r: int(r["rank"]))
    d = np.array([float(r["operator_minus_combo"]) for r in pr])
    if np.any(np.diff(d) < 0):
        raise SystemExit("panel b: the source rows are not sorted by the difference")
    sm = rows("b", "summary")[0]
    mean, lo, hi = (float(sm[k]) for k in ("mean_operator_minus_combo", "ci90_low", "ci90_high"))
    dl = float(sm["equivalence_delta"])
    if abs(d.mean() - mean) > 1e-12 or len(d) != int(sm["n_subjects"]):
        raise SystemExit("panel b: per-patient values do not reproduce the stored mean")
    x = np.arange(len(d))
    ax.axhspan(-dl, dl, color=LGREY, alpha=0.55, lw=0, zorder=0)
    ax.bar(x, d, width=1.0, color=np.where(d > 0, TEAL, NAVY), edgecolor="white", lw=0.15,
           zorder=2)
    ax.axhline(0, color=INK, lw=0.5, zorder=3)
    ax.axhline(mean, color=INK, lw=0.8, ls=(0, (3, 1.5)), zorder=4)
    # the mean with its 90% CI as one summary mark to the right of the bars
    xs = len(d) + 3.5
    ax.errorbar([xs], [mean], yerr=[[mean - lo], [hi - mean]], fmt="o", ms=3.6, color=INK,
                elinewidth=1.0, capsize=0, zorder=5, clip_on=False)
    ax.set_xlim(-0.6, len(d) + 6.0)
    ax.set_ylim(-0.55, 0.15)
    ax.set_yticks([-0.5, -0.25, 0])
    ax.set_yticklabels(["−0.5", "−0.25", "0"])
    ax.set_xticks([])
    ax.set_xlabel("patients, sorted")
    ax.set_ylabel("operator − interpolation ($r$)")
    clean(ax)
    hs = [Line2D([], [], color=INK, lw=1.0, marker="o", ms=3.4),
          mpl.patches.Patch(fc=LGREY, alpha=0.55, ec="none")]
    ax.legend(hs, ["mean (90% CI)", "±0.05 margin"], loc="lower right", bbox_to_anchor=(0.97, 0.0),
              handlelength=1.2, handletextpad=0.4, labelspacing=0.2, borderaxespad=0.2,
              frameon=False)


def main():
    fig = figure(160, 52)
    axa = fig.add_axes(mm_rect(fig, 33.0, 3.0, 36.0, 38.0))
    axb = fig.add_axes(mm_rect(fig, 88.0, 3.0, 70.0, 38.0))
    panel_a(axa)
    panel_b(axb)
    for L, x in (("a", 0.5), ("b", 76.0)):
        letter(fig, x, 0.5, L)
    FIGS.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for r in ROWS for k in r))
    with open(FIGS / "Supp_Figure_3.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(ROWS)
    return save(fig, "Supp_Figure_3", None, max_w_mm=183.0)


if __name__ == "__main__":
    main()
