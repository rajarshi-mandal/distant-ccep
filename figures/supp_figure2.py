#!/usr/bin/env python
"""Supplementary Figure 2: the value of each additional stimulated site.

  (a) held-out correlation over all valid contacts against the number of stimulated training sites,
      cohort means with interquartile bands, for neighbor interpolation and the distance-only model;
      dashed line, the geometry-only anchor; right axis, the share of attainable variance
  (b) within-patient gain over each patient's own anchor: median with 95% bootstrap intervals

Data: reports/results/SITE_BUDGET.json and site_budget_per_subject.json; averaging the
per-patient file over the analyzed cohort must reproduce the stored curve, anchor and ceiling.

    python3 figures/supp_figure2.py
"""
from __future__ import annotations

import numpy as np

from figstyle import INK, MODEL, SourceData, J, clean, figure, letter, mm_rect, save

B = J("results/SITE_BUDGET.json")                     # reports/results/SITE_BUDGET.json
PS = J("results/site_budget_per_subject.json")        # reports/results/site_budget_per_subject.json
DEDUP = J("results/dedup.json")                       # reports/results/dedup.json

sd = SourceData("Supplementary Figure 2")


def cohort():
    """Patients in the per-subject file minus the duplicates in dedup.json; their number must equal
    SITE_BUDGET.json's n_subjects (89)."""
    keep = [s for s in PS if s not in set(DEDUP["dropped"])]
    if len(keep) != B["n_subjects"]:
        raise SystemExit(f"{len(keep)} subjects after de-duplication, SITE_BUDGET.json says "
                         f"{B['n_subjects']}")
    return keep


def licence(keep):
    """Check that averaging the per-subject file over `keep` reproduces SITE_BUDGET.json's curves
    and anchor (means) and median ceiling; exit otherwise."""
    bad = []
    for trace, tr in B["traces"].items():                # SITE_BUDGET.json::traces.*.curve
        for k, pub in tr["curve"].items():
            v = [PS[s]["curves"][trace][k] for s in keep if k in PS[s]["curves"][trace]]
            if abs(float(np.mean(v)) - pub) > 1e-12:
                bad.append(f"{trace} k={k}: {np.mean(v):.12f} vs {pub:.12f}")
    a = np.mean([PS[s]["anchors"]["geometry_fixed"] for s in keep])
    if abs(a - B["anchors"]["geometry_fixed"]) > 1e-12:
        bad.append(f"anchor: {a:.12f} vs {B['anchors']['geometry_fixed']:.12f}")
    c = np.median([PS[s]["ceiling"] for s in keep])
    if abs(c - B["median_ceiling"]) > 1e-12:             # SITE_BUDGET.json::median_ceiling
        bad.append(f"median ceiling: {c:.12f} vs {B['median_ceiling']:.12f}")
    if bad:
        raise SystemExit("site_budget_per_subject.json does not reproduce SITE_BUDGET.json:\n  "
                         + "\n  ".join(bad))
    return True


def main():
    keep = cohort()
    licence(keep)
    anchor = B["anchors"]["geometry_fixed"]
    ceil = B["median_ceiling"]
    ks = sorted(B["traces"]["combo"]["curve"], key=float)
    kf = np.array([float(k) for k in ks])
    series = {}
    for trace in ("combo", "distance_only"):
        pub = B["traces"][trace]["curve"]                # SITE_BUDGET.json::traces.<t>.curve
        y = np.array([pub[k] for k in ks])
        per = [[PS[s]["curves"][trace][k] for s in keep if k in PS[s]["curves"][trace]]
               for k in ks]
        q1 = np.array([np.percentile(v, 25) for v in per])
        q3 = np.array([np.percentile(v, 75) for v in per])
        series[trace] = (y, q1, q3, np.array([len(v) for v in per]))
    # circles for interpolation and squares for distance only; a square reads larger than a circle of
    # the same size, so its size is trimmed to match
    STY = {"combo": dict(MODEL["interpolation"], marker="o", ms=5.8),
           "distance_only": dict(MODEL["distance"], marker="s", ms=5.0)}
    LAB = {"combo": "interpolation", "distance_only": "distance only"}

    # drawn at its printed width; one key for both panels, in b's empty upper left
    LW, MS, MEW, EW = 1.7, 5.4, 0.7, 1.5
    fig = figure(84, 108)
    ax = fig.add_axes(mm_rect(fig, 14.0, 4.0, 56.0, 42.0))
    for trace in ("distance_only", "combo"):
        y, q1, q3, n = series[trace]
        st = STY[trace]
        ax.fill_between(kf, q1, q3, color=st["color"], alpha=0.12, lw=0, zorder=1)
        ax.plot(kf, y, color=st["color"], lw=LW, marker=st["marker"], ms=st["ms"], mec="white",
                mew=MEW, zorder=3, solid_capstyle="round", label=LAB[trace])
        for k, yy, a1, a3, nn in zip(ks, y, q1, q3, n):
            sd.add("a", trace, k=float(k), held_out_r=yy, iqr_low=a1, iqr_high=a3, n_subjects=nn)
    ax.axhline(anchor, color=INK, ls=(0, (2.0, 1.6)), lw=1.0, zorder=2, label="geometry ($k$ = 0)")
    sd.add("a", "geometry_fixed_anchor", k=0.0, held_out_r=anchor, n_subjects=B["n_subjects"])
    sd.add("a", "median_ceiling", held_out_r=ceil, n_subjects=B["n_subjects"])
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 6, 12, 24, 48])
    ax.set_xticklabels(["1", "3", "6", "12", "24", "48"])
    ax.xaxis.set_minor_locator(__import__("matplotlib").ticker.NullLocator())
    ax.set_xlim(kf[0] * 0.85, kf[-1] * 1.18)
    ax.set_ylim(0.55, 0.76)
    ax.set_yticks([0.55, 0.6, 0.65, 0.7, 0.75])
    ax.set_xlabel("training sites")
    ax.set_ylabel("held-out $r$")
    clean(ax)

    def fwd(r):
        return 100.0 * np.asarray(r, float) ** 2 / ceil ** 2

    def inv(p_):
        return ceil * np.sqrt(np.clip(np.asarray(p_, float), 0, None) / 100.0)
    sax = ax.secondary_yaxis("right", functions=(fwd, inv))
    sax.set_ylabel("% of attainable variance")
    sax.tick_params(length=2.0, width=0.5, pad=1.5)
    sax.spines["right"].set_linewidth(0.5)
    hs, ls_ = ax.get_legend_handles_labels()
    ns = series["combo"][3]

    axb = fig.add_axes(mm_rect(fig, 14.0, 62.0, 56.0, 36.0))
    rng = np.random.default_rng(20261106)
    axb.axhline(0, color=INK, ls=(0, (2.0, 1.6)), lw=1.0, zorder=2)
    for trace in ("distance_only", "combo"):
        st = STY[trace]
        med, lo95, hi95 = [], [], []
        for k in ks:
            d = np.array([PS[s]["curves"][trace][k] - PS[s]["anchors"]["geometry_fixed"]
                          for s in keep if k in PS[s]["curves"][trace]])
            boots = np.median(rng.choice(d, (4000, d.size)), axis=1)
            med.append(np.median(d)); lo95.append(np.percentile(boots, 2.5))
            hi95.append(np.percentile(boots, 97.5))
            sd.add("b", trace, k=float(k), paired_median_gain=float(np.median(d)),
                   ci95_low=float(lo95[-1]), ci95_high=float(hi95[-1]), n_subjects=int(d.size),
                   n_positive=int((d > 0).sum()))
        off = 0.96 if trace == "distance_only" else 1.04
        axb.vlines(kf * off, lo95, hi95, color=st["color"], lw=EW, zorder=3, capstyle="round")
        axb.plot(kf * off, med, color=st["color"], lw=LW, marker=st["marker"], ms=st["ms"],
                 mec="white", mew=MEW, zorder=4, solid_capstyle="round", label=LAB[trace])
    axb.set_xscale("log")
    axb.set_xticks([1, 3, 6, 12, 24, 48])
    axb.set_xticklabels(["1", "3", "6", "12", "24", "48"])
    axb.xaxis.set_minor_locator(__import__("matplotlib").ticker.NullLocator())
    axb.set_xlim(kf[0] * 0.85, kf[-1] * 1.18)
    axb.set_ylim(-0.055, 0.105)
    axb.set_yticks([-0.05, 0, 0.05, 0.1])
    axb.set_yticklabels(["\u22120.05", "0", "0.05", "0.1"])
    axb.set_xlabel("training sites")
    axb.set_ylabel("gain over geometry ($r$)")
    clean(axb)
    # one key for both panels, in b's empty upper left (above the curves at k <= 6)
    order = [ls_.index(LAB["combo"]), ls_.index(LAB["distance_only"]), ls_.index("geometry ($k$ = 0)")]
    axb.legend([hs[i] for i in order], [ls_[i] for i in order], loc="upper left",
               bbox_to_anchor=(0.0, 1.02), handlelength=2.2, handletextpad=0.5,
               borderaxespad=0.2, labelspacing=0.3, frameon=False)
    letter(fig, 1.0, 1.0, "a")
    letter(fig, 1.0, 57.0, "b")
    print("SI Figure 2  --  marginal value of stimulation")
    print(f"  anchor {anchor:.4f}; ceiling {ceil:.4f}; ks {[int(k) for k in kf]}; cohort per k "
          f"{dict(zip([int(k) for k in kf], [int(v) for v in ns]))}")
    return save(fig, "Supp_Figure_2", sd, max_w_mm=86)


if __name__ == "__main__":
    main()
