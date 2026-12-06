#!/usr/bin/env python
"""Figure 2: reliability of distant response maps.

  (a) each patient's median per-site split-half reliability at contacts >= 40 mm without
      residualization, residualized on receptivity, and on receptivity and distance
  (b) the receptivity- and distance-residualized reliability by recording protocol, box width
      proportional to sqrt(n)
  (c) receptivity-residualized minus unresidualized reliability, per patient and distance bin

Data: reports/results/RELIABILITY.json, reliability_per_subject.json and dedup.json; protocol
groups from reports/summaries/polarity_twins.json. The per-patient values must reproduce the
cohort medians, IQRs, per-dataset medians and bin medians stored in RELIABILITY.json.

    python3 figures/figure2.py
"""
from __future__ import annotations

import numpy as np


from figstyle import (
    COHORT, COHORT_SHORT, GREY, INK, NAVY, TEAL, SourceData, J, boxes, clean, cohort_of, figure,
    letter, manifest_of, mm_rect, save, twin_keys)
import matplotlib.pyplot as plt  # noqa: E402  (after figstyle, which selects Agg)
import matplotlib as mpl

RELIABILITY = J("results/RELIABILITY.json")                  # reports/results/RELIABILITY.json
PS = J("results/reliability_per_subject.json")             # reports/results/reliability_per_subject.json
DEDUP = J("results/dedup.json")                # reports/results/dedup.json

VARIANTS = [("raw", "per_site_raw_median", "per_site_raw_SB", "raw", GREY),
            ("receptivity", "per_site_receptivity_median", "per_site_receptivity_SB",
             "receptivity-\nresidualized", NAVY),
            ("distance", "per_site_distance_median", "per_site_distance_SB",
             "+ distance\nresidualized", TEAL)]

sd = SourceData("Figure 2")
TITLE_FIT = []
LETTER_X = {}


def cohort():
    """Evaluable patients: the 93 records minus the four duplicates in dedup.json minus
    4774/sub-MAYO04, which is stored as null (no evaluable distant contacts); n = 88."""
    dropped = set(DEDUP["dropped"])
    ev = [k for k in PS if k not in dropped and PS[k]
          and PS[k].get("per_site_raw_median") is not None]
    if len(ev) != RELIABILITY["n_subjects"]:
        raise SystemExit(f"{len(ev)} evaluable subjects, RELIABILITY says {RELIABILITY['n_subjects']}")
    return ev


def licence(ev):
    """Check that the per-patient file reproduces RELIABILITY.json's estimands, per-site IQRs and
    per-dataset medians; exit otherwise."""
    bad = []
    for _, fld, est, _, _ in VARIANTS:
        got = float(np.median([PS[k][fld] for k in ev]))
        if abs(got - RELIABILITY["estimands"][est]) > 1e-12:
            bad.append(f"{est}: {got:.14f} vs {RELIABILITY['estimands'][est]:.14f}")
    for name in ("receptivity", "distance"):
        pub = RELIABILITY["per_site_IQR"][name]           # RELIABILITY.json::per_site_IQR
        for i, q in enumerate(("q25", "q75")):
            got = float(np.median([PS[k][f"per_site_{name}_{q}"] for k in ev]))
            if abs(got - pub[i]) > 1e-12:
                bad.append(f"per_site_IQR.{name}.{q}: {got:.14f} vs {pub[i]:.14f}")
    for d, row in RELIABILITY["by_dataset"].items():      # RELIABILITY.json::by_dataset
        v = [PS[k]["per_site_receptivity_median"] for k in ev if "ds00" + k.split("/")[0] == d]
        if len(v) != row["n_subjects"] or abs(float(np.median(v)) - row["per_site_SB_median"]) > 1e-12:
            bad.append(f"by_dataset.{d}: n={len(v)}/{row['n_subjects']} "
                       f"median={np.median(v):.14f} vs {row['per_site_SB_median']:.14f}")
    if bad:
        raise SystemExit("reliability_per_subject.json does not reproduce RELIABILITY.json:\n  "
                         + "\n  ".join(bad))



XC = [10.0, 25.0, 35.0, 45.0, 55.0, 65.0, 75.0]     # bin centers; the open 70+ bin drawn at 75
XW = [14.0, 8.4, 8.4, 8.4, 8.4, 8.4, 8.4]           # violin widths (mm of distance axis)
VCOL = {"raw": "#C9D1D8", "receptivity": "#7FA9BA", "distance": TEAL}
BIN_SHADE = mpl.colors.LinearSegmentedColormap.from_list("bins", ["#D7EFEF", TEAL, "#0A5A5A"])
YB = (-0.66, 0.90)                                  # main axis of panel c; beyond it, a broken segment


def panel_a(ax, ev):
    data, cols = [], []
    for name, fld, est, label, _ in VARIANTS:
        v = np.array([PS[k][fld] for k in ev])
        med = RELIABILITY["estimands"][est]
        if abs(float(np.median(v)) - med) > 1e-12:
            raise SystemExit(f"panel a: plotted median != stored median {med}")
        data.append(v)
        cols.append(VCOL[name])
        q1, q3 = np.percentile(v, [25, 75])
        for k in ev:
            sd.add("a", label.replace("\n", " "), subject=k, per_site_SB=PS[k][fld])
        sd.add("a", label.replace("\n", " ") + " summary", cohort_median=med, q25=float(q1),
               q75=float(q3), n_subjects=len(ev), box="IQR; whiskers 1.5 IQR; circles beyond")
    boxes(ax, data, range(3), cols, widths=0.56)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["none", "recept.", "+ dist."])
    ax.set_xlabel("residualized on")
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(-0.05, 1.0)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_ylabel("split-half reliability $\\rho$")
    clean(ax)


def panel_b(ax, axt, ev):
    """Panel c: per-patient paired differences by distance bin (violins), with a broken segment above."""
    bins = RELIABILITY["paired_bin_differences"]          # RELIABILITY.json::paired_bin_differences
    keys = list(bins)
    sub_bins = sorted({b for k in ev for b in PS[k].get("bins", {})},
                      key=lambda b: float(b.split("-")[0]))
    lower = {b: float(b[:-2].split("-")[0]) for b in keys}
    match = {b: next(sb for sb in sub_bins if float(sb.split("-")[0]) == lower[b]) for b in keys}
    if len(set(match.values())) != len(keys):
        raise SystemExit(f"bin key mapping is not one-to-one: {match}")
    for a in (ax, axt):
        a.axhline(0.0, color=INK, lw=0.5, zorder=1)
    n_top = 0
    for i, b in enumerate(keys):
        row = bins[b]
        pk = match[b]
        per = np.array([PS[k]["bins"][pk]["paired_diff"] for k in ev
                        if PS[k].get("bins", {}).get(pk, {}).get("paired_diff") is not None], float)
        if len(per) != row["n_subjects"]:
            raise SystemExit(f"bin {b}: {len(per)} values, RELIABILITY.json says {row['n_subjects']}")
        if abs(float(np.median(per)) - row["median_paired_diff"]) > 1e-12:
            raise SystemExit(f"bin {b}: median {np.median(per)} != {row['median_paired_diff']}")
        col = BIN_SHADE(0.15 + 0.85 * i / (len(keys) - 1))
        xc = XC[i]
        inside = per[(per >= YB[0]) & (per <= YB[1])]
        vp = ax.violinplot([per], positions=[xc], widths=XW[i], showextrema=False,
                           showmedians=False, points=200, bw_method=0.35)
        for body in vp["bodies"]:
            body.set_facecolor(col)
            body.set_edgecolor(INK)
            body.set_linewidth(0.35)
            body.set_alpha(0.95)
        q1, med, q3 = np.percentile(per, [25, 50, 75])
        hb = 1.35          # half-width of the inner box, mm of the distance axis
        ax.add_patch(plt.Rectangle((xc - hb, q1), 2 * hb, q3 - q1, fc="white", ec=INK, lw=0.4,
                                   zorder=3))
        ax.plot([xc - hb, xc + hb], [med, med], color=INK, lw=0.9, zorder=4,
                solid_capstyle="butt")
        top = per[per > YB[1]]
        if top.size:
            axt.scatter(np.full(top.size, xc), top, s=7, facecolor="none", edgecolor=INK, lw=0.5,
                        zorder=4)
            n_top += top.size
        low = per[per < YB[0]]
        if low.size:
            raise SystemExit(f"bin {b}: {low.size} values below the axis")
        lo, hi = row["ci95_bootstrap"]
        sd.add("c", "bin_summary", distance_bin=b, n_subjects=row["n_subjects"],
               median_paired_diff=row["median_paired_diff"], q25=float(q1), q75=float(q3),
               ci95_low=lo, ci95_high=hi, sign_test_n_positive=row["sign_test"]["n_positive"],
               n_beyond_main_axis=int(top.size), violin="Gaussian KDE, bandwidth factor 0.35")
        for v in per:
            sd.add("c", "per_patient_paired_difference", distance_bin=b, paired_diff=float(v))
    ax.set_xticks([0, 20, 30, 40, 50, 60, 70])
    ax.set_xlim(0, 81)
    ax.set_ylim(*YB)
    ax.set_yticks([-0.5, 0, 0.5])
    ax.set_yticklabels(["−0.5", "0", "0.5"])
    ax.set_xlabel("distance from stimulated pair (mm)")
    ax.set_ylabel("$\\Delta\\rho$, residualized − raw")
    clean(ax)
    # broken segment above, for the one value beyond the main axis
    topv = max(float(PS[k]["bins"][b]["paired_diff"]) for k in ev for b in PS[k].get("bins", {})
               if PS[k]["bins"][b].get("paired_diff") is not None)
    axt.set_xlim(0, 81)
    axt.set_ylim(topv - 0.25, topv + 0.25)
    axt.set_yticks([round(topv, 1)])
    axt.set_yticklabels([f"{topv:.1f}"])
    axt.set_xticks([])
    axt.spines["bottom"].set_visible(False)
    clean(axt, bottom=False)
    for a, y in ((axt, 0.0), (ax, 1.0)):
        a.plot([-0.012, 0.012], [y - 0.03 * (1 if a is ax else 6), y + 0.03 * (1 if a is ax else 6)],
               transform=a.transAxes, color=INK, lw=0.5, clip_on=False)
    return n_top


def panel_c(ax, ev):
    """Panel b: receptivity- and distance-residualized reliability by recording protocol."""
    tw = twin_keys()
    order = list(COHORT)
    data, cols, pos, widths = [], [], [], []
    for x, g in enumerate(order):
        ks = [k for k in ev if cohort_of(k, tw) == g and PS[k].get("per_site_distance_median") is not None]
        v = np.array([PS[k]["per_site_distance_median"] for k in ks])
        data.append(v)
        cols.append(VCOL["distance"])     # the quantity of a's third box, in its color
        pos.append(x)
        widths.append(0.13 * np.sqrt(v.size))
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        sd.add("b", g, n_subjects=len(v), median=float(med), q25=float(q1), q75=float(q3),
               box_width_rule="0.13 * sqrt(n)", variant="receptivity- and distance-residualized")
        for k, xx in zip(ks, v):
            sd.add("b", g + " per patient", subject=k, per_site_SB=float(xx))
    boxes(ax, data, pos, cols, widths=widths)
    ax.set_xticks(pos)
    ax.set_xticklabels([COHORT_SHORT[g] for g in order], linespacing=1.0)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.65, len(order) - 0.35)
    ax.set_ylim(-0.05, 1.0)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_ylabel("split-half reliability $\\rho$")
    clean(ax)


def main():
    ev = cohort()
    licence(ev)
    # two rows within the 150 mm text block: a and b on top, the distance violins (c) below, centered
    fig = figure(150, 111)
    axA = fig.add_axes(mm_rect(fig, 12.0, 4.0, 50.0, 36.0))
    axB = fig.add_axes(mm_rect(fig, 86.0, 4.0, 60.0, 36.0))
    w_c = 72.0
    x_c = 12.0 + (134.0 - w_c) / 2
    axCt = fig.add_axes(mm_rect(fig, x_c, 60.0, w_c, 4.0))
    # c: a 4 mm strip for the value beyond the main axis, then the 35 mm main plot
    axC = fig.add_axes(mm_rect(fig, x_c, 65.5, w_c, 35.0))
    panel_a(axA, ev)
    n_top = panel_b(axC, axCt, ev)          # the violins, lettered c
    panel_c(axB, ev)                        # the protocol groups, lettered b
    for L, x, top in (("a", 0.5, 1.0), ("b", 74.0, 1.0), ("c", x_c - 11.5, 57.0)):
        letter(fig, x, top, L)
    print("Figure 2  --  distant reliability")
    print(f"  manifest: RELIABILITY {manifest_of(RELIABILITY)}; panel b values on the broken segment: {n_top}")
    return save(fig, "Figure_2", sd, max_w_mm=150.0)


if __name__ == "__main__":
    main()
