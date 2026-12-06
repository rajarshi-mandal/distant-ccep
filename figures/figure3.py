#!/usr/bin/env python
"""Figure 3: distant topography identifies the stimulated site.

  (a) similarity between each site's second-half probe map and every first-half template for the
      example patient (count-equalized), correct templates outlined
  (b) each patient's mean normalized rank (unscorable incorrect templates excluded), sorted
  (c) each decoding control and the neural reference of its own run: median rank as a bar from chance

Data, in reports/results: SITE_DECODING and site_decoding_per_subject, FLOORS and
floors_per_subject, FLOORS_CROSS_SUBJECT, PRESTIMULUS, MASK_COMPOSITION, dedup and
decoder_example_matrix.npz (analysis/decoder_example.py); and, in $CCEP_RESULTS (default
reports/results), DECODER_UNSCORED_EXCLUDED, LEAVE_TWO_OUT_DECODER(_per_subject),
CONTROLS_UNSCORED_EXCLUDED_per_subject and PRESTIMULUS_LEAVE_TWO_OUT(_per_subject). Every
per-patient series must reproduce the stored cohort median it is plotted against.

    python3 figures/figure3.py
"""
from __future__ import annotations

import numpy as np
from matplotlib.colors import TwoSlopeNorm

import json
import os
from pathlib import Path

from figstyle import (
    GREY, INK, LGREY, MGREY, MM, TEAL, TEAL_TXT, SourceData, J, REP, clean, cohort_of, figure,
    letter, mm_rect, save, twin_keys)
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

# diverging blue-white-red for similarity, symmetric about zero
CMAP_SIM = LinearSegmentedColormap.from_list(
    "sim", ["#1B2F5B", "#4F7FB0", "#BFD3E6", "#FFFFFF", "#F2C6B4", "#D9734E", "#8E2A12"])

DEC = J("results/SITE_DECODING.json")            # reports/results/SITE_DECODING.json
DECP = J("results/site_decoding_per_subject.json")
FL = J("results/FLOORS.json")                     # reports/results/FLOORS.json
XS = J("results/FLOORS_CROSS_SUBJECT.json")       # reports/results/FLOORS_CROSS_SUBJECT.json
PRESTIM = J("results/PRESTIMULUS.json")                 # reports/results/PRESTIMULUS.json
MC = J("results/MASK_COMPOSITION.json")           # reports/results/MASK_COMPOSITION.json
DEDUP = J("results/dedup.json")
NPZ = REP / "results" / "decoder_example_matrix.npz"
# Decoding-control results; $CCEP_RESULTS overrides the directory.
RES = Path(os.environ.get("CCEP_RESULTS", str(REP / "results")))
UNSCORED = json.loads((RES / "DECODER_UNSCORED_EXCLUDED.json").read_text())
LTO = json.loads((RES / "LEAVE_TWO_OUT_DECODER.json").read_text())
CONTROLS_PS = json.loads((RES / "CONTROLS_UNSCORED_EXCLUDED_per_subject.json").read_text())["rows"]
LTO_PS = json.loads((RES / "LEAVE_TWO_OUT_DECODER_per_subject.json").read_text())["rows"]
PRESTIM_LTO_PS = json.loads((RES / "PRESTIMULUS_LEAVE_TWO_OUT_per_subject.json").read_text())["rows"]
FL_PS = J("results/floors_per_subject.json")
NPZ = REP / "results/decoder_example_matrix.npz"
# normalized rank: dark teal (0, perfect) through white (0.5, chance) to warm gray (worse than chance)
CMAP_RANK = LinearSegmentedColormap.from_list("rank", ["#0A5A5A", TEAL, "#BFE6E4", "#FFFFFF",
                                                      "#E9DED3", "#B59A85"])
EXAMPLE_SUBJECT = "4080/sub-ccepAgeUMCU14"   # the Fig. 1 patient (figures/example_patient.py)

sd = SourceData("Figure 3")
TITLE_FIT = []


LETTER_X = {}


def panel_a(ax, fig, cax, sax=None):
    """Panel a: the example patient's count-equalized probe x template similarity matrix
    (analysis/decoder_example.py) and each probe's normalized rank of its own template."""
    if not NPZ.exists():
        raise SystemExit(
            f"{NPZ} is absent; panel (a) needs it. Run:\n"
            f"  CCEP_PROCESSED=data/cache_main python3 analysis/decoder_example.py")
    z = np.load(NPZ, allow_pickle=False)
    S = z["S_count_equalised"]
    key, n = str(z["subject"]), int(z["n_sites"])
    ce = DEC["variants"]["count_equalised"]      # SITE_DECODING.json::variants.count_equalised
    # color limits symmetric about zero, set by the largest |r| in the matrix
    lim = float(np.nanmax(np.abs(S)))
    edges = np.arange(len(S) + 1) - 0.5
    im = ax.pcolormesh(edges, edges, S, cmap=CMAP_SIM, norm=TwoSlopeNorm(0.0, -lim, lim),
                       shading="flat", linewidth=0, rasterized=False)
    im.set_edgecolor("face")
    ax.set_aspect("equal")
    ax.set_xlim(-0.5, len(S) - 0.5)
    ax.set_ylim(len(S) - 0.5, -0.5)
    ax.set_xlabel("template site")
    ax.set_ylabel("probe site")
    ax.set_xticks([0, n - 1]); ax.set_yticks([0, n - 1])
    ax.set_xticklabels(["1", str(n)]); ax.set_yticklabels(["1", str(n)])
    ax.tick_params(length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.4)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("similarity (r)", labelpad=2)
    cb.ax.tick_params(width=0.4, length=1.5, pad=1)
    cb.outline.set_linewidth(0.4)
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cb.set_ticks([-0.5, 0, 0.5] if lim >= 0.5 else [-0.25, 0, 0.25])
    diag = np.diag(S)
    off = S[~np.eye(n, dtype=bool)]
    sd.add("a", "example_matrix", subject=key, n_sites=n, colour_vmin=-lim, colour_vmax=lim,
           median_diagonal_r=float(np.nanmedian(diag)),
           median_off_diagonal_r=float(np.nanmedian(off)),
           cohort_mean_diag_support=ce["mean_diag_support"],
           cohort_mean_off_support=ce["mean_off_support"],
           cohort_median_diag_excess=ce["median_diag_excess"])
    for i in range(n):
        sd.add("a", "diagonal", probe=i, r=float(diag[i]))
    if key != EXAMPLE_SUBJECT:
        raise SystemExit(f"panel a: example matrix is {key}, but the caption says it is the "
                         f"Fig. 1 patient {EXAMPLE_SUBJECT}")
    for i in range(n):
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fc="none", ec=INK, lw=0.35, zorder=3))
    # each probe's normalized rank of its own template (equation 3, plan convention); drawn as a
    # strip when sax is given, always checked against the stored per-patient rank
    rk = []
    for i in range(n):
        row = S[i]
        order = np.argsort(-np.where(np.isfinite(row), row, -np.inf))
        rk.append(int(np.where(order == i)[0][0]) / (n - 1))
    rk = np.array(rk)
    pub = DECP[EXAMPLE_SUBJECT]["count_equalised"]["mean_norm_rank"]
    if abs(rk.mean() - pub) > 1e-12:
        raise SystemExit(f"panel a: strip mean {rk.mean()} != stored per-patient rank {pub}")
    if sax is not None:
        sax.pcolormesh([0, 1], edges, rk[:, None], cmap=CMAP_RANK, vmin=0, vmax=1, shading="flat",
                       rasterized=False).set_edgecolor("face")
        sax.set_ylim(len(S) - 0.5, -0.5)
        sax.set_xlim(0, 1)
        sax.set_axis_off()
    for i in range(n):
        sd.add("a", "probe_rank", probe=i, norm_rank=float(rk[i]))
    sd.add("a", "probe_rank_mean", mean_norm_rank=float(rk.mean()), stored=pub,
           source="reports/results/site_decoding_per_subject.json::<subject>.count_equalised")
    return n, lim


def sorted_patients():
    """Patients and their mean normalized ranks under the excluded convention (unscorable
    templates removed), sorted ascending as in panel b. Checks that DECODER_UNSCORED_EXCLUDED
    reproduces the plan-convention ranks and the stored excluded-convention median."""
    dropped = set(DEDUP["dropped"])
    subs = [k for k, v in DECP.items() if k not in dropped and v and v.get("count_equalised")]
    ce = DEC["variants"]["count_equalised"]
    if len(subs) != ce["n_subjects"]:
        raise SystemExit(f"panel b: {len(subs)} subjects, SITE_DECODING.json says {ce['n_subjects']}")
    ps = UNSCORED["per_subject"]
    bad = [k for k in subs if abs(ps[k]["plan_convention"]["mean_norm_rank"] - DECP[k]["count_equalised"]
                                  ["mean_norm_rank"]) > 1e-12]
    if bad:
        raise SystemExit(f"panel b: DECODER_UNSCORED_EXCLUDED does not reproduce {bad[:3]}")
    rank = np.array([ps[k]["unscored_excluded"]["mean_norm_rank"] for k in subs])
    if abs(float(np.median(rank)) - UNSCORED["unscored_excluded"]["median_norm_rank"]["median"]) > 1e-12:
        raise SystemExit("panel b: excluded-convention median does not reproduce")
    order = np.argsort(rank)
    return [subs[i] for i in order], rank[order]


def panel_b(ax, hax):
    subs, rank = sorted_patients()
    tw = twin_keys()
    x = np.arange(len(subs))
    ax.bar(x, rank, width=1.0, color=TEAL, edgecolor="white", lw=0.15, align="center", zorder=2)
    ax.axhline(0.5, color=GREY, ls=(0, (2, 2)), lw=0.7, zorder=3)
    med = float(np.median(rank))
    ax.set_xlim(-0.5, len(subs) - 0.5)
    ax.set_ylim(0, 0.6)
    ax.set_yticks([0, med, 0.5])
    ax.set_yticklabels(["0", f"{med:.2f}", "0.5"])
    ax.get_yticklabels()[1].set_color(TEAL_TXT)
    ax.yaxis.get_major_ticks()[1].tick1line.set_color(TEAL)
    ax.yaxis.get_major_ticks()[1].tick1line.set_markersize(4.5)
    ax.yaxis.get_major_ticks()[1].tick1line.set_markeredgewidth(1.2)
    ax.set_xticks([])
    ax.set_xlabel("patients, sorted")
    ax.set_ylabel("normalized rank $R$")
    clean(ax)
    hax.hist(rank, bins=np.linspace(0, 0.6, 25), orientation="horizontal", color=LGREY,
             edgecolor="white", lw=0.3)
    hax.axhline(med, color=TEAL, lw=1.0)
    hax.axhline(0.5, color=GREY, ls=(0, (2, 2)), lw=0.7)
    hax.set_ylim(0, 0.6)
    hax.set_yticks([])
    hax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(2, integer=True))
    hax.set_xlabel("patients", labelpad=1)
    clean(hax, left=False)
    for i, (k, r) in enumerate(zip(subs, rank)):
        sd.add("b", "norm_rank_unscorable_excluded", rank_position=i, subject=k,
               cohort=cohort_of(k, tw), norm_rank=float(r),
               norm_rank_plan_convention=DECP[k]["count_equalised"]["mean_norm_rank"])
    sd.add("b", "summary", median_norm_rank_unscorable_excluded=med, n_subjects=len(subs),
           chance=0.5, source="reports/results/DECODER_UNSCORED_EXCLUDED.json")
    return subs


FAMILY = {"raw masks": "#6E7F8F", "headline": "#2C4A6E", "epoch": "#A8B6C3",
          "mask composition": "#C9B79C", "residualized": "#7FA9BA"}


def control_rows(dropped):
    """Every arm with its per-patient ranks under the plan convention (unscorable templates ranked
    last) and its stored median; where per-patient ranks exist, their median must equal it."""
    def p19(f):
        out = {}
        for k, v in CONTROLS_PS.items():
            if k in dropped:
                continue
            try:
                out[k] = float(f(v))
            except (KeyError, TypeError):
                pass
        return out

    def plain(d, f):
        return {k: float(f(v)) for k, v in d.items() if k not in dropped and v and f(v) is not None}

    def safe(f):
        def g(v):
            try:
                return f(v)
            except (KeyError, TypeError):
                return None
        return g

    fl, xa, c1, mc = FL["arms"], XS["arms"]["count_equalised"], PRESTIM["arms"], MC["medians"]
    R = LTO["results"]
    rows = [
        ("neural, raw masks", "raw masks", True, plain(FL_PS, safe(lambda v: v["neural"]["mean_norm_rank"])),
         fl["neural"]["median_norm_rank"]),
        ("baseline noise, raw masks", "raw masks", False,
         plain(FL_PS, safe(lambda v: v["baseline_sd"]["mean_norm_rank"])), fl["baseline_sd"]["median_norm_rank"]),
        ("geometry, raw masks", "raw masks", False,
         plain(FL_PS, safe(lambda v: v["geometry"]["mean_norm_rank"])), fl["geometry"]["median_norm_rank"]),
        ("neural (headline)", "headline", True,
         plain(DECP, safe(lambda v: v["count_equalised"]["mean_norm_rank"])),
         DEC["variants"]["count_equalised"]["median_norm_rank"]),
        ("cross-subject", "headline", False, {}, xa["median_norm_rank"]),
        ("post-stimulus", "epoch", True, p19(lambda v: v["c1"]["post_stim"]["ranked_last"]["mean_norm_rank"]),
         c1["post_stim"]["median_norm_rank"]),
        ("pre-stimulus", "epoch", False, p19(lambda v: v["c1"]["PRE_STIM"]["ranked_last"]["mean_norm_rank"]),
         c1["PRE_STIM"]["median_norm_rank"]),
        ("neural, one draw", "mask composition", True,
         p19(lambda v: v["mask_composition"]["neural_single_draw"]["ranked_last"]["mean_norm_rank"]),
         0.5 - mc["neural_displacement"]),
        ("pool-matched mask", "mask composition", False,
         p19(lambda v: v["mask_composition"]["pool_matched"]["ranked_last"]["norm_rank"]),
         0.5 - mc["pool_matched_displacement"]),
        ("frozen field", "mask composition", False,
         p19(lambda v: v["mask_composition"]["frozen_field"]["ranked_last"]["mean_norm_rank"]),
         0.5 - mc["frozen_field_displacement"]),
        ("mask overlap", "mask composition", False,
         p19(lambda v: v["mask_composition"]["mask_jaccard"]["ranked_last"]["mean_norm_rank"]),
         0.5 - mc["mask_jaccard_displacement"]),
        ("neural, residualized", "residualized", True,
         plain(LTO_PS, safe(lambda v: v["neural"]["plan_scoring"]["mean_norm_rank"])),
         R["neural"]["unscored_ranked_last"]["median_norm_rank"]),
        ("baseline noise, residualized", "residualized", False,
         plain(LTO_PS, safe(lambda v: v["baseline_sd"]["plan_scoring"]["mean_norm_rank"])),
         R["baseline_sd"]["unscored_ranked_last"]["median_norm_rank"]),
        ("geometry, residualized", "residualized", False,
         plain(LTO_PS, safe(lambda v: v["geometry"]["plan_scoring"]["mean_norm_rank"])),
         R["geometry"]["unscored_ranked_last"]["median_norm_rank"]),
        ("pre-stimulus, residualized", "residualized", False,
         plain(PRESTIM_LTO_PS, safe(lambda v: v["neural"]["plan_scoring"]["mean_norm_rank"])),
         json.loads((RES / "PRESTIMULUS_LEAVE_TWO_OUT.json").read_text())["results"]["unscored_ranked_last"]
         ["pre_median_norm_rank"]),
    ]
    out = []
    for lab, fam, ref, per, pub in rows:
        if per:
            m = float(np.median(list(per.values())))
            if abs(m - pub) > 1e-9:
                raise SystemExit(f"panel c: {lab} per-patient median {m} != stored median {pub}")
        out.append(dict(label=lab, family=fam, reference=ref, per=per, median=float(pub)))
    return out


def panel_c(ax_bar, ax_fam):
    dropped = set(DEDUP["dropped"])
    rows = sorted(control_rows(dropped), key=lambda r: r["median"])
    y = np.arange(len(rows))
    for yi, r in zip(y, rows):
        col = TEAL if r["reference"] else MGREY
        ax_bar.barh(yi, r["median"] - 0.5, left=0.5, height=0.66, color=col, edgecolor="none",
                    zorder=2)
    ax_bar.axvline(0.5, color=INK, lw=0.6, zorder=3)
    ax_bar.set_ylim(len(rows) - 0.5, -0.5)
    ax_bar.set_xlim(0, 0.56)
    ax_bar.set_xticks([0, 0.25, 0.5])
    ax_bar.set_xticklabels(["0", "0.25", "0.5"])
    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels([r["label"] for r in rows])
    ax_bar.set_xlabel("median $R$")
    clean(ax_bar, left=False)
    ax_bar.tick_params(axis="y", length=0, pad=7.5)
    # family strip, between the labels and the bars
    for yi, r in zip(y, rows):
        ax_fam.add_patch(plt.Rectangle((0, yi - 0.5), 1, 1, fc=FAMILY[r["family"]], ec="white",
                                       lw=0.4))
    ax_fam.set_xlim(0, 1)
    ax_fam.set_ylim(len(rows) - 0.5, -0.5)
    ax_fam.set_axis_off()
    for r in rows:
        sd.add("c", r["label"], family=r["family"], role="reference" if r["reference"] else "control",
               convention="plan (unscorable templates ranked last)", median_norm_rank=r["median"],
               n_patients=len(r["per"]))
        for k, v in r["per"].items():
            sd.add("c", r["label"] + " per patient", subject=k, norm_rank=v)
    return rows


def main():
    # 150 mm (the text width); a is a square matrix, c the control bars
    fig = figure(150, 134)
    axA = fig.add_axes(mm_rect(fig, 10.0, 4.0, 44.0, 44.0))
    cax = fig.add_axes(mm_rect(fig, 56.0, 4.0, 1.6, 24.0))
    axB = fig.add_axes(mm_rect(fig, 87.0, 4.0, 46.0, 44.0))
    hax = fig.add_axes(mm_rect(fig, 134.5, 4.0, 11.0, 44.0))
    n, lim = panel_a(axA, fig, cax, None)
    subs = panel_b(axB, hax)
    # c's bars, with their labels and key, centered on the a-b row above
    w_bar = 0.85 * 92.0
    fam = fig.add_axes(mm_rect(fig, 40.0, 66.0, 1.6, 52.0))
    axC = fig.add_axes(mm_rect(fig, 42.0, 66.0, w_bar, 52.0))
    rows = panel_c(axC, fam)
    # family key under the bars
    kax = fig.add_axes(mm_rect(fig, 42.0, 127.0, w_bar, 6.0))
    kax.set_axis_off()
    hs = [mpl.patches.Patch(fc=c, ec="none") for c in FAMILY.values()]
    kax.legend(hs, ["raw masks (n = 71)", "headline", "post vs pre", "mask composition",
                    "residualized"], loc="center", ncol=5, handlelength=0.9,
               handletextpad=0.35, columnspacing=0.9, borderaxespad=0, frameon=False)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    mm = lambda px: px / fig.dpi / MM

    def span(axes):
        bb = [a.get_tightbbox(r) for a in axes]
        return mm(min(b.x0 for b in bb)), mm(max(b.x1 for b in bb))
    top_lo, top_hi = span([axA, cax, axB, hax])
    c_lo, c_hi = span([axC, fam])
    dx = (top_lo + top_hi) / 2 - (c_lo + c_hi) / 2
    W_fig = fig.get_size_inches()[0] / MM
    for a in (axC, fam):
        pos = a.get_position()
        a.set_position([pos.x0 + dx / W_fig, pos.y0, pos.width, pos.height])
    pos = kax.get_position()            # the key centered under the whole of c
    kax.set_position([(c_lo + dx) / W_fig, pos.y0, (c_hi - c_lo) / W_fig, pos.height])
    print(f"  panel c: bars {w_bar:.1f} mm; c spans {c_lo + dx:.1f}-{c_hi + dx:.1f} mm, "
          f"row a-b spans {top_lo:.1f}-{top_hi:.1f} mm")
    for L, x, top in (("a", 0.5, 1.0), ("b", 74.0, 1.0), ("c", c_lo + dx - 3.0, 60.0)):
        letter(fig, x, top, L)
    print("Figure 3  --  site decoding and its controls")
    print(f"  panel a: {n} sites, color limit +/-{lim:.3f}; panel c: {len(rows)} rows; "
          f"panel b: {len(subs)} patients")
    return save(fig, "Figure_3", sd, max_w_mm=150.0)


if __name__ == "__main__":
    main()
