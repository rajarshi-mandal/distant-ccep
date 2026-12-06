"""Figure 1: distant responses to single-pulse stimulation, and the prediction design.

  (a) one stimulation site of the example patient on the fsaverage left pial surface: contacts within
      40 mm, and the distant contacts colored by early-response amplitude
  (b) every trial and the trial average at a near and a distant contact
  (c) the trial-averaged response of each distant contact, one band per contact at its distance
  (d) first-half against second-half amplitude at the distant contacts
  (e) the prediction design for the same held-out site, with every site within 20 mm removed

Data: reports/figwork/example_patient.npz and example_trials.npz (figures/example_patient.py and
example_trials.py), the example patient's cache in data/cache_main, and the fsaverage renders in
reports/figwork/brain (figures/brain_render.py). The example amplitudes must reproduce the cache.
Paths can be overridden with CCEP_EXAMPLE_NPZ, CCEP_EXAMPLE_TRIALS, CCEP_EXAMPLE_CACHE and
CCEP_BRAIN_DIR. COVER (data/trial_extract/ds004080, or CCEP_COVERAGE_DIR) is defined here for
Supplementary Figure 1.

    python3 figures/figure1.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.image as mpimg
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

from figstyle import (
    CMAP_TRACE, CORAL, INK, LGREY, NAVY, TEAL, SourceData, clean, figure, letter, mm_rect, save)

CMAP_MAP = mpl.colors.LinearSegmentedColormap.from_list(
    "map", ["#FBE7A1", "#9BD3B5", "#2BA39A", "#1F6E8C", "#1B2F5B"])

HOME = Path(__file__).resolve().parents[1]
NPZ = os.environ.get("CCEP_EXAMPLE_NPZ", str(HOME / "reports/figwork/example_patient.npz"))
TRIALS = os.environ.get("CCEP_EXAMPLE_TRIALS", str(HOME / "reports/figwork/example_trials.npz"))
BRAIN = Path(os.environ.get("CCEP_BRAIN_DIR", str(HOME / "reports/figwork/brain")))
COMPUTE = HOME / "data"
COVER = Path(os.environ.get("CCEP_COVERAGE_DIR", str(COMPUTE / "trial_extract/ds004080")))  # supp_figure1.py
CACHE = Path(os.environ.get("CCEP_EXAMPLE_CACHE",
                            str(COMPUTE / "cache_main/ds004080/sub-ccepAgeUMCU14.npz")))
HIDDEN_MM = 8.0     # a contact more than this far behind the visible surface is drawn faded
CUT, SCORE_CUT = 40.0, 60.0
TWIN, TTICKS = (-20.0, 150.0), [0, 50, 100, 150]     # time axis of panel b (ms)

Z = np.load(NPZ, allow_pickle=False)
TR = np.load(TRIALS, allow_pickle=False)
C = np.load(CACHE, allow_pickle=True)
sd = SourceData("Figure 1")
dist, amp, excl = Z["dist"], Z["amp"], Z["excl"]
xyz, names, t, avg = Z["xyz"], Z["names"], Z["t"], Z["avg"]
SITE = str(Z["site"])
far = (dist >= CUT) & ~excl
near = (dist < CUT) & ~excl
W_MM, H_MM = 183.0, 131.0

if list(C["contacts"]) != [str(n) for n in names] or str(TR["site"]) != SITE:
    raise SystemExit("cache, trial file and example file disagree on the montage or the site")
S_IDX = list(C["sites"]).index(SITE)
if np.nanmax(np.abs(C["responses"][S_IDX] - amp)) > 1e-9:
    raise SystemExit("example amplitudes do not reproduce the analysis cache")


def view(name):
    meta = json.loads((BRAIN / f"{name}.json").read_text())
    img = mpimg.imread(BRAIN / meta["png"])
    zb = np.load(BRAIN / f"{name}_zbuf.npy")
    return meta, img, zb


def project(meta, zb, p):
    """Screen position (mm) of fsaverage points, and how far each lies behind the visible surface."""
    R, U, Cm = (np.array(meta[k]) for k in ("right", "up", "toward_camera"))
    x0, x1, y0, y1 = meta["extent_mm"]
    sx, sy, dp = p @ R, p @ U, p @ Cm
    ix = ((sx - x0) / meta["zbuf_mm"]).astype(int).clip(0, zb.shape[1] - 1)
    iy = ((sy - y0) / meta["zbuf_mm"]).astype(int).clip(0, zb.shape[0] - 1)
    return sx, sy, zb[iy, ix] - dp


def show_brain(ax, meta, img, crop=None):
    x0, x1, y0, y1 = meta["extent_mm"]
    ax.imshow(img, extent=(x0, x1, y0, y1), origin="upper", interpolation="lanczos", zorder=0)
    if crop is None:
        crop = (x0, x1, y0, y1)
    ax.set_xlim(crop[0], crop[1])
    ax.set_ylim(crop[2], crop[3])
    ax.set_aspect("equal")
    ax.set_axis_off()


def select_examples():
    # near: of the scored contacts < 40 mm from the pair and >= 13 mm from it, the one whose
    # distance is closest to 20 mm; distant: the distant contact whose amplitude is closest to the
    # distant median (typical, not the largest).
    cand = np.where(near & (dist >= 13))[0]
    i_n = cand[np.argmin(np.abs(dist[cand] - 20.0))]
    fidx = np.where(far)[0]
    i_f = fidx[np.argmin(np.abs(amp[fidx] - np.median(amp[fidx])))]
    return i_n, i_f


# ------------------------------------------------------------------------------------- panel a
def panel_a(fig, i_n, i_f, x_mm, top_mm, w):
    meta, img, zb = view("lh_example")
    x0, x1, y0, y1 = meta["extent_mm"]
    h = w * (y1 - y0) / (x1 - x0)
    ax = fig.add_axes(mm_rect(fig, x_mm, top_mm, w, h))
    show_brain(ax, meta, img)
    sx, sy, gap = project(meta, zb, xyz)
    hid = gap > HIDDEN_MM
    norm = mpl.colors.LogNorm(vmin=30, vmax=float(np.nanmax(amp[far])))
    for sel, alpha in ((~hid, 1.0), (hid, 0.30)):
        m = near & sel
        ax.scatter(sx[m], sy[m], s=5, facecolor="white", edgecolor="#55606B", lw=0.35,
                   alpha=alpha, zorder=3)
        m = far & sel
        ax.scatter(sx[m], sy[m], s=12, c=amp[m], cmap=CMAP_MAP, norm=norm, edgecolor=INK,
                   lw=0.4, alpha=alpha, zorder=4)
    sc = ax.scatter([], [], c=[], cmap=CMAP_MAP, norm=norm)
    ax.scatter(sx[excl], sy[excl], s=34, marker="*", color=CORAL, edgecolor=INK, lw=0.35, zorder=6)
    for i, col in ((i_n, NAVY), (i_f, TEAL)):
        ax.scatter([sx[i]], [sy[i]], s=44, facecolor="none", edgecolor=col, lw=1.0, zorder=5)
    for i in range(len(names)):
        if excl[i]:
            continue
        sd.add("a", "contact", contact=str(names[i]), x_mm=float(xyz[i, 0]),
               y_mm=float(xyz[i, 1]), z_mm=float(xyz[i, 2]), distance_mm=float(dist[i]),
               n1_uV=float(amp[i]), distant=bool(far[i]), behind_visible_surface=bool(hid[i]))
    sd.add("a", "view", surface=meta["surface"], azimuth_deg=meta["azimuth_deg"],
           elevation_deg=meta["elevation_deg"], tinted_within_mm=meta["tinted_within_mm"],
           n_contacts=int((~excl).sum()), n_distant=int(far.sum()),
           n_behind_surface=int((hid & ~excl).sum()), site=SITE, n_trials=int(Z["n_trials"]))
    # color bar and marker key under the brain
    top = top_mm + h + 1.0
    cax = fig.add_axes(mm_rect(fig, x_mm + 3.0, top + 1.0, 24.0, 1.5))
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.solids.set_rasterized(False)
    cb.outline.set_linewidth(0.4)
    ticks = [v for v in (30, 100, 300) if norm.vmin <= v <= norm.vmax]
    cb.ax.xaxis.set_major_locator(FixedLocator(ticks))
    cb.ax.xaxis.set_minor_locator(NullLocator())
    cb.ax.set_xticklabels([str(v) for v in ticks])
    cb.ax.tick_params(width=0.4, length=1.5, pad=1)
    cb.set_label("amplitude (µV)", labelpad=1.0)
    kax = fig.add_axes(mm_rect(fig, x_mm + 34.0, top - 0.8, w - 34.0, 10.0))
    kax.set_axis_off()
    hs = [Line2D([], [], ls="none", marker="*", ms=6.5, mfc=CORAL, mec=INK, mew=0.35),
          Line2D([], [], ls="none", marker="o", ms=3.0, mfc="white", mec=INK, mew=0.4),
          mpl.patches.Patch(fc="#F2D3C9", ec=CORAL, lw=0.6)]
    kax.legend(hs, ["stimulated pair", "contact < 40 mm", "within 40 mm"], loc="upper left",
               ncol=1, handlelength=1.0, handletextpad=0.4, labelspacing=0.15, borderaxespad=0,
               frameon=False)
    return top + 10.0


# ------------------------------------------------------------------------------------- panel b
def panel_b(fig, x_mm, top_mm, w_mm, i_n, i_f, h_tr=21.0, gap=3.5):
    tt = TR["t"] * 1e3
    trials = TR["trials"]
    axes = []
    for k, (i, col, lab) in enumerate(((i_n, NAVY, "near"), (i_f, TEAL, "distant"))):
        ax = fig.add_axes(mm_rect(fig, x_mm, top_mm + k * (h_tr + gap), w_mm, h_tr))
        ax.axvspan(10, 100, color=LGREY, alpha=0.45, lw=0, zorder=0)
        ax.axvline(0, color=INK, lw=0.4, zorder=1)
        for j in range(trials.shape[0]):
            ax.plot(tt, trials[j, i], color="#9AA7B2", lw=0.3, alpha=0.8, zorder=2)
        m = np.nanmean(trials[:, i], axis=0)
        ax.plot(tt, m, color=col, lw=1.1, zorder=3)
        clean(ax)
        ax.set_xlim(*TWIN)
        ax.set_xticks(TTICKS)
        inw = (tt >= TWIN[0]) & (tt <= TWIN[1])
        ylo, yhi = np.nanmin(trials[:, i, inw]), np.nanmax(trials[:, i, inw])
        ax.set_ylim(ylo - 0.05 * (yhi - ylo), yhi + 0.05 * (yhi - ylo))
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
        ax.set_ylabel("µV", labelpad=1)
        if k == 0:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("time after pulse (ms)")
        for j in range(trials.shape[0]):
            for t_, v in zip(tt[::4], trials[j, i, ::4]):
                sd.add("b", lab + "_trial", contact=str(names[i]), distance_mm=float(dist[i]),
                       trial=j, t_ms=float(t_), uV=float(v) if np.isfinite(v) else None)
        for t_, v in zip(tt, m):
            sd.add("b", lab + "_mean", contact=str(names[i]), distance_mm=float(dist[i]),
                   t_ms=float(t_), uV=float(v) if np.isfinite(v) else None)
        axes.append(ax)
    sd.add("b", "selection_rule", near_rule="scored contact < 40 mm with distance >= 13 mm "
           "closest to 20 mm", near_contact=str(names[i_n]), near_distance_mm=float(dist[i_n]),
           distant_rule="distant contact whose amplitude is closest to the distant median",
           distant_contact=str(names[i_f]), distant_distance_mm=float(dist[i_f]),
           window_ms="10-100 (shaded)", n_trials=int(trials.shape[0]),
           trial_rows_in_csv="every 4th sample")
    return top_mm + 2 * h_tr + gap


# ------------------------------------------------------------------------------------- panel c
def panel_c_carpet(fig, x_mm, top_c, w_mm, h_carpet):
    """Every distant contact's trial average, one band per contact at its own distance."""
    ax = fig.add_axes(mm_rect(fig, x_mm, top_c, w_mm, h_carpet))
    cax = fig.add_axes(mm_rect(fig, x_mm + w_mm + 1.2, top_c, 1.4, 10.5))
    idx = np.where(far)[0]
    idx = idx[np.argsort(dist[idx])]
    d = dist[idx]
    edges = np.concatenate([[d[0] - (d[1] - d[0]) / 2], (d[1:] + d[:-1]) / 2,
                            [d[-1] + (d[-1] - d[-2]) / 2]])
    wt = (t >= TWIN[0] / 1e3) & (t <= TWIN[1] / 1e3)
    tm = t[wt] * 1e3
    te = np.concatenate([[tm[0]], (tm[1:] + tm[:-1]) / 2, [tm[-1]]])
    A = avg[idx][:, wt]
    lim = float(np.nanpercentile(np.abs(A), 97))
    pc = ax.pcolormesh(te, edges, np.ma.masked_invalid(A), cmap=CMAP_TRACE,
                       norm=mpl.colors.TwoSlopeNorm(0.0, -lim, lim), shading="flat",
                       linewidth=0, rasterized=False)
    pc.set_edgecolor("face")
    ax.axvline(0, color=INK, lw=0.4)
    ax.axvline(10, color=INK, lw=0.4, ls=(0, (1.5, 1.5)))
    ax.axvline(100, color=INK, lw=0.4, ls=(0, (1.5, 1.5)))
    win = (t >= 0.010) & (t <= 0.100)
    tw = t[win] * 1e3
    pk = np.array([tw[np.nanargmax(np.abs(avg[i, win]))] for i in idx])
    ax.scatter(pk, d, s=2.2, color=INK, edgecolor="none", zorder=4, clip_on=False)
    ax.set_xlim(*TWIN)
    ax.set_ylim(edges[-1], edges[0])
    ax.set_xticks(TTICKS)
    ax.set_xlabel("time after pulse (ms)")
    ax.set_ylabel("distance (mm)")
    clean(ax)
    cb = fig.colorbar(pc, cax=cax)
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(width=0.4, length=1.5, pad=1)
    tk = float(np.floor(lim / 50) * 50)
    cb.set_ticks([-tk, 0, tk])
    cb.ax.set_title("µV", pad=2)
    for i, pkv in zip(idx, pk):
        sd.add("c", "carpet_peak", contact=str(names[i]), distance_mm=float(dist[i]),
               peak_ms=float(pkv), amplitude_uV=float(amp[i]))
        for t_, v in zip(tm[::4], avg[i, wt][::4]):
            sd.add("c", "carpet_trial_average", contact=str(names[i]), distance_mm=float(dist[i]),
                   t_ms=float(t_), uV=float(v) if np.isfinite(v) else None)
    sd.add("c", "carpet_color_limits", vmin=-lim, vmax=lim, rule="97th percentile of |uV|; beyond it the color saturates",
           n_contacts=int(idx.size), carpet_rows_in_csv="every 4th sample")
    return top_c + h_carpet


# ------------------------------------------------------------------------------------- panel d
def example_split_half():
    """First- and second-half amplitude at the example site's distant contacts (analysis cache)."""
    cx, sx_ = C["contact_xyz"], C["stim_xyz"]
    h1, h2 = C["responses_h1"][S_IDX], C["responses_h2"][S_IDX]
    dd = np.linalg.norm(cx - sx_[S_IDX], axis=1)
    m = (dd >= CUT) & np.isfinite(h1) & np.isfinite(h2)
    m[list(C["stim_idx"][S_IDX])] = False
    return np.where(m)[0], h1[m], h2[m], dd[m]


def panel_d_scatter(fig, x_mm, top_mm, w_mm):
    ax = fig.add_axes(mm_rect(fig, x_mm, top_mm, w_mm, w_mm))
    idx, X, Y, dd = example_split_half()
    if idx.size != int(far.sum()):
        raise SystemExit(f"panel d: {idx.size} distant contacts in the cache, {int(far.sum())} in the example")
    if np.any(X <= 0) or np.any(Y <= 0):
        raise SystemExit("panel d: non-positive amplitude on a log axis")
    lx, ly = np.log10(X), np.log10(Y)
    slope, icpt = np.polyfit(lx, ly, 1)               # ordinary least squares, log10 y on log10 x
    r_log = float(np.corrcoef(lx, ly)[0, 1])
    lo = np.floor((min(lx.min(), ly.min()) - 0.08) * 10) / 10
    hi = np.ceil((max(lx.max(), ly.max()) + 0.08) * 10) / 10
    xs = np.array([lx.min(), lx.max()])
    ax.plot(xs, icpt + slope * xs, color=INK, lw=0.9, zorder=2, solid_capstyle="butt")
    ax.scatter(lx, ly, s=13, color=TEAL, edgecolor="white", lw=0.35, zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    major = [v for v in (10, 20, 50, 100, 200, 500, 1000) if lo <= np.log10(v) <= hi]
    minor = [v for d in (10, 100) for v in range(2 * d, 10 * d, d) if lo <= np.log10(v) <= hi]
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_locator(FixedLocator(np.log10(major)))
        a.set_minor_locator(FixedLocator(np.log10(minor)))
        a.set_major_formatter(mpl.ticker.FixedFormatter([f"{v:,}" for v in major]))
    ax.tick_params(which="minor", length=1.0, width=0.4)
    ax.set_xlabel("first half (µV)")
    ax.set_ylabel("second half (µV)")
    clean(ax)
    for k, xv, yv, dv in zip(idx, X, Y, dd):
        sd.add("d", "split_half_point", contact=str(C["contacts"][k]), distance_mm=float(dv),
               half1_uV=float(xv), half2_uV=float(yv))
    sd.add("d", "least_squares_line", fit="ordinary least squares of log10(second half) on "
           "log10(first half)", slope=float(slope), intercept_log10_uV=float(icpt),
           n_contacts=int(idx.size), pearson_r_log10=r_log, site=SITE,
           contacts=">= 40 mm from the site's pair, stimulated contacts excluded",
           cache=str(CACHE.relative_to(HOME)))
    return top_mm + w_mm, slope, icpt


# ------------------------------------------------------------------------------------- panel e
def removed_sets():
    pair = set(int(v) for v in C["stim_idx"][S_IDX])
    mid = C["stim_xyz"]
    dmid = np.linalg.norm(mid - mid[S_IDX], axis=1)
    shared = np.array([len(set(int(v) for v in C["stim_idx"][j]) & pair) > 0 and j != S_IDX
                       for j in range(len(C["sites"]))])
    r20 = shared | ((dmid < BLOCK_MM) & (np.arange(len(dmid)) != S_IDX))
    return shared, r20 & ~shared, dmid


BLOCK_MM = 20.0
# the marks of panel a: stars for stimulation, white circles for contacts that are not of interest,
# ink-edged filled circles for the contacts that are; one fill from panel a's amplitude map
SCORED_FC = CMAP_MAP(0.5)
SITE_FC = "#55606B"


def panel_e(fig, x_mm, top_mm, w_mm):
    meta, img, zb = view("lh_example_t20")
    if meta["tinted_within_mm"] != BLOCK_MM:
        raise SystemExit("panel e: the render's tint radius is not the blocking distance")
    if np.linalg.norm(Z["sxyz"] - C["stim_xyz"][S_IDX]) > 1e-9:
        raise SystemExit("panel e: the render's tint center is not the held-out site's midpoint")
    x0, x1, y0, y1 = meta["extent_mm"]
    h = w_mm * (y1 - y0) / (x1 - x0)
    cxyz = C["contact_xyz"]
    sx, sy, g = project(meta, zb, cxyz)
    mx, my, mg = project(meta, zb, C["stim_xyz"])
    ok = np.all(np.isfinite(cxyz), axis=1)
    shared, near20, dmid = removed_sets()
    pair = list(int(v) for v in C["stim_idx"][S_IDX])
    dc = np.linalg.norm(cxyz - C["stim_xyz"][S_IDX], axis=1)
    scored = (dc >= SCORE_CUT) & ok
    scored[pair] = False
    other = ok & ~scored
    hidc, hidm = g > HIDDEN_MM, mg > HIDDEN_MM
    ax = fig.add_axes(mm_rect(fig, x_mm, top_mm, w_mm, h))
    show_brain(ax, meta, img)
    keep = ~shared & ~near20 & (np.arange(len(shared)) != S_IDX)
    removed = shared | near20
    # four marks only, all from panel a: scored contacts as a's distant contacts (one fill), sites
    # as stars -- training sites small and filled, removed ones open with a coral outline (all lie
    # in the tinted 20 mm zone; the two sharing a contact are among them), the held-out one large
    for sel, alpha in ((~hidc, 1.0), (hidc, 0.30)):
        m = scored & sel
        ax.scatter(sx[m], sy[m], s=12, facecolor=SCORED_FC, edgecolor=INK, lw=0.4, alpha=alpha,
                   zorder=4)
    for sel, alpha in ((~hidm, 1.0), (hidm, 0.30)):
        m = keep & sel
        ax.scatter(mx[m], my[m], s=13, marker="*", facecolor=SITE_FC, edgecolor="none",
                   alpha=alpha, zorder=5)
        m = removed & sel
        ax.scatter(mx[m], my[m], s=17, marker="*", facecolor="white", edgecolor=CORAL, lw=0.6,
                   alpha=alpha, zorder=5)
    ax.scatter([mx[S_IDX]], [my[S_IDX]], s=40, marker="*", color=CORAL, edgecolor=INK, lw=0.35,
               zorder=6)
    for key, sel in (("standard", np.zeros_like(shared)), ("contact_sharing_removed", shared),
                     ("plus_within_20mm_removed", shared | near20)):
        kept = ~sel & (np.arange(len(sel)) != S_IDX)
        sd.add("e", key, n_training_sites_kept=int(kept.sum()), n_removed=int(sel.sum()),
               removed_sites=";".join(str(C["sites"][j]) for j in np.where(sel)[0]),
               held_out=SITE, n_scored_contacts=int(scored.sum()), score_cut_mm=SCORE_CUT)
    for j in range(len(C["sites"])):
        sd.add("e", "site", site=str(C["sites"][j]), midpoint_distance_to_held_out_mm=float(dmid[j]),
               shares_contact=bool(shared[j]), removed_only_within_20mm=bool(near20[j]),
               held_out=j == S_IDX, behind_visible_surface=bool(hidm[j]))
    sd.add("e", "view", surface=meta["surface"], azimuth_deg=meta["azimuth_deg"],
           elevation_deg=meta["elevation_deg"], tinted_within_mm=meta["tinted_within_mm"],
           n_sites=len(C["sites"]), n_scored_contacts=int(scored.sum()),
           n_other_contacts=int(other.sum()))
    return h, int(shared.sum()), int(near20.sum()), int(scored.sum())


def panel_e_key(fig, x_mm, top_mm, w_mm, h_mm):
    kax = fig.add_axes(mm_rect(fig, x_mm, top_mm, w_mm, h_mm))
    kax.set_axis_off()
    hs = [Line2D([], [], ls="none", marker="*", ms=6.5, mfc=CORAL, mec=INK, mew=0.35),
          Line2D([], [], ls="none", marker="*", ms=4.3, mfc=SITE_FC, mec="none"),
          Line2D([], [], ls="none", marker="*", ms=4.9, mfc="white", mec=CORAL, mew=0.6),
          Line2D([], [], ls="none", marker="o", ms=3.4, mfc=SCORED_FC, mec=INK, mew=0.4)]
    kax.legend(hs, ["held-out site", "training site", "removed (≤ 20 mm)", "scored contact"],
               loc="upper left", ncol=2, handlelength=1.0, handletextpad=0.4, labelspacing=0.15,
               columnspacing=1.0, borderaxespad=0, frameon=False)


def main():
    i_n, i_f = select_examples()
    top1, top2 = 4.5, 71.0
    fig = figure(W_MM, H_MM)
    w_brain = 58.0
    a_bottom = panel_a(fig, i_n, i_f, 1.5, top1, w_brain)
    b_bottom = panel_b(fig, 73.0, top1, 42.0, i_n, i_f)
    side_c = 41.0                                  # square carpet, bottom aligned with b
    panel_c_carpet(fig, 130.0, b_bottom - side_c, side_c, side_c)
    # bottom row, centered: d (square, y label to its left) and e (a brain the size of a's)
    w_d, gap = 45.0, 16.0
    x_d = (W_MM - (12.0 + w_d + gap + w_brain)) / 2 + 12.0
    x_e = x_d + w_d + gap
    d_bottom, slope, icpt = panel_d_scatter(fig, x_d, top2 + 1.5, w_d)
    h_e, n_sh, n_20, n_sc = panel_e(fig, x_e, top2, w_brain)
    panel_e_key(fig, x_e + 3.0, top2 + h_e + 2.0, w_brain - 3.0, 8.0)
    for L, x_mm, top in (("a", 0.5, 1.0), ("b", 62.0, 1.0), ("c", 118.0, 1.0),
                         ("d", x_d - 12.0, top2 - 2.0), ("e", x_e - 4.0, top2 - 2.0)):
        letter(fig, x_mm, top, L)
    print("example site", SITE, "trials", int(Z["n_trials"]), "distant contacts", int(far.sum()))
    print(f"panel b near {names[i_n]} {dist[i_n]:.2f} mm; distant {names[i_f]} {dist[i_f]:.2f} mm")
    print(f"panel d: log-log least squares slope {slope:.3f}, intercept {icpt:.3f}")
    print(f"panel e: {n_sh} contact-sharing sites, {n_20} more within 20 mm, {n_sc} scored contacts")
    print(f"layout: a bottom {a_bottom:.1f}, b bottom {b_bottom:.1f}, d bottom {d_bottom:.1f}, "
          f"e bottom {top2 + h_e:.1f} of {H_MM}")
    return save(fig, "Figure_1", sd, allow_raster=True)


if __name__ == "__main__":
    main()
