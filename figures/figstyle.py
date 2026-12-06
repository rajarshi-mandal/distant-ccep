#!/usr/bin/env python
"""Shared figure style: palette, type, layout helpers, source-data collection and a checked save().

Canvas at most 183 x 170 mm (89 mm for a single column); all text 8 pt, bold panel letters 9 pt,
Arial or Helvetica, never below 5 pt. ROOT is $CCEP_ROOT or the repository root; figures go to
reports/figs/.

save() writes <stem>.pdf, <stem>.png (300 dpi) and <stem>.csv (source data) and raises
AssertionError if the declared canvas or the page of the written PDF exceeds the column width or
170 mm (bbox_inches="tight" can make the saved page larger than the declared figsize, so both are
checked), if any text is below 5 pt, if the font chain falls back from Arial/Helvetica, if a
character is missing from the font, or if the PDF embeds a raster image without allow_raster=True.
The checks use explicit `raise` rather than `assert`, so `python -O` keeps them.
"""
from __future__ import annotations

import csv
import logging
import os
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.text import Text

# ---------------------------------------------------------------- analysis root
# CCEP_ROOT: the directory holding data/ and reports/ (default: the repository root).
ROOT = Path(os.environ.get("CCEP_ROOT", Path(__file__).resolve().parents[1]))
if not (ROOT / "reports").is_dir():
    raise SystemExit(
        f"CCEP_ROOT does not point at the analysis root (looked for {ROOT / 'reports'}). "
        "Set CCEP_ROOT to the directory containing data/ and reports/.")
REP = ROOT / "reports"
FIGS = REP / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- canvas
MM = 1 / 25.4
W1, W2, HMAX = 89 * MM, 183 * MM, 170 * MM       # single column, double column, max height

# ---------------------------------------------------------------- palette
# Color roles: each color means the same thing in every panel of every figure.
INK = "#0E2233"      # all text, axis lines, spines
TEAL = "#0FA3A3"     # the quantity under test -- the operator, the primary estimate
NAVY = "#20456E"     # the geometric comparator -- distance, the tuned kernel
GREY = "#9AA7B2"     # nulls and non-geometric controls
LGREY = "#D6DCE1"    # connector lines, ceiling bands, de-emphasis
CORAL = "#E4572E"    # one highlight per panel -- stim site, fit line, reference, adverse marker
AMBER = "#E8912A"    # the distance-only model
# Text variants of teal and coral: same hue, dark enough for 4.5:1 contrast on white.
TEAL_TXT = "#0A7472"
CORAL_TXT = "#AC3B1B"
# Model identity: one color and one marker per model in every figure. The mean-map gray is darker
# than GREY so that it reaches 3:1 contrast as a mark on white.
MGREY = "#6F7C87"
MODEL = {
    "operator": dict(color=TEAL, marker="o", label="operator"),
    "interpolation": dict(color=NAVY, marker="s", label="interpolation"),
    "mean map": dict(color=MGREY, marker="^", label="mean map"),
    "distance": dict(color=AMBER, marker="D", label="distance only"),
}

# Cohort identity: one hue per recording protocol, used wherever patients are colored.
COHORT = {
    "Utrecht, one polarity": "#2C7DA0",
    "Utrecht, two polarities": "#8EC5DB",
    "Mayo, ECoG": "#C77D2E",
    "Mayo, stereo-EEG": "#7E5AA6",
}
COHORT_SHORT = {"Utrecht, one polarity": "Utrecht\n1 pol.", "Utrecht, two polarities": "Utrecht\n2 pol.",
                "Mayo, ECoG": "Mayo\nECoG", "Mayo, stereo-EEG": "Mayo\nSEEG"}


def cohort_of(key: str, twins: set) -> str:
    """Recording protocol of a patient key such as '4080/sub-ccepAgeUMCU14'."""
    d = key.split("/")[0]
    return ("Utrecht, one polarity" if d == "4080" and key not in twins else
            "Utrecht, two polarities" if d == "4080" else
            "Mayo, ECoG" if d == "4774" else "Mayo, stereo-EEG")


def twin_keys() -> set:
    """ds004080 patients whose pairs are released as two opposite-polarity sites."""
    import json as _json
    path = os.environ.get("CCEP_TWINS", str(ROOT / "reports/summaries/polarity_twins.json"))
    return set("4080/" + s for s in _json.load(open(path))["twin_subjects"])


def boxes(ax, data, positions, colors, widths=0.5, vert=True, lw=0.6, flier_ms=2.4):
    """House box plot: filled box, white median, whiskers to 1.5 IQR, open-circle outliers."""
    bp = ax.boxplot(data, positions=positions, widths=widths, vert=vert, patch_artist=True,
                    showfliers=True, whis=1.5, manage_ticks=False,
                    medianprops=dict(color="white", lw=1.1, solid_capstyle="butt"),
                    whiskerprops=dict(color=INK, lw=lw), capprops=dict(color=INK, lw=lw),
                    boxprops=dict(lw=lw, edgecolor=INK),
                    flierprops=dict(marker="o", ms=flier_ms, mfc="none", mec=INK, mew=0.45))
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
    return bp


CMAP_AMP = LinearSegmentedColormap.from_list("amp", ["#FFFFFF", "#BFE9E9", TEAL, NAVY])
CMAP_TRACE = LinearSegmentedColormap.from_list("tr", [NAVY, "#6C93B8", "#FFFFFF", "#EBA96B", CORAL])

# ---------------------------------------------------------------- type
FONT_CHAIN = ["Arial", "Helvetica", "Helvetica Neue"]
# One type size for every label (journal guidance: Helvetica or Arial, 8-12 pt, minimal variation).
BODY, TICK, SMALL, PANEL_PT = 8, 8, 8, 9          # all text 8 pt; bold panel letters 9 pt
MIN_PT = 5                                        # journal floor at final size

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": FONT_CHAIN,
    "font.size": BODY, "axes.titlesize": BODY, "axes.labelsize": BODY,
    "xtick.labelsize": TICK, "ytick.labelsize": TICK, "legend.fontsize": SMALL,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.0, "ytick.major.size": 2.0, "lines.linewidth": 0.75,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "axes.titlelocation": "left", "axes.titlepad": 3.0,
    "figure.dpi": 300, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
    "svg.fonttype": "none", "pdf.compression": 6,
})
PANEL_KW = dict(fontsize=PANEL_PT, fontweight="bold", va="bottom", ha="right")


def resolved_font() -> str:
    """Font file matplotlib resolves for body text (the chain falls back to DejaVu Sans without
    warning when Arial and Helvetica are absent)."""
    return findfont(FontProperties(family=FONT_CHAIN))


def font_ok() -> bool:
    return "dejavu" not in Path(resolved_font()).name.lower()


# ---------------------------------------------------------------- panel grammar
def figure(w_mm: float, h_mm: float):
    """A figure declared in millimeters, refused at creation if it cannot fit the page."""
    if w_mm > 183 + 1e-9 or h_mm > 170 + 1e-9:
        raise AssertionError(f"{w_mm:.0f} x {h_mm:.0f} mm exceeds 183 x 170 -- cut content, "
                             f"do not widen the canvas")
    return plt.figure(figsize=(w_mm * MM, h_mm * MM))


def panel(ax, letter: str, dx: float = -0.055, dy: float = 1.02):
    """Bold lowercase panel letter, upright, hung outside the axes at the top left."""
    return ax.text(dx, dy, letter, transform=ax.transAxes, **PANEL_KW)


def letter(fig, x_mm: float, top_mm: float, L: str):
    """Bold lowercase panel letter at a page position in mm from the top-left corner."""
    w, h = fig.get_size_inches() / MM
    return fig.text(x_mm / w, 1 - top_mm / h, L, fontsize=PANEL_PT, fontweight="bold",
                    color=INK, va="top", ha="left")


def mm_rect(fig, x_mm: float, top_mm: float, w_mm: float, h_mm: float):
    """[left, bottom, width, height] figure fractions from page millimeters (top-left origin)."""
    W, H = fig.get_size_inches() / MM
    return [x_mm / W, (H - top_mm - h_mm) / H, w_mm / W, h_mm / H]


def clean(ax, left=True, bottom=True):
    """Despined axes with outward ticks and the house line weights."""
    despine(ax, left=left, bottom=bottom)
    ax.tick_params(length=2.0, width=0.5, pad=1.5)
    return ax


def despine(ax, left: bool = True, bottom: bool = True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)


# ---------------------------------------------------------------- devices
# ---------------------------------------------------------------- color vision
_M_DEUTAN = np.array([[0.367322, 0.860646, -0.227968],      # Machado, Oliveira & Fernandes 2009,
                      [0.280085, 0.672501, 0.047413],       # severity 1.0, applied to LINEAR RGB
                      [-0.011820, 0.042940, 0.968881]])     # doi:10.1109/TVCG.2009.113


# ---------------------------------------------------------------- source data
class SourceData:
    """Source data of one figure: the plotted values, one row per point (figure, panel, series and
    free fields), collected while the panels are drawn and written as CSV by save()."""

    def __init__(self, figure: str):
        self.figure, self.rows, self.cols = figure, [], []

    def add(self, panel: str, series: str, **fields):
        row = {"figure": self.figure, "panel": panel, "series": series}
        row.update(fields)
        for k in row:
            if k not in self.cols:
                self.cols.append(k)
        self.rows.append(row)
        return self

    def extend(self, panel: str, series: str, xs, ys, **const):
        for x, y in zip(xs, ys):
            self.add(panel, series, x=x, y=y, **const)
        return self

    def write(self, path: Path):
        with open(path, "w", newline="") as fh:
            # LF line endings rather than the csv module's default CRLF.
            w = csv.DictWriter(fh, fieldnames=self.cols, extrasaction="ignore",
                               lineterminator="\n")
            w.writeheader()
            for r in self.rows:
                w.writerow({c: r.get(c, "") for c in self.cols})
        return len(self.rows)


# ---------------------------------------------------------------- save
_MEDIABOX = re.compile(rb"/MediaBox\s*\[\s*([\d.+-]+)\s+([\d.+-]+)\s+([\d.+-]+)\s+([\d.+-]+)\s*\]")


def _pdf_size_mm(path: Path):
    """Page size of a written PDF, in mm, from its MediaBox (PDF units are 1/72 in)."""
    m = _MEDIABOX.search(path.read_bytes())
    if not m:
        return None
    x0, y0, x1, y1 = (float(v) for v in m.groups())
    return (x1 - x0) / 72 / MM, (y1 - y0) / 72 / MM


class _GlyphWatch(logging.Handler):
    """Collects matplotlib's "missing from font" reports (a character the font cannot draw, which
    renders as a hollow box) so that save() can fail on them.

    The report arrives as a `UserWarning` in matplotlib 3.9 and through the `matplotlib` logger in
    other versions, at draw time and again at savefig time, so both channels are watched across
    both calls."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.missing = []

    def emit(self, record):
        self._note(record.getMessage())

    def _note(self, msg):
        if "missing from font" in str(msg):
            self.missing.append(str(msg))

    def __enter__(self):
        self.log = logging.getLogger("matplotlib")
        self.log.addHandler(self)
        self._cm = warnings.catch_warnings(record=True)
        self._caught = self._cm.__enter__()
        warnings.simplefilter("always")
        return self

    def __exit__(self, *exc):
        for w in self._caught:
            self._note(w.message)
        self._cm.__exit__(*exc)
        self.log.removeHandler(self)
        return False


def _text_artists(fig):
    seen, out = set(), []
    for t in fig.findobj(Text):
        if id(t) in seen:
            continue
        seen.add(id(t))
        if not t.get_visible():
            continue
        s = t.get_text()
        if s is None or not str(s).strip():
            continue
        out.append(t)
    return out


def save(fig, stem: str, sd: SourceData = None, png: bool = True,
         pad_inches: float = 0.02, verbose: bool = True, max_w_mm: float = 183.0,
         allow_raster: bool = False):
    """Check the figure, then write <stem>.pdf, <stem>.png (300 dpi) and <stem>.csv (source data)
    to reports/figs/. Returns a dict of the checked quantities."""
    gw = _GlyphWatch()
    gw.__enter__()
    fig.canvas.draw()

    # --- guard 1a: the declared canvas -------------------------------------------------
    # `max_w_mm` is the column width the figure is laid out for (89 single, 183 double); a wider
    # figure would be scaled down, shrinking its text below the stated sizes.
    w, h = fig.get_size_inches()
    if not (w <= max_w_mm * MM + 1e-9 and h <= HMAX + 1e-9):
        raise AssertionError(f"{stem}: {w / MM:.0f} x {h / MM:.0f} mm exceeds "
                             f"{max_w_mm:.0f} x 170")

    # --- guard 2: nothing below the journal's 5 pt floor at final size -----------------
    small = [(t.get_text()[:40], t.get_fontsize()) for t in _text_artists(fig)
             if t.get_fontsize() < MIN_PT - 1e-9]
    if small:
        raise AssertionError(f"{stem}: text below {MIN_PT} pt: {small[:6]}")

    # --- fonts: Arial or Helvetica, not the DejaVu Sans fallback ----------------------
    font = resolved_font()
    if not font_ok():
        raise AssertionError(f"{stem}: font chain {FONT_CHAIN} fell back to {Path(font).name}; "
                             f"the journal requires Helvetica or Arial")

    pdf = FIGS / f"{stem}.pdf"
    fig.savefig(pdf, bbox_inches="tight", facecolor="white", pad_inches=pad_inches)
    if png:
        fig.savefig(FIGS / f"{stem}.png", bbox_inches="tight", facecolor="white",
                    dpi=300, pad_inches=pad_inches)
    gw.__exit__(None, None, None)
    if gw.missing:
        pdf.unlink(missing_ok=True)
        (FIGS / f"{stem}.png").unlink(missing_ok=True)
        raise AssertionError(f"{stem}: characters the font cannot draw, which render as hollow "
                             f"boxes: {sorted(set(gw.missing))[:4]}")

    # --- guard 1b: the page of the written PDF ------------------------------------------
    # bbox_inches="tight" re-derives the page from the artists, so a panel letter or title that
    # extends past the figure edge makes the page larger than the declared figsize.
    size = _pdf_size_mm(pdf)
    if size is None:
        raise AssertionError(f"{stem}: could not read a MediaBox back out of {pdf.name}; the "
                             f"size guard cannot be confirmed, so this is a failure, not a pass")
    pw, ph = size
    if not (pw <= max_w_mm + 1e-6 and ph <= 170 + 1e-6):
        raise AssertionError(f"{stem}: saved page {pw:.1f} x {ph:.1f} mm exceeds "
                             f"{max_w_mm:.0f} x 170 (declared {w / MM:.0f} x {h / MM:.0f}; "
                             f"tight bbox grew it)")

    # Vector PDF; raster elements need >= 300 dpi at final size. An imshow raster's resolution
    # depends on its printed size, so by default no raster is allowed: heatmaps use pcolormesh
    # and colorbar solids are not rasterized. allow_raster=True permits rasters (brain renders).
    n_img = len(re.findall(rb"/Subtype\s*/Image", pdf.read_bytes()))
    if n_img and not allow_raster:
        raise AssertionError(
            f"{stem}: {n_img} raster element(s) embedded in the PDF. Use pcolormesh rather than "
            f"imshow, and cb.solids.set_rasterized(False) on any colorbar, or pass "
            f"allow_raster=True having checked each one clears 300 dpi at final size")

    n_rows = sd.write(FIGS / f"{stem}.csv") if sd is not None else 0
    txt = _text_artists(fig)
    info = {"stem": stem, "declared_mm": (round(w / MM, 1), round(h / MM, 1)),
            "pdf_mm": (round(pw, 1), round(ph, 1)), "n_text_artists": len(txt),
            "min_pt": round(min(t.get_fontsize() for t in txt), 2) if txt else None,
            "font": Path(font).name, "csv_rows": n_rows,
            "raster_elements": n_img}
    if verbose:
        print(f"  saved {stem}.pdf  page {pw:.1f} x {ph:.1f} mm  (declared {w / MM:.0f} x "
              f"{h / MM:.0f})  min text {info['min_pt']} pt  font {info['font']}  "
              f"csv {n_rows} rows  raster={n_img}")
    plt.close(fig)
    return info


# ---------------------------------------------------------------- json helpers
def J(rel: str):
    """Load a JSON result file, path relative to reports/."""
    import json
    return json.loads((REP / rel).read_text())


def manifest_of(obj) -> str:
    """First 12 characters of a result file's cache-manifest SHA-256, from its provenance block."""
    p = obj.get("provenance") or obj.get("_provenance") or {}
    return (p.get("cache_manifest_sha256") or "")[:12]
