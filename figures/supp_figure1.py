"""Supplementary Figure 1: contact coverage of the Utrecht cohort.

Every analyzed Utrecht patient's contacts on the fsaverage pial surface, left hemisphere above and
right below, lateral views; contacts more than 8 mm behind the visible surface are not drawn.

Data: contact coordinates from the per-trial extracts (data/trial_extract/ds004080/*/contact_xyz.npy,
or CCEP_COVERAGE_DIR) and the fsaverage renders made by figures/brain_render.py (lh_lateral,
rh_lateral).

    python3 figures/supp_figure1.py
"""
from __future__ import annotations

import numpy as np

from figstyle import SourceData, figure, mm_rect, save
from figure1 import COVER, HIDDEN_MM, project, show_brain, view

W_MM, GAP_MM = 64.0, 2.0


def main():
    sd = SourceData("Supplementary Figure 1")
    subs = sorted(p for p in COVER.iterdir() if (p / "contact_xyz.npy").exists())
    P = np.concatenate([np.load(p / "contact_xyz.npy") for p in subs])
    P = P[np.all(np.isfinite(P), axis=1)]
    hs = []
    for name in ("lh_lateral", "rh_lateral"):
        x0, x1, y0, y1 = view(name)[0]["extent_mm"]
        hs.append(W_MM * (y1 - y0) / (x1 - x0))
    fig = figure(W_MM, sum(hs) + GAP_MM)
    top = 0.0
    for (name, hemi), h in zip((("lh_lateral", P[:, 0] < 0), ("rh_lateral", P[:, 0] >= 0)), hs):
        meta, img, zb = view(name)
        ax = fig.add_axes(mm_rect(fig, 0.0, top, W_MM, h))
        show_brain(ax, meta, img)
        sx, sy, gap = project(meta, zb, P[hemi])
        vis = gap <= HIDDEN_MM
        ax.scatter(sx[vis], sy[vis], s=2.6, color="#1B2F5B", edgecolor="none", alpha=0.75, zorder=3)
        sd.add("coverage", name, n_patients=len(subs), n_contacts_hemisphere=int(hemi.sum()),
               n_contacts_on_visible_lateral_surface=int(vis.sum()),
               hidden_rule=f"not drawn if more than {HIDDEN_MM:g} mm behind the visible surface")
        print(name, "contacts", int(hemi.sum()), "drawn", int(vis.sum()))
        top += h + GAP_MM
    print("patients", len(subs), "contacts", int(len(P)))
    return save(fig, "Supp_Figure_1", sd, allow_raster=True, max_w_mm=89.0)


if __name__ == "__main__":
    main()
