"""Render fsaverage pial hemispheres for the Figure 1 brain panels.

Needs nilearn. Writes to reports/figwork/brain (or out_dir), per view, a transparent PNG of the
shaded surface and a JSON with its extent in screen millimeters and the camera basis that projects
any fsaverage coordinate onto it, plus a 1 mm depth buffer (<view>_zbuf.npy) with which a figure
script tests whether a contact lies on the visible surface. Not an analysis input.

Surface: FreeSurfer fsaverage (MNI305), full resolution, from nilearn's fetch_surf_fsaverage.
ds004080 electrode coordinates are given in this space (coordsystem.json: "fsaverage").
Tinted views read the stimulated-pair midpoint from reports/figwork/example_patient.npz.

    python3 figures/brain_render.py [out_dir] [view ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from nilearn import datasets, surface

FIGWORK = Path(__file__).resolve().parents[1] / "reports" / "figwork"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else FIGWORK / "brain"
OUT.mkdir(parents=True, exist_ok=True)
FS = datasets.fetch_surf_fsaverage("fsaverage")

# name: (hemisphere, azimuth deg, elevation deg). Azimuth turns the camera toward anterior.
VIEWS = {
    "lh_lateral": ("left", 0.0, 0.0, None),
    "rh_lateral": ("right", 0.0, 0.0, None),
    # the Figure 1 example patient (left frontal montage): a frontolateral view from slightly above,
    # with the cortex within 40 mm of the stimulated pair's midpoint tinted
    "lh_example": ("left", 25.0, 20.0, 40.0),
    # the same view, untinted
    "lh_example_plain": ("left", 25.0, 20.0, None),
    # the same view with the cortex within 20 mm tinted, for the prediction-design panel (Figure 1e):
    # training sites whose midpoint lies within 20 mm are withheld in the strictest evaluation
    "lh_example_t20": ("left", 25.0, 20.0, 20.0),
}
EXAMPLE = FIGWORK / "example_patient.npz"
TINT = np.array([0.957, 0.788, 0.737])     # pale coral wash over the tinted zone
EDGE = np.array([0.80, 0.33, 0.20])        # the zone boundary
PX_PER_MM = 14.0          # ~ 2,400 px across a 170 mm hemisphere: > 600 dpi at 70 mm print width
ZBUF_MM = 1.0


def camera(hemi, az, el):
    a, e = np.deg2rad(az), np.deg2rad(el)
    sgn = -1.0 if hemi == "left" else 1.0
    c = np.array([sgn * np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    z = np.array([0.0, 0.0, 1.0])
    up = z - (z @ c) * c
    up /= np.linalg.norm(up)
    right = np.cross(up, c)
    return c, up, right


def render(name, hemi, az, el, tint_mm=None):
    coords, faces = surface.load_surf_mesh(FS[f"pial_{hemi}"])
    coords = np.asarray(coords, float)
    faces = np.asarray(faces, int)
    sulc = np.asarray(surface.load_surf_data(FS[f"sulc_{hemi}"]), float)
    c, up, right = camera(hemi, az, el)
    sx, sy, dep = coords @ right, coords @ up, coords @ c

    tri = coords[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    facing = n @ c
    keep = facing > -0.05                              # back faces are never visible
    fdep = dep[faces].mean(axis=1)
    # headlight from slightly above and in front, so gyral crowns catch the light
    L = c + 0.35 * up - 0.20 * right
    L /= np.linalg.norm(L)
    lam = np.clip(n @ L, 0, 1)
    s = np.tanh(sulc[faces].mean(axis=1) / 4.0)        # sulc > 0 is sulcal depth
    albedo = 0.84 - 0.24 * s
    g = albedo * (0.40 + 0.60 * lam ** 0.85)
    rgb = np.stack([g * 0.985, g * 0.99, g * 1.0], axis=1).clip(0, 1)
    if tint_mm is not None:
        sxyz = np.load(EXAMPLE)["sxyz"]
        dd = np.linalg.norm(coords - sxyz, axis=1)[faces].mean(axis=1)
        inside = dd < tint_mm
        rgb[inside] = rgb[inside] * (0.62 + 0.38 * TINT) + 0.0
        band = np.abs(dd - tint_mm) < 0.5
        rgb[band] = 0.25 * rgb[band] + 0.75 * EDGE

    idx = np.where(keep)[0]
    idx = idx[np.argsort(fdep[idx])]                   # painter's algorithm: far to near
    poly = np.stack([sx[faces[idx]], sy[faces[idx]]], axis=2)

    x0, x1 = sx.min() - 2, sx.max() + 2
    y0, y1 = sy.min() - 2, sy.max() + 2
    w_in, h_in = (x1 - x0) * PX_PER_MM / 300, (y1 - y0) * PX_PER_MM / 300
    fig = plt.figure(figsize=(w_in, h_in), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_axis_off()
    pc = PolyCollection(poly, facecolors=rgb[idx], edgecolors=rgb[idx], linewidths=0.15,
                        antialiaseds=True)
    ax.add_collection(pc)
    png = OUT / f"{name}.png"
    fig.savefig(png, dpi=300, transparent=True)
    plt.close(fig)

    # coarse depth buffer: the nearest surface depth in each 1 mm screen cell, 3 x 3 max-filtered
    nx, ny = int(np.ceil((x1 - x0) / ZBUF_MM)), int(np.ceil((y1 - y0) / ZBUF_MM))
    zb = np.full((ny, nx), -np.inf)
    ix = ((sx - x0) / ZBUF_MM).astype(int).clip(0, nx - 1)
    iy = ((sy - y0) / ZBUF_MM).astype(int).clip(0, ny - 1)
    np.maximum.at(zb, (iy, ix), dep)
    # fill only the empty cells (vertex spacing ~0.9 mm leaves a few) from their neighbors; a full
    # max filter would let a gyral crown hide a contact lying in the adjacent sulcal bank
    from scipy.ndimage import maximum_filter
    zb = np.where(np.isfinite(zb), zb, maximum_filter(zb, size=3, mode="nearest"))
    np.save(OUT / f"{name}_zbuf.npy", zb.astype(np.float32))
    meta = dict(name=name, hemisphere=hemi, azimuth_deg=az, elevation_deg=el,
                extent_mm=[float(x0), float(x1), float(y0), float(y1)],
                right=right.tolist(), up=up.tolist(), toward_camera=c.tolist(),
                zbuf_mm=ZBUF_MM, zbuf_shape=list(zb.shape), png=png.name,
                surface="fsaverage pial (nilearn fetch_surf_fsaverage('fsaverage'))",
                n_faces_drawn=int(idx.size),
                tinted_within_mm=tint_mm)
    (OUT / f"{name}.json").write_text(json.dumps(meta, indent=1))
    print(name, "faces", idx.size, "extent", [round(v, 1) for v in meta["extent_mm"]])


for k, (h, a, e, tint) in VIEWS.items():
    if len(sys.argv) > 2 and k not in sys.argv[2:]:
        continue
    render(k, h, a, e, tint)
