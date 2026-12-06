"""Helpers shared by the analysis scripts: caches, cache views, provenance, polarity twins, statistics.

- cache loading: per-subject .npz files of a cache directory (data/cache_*) and the per-trial
  N1-window store written by extract_trials.py (data/trial_extract/<ds>/<sub>);
- cache views: shallow copies of a CCEPSubject with some arrays replaced (nothing written to disk);
- provenance: provenance_stamp.provenance plus the manifest of every cache read;
- opposite-polarity twin sites (X-Y / Y-X) and contact sharing between sites;
- statistics: sign test, paired mean difference with a t-based CI, NaN-safe median and mean.
Results are written to reports/results/ (or CCEP_RESULTS_DIR).
"""
from __future__ import annotations

import copy
import json
import os
import sys
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

import provenance_stamp as PV  # noqa: E402
from data.ccep_pipeline import CCEPSubject  # noqa: E402

DATA = ROOT / "data"
RESULTS_DIR = Path(os.environ.get("CCEP_RESULTS_DIR", ROOT / "reports" / "results"))
DATASETS = ["ds004774", "ds004696", "ds004457", "ds003708", "ds004080"]   # = loso.DATASETS
DUP = {"4457/sub-1", "4457/sub-2", "4457/sub-4", "3708/sub-01"}
NON_UTRECHT = ("4774", "4696", "4457")
CACHES = {
    "cache_main": DATA / "cache_main",
    "cache_long_epoch_trials": DATA / "cache_long_epoch_trials",
    "cache_n1_15ms": DATA / "cache_n1_15ms",
    "cache_n1_20ms": DATA / "cache_n1_20ms",
}
EXTRACT = DATA / "trial_extract"


def cache_files(cache: Path):
    return [(ds, p) for ds in DATASETS for p in sorted((cache / ds).glob("sub-*.npz"))]


def key_of(ds, p):
    return f"{ds[-4:]}/{Path(p).stem}"


def store_manifest(store: Path):
    """cache_manifest's definition (sha256 over relative path + size, sorted) for a per-trial
    store, which holds .npy/.json files rather than .npz."""
    import hashlib
    h, n = hashlib.sha256(), 0
    for p in sorted(Path(store).rglob("*")):
        if p.is_file() and p.suffix in (".npy", ".json"):
            h.update(str(p.relative_to(store)).encode())
            h.update(str(p.stat().st_size).encode())
            n += 1
    return h.hexdigest(), n


def cache_stamp(cache: Path):
    sha, n = PV.cache_manifest(Path(cache))
    if n == 0 and Path(cache).exists():
        sha, n = store_manifest(Path(cache))
    return {"cache_dir": str(Path(cache).relative_to(ROOT)) if str(cache).startswith(str(ROOT))
            else str(cache), "cache_files": n, "cache_manifest_sha256": sha}


def provenance(script, what, caches, n_subjects, extra=None):
    """Provenance block for an output file: provenance_stamp.provenance plus every cache read."""
    caches = [Path(c) for c in caches]
    d = PV.provenance(script, n_loaded=None, n_scored=n_subjects, cache=caches[0])
    d["script"] = str(Path(script).resolve().relative_to(ROOT))
    d["caches_read"] = [cache_stamp(c) for c in caches]
    d["n_subjects"] = n_subjects
    if extra:
        d.update(extra)
    return {"_what": what, "_provenance": d}


# ------------------------------------------------------------------ polarity twins


def twin_pairs(sites):
    """Index pairs (i, j), i < j, whose labels are the same two contacts in reversed order
    ("F05-F06" and "F06-F05"): the same pair stimulated in both polarities, released as two sites."""
    idx = {s: i for i, s in enumerate(sites)}
    out = []
    for s, i in idx.items():
        a = str(s).split("-")
        if len(a) != 2:
            continue
        r = f"{a[1]}-{a[0]}"
        j = idx.get(r)
        if j is not None and i < j:
            out.append((i, j))
    return sorted(out)


def shares_contact(cs, a, b):
    sa = {int(x) for x in cs.stim_idx[a] if x >= 0}
    sb = {int(x) for x in cs.stim_idx[b] if x >= 0}
    la = set(str(cs.sites[a]).split("-"))
    lb = set(str(cs.sites[b]).split("-"))
    return bool(sa & sb) or bool(la & lb)


# ------------------------------------------------------------------ extraction store


class Extract:
    """Per-trial N1-window store written by extract_trials.py."""

    def __init__(self, ds, sub):
        d = EXTRACT / ds / sub
        self.dir = d
        self.meta = json.loads((d / "meta.json").read_text())
        self.X = np.load(d / "trial_n1win.npy", mmap_mode="r")
        self.A = np.load(d / "trial_art.npy", mmap_mode="r")
        self.onset = np.load(d / "trial_onset_s.npy")
        self.off = np.load(d / "trial_site_offsets.npy")
        self.t = np.load(d / "t_n1win.npy")
        self.t_art = np.load(d / "t_art.npy")
        self.stim_idx = np.load(d / "stim_idx.npy")
        self.sites = self.meta["sites"]

    def trials(self, s):
        return np.asarray(self.X[self.off[s]:self.off[s + 1]])

    def art(self, s):
        return np.asarray(self.A[self.off[s]:self.off[s + 1]])

    def onsets(self, s):
        return self.onset[self.off[s]:self.off[s + 1]]


def peak_signed(E, tmask=None):
    """Value, sign kept, at the absolute peak of the trial average -- the pipeline's `_amp`, NaN-safe."""
    seg = np.nanmean(E, axis=0)
    if tmask is not None:
        seg = seg[:, tmask]
    ok = np.isfinite(seg).any(axis=1)
    j = np.zeros(seg.shape[0], int)
    if ok.any():
        j[ok] = np.nanargmax(np.abs(seg[ok]), axis=1)
    return np.where(ok, seg[np.arange(seg.shape[0]), j], np.nan), j


def sb_pair(a, b):
    """The pipeline's `_sb_pair`: Spearman-Brown-corrected Pearson r over pairwise-finite elements
    (NaN with fewer than 10 such elements or a constant side)."""
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10 or np.std(a[ok]) < 1e-12 or np.std(b[ok]) < 1e-12:
        return np.nan
    r = float(np.corrcoef(a[ok], b[ok])[0, 1])
    return (2 * r) / (1 + r) if np.isfinite(r) and r > -1 else np.nan


def keep_mask(n_c, stim_idx_row):
    k = np.ones(n_c, bool)
    for e in stim_idx_row:
        if e >= 0:
            k[e] = False
    return k


def view(cs, **fields):
    """A shallow copy of a CCEPSubject with some arrays replaced (nothing written to disk)."""
    v = copy.copy(cs)
    for k, val in fields.items():
        setattr(v, k, val)
    return v


# ------------------------------------------------------------------ statistics


def sign_test(x):
    x = np.asarray([v for v in x if np.isfinite(v) and v != 0], float)
    if not x.size:
        return None
    k, n = int((x > 0).sum()), int(x.size)
    p_pos = sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n      # P(K >= k)
    p_neg = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n      # P(K <= k)
    return {"n": n, "n_positive": k, "p_one_sided_greater": float(p_pos),
            "p_one_sided_less": float(p_neg), "p_two_sided": float(min(1.0, 2 * min(p_pos, p_neg)))}


def paired_summary(a, b, level=0.90):
    """Paired mean difference a - b with a t-based CI and win count, over keys present in both."""
    from scipy import stats
    keys = [k for k in a if k in b and a[k] is not None and b[k] is not None
            and np.isfinite(a[k]) and np.isfinite(b[k])]
    d = np.array([a[k] - b[k] for k in keys], float)
    if d.size < 2:
        return {"n": int(d.size)}
    m, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(d.size))
    tq = float(stats.t.ppf(0.5 + level / 2, d.size - 1))
    return {"n": int(d.size), "mean_diff": m, f"ci{int(level*100)}_t": [m - tq * se, m + tq * se],
            "sd_diff": float(d.std(ddof=1)), "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
            "ties": int((d == 0).sum())}


def jdump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    path.write_text(json.dumps(obj, indent=1, default=conv))


def nanmed(x):
    a = np.array([v for v in x if v is not None], float)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else None


def nanmean(x):
    a = np.array([v for v in x if v is not None], float)
    a = a[np.isfinite(a)]
    return float(np.mean(a)) if a.size else None


# Twin patients from summaries/polarity_twins.py (twin_subjects): ds004080 patients in which any
# site X-Y also appears as Y-X across ALL runs of the patient. The analyzed cache holds one run per
# patient (the largest events.tsv), so the scripts define twin status from the analyzed run's own
# sites and report this list as a sensitivity split.
ALL_RUN_TWINS = {f"4080/sub-ccepAgeUMCU{i:02d}" for i in
               (2, 12, 34, 48, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66,
                67, 68, 69, 70, 71, 72, 73, 74)}
