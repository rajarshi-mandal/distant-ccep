#!/usr/bin/env python
"""Build per-subject CCEP caches for a BIDS-iEEG CCEP dataset.

Downloads each subject's signal and sidecars from OpenNeuro S3 into ../Open Neuro <dataset> if they
are missing, builds the subject with build_subject (src/data/ccep_pipeline.py) and saves
<CCEP_PROCESSED>/<dataset>/<subject>.npz (default base data/processed; with --robust the dataset
directory gets a _robust suffix). Subjects already built are skipped unless --force is given.
Preprocessing variants are selected by environment switches read by the pipeline (CCEP_EPOCH,
CCEP_EMIT_TRIALS, CCEP_N1_WIN, CCEP_REF). The first argument, if it matches dsNNNNNN, selects the
dataset (default ds004774); the remaining arguments are subjects (default: a short built-in list).

    CCEP_PROCESSED=data/cache_main python3 scripts/build_ccep.py <dataset> sub-X sub-Y ...
"""
import os
import pathlib
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJ = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
from data.ccep_pipeline import build_subject  # noqa: E402

DEFAULT = ["sub-MAYO01", "sub-MAYO02", "sub-MAYO05", "sub-UMCU59"]


def fetch(dataset: str, dataset_root: Path, sub: str):
    """Selective S3 pull of a subject's ieeg dir (skips if already present)."""
    dest = dataset_root / sub
    if dest.exists() and any(dest.rglob("*_events.tsv")):
        if any(dest.rglob("*_ieeg.mefd")) or any(dest.rglob("*_ieeg.eeg")):
            print(f"  [{sub}] already downloaded")
            return
    print(f"  [{sub}] fetching from S3 ...")
    cmd = ["aws", "s3", "cp", "--no-sign-request", "--recursive",
           f"s3://openneuro.org/{dataset}/{sub}/", str(dest) + "/"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def main():
    args = sys.argv[1:]
    dataset = "ds004774"
    robust = False
    if "--robust" in args:
        args.remove("--robust"); robust = True
    while "--force" in args:          # a flag, not a subject name
        args.remove("--force")
    if args and re.fullmatch(r"ds\d{6}", args[0]):
        dataset = args.pop(0)
    subs = args or DEFAULT
    dataset_root = PROJ / f"Open Neuro {dataset}"
    suffix = "_robust" if robust else ""
    # Cache base directory: CCEP_PROCESSED, default data/processed.
    base = pathlib.Path(os.environ.get("CCEP_PROCESSED", ROOT / "data" / "processed"))
    CACHE_DIR = base / (dataset + suffix)
    os.makedirs(CACHE_DIR, exist_ok=True)
    if any(CACHE_DIR.glob("*.npz")) and "--force" not in sys.argv and not subs:
        print(f"refusing to write into non-empty {CACHE_DIR} without --force")
        sys.exit(2)
    force = "--force" in sys.argv
    for sub in subs:
        out_early = CACHE_DIR / f"{sub}.npz"
        if out_early.exists() and not force:
            # Already built: skipped, so an interrupted build resumes where it stopped. Memory, not
            # disk, limits a build: _load_signal materializes the whole recording as float64 and the
            # BrainVision path makes a second copy.
            print(f"[skip] {sub} already built at {out_early} (--force to rebuild)")
            continue
        fetch(dataset, dataset_root, sub)
        print(f"[build] {dataset} {sub}{' (robust)' if robust else ''}")
        cs = build_subject(str(dataset_root), sub, robust=robust)
        # Save before the summary print; the print is NaN-safe because n_trials can be all-NaN
        # under the bipolar montage.
        import numpy as np
        out = CACHE_DIR / f"{sub}.npz"
        cs.save(str(out))
        rel = cs.reliability[np.isfinite(cs.reliability)]
        nt = np.asarray(cs.n_trials, float)
        nt_med = np.nanmedian(nt) if np.isfinite(nt).any() else float("nan")
        print(f"  -> {len(cs.sites)} sites x {len(cs.contacts)} contacts | "
              f"reliability median={np.nanmedian(rel) if rel.size else float('nan'):.2f} "
              f"(>{0.5}: {int((rel > 0.5).sum())}/{len(rel)}) | "
              f"trials/site median={nt_med:.0f}")
        print(f"  saved {out}")


if __name__ == "__main__":
    main()
