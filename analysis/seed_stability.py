"""Seed stability of the count-equalized site decoder.

The count-equalized decoder draws random contact subsamples; CCEP_SEED_SALT changes their seeds. This
runs analysis/site_decoding.py once per salt ("" is the default stream; "s1" and "s2" are re-draws) at
CCEP_CE_DRAWS draws per probe-template pair, and records for each run the cohort median top-1, top-1
over chance, normalized rank and the fraction of patients with BH q < 0.05. The `original` variant has
no random component and is read back as a control: its values must not change across salts. Spreads
are max - min over salts. The decoder's checkpoint is deleted before each run, and its result files are
restored afterwards, so the default run's outputs are left in place.

Output: reports/results/SEED_STABILITY.json.

    python3 analysis/seed_stability.py --draws 50
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

import provenance_stamp as P  # noqa: E402
from cache_contract import declare_path  # noqa: E402

OUT = ROOT / "reports" / "results"
SALTS = ["", "s1", "s2"]


def _read(path, keys):
    """Value at a key path in a JSON file (key lists: some metric names contain a '.')."""
    d = json.loads(Path(path).read_text())
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def sweep(cache, draws):
    """One site_decoding.py run per salt; returns the cohort statistics of each run."""
    art, per = OUT / "SITE_DECODING.json", OUT / "site_decoding_per_subject.json"
    ckpt = OUT / ".site_decoding.ckpt.json"
    backup = art.read_text() if art.exists() else None
    backup_per = per.read_text() if per.exists() else None
    rows = {}
    try:
        for s in SALTS:
            if ckpt.exists():
                ckpt.unlink()           # the checkpoint is keyed by subject only, so a salt would replay it
            env = dict(os.environ, CCEP_PROCESSED=str(cache), CCEP_CE_DRAWS=str(draws), CCEP_SEED_SALT=s)
            r = subprocess.run([sys.executable, str(ROOT / "analysis" / "site_decoding.py")],
                               capture_output=True, text=True, env=env, cwd=str(ROOT))
            name = s or "default"
            if r.returncode != 0:
                rows[name] = {"_failed": True, "_stderr": r.stderr[-2000:]}
                continue
            ce, orig = ["variants", "count_equalised"], ["variants", "original"]
            rows[name] = {
                "_failed": False,
                "count_equalised": {
                    "top1": _read(art, ce + ["median_top1"]),
                    "top1_over_chance": _read(art, ce + ["median_top1_over_chance"]),
                    "norm_rank": _read(art, ce + ["median_norm_rank"]),
                    "bh": _read(art, ce + ["frac_patients_BH_q_lt_0.05"]),
                },
                "original_control": {
                    "top1_over_chance": _read(art, orig + ["median_top1_over_chance"]),
                    "bh": _read(art, orig + ["frac_patients_BH_q_lt_0.05"]),
                },
            }
    finally:
        if ckpt.exists():
            ckpt.unlink()
        if backup is not None:
            art.write_text(backup)
        if backup_per is not None:
            per.write_text(backup_per)
    return rows


def spread(rows, path):
    """Values of one statistic across the successful runs, with min, max, median and max - min."""
    v = []
    for r in rows.values():
        if r.get("_failed"):
            continue
        x = r
        for k in path:
            x = (x or {}).get(k) if isinstance(x, dict) else None
        if x is not None and np.isfinite(x):
            v.append(float(x))
    if len(v) < 2:
        return {"n": len(v), "values": v, "spread": None}
    return {"n": len(v), "values": v, "min": min(v), "max": max(v),
            "median": float(np.median(v)), "spread": max(v) - min(v)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=50)
    ap.add_argument("--cache", default=str(ROOT / "data" / "cache_main"))
    args = ap.parse_args()
    declare_path(args.cache, "cache_main", script="seed_stability.py")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = sweep(Path(args.cache), args.draws)
    ce = {k: spread(rows, ["count_equalised", k]) for k in ("top1", "top1_over_chance", "norm_rank", "bh")}
    ctrl = {k: spread(rows, ["original_control", k]) for k in ("top1_over_chance", "bh")}
    doc = {
        "draws_per_pair": args.draws,
        "salts": SALTS,
        "per_seed": rows,
        "spreads": {"count_equalised": ce, "original_deterministic_control": ctrl},
        "deterministic_control_held": all(v.get("spread") in (0.0, None) for v in ctrl.values()),
        "provenance": P.provenance(__file__, cache=Path(args.cache)),
    }
    (OUT / "SEED_STABILITY.json").write_text(json.dumps(doc, indent=2))
    print(f"\n  {args.draws} draws per pair, salts {SALTS}\n")
    for k, s in ce.items():
        vals = ", ".join(f"{x:.4f}" for x in s.get("values", []))
        sp = s.get("spread")
        print(f"  {k:18s} {vals:38s} spread {('-' if sp is None else f'{sp:.4f}')}")
    print(f"\n  deterministic control held: {doc['deterministic_control_held']}")
    print(f"-> {OUT / 'SEED_STABILITY.json'}")


if __name__ == "__main__":
    main()
