#!/usr/bin/env python
"""Example count-equalized probe x template similarity matrix for one patient (Figure 2a).

The patient is chosen from the site-decoding results by this rule:
  1. eligible: patients in site_decoding_per_subject.json with a count_equalised score, minus the
     duplicates listed in dedup.json (their number must equal n_subjects in SITE_DECODING.json);
  2. keep those whose site count is within 15% of the cohort median site count;
  3. of those, take the one whose count_equalised mean normalized rank is closest to the cohort
     median normalized rank;
  4. ties are broken by subject key, ascending.

The matrices are recomputed as site_decoding.subject() builds them (same masks, loop order and rng
stream). The number of count-equalized draws is read from SITE_DECODING.json
(_provenance.seed_manifest.ce_draws) and set before count_equalization is imported; a conflicting
CCEP_CE_DRAWS is an error. Rescoring the count_equalised matrix with site_decoding._score must
reproduce the stored per-subject record (n_sites, top-1, chance, top-1 / chance, mean normalized rank,
p) to within 1e-12, otherwise nothing is written. Run after site_decoding.py and the deduplication
step of reproduce.sh.

Output: reports/results/decoder_example_matrix.npz (the count_equalised matrix and the matrix with
probe on m_i and template on m_j, site labels and indices, mask sizes, mean diagonal and off-diagonal
contact support, median diagonal minus median off-diagonal similarity, the rescored record and
provenance).

    CCEP_PROCESSED=data/cache_main CCEP_CE_DRAWS=50 python3 analysis/decoder_example.py
"""
from __future__ import annotations

import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

# Set CCEP_CE_DRAWS to the draw count recorded in SITE_DECODING.json before count_equalization reads
# it at import time.
_COH_PATH = ROOT / "reports" / "results" / "SITE_DECODING.json"
CE_DRAWS_RECORDED = int(json.loads(_COH_PATH.read_text())["_provenance"]["seed_manifest"]
                        ["ce_draws"])
_env = os.environ.get("CCEP_CE_DRAWS")
if _env is None:
    os.environ["CCEP_CE_DRAWS"] = str(CE_DRAWS_RECORDED)
elif int(_env) != CE_DRAWS_RECORDED:
    raise SystemExit(f"CCEP_CE_DRAWS={_env} but SITE_DECODING.json records "
                     f"ce_draws={CE_DRAWS_RECORDED}; another draw count gives another matrix.")

import loso as L  # noqa: E402
import propagation_operator as OP  # noqa: E402
import site_decoding as D  # noqa: E402
from data.ccep_pipeline import CCEPSubject  # noqa: E402
from count_equalization import CE_DRAWS, averaged_pair_r, count_equalised_floor  # noqa: E402
from provenance_stamp import provenance  # noqa: E402
from cache_contract import declare  # noqa: E402

OUT = ROOT / "reports" / "results" / "decoder_example_matrix.npz"
PER = ROOT / "reports" / "results" / "site_decoding_per_subject.json"
COH = ROOT / "reports" / "results" / "SITE_DECODING.json"
DEDUP = ROOT / "reports" / "results" / "dedup.json"
SITE_TOL = 0.15


def choose(per, cohort, dropped):
    """Selection rule; returns key, median site count, median rank, number of mid-size patients."""
    ok = {k: v for k, v in per.items()
          if k not in dropped and v and v.get("count_equalised")}
    if len(ok) != cohort["n_subjects"]:
        raise SystemExit(f"{len(ok)} eligible subjects, SITE_DECODING says "
                         f"{cohort['n_subjects']}")
    med_sites = float(np.median([v["_n_sites"] for v in ok.values()]))
    med_rank = cohort["variants"]["count_equalised"]["median_norm_rank"]
    mid = {k: v for k, v in ok.items()
           if abs(v["_n_sites"] - med_sites) <= SITE_TOL * med_sites}
    key = min(sorted(mid), key=lambda k: abs(mid[k]["count_equalised"]["mean_norm_rank"]
                                             - med_rank))
    return key, med_sites, med_rank, len(mid)


def example_matrix(cs, key):
    """site_decoding.subject() similarity matrices for one patient, with sites, masks, support."""
    sites = np.arange(len(cs.sites))
    rel = sites[(np.isfinite(cs.reliability)) & (cs.reliability >= OP.REL_MIN)]
    keep, masks = [], []
    for s in rel:
        dist = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[s][None], axis=1)
        m = L._valid_mask(cs, s, []) & np.isfinite(dist) & (dist >= D.CUT)
        if m.sum() < D.MIN_C:
            continue
        keep.append(int(s))
        masks.append(m)
    n = len(keep)
    H1 = np.asarray(cs.responses_h1, float)
    H2 = np.asarray(cs.responses_h2, float)
    T_raw = np.array([np.where(L._valid_mask(cs, s, []), H1[s], np.nan) for s in keep])
    P_raw = np.array([np.where(L._valid_mask(cs, s, []), H2[s], np.nan) for s in keep])
    T_msk = np.array([np.where(masks[a], T_raw[a], np.nan) for a in range(n)])
    P_msk = np.array([np.where(masks[a], P_raw[a], np.nan) for a in range(n)])

    rng = np.random.default_rng(zlib.crc32((key + D.SEED_SALT).encode()))
    S = {v: np.full((n, n), np.nan) for v in D.VARIANTS}
    supp = {"diag": [], "off": []}
    for i in range(n):
        Mi = masks[i]
        floor_n = count_equalised_floor(i, masks, P_raw, T_raw, D.MIN_C)
        for j in range(n):
            S["original"][i, j] = D._r(P_msk[i], T_msk[j])[0]
            S["per_probe"][i, j] = D._r(np.where(Mi, P_raw[i], np.nan),
                                        np.where(Mi, T_raw[j], np.nan))[0]
            both = Mi & masks[j] & np.isfinite(P_raw[i]) & np.isfinite(T_raw[j])
            idx = np.flatnonzero(both)
            if len(idx) >= floor_n:
                r_c, k_c = averaged_pair_r(P_raw[i], T_raw[j], idx, floor_n, rng,
                                           lambda a, b: D._r(a, b)[0]), floor_n
            else:
                r_c, k_c = np.nan, 0
            S["count_equalised"][i, j] = r_c
            (supp["diag"] if i == j else supp["off"]).append(k_c)
    return S, keep, masks, supp


def main():
    cache = declare("cache_main", script="decoder_example.py")
    if CE_DRAWS != CE_DRAWS_RECORDED:
        raise SystemExit(f"count_equalization.CE_DRAWS is {CE_DRAWS}, SITE_DECODING.json records "
                         f"{CE_DRAWS_RECORDED}")
    per = json.loads(PER.read_text())
    cohort = json.loads(COH.read_text())
    dropped = set(json.loads(DEDUP.read_text())["dropped"])

    key, med_sites, med_rank, n_mid = choose(per, cohort, dropped)
    want = per[key]["count_equalised"]
    print(f"example patient: {key}")
    print(f"  count-equalized draws {CE_DRAWS} (from the SITE_DECODING.json seed_manifest)")
    print(f"  cohort median sites {med_sites:.0f}; {n_mid} patients within {SITE_TOL:.0%} of it")
    print(f"  cohort median normalized rank {med_rank:.6f}; this patient "
          f"{want['mean_norm_rank']:.6f}")
    print(f"  sites {per[key]['_n_sites']}  x-chance {want['top1_over_chance']:.1f}")

    ds, sub = key.split("/")
    path = cache / f"ds00{ds}" / f"{sub}.npz"
    if not path.exists():
        raise SystemExit(f"{path} not found in the declared cache")
    cs = CCEPSubject.load(str(path))
    S, keep, masks, supp = example_matrix(cs, key)

    # The recomputed count_equalised matrix must reproduce the stored per-subject record.
    got = D._score(S["count_equalised"],
                   np.random.default_rng(zlib.crc32((key + "count_equalised").encode())))
    bad = [f"{f}: {got[f]!r} vs {want[f]!r}" for f in
           ("n_sites", "top1", "chance_top1", "top1_over_chance", "mean_norm_rank", "p")
           if abs(float(got[f]) - float(want[f])) > 1e-12]
    if bad:
        raise SystemExit("the recomputed matrix does not reproduce "
                         f"site_decoding_per_subject.json::{key}.count_equalised"
                         ":\n  " + "\n  ".join(bad))
    print(f"  rescoring the matrix reproduces the stored record "
          f"(top1 {got['top1']:.10f}, rank {got['mean_norm_rank']:.10f}, p {got['p']:.6f})")

    prov = provenance(__file__, cache=cache, n_loaded=1, n_scored=1)
    np.savez_compressed(
        OUT,
        subject=key, dataset=f"ds00{ds}",
        S_count_equalised=S["count_equalised"], S_original=S["original"],
        site_labels=np.array([str(cs.sites[s]) for s in keep]),
        site_index=np.array(keep, int),
        mask_sizes=np.array([int(m.sum()) for m in masks], int),
        mean_diag_support=float(np.mean(supp["diag"])),
        mean_off_support=float(np.mean(supp["off"])),
        n_sites=len(keep), cut_mm=D.CUT,
        median_diag_excess=float(np.median(np.diag(S["count_equalised"]))
                                 - np.median(S["count_equalised"][~np.eye(len(keep), dtype=bool)])),
        provenance=json.dumps(prov), scored=json.dumps(got),
    )
    print(f"  diag support {np.mean(supp['diag']):.2f}  off-diag {np.mean(supp['off']):.2f}")
    print(f"  wrote {OUT.relative_to(ROOT)}  ({OUT.stat().st_size / 1024:.0f} kB, "
          f"{len(keep)}x{len(keep)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
