#!/usr/bin/env python
"""Site decoding and split-half reliability under three references.

Reruns the per-subject functions of site_decoding.py (three mask variants) and
split_half_reliability.py (per-site distant reliability, Spearman-Brown corrected, residualized on
receptivity and on distance) on a cache built with one reference:

  asis      as acquired (data/cache_long_epoch)
  car_excl  per-site common-average reference excluding contacts within 20 mm of the stimulating
            pair, so the near-field response does not enter the subtracted average
            (data/cache_ref_car_excl)
  bipolar   adjacent-contact differences within a shaft (data/cache_ref_bipolar)

--tag <ref> writes REFERENCE_SCHEMES_<ref>.json (cohort medians, montage coverage) and
reference_schemes_<ref>_per_subject.json; per-subject results are checkpointed and resumed.
--merge writes REFERENCE_SCHEMES.json: every arm, its medians next to asis, and paired
within-subject differences versus asis (median, quartiles, number positive) on the subjects common
to both. Outputs in reports/results/.

    CCEP_PROCESSED=data/cache_long_epoch CCEP_CE_DRAWS=1 python3 analysis/reference_schemes.py --tag asis
    CCEP_PROCESSED=data/cache_ref_bipolar CCEP_CE_DRAWS=1 python3 analysis/reference_schemes.py --tag bipolar
    CCEP_PROCESSED=data/cache_ref_car_excl CCEP_CE_DRAWS=1 python3 analysis/reference_schemes.py --tag car_excl
    python3 analysis/reference_schemes.py --merge
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

import loso as L  # noqa: E402
import site_decoding as SD  # noqa: E402
import split_half_reliability as SHR  # noqa: E402
from data.ccep_pipeline import CCEPSubject  # noqa: E402
from provenance_stamp import provenance  # noqa: E402
from cache_contract import declare  # noqa: E402

OUT = ROOT / "reports" / "results"
DUP = SD.DUP


def _med(vals):
    a = np.asarray([v for v in vals if v is not None], float)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else None


def run(tag: str) -> dict:
    ck = OUT / f".ref_{tag}.ckpt.json"
    res = json.loads(ck.read_text()) if ck.exists() else {}
    caches = [(ds, p) for ds in L.DATASETS
              for p in sorted((L.PROCESSED / ds).glob("sub-*.npz"))]
    if not caches:
        raise SystemExit(f"no caches under {L.PROCESSED}; build them first")
    t0 = time.time()
    for i, (ds, p) in enumerate(caches):
        key = f"{ds[-4:]}/{p.stem}"
        if key in res:
            continue
        cs = CCEPSubject.load(str(p))
        res[key] = {"dec": SD.subject(cs, key), "r3": SHR.subject(cs)}
        ck.write_text(json.dumps(res))
        if (i + 1) % 10 == 0:
            print(f"  [{tag}] {i+1}/{len(caches)} {time.time()-t0:.0f}s", flush=True)

    rows = {k: v for k, v in res.items() if k not in DUP}
    dec = {k: v["dec"] for k, v in rows.items() if v.get("dec")}
    r3 = {k: v["r3"] for k, v in rows.items() if v.get("r3")}

    summary = {"reference": tag,
               "cache": str(L.PROCESSED),
               "n_cached": len(caches), "n_decoded": len(dec), "n_r3": len(r3),
               "variants": {}, "reliability": {}}
    for v in SD.VARIANTS:
        vals = [r[v] for r in dec.values() if r.get(v)]
        if not vals:
            continue
        ps = [x["p"] for x in vals]
        q = SD.bh_fdr(ps)
        summary["variants"][v] = {
            "n_subjects": len(vals),
            "median_norm_rank": _med([x["mean_norm_rank"] for x in vals]),
            "median_top1": _med([x["top1"] for x in vals]),
            "median_top1_over_chance": _med([x["top1_over_chance"] for x in vals]),
            "frac_patients_BH_q_lt_0.05": float(np.mean(q < 0.05)),
            "mean_diag_support": float(np.mean([x["mean_diag_support"] for x in vals])),
            "mean_off_support": float(np.mean([x["mean_off_support"] for x in vals])),
        }
    for k_out, k_in in [("per_site_receptivity_SB", "per_site_receptivity_median"),
                        ("per_site_distance_SB", "per_site_distance_median"),
                        ("per_site_raw_SB", "per_site_raw_median"),
                        ("pooled_receptivity_SB", "pooled_receptivity_SB")]:
        summary["reliability"][k_out] = _med([v.get(k_in) for v in r3.values()])
    summary["reliability"]["n_subjects"] = len(r3)

    # Montage coverage: median sites scored and dropped per subject (the bipolar montage loses
    # contacts).
    summary["montage"] = {
        "median_sites_scored": _med([r.get("_n_sites") for r in dec.values()]),
        "median_sites_dropped": _med([r.get("_n_sites_dropped") for r in dec.values()]),
    }
    summary["_provenance"] = provenance(__file__, n_loaded=len(res), n_scored=len(dec),
                                        seeds={"per_subject": "crc32(subject+variant)"},
                                        cache=L.PROCESSED)
    (OUT / f"REFERENCE_SCHEMES_{tag}.json").write_text(json.dumps(summary, indent=1))
    ck.replace(OUT / f"reference_schemes_{tag}_per_subject.json")
    return summary


def _paired(a_rows, b_rows, get):
    """Median within-subject difference b - a over subjects present in both, with quartiles and the
    number of positive differences."""
    keys = sorted(set(a_rows) & set(b_rows))
    d = []
    for k in keys:
        x, y = get(a_rows[k]), get(b_rows[k])
        if x is not None and y is not None and np.isfinite(x) and np.isfinite(y):
            d.append(y - x)
    if not d:
        return None
    d = np.asarray(d, float)
    return {"median_paired_diff": float(np.median(d)),
            "n_positive": int((d > 0).sum()), "n_pairs": int(d.size),
            "q25": float(np.percentile(d, 25)), "q75": float(np.percentile(d, 75))}


def merge() -> dict:
    got = {}
    for p in sorted(OUT.glob("REFERENCE_SCHEMES_*.json")):
        s = json.loads(p.read_text())
        got[s["reference"]] = s
    if "asis" not in got:
        raise SystemExit("no asis arm; run --tag asis first")
    base = got["asis"]
    cmp = {"_primary": "count_equalised median_norm_rank, chance 0.500",
           "arms": got, "delta_vs_asis": {}}
    for tag, s in got.items():
        if tag == "asis":
            continue
        d = {}
        for v in SD.VARIANTS:
            a, b = base["variants"].get(v), s["variants"].get(v)
            if not (a and b):
                continue
            d[v] = {"norm_rank": [a["median_norm_rank"], b["median_norm_rank"]],
                    "top1_over_chance": [a["median_top1_over_chance"],
                                         b["median_top1_over_chance"]],
                    "n_subjects": [a["n_subjects"], b["n_subjects"]]}
        d["per_site_distance_SB"] = [base["reliability"]["per_site_distance_SB"],
                                     s["reliability"]["per_site_distance_SB"]]
        # Paired differences from the per-subject files, on the subjects common to both arms (the
        # medians above are each on the cohort that arm retained).
        pa = OUT / "reference_schemes_asis_per_subject.json"
        pb = OUT / f"reference_schemes_{tag}_per_subject.json"
        if pa.exists() and pb.exists():
            ra = {k: v for k, v in json.loads(pa.read_text()).items() if k not in DUP}
            rb = {k: v for k, v in json.loads(pb.read_text()).items() if k not in DUP}
            d["paired"] = {
                "per_site_distance_SB": _paired(
                    ra, rb, lambda v: (v.get("r3") or {}).get("per_site_distance_median")),
                "count_equalised_norm_rank": _paired(
                    ra, rb, lambda v: ((v.get("dec") or {}).get("count_equalised")
                                       or {}).get("mean_norm_rank")),
            }
            d["cohort"] = {"n_common": len(set(ra) & set(rb)),
                           "lost_vs_asis": sorted(set(k for k in ra if ra[k].get("dec"))
                                                  - set(k for k in rb if rb[k].get("dec")))}
        cmp["delta_vs_asis"][tag] = d
    (OUT / "REFERENCE_SCHEMES.json").write_text(json.dumps(cmp, indent=1))
    return cmp


def main():
    declare("cache_ref_*", "cache_long_epoch", script="reference_schemes.py")  # caches this script may read
    OUT.mkdir(parents=True, exist_ok=True)
    if "--merge" in sys.argv:
        c = merge()
        print("\n=== reference schemes ===")
        print(f"  {'reference':10s} {'normrank':>9s} {'xchance':>8s} {'BHq<.05':>8s} "
              f"{'distSB':>8s} {'sites':>6s}   n")
        for tag, s in c["arms"].items():
            v = s["variants"].get("count_equalised") or {}
            print(f"  {tag:10s} {v.get('median_norm_rank', float('nan')):9.3f} "
                  f"{v.get('median_top1_over_chance', float('nan')):8.1f} "
                  f"{v.get('frac_patients_BH_q_lt_0.05', float('nan'))*100:7.1f}% "
                  f"{s['reliability']['per_site_distance_SB'] or float('nan'):+8.4f} "
                  f"{s['montage']['median_sites_scored'] or float('nan'):6.0f} "
                  f"{v.get('n_subjects', 0):3d}")
        return
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "asis"
    s = run(tag)
    v = s["variants"].get("count_equalised", {})
    print(f"\n=== {tag}: n={s['n_decoded']} decoded, {s['n_r3']} with reliability ===")
    print(f"  count_equalised norm rank {v.get('median_norm_rank')}, "
          f"{v.get('median_top1_over_chance')}x chance, "
          f"BH {v.get('frac_patients_BH_q_lt_0.05')}")
    print(f"  per-site distance-residualized SB {s['reliability']['per_site_distance_SB']}")


if __name__ == "__main__":
    main()
