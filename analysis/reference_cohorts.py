#!/usr/bin/env python
"""Reference-scheme comparison on the common cohort, with an exclusion ledger.

Reads reference_schemes_{asis,car_excl,bipolar}_per_subject.json (from reference_schemes.py), drops
the re-released recordings (site_decoding.DUP) and counts a subject as decoded under an arm when its
`dec` block has a count_equalised entry. The common cohort is the subjects decoded under all three
arms. Per arm: median count-equalized mean normalized rank on its own cohort and on the common
cohort, margin over asis, and the arm ordering on the common cohort (lower is better). The exclusion
ledger lists
each subject missing from an arm and what its per-subject entry holds. Also, on the common cohort:
the number of subjects whose per-site distance-residualized reliability is higher under bipolar
than as acquired, and the median paired difference.

Output: reports/results/REFERENCE_LEDGER.json.

    python3 analysis/reference_cohorts.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from provenance_stamp import NO_CACHE, provenance  # noqa: E402
from cache_contract import declare_no_cache  # noqa: E402

P3 = ROOT / "reports" / "results"
OUT = ROOT / "reports" / "results" / "REFERENCE_LEDGER.json"

ARMS = ("asis", "car_excl", "bipolar")
PRIMARY = ("count_equalised", "mean_norm_rank")   # per-subject key; the summary takes its median


# Re-released recordings, excluded as in reference_schemes.py (imported from site_decoding).
sys.path.insert(0, str(ROOT / "src"))
import site_decoding as SD  # noqa: E402
DUP = SD.DUP


def _per_subject(arm):
    return json.loads((P3 / f"reference_schemes_{arm}_per_subject.json").read_text())


def _decoded(rec):
    """Decoded under an arm as `reference_schemes` counts it: a truthy `dec` block whose
    count_equalised entry is truthy."""
    if not isinstance(rec, dict):
        return False
    dec = rec.get("dec")
    return bool(dec) and isinstance(dec, dict) and bool(dec.get(PRIMARY[0]))


def _value(rec, variant=PRIMARY[0], field=PRIMARY[1]):
    return float(rec["dec"][variant][field])


def main():
    declare_no_cache(script="reference_cohorts.py")  # reads result files, not a subject cache

    per = {a: {k: v for k, v in _per_subject(a).items() if k not in DUP} for a in ARMS}
    subjects = sorted(set().union(*(set(p) for p in per.values())))
    ok = {a: {s for s in subjects if _decoded(per[a].get(s))} for a in ARMS}
    common = sorted(set.intersection(*(ok[a] for a in ARMS)))

    ledger = []
    for s in subjects:
        row = {"subject": s, "decoded": {a: (s in ok[a]) for a in ARMS}}
        if not all(row["decoded"].values()):
            row["missing_from"] = [a for a in ARMS if s not in ok[a]]
            row["what_the_artefact_says"] = {}
            for a in row["missing_from"]:
                rec = per[a].get(s)
                if not isinstance(rec, dict):
                    row["what_the_artefact_says"][a] = "no entry in the per-subject file"
                elif not rec.get("dec"):
                    # `dec` is null: the per-subject file records no reason, so only the absence
                    # (and whether reliability is present) is reported.
                    row["what_the_artefact_says"][a] = (
                        f"`dec` is {rec.get('dec')!r}, no reason recorded; "
                        f"reliability {'present' if rec.get('r3') else 'absent'}")
                else:
                    row["what_the_artefact_says"][a] = (
                        f"`dec` present, no usable {PRIMARY[0]}; "
                        f"n_sites = {rec['dec'].get('_n_sites')}, "
                        f"dropped = {rec['dec'].get('_n_sites_dropped')}")
            ledger.append(row)

    # Primary statistic on each arm's own cohort and on the common cohort.
    recomputed, own_cohort = {}, {}
    for a in ARMS:
        own_cohort[a] = {"n": len(ok[a]),
                         "median": float(np.median([_value(per[a][s]) for s in sorted(ok[a])]))}
        recomputed[a] = {"n": len(common),
                         "median": float(np.median([_value(per[a][s]) for s in common]))}
    order_com = sorted(ARMS, key=lambda a: recomputed[a]["median"])

    # Paired reliability on the common cohort: bipolar versus as acquired.
    def _rel(arm, s):
        """Per-site distance-residualized reliability of one subject (`per_site_distance_median`
        in the per-subject file; its median is `per_site_distance_SB` in the summary)."""
        r = (per[arm].get(s) or {}).get("r3")
        if isinstance(r, dict) and r.get("per_site_distance_median") is not None:
            return float(r["per_site_distance_median"])
        return None

    pairs = [(s, _rel("asis", s), _rel("bipolar", s)) for s in common]
    pairs = [(s, a, b) for s, a, b in pairs if a is not None and b is not None]
    n_up = sum(1 for _, a, b in pairs if b > a)
    rel_claim = {
        "n_pairs_recomputed": len(pairs),
        "n_improving": n_up,
        "unanimous": bool(pairs) and n_up == len(pairs),
        "median_paired_diff": float(np.median([b - a for _, a, b in pairs])) if pairs else None,
        "_note": ("empty when the per-subject files carry no reliability entries"),
    }

    out = {
        "n_subjects_in_files": len(subjects),
        "n_decoded_per_arm": {a: len(ok[a]) for a in ARMS},
        "n_common": len(common),
        "common_subjects": common,
        "own_cohorts": own_cohort,
        "common_cohort": recomputed,
        # Margin over asis (asis median - arm median), on each arm's own cohort and the common one.
        "margin_over_asis": {
            a: {"own_cohort": own_cohort["asis"]["median"] - own_cohort[a]["median"],
                "common_cohort": recomputed["asis"]["median"] - recomputed[a]["median"]}
            for a in ARMS if a != "asis"},
        "ordering_on_common": order_com,
        "exclusion_ledger": ledger,
        "bipolar_reliability_paired": rel_claim,
        "provenance": provenance(__file__, cache=NO_CACHE),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))

    print("\nreference schemes on the common cohort\n")
    print(f"  {'arm':10s} {'own n':>6s} {'own median':>12s} {'common n':>9s} {'common median':>15s}")
    for a in ARMS:
        print(f"  {a:10s} {own_cohort[a]['n']:6d} {own_cohort[a]['median']:12.4f} "
              f"{recomputed[a]['n']:9d} {recomputed[a]['median']:15.4f}")
    print(f"\n  ordering on the common cohort: {' < '.join(order_com)}")
    print(f"\n  exclusion ledger ({len(ledger)} subject(s) not decoded under every reference):")
    for r in ledger:
        print(f"    {r['subject']:26s} missing from {r['missing_from']}")
        for a, why in r["what_the_artefact_says"].items():
            print(f"        {a}: {why}")
    print(f"\n  bipolar reliability claim: {rel_claim['n_improving']}/"
          f"{rel_claim['n_pairs_recomputed']} improving")
    print(f"  wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
