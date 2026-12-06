#!/usr/bin/env python
"""Whole-cohort reliability and decoder rank with each opposite-polarity twin pair merged into one site.

Each twin pair (X-Y / Y-X) becomes ONE site with its trials in onset order, so the temporal halves
fall on the two polarities; patients without twins are unchanged. Reads only
reports/results/ARTIFACT_CONTROLS_per_subject.json (written by artifact_controls.py) and computes no
new maps. Reports REL and RANK medians (as defined in artifact_controls.py), base vs merged, with
paired merged-minus-base summaries, for all patients, ds004080 and the twin patients.
Output: reports/results/ARTIFACT_TWINS.json.

    python3 analysis/artifact_twins.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shared_utils as C  # noqa: E402


def main():
    src = C.RESULTS_DIR / "ARTIFACT_CONTROLS_per_subject.json"
    rows = json.loads(src.read_text())["rows"]
    keys = [k for k in rows if k not in C.DUP and rows[k]["base"]["REL"] is not None]
    out = {}
    for name, sel in (("all_88", lambda k: True),
                      ("ds004080", lambda k: k.startswith("4080")),
                      ("twin_patients", lambda k: rows[k]["twin_patient"])):
        ks = [k for k in keys if sel(k)]
        merged = {k: (rows[k].get("twin_merged") or rows[k]["base"]) for k in ks}
        base = {k: rows[k]["base"] for k in ks}
        out[name] = {
            "n": len(ks),
            "n_with_any_twin_pair_merged": sum(1 for k in ks if rows[k].get("twin_merged")),
            "REL_median_base": C.nanmed([base[k]["REL"] for k in ks]),
            "REL_median_twins_merged": C.nanmed([merged[k]["REL"] for k in ks]),
            "RANK_median_base": C.nanmed([base[k]["RANK"] for k in ks]),
            "RANK_median_twins_merged": C.nanmed([merged[k]["RANK"] for k in ks]),
            "REL_merged_minus_base": C.paired_summary({k: merged[k]["REL"] for k in ks},
                                                      {k: base[k]["REL"] for k in ks}),
            "RANK_merged_minus_base": C.paired_summary({k: merged[k]["RANK"] for k in ks},
                                                       {k: base[k]["RANK"] for k in ks}),
            "median_sites_decoded_base": C.nanmed([base[k]["n_sites_dec"] for k in ks]),
            "median_sites_decoded_merged": C.nanmed([merged[k]["n_sites_dec"] for k in ks])}
    doc = C.provenance(__file__, "Residualized split-half reliability (REL) and count-equalized decoder "
                       "rank (RANK), each opposite-polarity twin pair merged into one ~10-trial site "
                       "(trials in onset order, so the temporal halves fall on the two polarities); "
                       "patients without twins unchanged.", [C.CACHES["cache_main"], C.EXTRACT], len(keys),
                       extra={"source": str(src.relative_to(C.ROOT))})
    doc["results"] = out
    C.jdump(C.RESULTS_DIR / "ARTIFACT_TWINS.json", doc)
    print(json.dumps(out, indent=1)[:1500])


if __name__ == "__main__":
    main()
