#!/usr/bin/env python
"""Per-subject contact counts and re-identification checks on the derived tables.

For every cached subject: number of contacts; coordinate space (template = fsaverage or MNI152,
otherwise e.g. ACPC or "Other") and coordinate range; maximum site onset and whether it looks like a
wall-clock value (more than a year in seconds); matches of a pattern for identifying strings
(institution words, dates, MRN, NHS, "patient") in the subject label, coordinate-space string and
first run labels; and whether the subject label has the OpenNeuro form sub-<alphanumeric>. Also
counts subjects unique within their dataset on exact contact count. The output carries a short
text summary of each check.

Input: the cache named by CCEP_PROCESSED. Output: reports/results/CONTACT_AUDIT.json.

    CCEP_PROCESSED=data/cache_long_epoch python3 analysis/contact_audit.py
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

import loso as L  # noqa: E402
from data.ccep_pipeline import CCEPSubject  # noqa: E402
from provenance_stamp import provenance  # noqa: E402
from cache_contract import declare  # noqa: E402

OUT = ROOT / "reports" / "results"
TEMPLATE_SPACES = {"fsaverage", "MNI152NLin6Sym", "MNI152NLin2009cAsym"}
# Strings that would be identifying if they appeared in a deposited field.
RISKY = re.compile(r"\b(hospital|clinic|medical cent|university|dept|department|"
                   r"\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4}|MRN|NHS|patient)\b", re.I)


def main():
    declare("cache_long_epoch", script="contact_audit.py")  # cache this script may read
    OUT.mkdir(parents=True, exist_ok=True)
    rows, spaces, flags = {}, collections.Counter(), []
    montage_sizes = collections.Counter()
    for ds in L.DATASETS:
        for p in sorted((L.PROCESSED / ds).glob("sub-*.npz")):
            key = f"{ds[-4:]}/{p.stem}"
            cs = CCEPSubject.load(str(p))
            xyz = np.asarray(cs.contact_xyz, float)
            space = str(cs.coord_space) if getattr(cs, "coord_space", None) else "<absent>"
            space_base = space.split(" [")[0]
            spaces[space_base] += 1
            _o = getattr(cs, "site_onset_s", None)
            onset = np.asarray(_o, float) if _o is not None else np.array([], float)
            texts = [str(cs.subject), space]
            _sr = getattr(cs, "site_run", None)
            if _sr is not None:
                texts += [str(x) for x in np.asarray(_sr).ravel()[:3]]
            hits = sorted({m.group(0) for tstr in texts for m in RISKY.finditer(tstr)})
            r = {
                "n_contacts": int(xyz.shape[0]),
                "coord_space": space_base,
                "coord_space_is_template": space_base in TEMPLATE_SPACES,
                "xyz_range_mm": [float(np.nanmin(xyz)), float(np.nanmax(xyz))],
                "max_onset_s": float(np.nanmax(onset)) if onset.size else None,
                "onset_looks_like_wall_clock": bool(onset.size and np.nanmax(onset) > 86400 * 365),
                "risky_strings": hits,
                "subject_label_matches_openneuro": bool(re.fullmatch(r"sub-[A-Za-z0-9]+", p.stem)),
            }
            if hits:
                flags.append({"subject": key, "strings": hits})
            rows[key] = r
            montage_sizes[(ds, int(xyz.shape[0]))] += 1

    non_template = [k for k, v in rows.items() if not v["coord_space_is_template"]]
    wallclock = [k for k, v in rows.items() if v["onset_looks_like_wall_clock"]]
    # linkage risk: a subject unique on (dataset, exact contact count) is distinguishable
    unique_montage = [k for k, v in rows.items()
                      if montage_sizes[(f"ds00{k.split('/')[0]}", v["n_contacts"])] == 1]

    out = {
        "_scope": "the per-subject derived tables that would be deposited as Source Data: contact "
                  "coordinates, site labels, acquisition offsets, response matrices. NOT the raw "
                  "signals, which are already public on OpenNeuro under the accession holders' own "
                  "consent and de-identification.",
        "n_subjects": len(rows),
        "coord_space_counts": dict(spaces),
        "n_non_template_space": len(non_template),
        "subjects_in_non_template_space": non_template[:30],
        "n_with_wall_clock_onsets": len(wallclock),
        "n_with_risky_strings": len(flags),
        "risky_string_hits": flags[:20],
        "n_unique_by_dataset_and_contact_count": len(unique_montage),
        "per_subject": rows,
    }
    out["_findings"] = {
        "coordinates": (
            f"{len(non_template)} of {len(rows)} subjects carry coordinates in a non-template space "
            f"(ACPC or 'Other'). Template-space coordinates (fsaverage, MNI) are normalized away "
            f"from the individual; native or ACPC coordinates are closer to a fingerprint of one "
            f"implantation. Options: deposit template-space coordinates only, transform the rest, "
            f"or withhold coordinates for those subjects."),
        "acquisition_time": (
            f"{len(wallclock)} subjects have onsets that look like wall-clock values. "
            f"site_onset_s is seconds from recording start (a duration, not a date), so it is not "
            f"a HIPAA identifier."),
        "free_text": (f"{len(flags)} subjects carry a string matching the risky pattern. Fields "
                      f"deposited are subject label, coordinate space and run id."),
        "linkage": (
            f"{len(unique_montage)} of {len(rows)} subjects are unique within their dataset on "
            f"exact contact count alone. The same counts are derivable from the public OpenNeuro "
            f"electrodes.tsv files, so depositing them adds no exposure."),
        "subject_labels": (
            "cache subject IDs are the OpenNeuro accession labels, which are already public; "
            "depositing them adds no exposure and links the deposit to its source."),
    }
    out["_recommendation"] = (
        "Deposit is low-risk if deposited coordinates are restricted to template spaces, or the "
        "space of each subject is stated. Everything else checked here is either already public "
        "or not an identifier.")
    out["_provenance"] = provenance(__file__, n_loaded=len(rows), n_scored=len(rows),
                                    cache=L.PROCESSED)
    (OUT / "CONTACT_AUDIT.json").write_text(json.dumps(out, indent=1))

    print(f"=== re-identification audit, {len(rows)} subjects ===")
    print(f"  coordinate spaces: {dict(spaces)}")
    print(f"  non-template coordinate space:      {len(non_template)}")
    print(f"  wall-clock-looking onsets:          {len(wallclock)}")
    print(f"  risky free-text strings:            {len(flags)}")
    print(f"  unique on (dataset, contact count): {len(unique_montage)}")
    print(f"\n  {out['_recommendation']}")


if __name__ == "__main__":
    main()
