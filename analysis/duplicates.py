#!/usr/bin/env python
"""Evidence for re-released recordings among the cached subjects.

Every pair of cached subjects is compared on four features:

  contact names      Jaccard overlap of electrode labels (case-insensitive)
  geometry           fraction of one subject's contacts with a contact of the other within 2 mm
                     (independent of contact order and labels)
  stimulation sites  Jaccard overlap of site labels, and site counts
  responses          correlation of the per-contact mean evoked amplitude over shared contact labels

A pair is flagged when name overlap >= 0.60 and either geometry match >= 0.60 or response
correlation >= 0.95; the response criterion catches the same recording released in two datasets
under different coordinate spaces, where geometry cannot match. Each flagged pair is reported with
its features and whether it involves one of the four dropped recordings (CLAIMED). A dropped
recording that appears in no flagged pair is rescanned against every subject without the
name-overlap condition (five best matches by geometry plus name overlap).

Input: the cache named by CCEP_PROCESSED. Output: reports/results/DUPLICATES.json, from which
reproduce.sh derives dedup.json.

    python3 analysis/duplicates.py
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

import loso as L  # noqa: E402
from provenance_stamp import provenance  # noqa: E402
from data.ccep_pipeline import CCEPSubject  # noqa: E402
from cache_contract import declare  # noqa: E402

OUT = ROOT / "reports" / "results"
CLAIMED = {"3708/sub-01", "4457/sub-1", "4457/sub-2", "4457/sub-4"}   # recordings dropped as re-releases
# A pair is flagged when name overlap >= NAME_OVERLAP_MIN and either geometry match >= GEOM_MATCH_MIN
# (contacts within GEOM_TOL_MM) or response correlation >= RESP_MIN.
NAME_OVERLAP_MIN = 0.60
GEOM_MATCH_MIN = 0.60
GEOM_TOL_MM = 2.0
# Response correlation is applied independently of geometry, so a recording released in two
# datasets under different coordinate spaces is still flagged. It is a detection threshold for an
# identity check, not a hypothesis test.
RESP_MIN = 0.95


def summarise(cs):
    names = [str(c) for c in np.asarray(cs.contacts).ravel()]
    return {
        "n_contacts": len(names),
        "names": names,
        "name_set": set(n.strip().upper() for n in names),
        "xyz": np.asarray(cs.contact_xyz, float),
        "sites": set(str(s).strip().upper() for s in np.asarray(cs.sites).ravel()),
        "n_sites": int(len(np.asarray(cs.sites).ravel())),
        "resp": np.asarray(cs.responses, float),
    }


def geom_match(A, B):
    """Fraction of A's contacts with a B contact within GEOM_TOL_MM. Order- and label-independent."""
    a = A[np.isfinite(A).all(axis=1)] if A.ndim == 2 else np.empty((0, 3))
    b = B[np.isfinite(B).all(axis=1)] if B.ndim == 2 else np.empty((0, 3))
    if len(a) < 5 or len(b) < 5:
        return None
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    return float(np.mean(d.min(axis=1) <= GEOM_TOL_MM))


def resp_corr(A, B):
    """Correlation of the per-contact mean response (averaged over sites) on shared contact labels;
    None when fewer than 10 contacts are usable."""
    shared = [n for n in A["names"] if n.strip().upper() in B["name_set"]]
    if len(shared) < 10:
        return None, 0
    ia = [A["names"].index(n) for n in shared]
    bi = {n.strip().upper(): i for i, n in enumerate(B["names"])}
    ib = [bi[n.strip().upper()] for n in shared]
    # compare the per-contact mean response, which does not require the site orders to agree
    x = np.nanmean(A["resp"][:, ia], axis=0)
    y = np.nanmean(B["resp"][:, ib], axis=0)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 10 or np.std(x[ok]) < 1e-12 or np.std(y[ok]) < 1e-12:
        return None, int(ok.sum())
    return float(np.corrcoef(x[ok], y[ok])[0, 1]), int(ok.sum())


def main():
    declare("cache_main", script="duplicates.py")  # cache this script may read
    OUT.mkdir(parents=True, exist_ok=True)
    subs = {}
    for ds in L.DATASETS:
        for p in sorted((L.PROCESSED / ds).glob("sub-*.npz")):
            subs[f"{ds[-4:]}/{p.stem}"] = summarise(CCEPSubject.load(str(p)))
    keys = sorted(subs)
    print(f"loaded {len(keys)} subjects; comparing {len(keys)*(len(keys)-1)//2} pairs")

    flagged, checked = [], 0
    for a, b in itertools.combinations(keys, 2):
        A, B = subs[a], subs[b]
        inter = A["name_set"] & B["name_set"]
        union = A["name_set"] | B["name_set"]
        name_ov = len(inter) / max(len(union), 1)
        checked += 1
        if name_ov < NAME_OVERLAP_MIN:
            continue
        gm = geom_match(A["xyz"], B["xyz"])
        r, n_shared = resp_corr(A, B)
        if (gm or 0) < GEOM_MATCH_MIN and (r or -1) < RESP_MIN:
            continue
        site_ov = len(A["sites"] & B["sites"]) / max(len(A["sites"] | B["sites"]), 1)
        flagged.append({
            "pair": [a, b],
            "same_dataset": a.split("/")[0] == b.split("/")[0],
            "n_contacts": [A["n_contacts"], B["n_contacts"]],
            "contact_name_jaccard": name_ov,
            "geometry_match_frac": gm,
            "n_sites": [A["n_sites"], B["n_sites"]],
            "site_name_jaccard": site_ov,
            "response_corr_on_shared": r,
            "n_shared_contacts_scored": n_shared,
            "matched_on": ("geometry+response" if (gm or 0) >= GEOM_MATCH_MIN and (r or -1) >= RESP_MIN
                           else "geometry" if (gm or 0) >= GEOM_MATCH_MIN else "response only"),
            "already_dropped": (a in CLAIMED) or (b in CLAIMED),
        })

    flagged.sort(key=lambda f: -(f["contact_name_jaccard"] + (f["geometry_match_frac"] or 0)))
    unexplained = [f for f in flagged if not f["already_dropped"]]
    # dropped recordings that appear in no flagged pair
    covered = {k for f in flagged for k in f["pair"] if k in CLAIMED}
    unsupported = sorted(CLAIMED - covered)

    # Rescan each of them against every subject without the name-overlap condition.
    orphans = {}
    for k in sorted(CLAIMED - covered):
        A = subs[k]
        best = []
        for other in keys:
            if other == k:
                continue
            B = subs[other]
            gm = geom_match(A["xyz"], B["xyz"])
            jac = len(A["name_set"] & B["name_set"]) / max(len(A["name_set"] | B["name_set"]), 1)
            best.append({"subject": other, "geometry_match_frac": gm,
                         "contact_name_jaccard": jac, "n_contacts": B["n_contacts"]})
        best.sort(key=lambda r: -((r["geometry_match_frac"] or 0) + r["contact_name_jaccard"]))
        orphans[k] = {
            "n_contacts": A["n_contacts"], "n_sites": A["n_sites"],
            "best_matches": best[:5],
            "_caveat": "a same-patient pair recorded in different coordinate spaces would not match "
                       "on geometry, so a low geometry score alone does not rule out duplication; a "
                       "contact-name Jaccard of 0.000 against every subject is the stronger signal.",
        }

    out = {
        "_thresholds": {
            "contact_name_jaccard_min": NAME_OVERLAP_MIN,
            "geometry_match_frac_min": GEOM_MATCH_MIN,
            "geometry_tolerance_mm": GEOM_TOL_MM,
            "response_corr_min": RESP_MIN},
        "n_subjects": len(keys), "n_pairs_compared": checked,
        "claimed_duplicates": sorted(CLAIMED),
        "n_flagged_pairs": len(flagged),
        "n_flagged_not_already_dropped": len(unexplained),
        "claimed_drops_with_no_supporting_pair": unsupported,
        "flagged_pairs": flagged,
        "unsupported_drops_rescanned": orphans,
    }
    out["_provenance"] = provenance(__file__, n_loaded=len(keys), n_scored=len(keys),
                                    seeds={}, cache=L.PROCESSED)
    if unexplained:
        out["summary"] = (f"{len(unexplained)} flagged pair(s) involve no dropped recording; both "
                          f"subjects of each are still in the cohort.")
    elif unsupported:
        out["summary"] = (
            f"every flagged pair involves a dropped recording, but {len(unsupported)} dropped "
            f"recording(s) appear in no flagged pair: {unsupported}. Best matches without the "
            f"name-overlap condition are under unsupported_drops_rescanned.")
    else:
        out["summary"] = ("every flagged pair involves a dropped recording, and every dropped "
                          "recording appears in at least one flagged pair.")
    (OUT / "DUPLICATES.json").write_text(json.dumps(out, indent=1))

    print(f"\n=== {len(flagged)} flagged pairs of {checked} compared ===")
    for f in flagged:
        tag = "already dropped" if f["already_dropped"] else "*** neither dropped ***"
        r = f["response_corr_on_shared"]
        print(f"  {f['pair'][0]:24s} vs {f['pair'][1]:24s}  {tag}")
        print(f"      contacts {f['n_contacts']}  name-Jaccard {f['contact_name_jaccard']:.3f}  "
              f"geometry {f['geometry_match_frac']:.3f}  sites {f['n_sites']} "
              f"(Jaccard {f['site_name_jaccard']:.3f})")
        print(f"      response r on {f['n_shared_contacts_scored']} shared contacts: "
              f"{('%.4f' % r) if r is not None else 'n/a'}   [matched on {f['matched_on']}]")
    for k, o in orphans.items():
        print(f"\n  {k} appears in no flagged pair "
              f"({o['n_contacts']} contacts, {o['n_sites']} sites). Best matches:")
        for m in o["best_matches"][:3]:
            print(f"      {m['subject']:26s} n={m['n_contacts']:4d}  "
                  f"geometry {(m['geometry_match_frac'] or 0):.3f}  "
                  f"name-Jaccard {m['contact_name_jaccard']:.3f}")
    print(f"\n  {out['summary']}")


if __name__ == "__main__":
    main()
