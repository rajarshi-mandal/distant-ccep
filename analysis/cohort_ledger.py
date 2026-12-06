#!/usr/bin/env python
"""Cohort accounting: which subjects each result file includes.

Reference cohort: the subjects cached in data/cache_main minus the re-released recordings
(site_decoding.DUP). Every JSON under reports/ (except copies under baseline/) that carries a
cohort size (n_subjects, n_decoded, n_pairs, or provenance n_subjects_scored) is classed as

  MATCHES_REFERENCE  n equals the reference cohort size
  DECLARED           the file has a list-valued field whose name contains "exclud"
  RECOVERABLE        the dropped subjects follow from subject keys in the file itself or in a
                     companion file beside it (FOO.json with foo_per_subject.json)
  UNACCOUNTABLE      none of the above

A file is in scope when its provenance cache directory name starts with "cache_" and n does not
exceed the number of cached subjects. The *_all fields count every file with a cohort size, without
the scope filter.

Output: reports/results/COHORT_LEDGER.json.

    python3 analysis/cohort_ledger.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "src"))

from site_decoding import DUP  # noqa: E402  -- imported, never restated
from provenance_stamp import NO_CACHE, provenance  # noqa: E402
from cache_contract import declare_no_cache  # noqa: E402

OUT = ROOT / "reports" / "results" / "COHORT_LEDGER.json"
REPORTS = ROOT / "reports"
CACHE = ROOT / "data" / "cache_main"

# Subject key, e.g. 4774/sub-MAYO01. A companion file is a JSON beside a result file that holds
# subject keys.
SUBJECT_KEY = re.compile(r"^\d{4}/sub-")


def reference_cohort():
    """Return (cached subjects minus the re-released recordings, all cached subjects)."""
    keys = {f"{p.parent.name[-4:]}/{p.stem}" for p in CACHE.rglob("sub-*.npz")}
    return keys - set(DUP), keys


def _cohort_n(d):
    if not isinstance(d, dict):
        return None
    for k in ("n_subjects", "n_decoded", "n_pairs"):
        if isinstance(d.get(k), int):
            return d[k]
    prov = d.get("_provenance") or d.get("provenance") or {}
    n = prov.get("n_subjects_scored")
    return n if isinstance(n, int) else None


def _in_scope(d, n, n_cached):
    """Whether `n` is a cohort drawn from the CCEP cache: the file's provenance names a cache
    directory starting with "cache_", and `n` does not exceed the number of cached subjects."""
    prov = d.get("_provenance") or d.get("provenance") or {}
    cache = Path(prov.get("cache_dir") or "").name
    return cache.startswith("cache_") and n is not None and n <= n_cached


def _subject_keys(obj):
    """Subject keys at the top level of a companion file, or under a `per_subject`-ish block."""
    if not isinstance(obj, dict):
        return set()
    top = {k for k in obj if SUBJECT_KEY.match(k)}
    if top:
        return top
    for k, v in obj.items():
        if "per_subject" in k or k in ("per_subject", "subjects", "rows"):
            got = _subject_keys(v)
            if got:
                return got
    return set()


def _companions(art: Path):
    """Files beside a result file that carry subject keys, matched by name prefix (FOO.json is
    accompanied by foo_per_subject.json)."""
    stem = art.stem.lower()
    out = {}
    for p in sorted(art.parent.glob("*.json")):
        if p == art:
            continue
        base = p.stem.lower()
        if not (base.startswith(stem.split("_")[0][:6]) or stem.split("_")[0][:6] in base):
            continue
        try:
            keys = _subject_keys(json.loads(p.read_text()))
        except Exception:
            continue
        if keys:
            out[p.name] = keys
    return out


def main():
    declare_no_cache(script="cohort_ledger.py")  # reads result files and the cache file list

    ref, cached = reference_cohort()
    rows, accountable, total = [], 0, 0

    for art in sorted(REPORTS.rglob("*.json")):
        if "baseline/" in str(art):          # copies under baseline/ are skipped
            continue
        try:
            d = json.loads(art.read_text())
        except Exception:
            continue
        n = _cohort_n(d)
        if n is None:
            continue
        rel = str(art.relative_to(ROOT))
        scoped = _in_scope(d, n, len(cached))
        total += 1

        own = _subject_keys(d)
        comp = _companions(art)
        best_name, best = None, own
        for name, keys in comp.items():
            if len(keys) > len(best):
                best_name, best = name, keys

        # A list-valued field whose name contains "exclud" declares the dropped subjects.
        declared = next((d[k] for k in d if "exclud" in k.lower() and isinstance(d[k], list)), None)

        if n == len(ref):
            status, dropped, how = "MATCHES_REFERENCE", [], "n equals the reference cohort size"
        elif declared is not None:
            status, dropped, how = "DECLARED", sorted(map(str, declared)), "artefact declares it"
        elif best:
            missing = sorted(ref - best)
            extra = sorted(best - ref)
            status = "RECOVERABLE"
            dropped = missing
            how = f"derived from {best_name or 'the artefact itself'} ({len(best)} subject keys)"
            if extra:
                how += f"; {len(extra)} key(s) not in the reference cohort"
        else:
            status, dropped, how = "UNACCOUNTABLE", [], "no per-subject record anywhere beside it"

        if status != "UNACCOUNTABLE":
            accountable += 1
        rows.append({"artefact": rel, "n_reported": n, "n_reference": len(ref),
                     "shortfall": len(ref) - n, "status": status, "how": how,
                     "in_scope": scoped,
                     "dropped_subjects": dropped[:40],
                     "n_dropped_recovered": len(dropped)})

    # Over every file with a cohort size (no scope filter), then over in-scope files only.
    frac = accountable / total if total else 0.0

    sc = [r for r in rows if r["in_scope"]]
    sc_ok = sum(1 for r in sc if r["status"] != "UNACCOUNTABLE")
    sc_frac = sc_ok / len(sc) if sc else 0.0

    by_status = {}
    for r in sc:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1

    out = {
        "scope": "result files stamping a data/cache_* cache with n <= the cached count",
        "_both_reported_because": (
            "the *_all fields apply the same rule to every file with a cohort size, without the "
            "scope filter"),
        "n_artefacts_all": total,
        "n_accountable_all": accountable,
        "fraction_accountable_all": frac,
        "out_of_scope": [{"artefact": r["artefact"], "n": r["n_reported"]}
                         for r in rows if not r["in_scope"]],
        "reference_cohort_n": len(ref),
        "cached_n": len(cached),
        "duplicate_keys_removed": sorted(DUP),
        "n_artefacts_with_a_cohort_size": len(sc),
        "n_accountable": sc_ok,
        "fraction_accountable": sc_frac,
        "by_status": by_status,
        "rows": rows,
        "provenance": provenance(__file__, cache=NO_CACHE),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))

    print(f"\ncohort accounting. Reference cohort {len(ref)} "
          f"({len(cached)} cached minus {len(DUP)} re-released recordings)\n")
    for s, k in sorted(by_status.items(), key=lambda x: -x[1]):
        print(f"  {s:18s} {k:3d}")
    print()
    for r in sc:
        if r["status"] == "UNACCOUNTABLE":
            print(f"  UNACCOUNTABLE  n={r['n_reported']:3d} (short {r['shortfall']:+3d})  "
                  f"{r['artefact']}")
    oos = [r for r in rows if not r["in_scope"]]
    print(f"\n  {len(oos)} file(s) out of scope (n is not a CCEP cohort):")
    for r in oos:
        print(f"    n={r['n_reported']:4d}  {r['artefact']}")
    print(f"\n  in scope : {sc_ok}/{len(sc)} accountable ({sc_frac:.0%})")
    print(f"  no scope filter, all {total} files: {accountable} accountable "
          f"({frac:.0%})")
    print(f"  wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
