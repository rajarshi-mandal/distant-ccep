#!/usr/bin/env python
"""Cache declarations: each analysis script states which subject caches its results are valid for.

    from cache_contract import declare
    CACHE = declare("cache_long_epoch")

declare(*allowed) resolves CCEP_PROCESSED (default data/processed; reproduce.sh always sets it) and raises
CacheContractViolation, a SystemExit, unless the cache's basename matches one of `allowed`
(basenames or fnmatch patterns, e.g. "cache_ref_*" for a script that runs on each re-referenced
cache). It returns the resolved path for provenance(cache=...). declare_path(cache, *allowed)
applies the same check to a cache path the script takes as an argument. declare_no_cache() marks a
script that reads no subject cache and checks nothing. There is no environment override.
"""
from __future__ import annotations

import fnmatch
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))


class CacheContractViolation(SystemExit):
    """SystemExit so an unguarded runner still stops, with a message that names both caches."""


def resolve() -> Path:
    """The cache this process reads: CCEP_PROCESSED, default ROOT/data/processed (as in loso)."""
    return Path(os.environ.get("CCEP_PROCESSED", ROOT / "data" / "processed"))


def declare(*allowed: str, script: str | None = None) -> Path:
    """Return the resolved cache if its basename matches `allowed`, else raise CacheContractViolation.

    `allowed` entries are basenames or fnmatch patterns over basenames. The returned path is meant
    for `provenance(cache=...)`, so the stamped cache is always a declared one.
    """
    if not allowed:
        raise ValueError("declare() with no caches is not a declaration")
    cache = resolve()
    name = cache.name
    if any(fnmatch.fnmatch(name, pat) for pat in allowed):
        return cache
    who = script or "this script"
    raise CacheContractViolation(
        f"\nCACHE CONTRACT VIOLATION\n"
        f"  {who} declares it is valid against: {', '.join(allowed)}\n"
        f"  CCEP_PROCESSED resolves to:         {name}   ({cache})\n"
        f"\n"
        f"  Refusing to run. Three wrong-cache runs have happened; one overwrote a good n = 89\n"
        f"  artefact with an n = 0 one. Among the nested caches a mismatch fails by a missing\n"
        f"  field; across the cache_ref_* family it returns numbers that look fine and are\n"
        f"  wrong. See reports/results/CACHE_RELATIONS.json for which case this is.\n"
        f"  If {name} really is valid here, say so in the source and commit that.\n")


def declare_path(cache, *allowed: str, script: str | None = None) -> Path:
    """As declare(), for a script whose cache path comes from an argument rather than CCEP_PROCESSED."""
    if not allowed:
        raise ValueError("declare_path() with no caches is not a declaration")
    cache = Path(cache)
    if any(fnmatch.fnmatch(cache.name, pat) for pat in allowed):
        return cache
    who = script or "this script"
    raise CacheContractViolation(
        f"\nCACHE CONTRACT VIOLATION\n"
        f"  {who} declares it is valid against: {', '.join(allowed)}\n"
        f"  its cache argument resolves to:     {cache.name}   ({cache})\n"
        f"\n"
        f"  Refusing to run. If {cache.name} really is valid here, say so in the source.\n")


def declare_no_cache(script: str | None = None) -> None:
    """Declare that this script reads no subject cache (for scripts that read only result files,
    sources or raw BIDS data). It checks nothing; audit_findings() finds the call in the source."""
    return None


# ---------------------------------------------------------------------------- audit
