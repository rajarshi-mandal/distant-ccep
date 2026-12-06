#!/usr/bin/env python
"""Provenance block written into every result file, under the key "_provenance".

The block records: the git commit (suffixed "-dirty" when the working tree has uncommitted changes);
the subject cache directory and whether the caller named it explicitly; a SHA-256 manifest of the
cache (relative path and size of every .npz file) and its file count; subjects loaded and scored;
the seed manifest; hostname; Python version; wall-clock seconds since import; and the generating
command (`generated_by`). A result derived from another result file can also carry key fields of
that file's provenance.

    from provenance_stamp import provenance
    out["_provenance"] = provenance(__file__, n_loaded=93, n_scored=89, seeds={"perm": 0})
"""
from __future__ import annotations

import hashlib
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_T0 = time.time()


def _git_sha():
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True,
                               text=True, timeout=10).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return None


def cache_manifest(cache: Path):
    """SHA-256 over the relative path and size of every .npz file in the cache, and the file count."""
    if not cache.exists():
        return None, 0
    h, n = hashlib.sha256(), 0
    for p in sorted(cache.rglob("*.npz")):
        h.update(str(p.relative_to(cache)).encode())
        h.update(str(p.stat().st_size).encode())
        n += 1
    return h.hexdigest(), n


def _resolves_to(a, b):
    """Are `a` and `b` the same file on disk? Tolerant of a path that does not exist."""
    try:
        return os.path.samefile(a, b)
    except OSError:
        try:
            return Path(a).resolve() == Path(b).resolve()
        except OSError:
            return False


def _rel(path):
    """Repository-relative when the path is inside ROOT, unchanged otherwise."""
    path = str(path)
    return str(Path(path).relative_to(ROOT)) if path.startswith(str(ROOT)) else path


PYTEST_LABEL = "<invoked under pytest>"
FOREIGN_ARGV_LABEL = "<invoked by {}>"
NO_ARGV_LABEL = "<invoked with no argv[0]>"


def under_pytest():
    """True when this process is a pytest run (pytest imported, or argv[0] is the pytest script).

    PYTEST_CURRENT_TEST is not used because child processes inherit it.
    """
    return "pytest" in sys.modules or Path(sys.argv[0] or "").name in ("pytest", "py.test")


def generated_by(script):
    """The generating command: the script path, plus the process arguments when they belong to it.

    Arguments are appended only when sys.argv[0] resolves to `script`; otherwise the host process is
    named instead ("<invoked under pytest>", "<invoked by ...>" or "<invoked with no argv[0]>").
    The script path is always the first token.
    """
    name = _rel(script)
    if under_pytest():
        return f"{name} {PYTEST_LABEL}"
    argv0 = sys.argv[0] if sys.argv else ""
    if not argv0:
        return f"{name} {NO_ARGV_LABEL}"
    if _resolves_to(argv0, script):
        return " ".join([name] + sys.argv[1:])
    return f"{name} {FOREIGN_ARGV_LABEL.format(_rel(argv0))}"


class _NoCache:
    """Sentinel for `cache=NO_CACHE`. A distinct object, not a string, so it cannot be confused
    with a directory name and cannot be produced by accident."""

    def __repr__(self):
        return "NO_CACHE"


NO_CACHE = _NoCache()
NO_CACHE_LABEL = "<none: reads no subject cache>"


def provenance(script, n_loaded=None, n_scored=None, seeds=None, cache=None, extra=None,
               source_provenance=None):
    """Provenance block for `script`; `cache_explicit` records whether the caller named the cache.

    Without `cache`, the cache directory falls back to CCEP_PROCESSED, else ROOT/data/processed.
    `cache=NO_CACHE` records that the script reads no subject cache. For a result derived from
    another result file, `source_provenance` is that file's provenance; its cache_dir,
    cache_manifest_sha256, git_sha and generated_by are copied under "_source_provenance".
    `extra` entries are merged into the block.
    """
    explicit = cache is not None
    # `cache=NO_CACHE` (the script reads no subject cache) takes precedence over the CCEP_PROCESSED
    # fallback.
    no_cache = cache is NO_CACHE
    if no_cache:
        cache_dir, digest, n_files = NO_CACHE_LABEL, None, 0
    else:
        cache = Path(cache) if cache else Path(
            os.environ.get("CCEP_PROCESSED", ROOT / "data" / "processed"))
        cache_dir = str(cache)
        digest, n_files = cache_manifest(cache)
    d = {
        "git_sha": _git_sha(),
        "cache_dir": cache_dir,
        "cache_explicit": explicit or no_cache,
        "reads_no_subject_cache": no_cache,
        "cache_files": n_files,
        "cache_manifest_sha256": digest,
        "n_subjects_loaded": n_loaded,
        "n_subjects_scored": n_scored,
        "seed_manifest": seeds or {},
        "hostname": socket.gethostname(),
        "python": sys.version.split()[0],
        "wall_clock_s": round(time.time() - _T0, 1),
        "generated_by": generated_by(script),
    }
    if source_provenance:
        d["_source_provenance"] = {
            k: source_provenance.get(k)
            for k in ("cache_dir", "cache_manifest_sha256", "git_sha", "generated_by")
        }
    if extra:
        d.update(extra)
    return d
