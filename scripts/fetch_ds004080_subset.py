#!/usr/bin/env python
"""Fetch the largest stimulation run of each ds004080 (ccepAge) subject from OpenNeuro.

ds004080 holds about ten SPES runs per subject, each a multi-GB BrainVision file (about 20 GB per
subject in full), and each run stimulates a subset of sites. For each subject, the run with the
largest events.tsv (most stimulation events) is downloaded with its sidecars, together with the
subject-level electrodes and coordsystem files, into ../Open Neuro ds004080 in the per-subject
layout that build_subject() reads as a single run.

Files already present at the expected size are skipped; each download is tried up to four times,
and a failed file marks the subject [INCOMPLETE] without stopping the run. Needs the AWS CLI (no
account). Argument: number of subjects, in listing order (default 20).

    python3 scripts/fetch_ds004080_subset.py 74
"""
import os
import subprocess
import sys

S3 = "s3://openneuro.org/ds004080"
DEST = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "Open Neuro ds004080"))


def s3_ls(path):
    out = subprocess.run(["aws", "s3", "ls", "--no-sign-request", path],
                         capture_output=True, text=True).stdout
    return out.splitlines()


def s3_ls_recursive(path):
    out = subprocess.run(["aws", "s3", "ls", "--no-sign-request", "--recursive", path],
                         capture_output=True, text=True).stdout
    return [ln.split() for ln in out.splitlines() if ln.strip()]


def cp(src, dst, expected_size, tries=4):
    """Download src->dst unless already present at expected_size; retry; return True on success."""
    if os.path.exists(dst) and os.path.getsize(dst) == int(expected_size):
        return True
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for _ in range(tries):
        r = subprocess.run(["aws", "s3", "cp", "--no-sign-request",
                            "--cli-read-timeout", "0", src, dst],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if r.returncode == 0 and os.path.exists(dst) and os.path.getsize(dst) == int(expected_size):
            return True
    return False


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    subs = [ln.split()[-1].rstrip("/") for ln in s3_ls(f"{S3}/") if "PRE sub-" in ln][:n]
    print(f"fetching largest run for {len(subs)} subjects")
    for sub in subs:
        files = s3_ls_recursive(f"{S3}/{sub}/")          # rows: [date, time, size, key]
        size_of = {f[3]: int(f[2]) for f in files}
        # subject-level electrodes/coordsystem (shared)
        for key, sz in size_of.items():
            base = key.split("/")[-1]
            if base.endswith(("_electrodes.tsv", "_electrodes.json", "_coordsystem.json")):
                cp(f"s3://openneuro.org/{key}", os.path.join(DEST, key.split("ds004080/")[1]), sz)
        # pick run with the largest events.tsv (most stims)
        ev = [(sz, key) for key, sz in size_of.items() if key.endswith("_events.tsv")]
        if not ev:
            print(f"  {sub}: no events"); continue
        _, ev_key = max(ev)
        stem = ev_key[: ev_key.index("_events.tsv")].split("/")[-1]   # sub-..._run-XXXXXX
        ok, total = True, 0
        for key, sz in size_of.items():
            if stem in key.split("/")[-1]:
                got = cp(f"s3://openneuro.org/{key}", os.path.join(DEST, key.split("ds004080/")[1]), sz)
                ok &= got
                total += sz
        print(f"  {sub}: run {stem.split('_')[-1]} ({total/1e9:.1f} GB){'' if ok else '  [INCOMPLETE]'}")


if __name__ == "__main__":
    main()
