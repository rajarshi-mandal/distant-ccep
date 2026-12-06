#!/usr/bin/env python
"""Per-trial N1-window and stimulus-artifact-window epochs, one subject per call.

Repeats the front end of build_subject (src/data/ccep_pipeline.py) on the raw BIDS recording: the
same sidecars, channel selection (status == good, no ECG/EKG, coordinates required), epoching,
baseline subtraction, artifact blanking, out-of-range trial removal and >= 4 trials per site, with
the default pipeline settings (CCEP_* window, reference and robust overrides are refused). Stores,
per retained trial:

    trial_n1win  [T, n_c, n_w]  baseline-corrected, blanked epoch samples inside the N1 window
                                (0.010 <= t <= 0.100 s), float64
    trial_art    [T, n_c, n_a]  baseline-corrected samples inside the blanking window
                                (-0.002 .. 0.010 s), taken before blanking
    trial_onset_s, trial_site_offsets (CSR over sites, same site order as the cache)

plus contact and stimulation coordinates, time axes and meta.json (sites, windows, events columns,
per-site event values). artifact_controls.py checks that these reproduce the cache's responses,
split-half responses and reliability exactly.

  --avgbsd   only avg_baseline_sd.npy: per site and contact, the SD over the baseline window
             (-0.50 .. -0.05 s) of the trial-averaged, baseline-corrected signal
  --prestim  needs CCEP_EPOCH=-1.0,1.0; stores trial_pre_n1win (the pre-stimulus mirror window,
             corrected on its own mirrored baseline) instead of trial_art

Raw data: ../Open Neuro <dataset>. Output: data/trial_extract/<dataset>/<subject>/, or
data/trial_extract_bsd and data/trial_extract_pre (overridable with CCEP_EXTRACT_OUT,
CCEP_EXTRACT_BSD_OUT, CCEP_EXTRACT_PRE_OUT).

    python3 analysis/extract_trials.py <dataset> <subject>
    python3 analysis/extract_trials.py <dataset> <subject> --avgbsd
    CCEP_EPOCH=-1.0,1.0 python3 analysis/extract_trials.py <dataset> <subject> --prestim
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import data.ccep_pipeline as CP  # noqa: E402

OUTBASE = Path(os.environ.get("CCEP_EXTRACT_OUT", ROOT / "data" / "trial_extract"))


def main():
    ds, sub = sys.argv[1], sys.argv[2]
    prestim = "--prestim" in sys.argv
    # Default pipeline settings only: any override is refused, except CCEP_EPOCH=-1.0,1.0, which
    # --prestim requires.
    for k in ("CCEP_N1_WIN", "CCEP_BASE_WIN", "CCEP_BLANK_WIN", "CCEP_EPOCH", "CCEP_REF",
              "CCEP_ROBUST", "CCEP_PRE_ONSET"):
        if k == "CCEP_EPOCH" and prestim:
            if os.environ.get(k) != "-1.0,1.0":
                raise SystemExit("--prestim requires CCEP_EPOCH=-1.0,1.0 (the cache_long_epoch_trials epoch)")
            continue
        if os.environ.get(k):
            raise SystemExit(f"{k} is set; extract_trials uses the default pipeline settings only")
    avgbsd = "--avgbsd" in sys.argv
    global OUTBASE
    if avgbsd:
        OUTBASE = Path(os.environ.get("CCEP_EXTRACT_BSD_OUT", ROOT / "data" / "trial_extract_bsd"))
    if prestim:
        OUTBASE = Path(os.environ.get("CCEP_EXTRACT_PRE_OUT", ROOT / "data" / "trial_extract_pre"))
    t0 = time.time()
    dataset_root = ROOT.parent / f"Open Neuro {ds}"
    ieeg = CP._find_ieeg_dir(str(dataset_root), sub)
    ev_path = CP._sidecar(ieeg, "_events.tsv")
    ev = pd.read_csv(ev_path, sep="\t")
    ch = pd.read_csv(CP._sidecar(ieeg, "_channels.tsv"), sep="\t")
    el = pd.read_csv(CP._sidecar(ieeg, "_electrodes.tsv"), sep="\t")
    names, data, fs = CP._load_signal(ieeg)
    name2row = {n: i for i, n in enumerate(names)}

    # ---- contact selection, as in build_subject
    good = set(ch[ch["status"] == "good"]["name"]) if "status" in ch else set(ch["name"])
    badtype = {"ECG", "EKG"}
    if "type" in ch:
        good &= set(ch[~ch["type"].isin(badtype)]["name"])
    el = el[el["name"].isin(good) & el["name"].isin(names)].copy()
    el = el.dropna(subset=["x", "y", "z"])
    contacts = list(el["name"])
    contact_xyz = el[["x", "y", "z"]].to_numpy(dtype=float)
    cidx = {n: i for i, n in enumerate(contacts)}
    n_c = len(contacts)

    fs = float(fs)
    EPOCH, BASE_WIN, BLANK_WIN, N1_WIN = CP.EPOCH, CP.BASE_WIN, CP.BLANK_WIN, CP.N1_WIN
    n_pre, n_post = int(-EPOCH[0] * fs), int(EPOCH[1] * fs)
    t = np.arange(-n_pre, n_post) / fs
    base_m = (t >= BASE_WIN[0]) & (t <= BASE_WIN[1])
    blank_m = (t >= BLANK_WIN[0]) & (t <= BLANK_WIN[1])
    n1_m = (t >= N1_WIN[0]) & (t <= N1_WIN[1])

    ev = ev[ev["status"] == "good"].copy() if "status" in ev else ev
    ev = ev[ev["electrical_stimulation_site"].notna()]
    contact_rows = np.array([name2row[c] for c in contacts])

    sites, stim_idx, stim_xyz, n_presented = [], [], [], []
    tw, ta, ton, offs, tpre, bsd_avg = [], [], [], [0], [], []
    extra_cols = [c for c in ev.columns if c not in ("onset", "duration", "sample_start",
                                                     "sample_end", "offset")]
    site_event_info = {}
    for site, grp in ev.groupby("electrical_stimulation_site"):
        pair = str(site).split("-")
        onsets_s = grp["onset"].to_numpy(dtype=float)
        onsets = (onsets_s * fs).astype(int)
        win = n_pre + n_post
        ep = np.full((len(onsets), n_c, win), np.nan)
        for i, o in enumerate(onsets):
            s0, s1 = o - n_pre, o + n_post
            if s0 < 0 or s1 > data.shape[1]:
                continue
            ep[i] = data[contact_rows, s0:s1]
        if prestim:   # pre-stimulus mirror window as in build_subject, cut before baseline subtraction
            pre_hi = CP.PRE_N1_WIN[1] + 0.05
            pre_slice = t <= pre_hi
            _nominal_pb = int(round((CP.PRE_BASE_WIN[1] - CP.PRE_BASE_WIN[0]) * fs))
            _pb_samples = int(((t >= CP.PRE_BASE_WIN[0] - 0.5 / fs) & (t <= CP.PRE_BASE_WIN[1])).sum())
            if not (bool(pre_slice.any()) and _pb_samples >= 0.95 * _nominal_pb):
                raise SystemExit("pre-stimulus mirror not available under this epoch")
            ep_pre = ep[:, :, pre_slice].copy()
            tp = t[pre_slice]
            pb = (tp >= CP.PRE_BASE_WIN[0]) & (tp <= CP.PRE_BASE_WIN[1])
            pn = (tp >= CP.PRE_N1_WIN[0]) & (tp <= CP.PRE_N1_WIN[1])
        ep = ep - np.nanmean(ep[:, :, base_m], axis=2, keepdims=True)
        art = ep[:, :, blank_m].copy()                 # the artifact, before it is blanked
        ep[:, :, blank_m] = np.nan
        valid = ~np.all(np.isnan(ep[:, 0, :]), axis=1)
        ep = ep[valid]
        art = art[valid]
        if ep.shape[0] < 4:
            continue
        if avgbsd:
            # SD over the baseline window (-0.50..-0.05 s) of the trial-averaged, baseline-corrected
            # signal: the noise level of the average the N1 peak is read from
            bsd_avg.append(np.nanstd(np.nanmean(ep[:, :, base_m], axis=0), axis=1))
        if prestim:
            ep_pre = ep_pre[valid]
            epp = ep_pre - np.nanmean(ep_pre[:, :, pb], axis=2, keepdims=True)
            tpre.append(epp[:, :, pn])
        pair_xyz = [contact_xyz[cidx[p]] for p in pair if p in cidx]
        sx = np.mean(pair_xyz, axis=0) if pair_xyz else np.array([np.nan] * 3)
        si = [cidx.get(p, -1) for p in pair]
        si = (si + [-1, -1])[:2]
        sites.append(str(site))
        stim_idx.append(si)
        stim_xyz.append(sx)
        n_presented.append(int(len(onsets_s)))
        tw.append(ep[:, :, n1_m])
        ta.append(art)
        ton.append(onsets_s[valid])
        offs.append(offs[-1] + ep.shape[0])
        # every events column that could encode polarity, per site, verbatim (small)
        site_event_info[str(site)] = {c: sorted(set(map(str, grp[c].tolist())))[:6]
                                      for c in extra_cols if c != "electrical_stimulation_site"}

    out = OUTBASE / ds / sub
    out.mkdir(parents=True, exist_ok=True)
    if avgbsd:
        np.save(out / "avg_baseline_sd.npy", np.array(bsd_avg, float))
        (out / "meta.json").write_text(json.dumps({"dataset": ds, "subject": sub, "sites": sites,
                                                   "fs": fs, "baseline_window": BASE_WIN,
                                                   "avgbsd_store": True}))
        print(f"{ds}/{sub}: avg-baseline SD for {len(sites)} sites -> {out}")
        return
    np.save(out / "trial_n1win.npy", np.concatenate(tw, axis=0).astype(np.float64))
    if prestim:
        np.save(out / "trial_pre_n1win.npy", np.concatenate(tpre, axis=0).astype(np.float64))
    else:
        np.save(out / "trial_art.npy", np.concatenate(ta, axis=0).astype(np.float64))
    np.save(out / "trial_onset_s.npy", np.concatenate(ton).astype(np.float64))
    np.save(out / "trial_site_offsets.npy", np.asarray(offs, np.int64))
    np.save(out / "contact_xyz.npy", contact_xyz)
    np.save(out / "stim_xyz.npy", np.array(stim_xyz, float))
    np.save(out / "stim_idx.npy", np.array(stim_idx, dtype=int))
    np.save(out / "t_n1win.npy", t[n1_m])
    np.save(out / "t_art.npy", t[blank_m])
    meta = {"dataset": ds, "subject": sub, "fs": fs, "events_file": os.path.basename(ev_path),
            "n_events_files": len(list(Path(ieeg).glob("*_events.tsv"))),
            "contacts": contacts, "sites": sites, "n_presented": n_presented,
            "events_columns": list(ev.columns), "site_event_info": site_event_info,
            "windows": {"epoch": EPOCH, "base": BASE_WIN, "blank": BLANK_WIN, "n1": N1_WIN,
                        "pre_base": CP.PRE_BASE_WIN, "pre_n1": CP.PRE_N1_WIN},
            "prestim_store": prestim,
            "pipeline_module": str(Path(CP.__file__).relative_to(ROOT)),
            "wall_s": round(time.time() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(meta))
    print(f"{ds}/{sub}: {len(sites)} sites, {offs[-1]} trials, {n_c} contacts, "
          f"{time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
