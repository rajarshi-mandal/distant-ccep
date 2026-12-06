"""Per-subject CCEP caches from BIDS-iEEG single-pulse stimulation recordings.

build_subject() reads one subject's events, channels and electrodes sidecars and the MEF3 (pymef)
or BrainVision (MNE) signal, and returns a CCEPSubject, saved as one .npz per subject by
scripts/build_ccep.py into the cache directory given by CCEP_PROCESSED. Core fields:

    responses         [n_sites, n_contacts]  |N1| of the trial average (uV); NaN at the stimulated
                                             pair and where the N1 window has no finite samples
    responses_signed  [n_sites, n_contacts]  N1 with its polarity
    n2                [n_sites, n_contacts]  |N2| of the trial average (uV)
    reliability       [n_sites]              split-half (Spearman-Brown) reliability of the N1 map
    stim_xyz          [n_sites, 3]           mean coordinate of the stimulated pair
    stim_idx          [n_sites, 2]           contact indices of the stimulated pair, -1 if absent
    contact_xyz       [n_contacts, 3]        contact coordinates from electrodes.tsv (mm)
    contacts          [n_contacts]           good recording channels with coordinates
    n_trials          [n_sites]              trials averaged per site
The other fields (trial splits, latencies, canonical-response amplitudes, pre-stimulus mirror,
acquisition metadata, optional per-trial block) are listed on CCEPSubject.

Per stimulation site: epoch (EPOCH) around each onset, re-reference (CCEP_REF), record the baseline
SD, subtract the baseline mean (BASE_WIN), blank the stimulus artifact (BLANK_WIN), require >= 4
valid trials, and average trials (mean; median with MAD-based trial rejection when robust). N1 and
N2 are the trial-average values at the sample of largest |amplitude| within N1_WIN and N2_WIN.
Windows and options are read from environment variables; each preprocessing variant is built into
its own cache directory.
"""
from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd


# CCEP windows (seconds relative to stimulus onset). Each can be overridden by an environment
# variable "lo,hi" (e.g. CCEP_N1_WIN=0.015,0.100); a build with other windows should write to its
# own cache directory (CCEP_PROCESSED).
def _win(name, default):
    v = os.environ.get(name)
    if not v:
        return default
    lo, hi = (float(x) for x in v.split(","))
    return (lo, hi)


N1_WIN = _win("CCEP_N1_WIN", (0.010, 0.100))   # early direct response
N2_WIN = _win("CCEP_N2_WIN", (0.100, 0.300))   # later/indirect
CRP_WIN = _win("CCEP_CRP_WIN", (0.010, 0.300))  # canonical-response (matched-filter) window
BASE_WIN = _win("CCEP_BASE_WIN", (-0.5, -0.05))  # pre-stim baseline
BLANK_WIN = _win("CCEP_BLANK_WIN", (-0.002, 0.010))  # stimulus-artifact blank
EPOCH = _win("CCEP_EPOCH", (-0.5, 1.0))

# --- pre-stimulus mirror ----------------------------------------------------------------------
# A pseudo-onset at t = PRE_ONSET, with baseline and measurement windows at the same offsets and
# lengths as the post-stimulus ones:
#   post-stim:  baseline (-0.50, -0.05) = 450 ms ending 50 ms before onset;  N1 (0.010, 0.100)
#   mirror:     baseline (-1.00, -0.55) = 450 ms ending 50 ms before -0.5;  "N1" (-0.490, -0.400)
# Requires CCEP_EPOCH=-1.0,1.0. With the default epoch the mirror baseline is not sampled and the
# mirror arrays are all NaN.
# --- re-referencing (CCEP_REF) ----------------------------------------------------------------
# A stimulation-affected reference adds a site-specific signal to every contact (Huang 2025,
# J Neurosci Methods 419:110461); car_excl and bipolar remove a shared reference.
#   asis      as acquired.
#   car_excl  subtract the common average of contacts at >= CAR_EXCL_MM from the stimulating pair
#             (pair excluded), computed per stimulation site; applied when >= 8 contacts qualify.
#   bipolar   difference of each contact with the next-numbered contact sharing its name prefix;
#             the last contact of each group has no partner and is NaN.
CCEP_REF = os.environ.get("CCEP_REF", "asis")
CAR_EXCL_MM = float(os.environ.get("CCEP_CAR_EXCL_MM", 20.0))
PRE_ONSET = float(os.environ.get("CCEP_PRE_ONSET", -0.5))
PRE_BASE_WIN = (PRE_ONSET + BASE_WIN[0], PRE_ONSET + BASE_WIN[1])
PRE_N1_WIN = (PRE_ONSET + N1_WIN[0], PRE_ONSET + N1_WIN[1])
# trial aggregation: robust=True uses the median plus MAD-based artifact-trial rejection
ROBUST_DEFAULT = os.environ.get("CCEP_ROBUST", "") == "1"
# Per-trial block (trial_* fields), written only with CCEP_EMIT_TRIALS=1 (the
# cache_long_epoch_trials build, used by the trial-exchange null).
EMIT_TRIALS = os.environ.get("CCEP_EMIT_TRIALS", "") == "1"


@dataclass
class CCEPSubject:
    subject: str
    contacts: list
    contact_xyz: np.ndarray      # [n_contacts, 3]
    sites: list                  # stim-site labels e.g. "LTG1-LTG2"
    responses: np.ndarray        # [n_sites, n_contacts] abs N1 (uV), NaN excluded
    responses_signed: np.ndarray
    n2: np.ndarray
    stim_xyz: np.ndarray         # [n_sites, 3]
    stim_idx: np.ndarray         # [n_sites, 2] int
    reliability: np.ndarray      # [n_sites]
    n_trials: np.ndarray         # [n_sites]
    fs: float
    responses_pre_h1: np.ndarray = None   # pre-stimulus mirror |N1|, first / second half of trials
    responses_pre_h2: np.ndarray = None
    latency_pre_h1: np.ndarray = None
    latency_pre_h2: np.ndarray = None
    reliability_pre: np.ndarray = None    # split-half Spearman-Brown reliability of the mirror map
    responses_i1: np.ndarray = None       # interleaved halves ep[0::2] / ep[1::2]
    responses_i2: np.ndarray = None
    responses_sel1: np.ndarray = None     # trial quarter-blocks 1 and 2 (for selecting sites)
    responses_sel2: np.ndarray = None
    responses_rep1: np.ndarray = None     # trial quarter-blocks 3 and 4 (for reporting)
    responses_rep2: np.ndarray = None
    split_scheme: str = None              # text description of every trial split in the cache
    responses_h1: np.ndarray = None   # [n_sites, n_contacts] abs N1 from the temporal first half
    responses_h2: np.ndarray = None   # [n_sites, n_contacts] abs N1 from second half of trials
    responses_crp: np.ndarray = None  # [n_sites, n_contacts] canonical-shape (CRP) amplitude
    crp_h1: np.ndarray = None         # CRP amplitude, first half of trials
    crp_h2: np.ndarray = None         # CRP amplitude, second half of trials
    reliability_crp: np.ndarray = None  # [n_sites] split-half reliability of the CRP target
    latency: np.ndarray = None        # [n_sites, n_contacts] N1 peak latency (ms), NaN excluded
    latency_h1: np.ndarray = None     # N1 latency (ms), first half of trials
    latency_h2: np.ndarray = None     # N1 latency (ms), second half of trials
    # --- acquisition and preprocessing metadata ---
    baseline_sd: np.ndarray = None    # [n_sites, n_contacts] SD over the pre-stimulus baseline
                                      # window, averaged over trials, taken before the baseline
                                      # mean is subtracted (for a k x SD response criterion)
    site_onset_s: np.ndarray = None   # [n_sites] median stimulation onset in seconds; gives the
                                      # acquisition order (sites are stored sorted by label)
    site_run: np.ndarray = None       # [n_sites] run id the site was acquired in (object/str)
    stim_current_ma: np.ndarray = None   # [n_sites] median electrical_stimulation_current
    # --- per-trial block (CSR), present only with CCEP_EMIT_TRIALS=1 ---
    trial_n1: np.ndarray = None          # [total_trials, n_contacts] float64, N1 with polarity at
                                         # the site's trial-average peak sample (the same sample
                                         # for every trial, so trials are exchangeable across sites)
    trial_pre_n1: np.ndarray = None      # [total_trials, n_contacts] float64, pre-stim mirror
    trial_baseline_sd: np.ndarray = None # [total_trials] float64, baseline SD pooled over contacts
    trial_site_offsets: np.ndarray = None  # [n_sites + 1] int64 CSR offsets into the blocks above
    trial_onset_s: np.ndarray = None     # [total_trials] float64 acquisition onset per trial
    trial_run: np.ndarray = None         # [total_trials] int32 index into trial_run_names
    trial_run_names: np.ndarray = None   # [n_runs] str
    trial_peak_idx: np.ndarray = None    # [n_sites, n_contacts] int32 N1 sample index of trial_n1
    stim_pulsewidth_s: np.ndarray = None # [n_sites] median electrical_stimulation_pulsewidth
    retained_frac: np.ndarray = None  # [n_sites] fraction of presented events kept after epoching,
                                      # artifact rejection and the >= 4-trial minimum
    coord_space: str = None           # iEEGCoordinateSystem from coordsystem.json, plus the run
                                      # used when the subject has several runs

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(
            path,
            subject=self.subject,
            contacts=np.array(self.contacts, dtype=object),
            contact_xyz=self.contact_xyz,
            sites=np.array(self.sites, dtype=object),
            responses=self.responses,
            responses_signed=self.responses_signed,
            n2=self.n2,
            stim_xyz=self.stim_xyz,
            stim_idx=self.stim_idx,
            reliability=self.reliability,
            n_trials=self.n_trials,
            **{k: v for k, v in (
                ("baseline_sd", self.baseline_sd), ("site_onset_s", self.site_onset_s),
                ("site_run", self.site_run), ("stim_current_ma", self.stim_current_ma),
                ("stim_pulsewidth_s", self.stim_pulsewidth_s),
                ("retained_frac", self.retained_frac),
                ("coord_space", self.coord_space),
                ("split_scheme", self.split_scheme),
                ("responses_pre_h1", self.responses_pre_h1),
                ("responses_pre_h2", self.responses_pre_h2),
                ("latency_pre_h1", self.latency_pre_h1),
                ("latency_pre_h2", self.latency_pre_h2),
                ("reliability_pre", self.reliability_pre),
                ("responses_i1", self.responses_i1),
                ("responses_i2", self.responses_i2),
                ("responses_sel1", self.responses_sel1),
                ("responses_sel2", self.responses_sel2),
                ("responses_rep1", self.responses_rep1),
                ("responses_rep2", self.responses_rep2),
                ("trial_n1", self.trial_n1),
                ("trial_pre_n1", self.trial_pre_n1),
                ("trial_baseline_sd", self.trial_baseline_sd),
                ("trial_site_offsets", self.trial_site_offsets),
                ("trial_onset_s", self.trial_onset_s),
                ("trial_run", self.trial_run),
                ("trial_run_names", self.trial_run_names),
                ("trial_peak_idx", self.trial_peak_idx),
                ) if v is not None},
            fs=self.fs,
            responses_h1=self.responses_h1 if self.responses_h1 is not None else np.zeros(0),
            responses_h2=self.responses_h2 if self.responses_h2 is not None else np.zeros(0),
            responses_crp=self.responses_crp if self.responses_crp is not None else np.zeros(0),
            crp_h1=self.crp_h1 if self.crp_h1 is not None else np.zeros(0),
            crp_h2=self.crp_h2 if self.crp_h2 is not None else np.zeros(0),
            reliability_crp=self.reliability_crp if self.reliability_crp is not None else np.zeros(0),
            latency=self.latency if self.latency is not None else np.zeros(0),
            latency_h1=self.latency_h1 if self.latency_h1 is not None else np.zeros(0),
            latency_h2=self.latency_h2 if self.latency_h2 is not None else np.zeros(0),
        )

    @staticmethod
    def load(path: str) -> "CCEPSubject":
        z = np.load(path, allow_pickle=True)
        h1 = z["responses_h1"] if "responses_h1" in z.files else None
        h2 = z["responses_h2"] if "responses_h2" in z.files else None
        def _opt(key):
            v = z[key] if key in z.files else None
            return v if (v is not None and v.size) else None
        return CCEPSubject(
            subject=str(z["subject"]),
            contacts=list(z["contacts"]),
            contact_xyz=z["contact_xyz"],
            sites=list(z["sites"]),
            responses=z["responses"],
            responses_signed=z["responses_signed"],
            n2=z["n2"],
            stim_xyz=z["stim_xyz"],
            stim_idx=z["stim_idx"],
            reliability=z["reliability"],
            n_trials=z["n_trials"],
            **{k: (str(z[k]) if k == "coord_space" else z[k])
               for k in ("baseline_sd", "site_onset_s", "site_run", "stim_current_ma",
                         "stim_pulsewidth_s", "retained_frac", "coord_space") if k in z.files},
            fs=float(z["fs"]),
            responses_h1=h1 if (h1 is not None and h1.size) else None,
            responses_h2=h2 if (h2 is not None and h2.size) else None,
            responses_crp=_opt("responses_crp"),
            crp_h1=_opt("crp_h1"),
            crp_h2=_opt("crp_h2"),
            reliability_crp=_opt("reliability_crp"),
            latency=_opt("latency"),
            responses_pre_h1=_opt("responses_pre_h1"),
            responses_pre_h2=_opt("responses_pre_h2"),
            latency_pre_h1=_opt("latency_pre_h1"),
            latency_pre_h2=_opt("latency_pre_h2"),
            reliability_pre=_opt("reliability_pre"),
            responses_i1=_opt("responses_i1"),
            responses_i2=_opt("responses_i2"),
            responses_sel1=_opt("responses_sel1"),
            responses_sel2=_opt("responses_sel2"),
            responses_rep1=_opt("responses_rep1"),
            responses_rep2=_opt("responses_rep2"),
            split_scheme=(str(z["split_scheme"]) if "split_scheme" in z.files else None),
            latency_h1=_opt("latency_h1"),
            latency_h2=_opt("latency_h2"),
            trial_n1=_opt("trial_n1"),
            trial_pre_n1=_opt("trial_pre_n1"),
            trial_baseline_sd=_opt("trial_baseline_sd"),
            trial_site_offsets=_opt("trial_site_offsets"),
            trial_onset_s=_opt("trial_onset_s"),
            trial_run=_opt("trial_run"),
            trial_run_names=_opt("trial_run_names"),
            trial_peak_idx=_opt("trial_peak_idx"),
        )


# ----------------------------------------------------------------------------- IO


def _find_ieeg_dir(dataset_root: str, sub: str) -> str:
    hits = glob.glob(os.path.join(dataset_root, sub, "ses-*", "ieeg"))
    if not hits:
        raise FileNotFoundError(f"no ieeg dir for {sub} under {dataset_root}")
    return sorted(hits)[0]


def _sidecar(ieeg_dir: str, suffix: str) -> str:
    hits = sorted(glob.glob(os.path.join(ieeg_dir, f"*{suffix}")))
    if not hits:
        raise FileNotFoundError(f"missing {suffix} in {ieeg_dir}")
    return hits[0]


def _load_signal(ieeg_dir: str):
    """Return (chan_names, data[n_chan, n_samp], fs). Supports MEF3 (.mefd) and BrainVision."""
    mefd = sorted(glob.glob(os.path.join(ieeg_dir, "*_ieeg.mefd")))
    if mefd:
        from pymef.mef_session import MefSession
        ms = MefSession(mefd[0], None)
        bi = ms.read_ts_channel_basic_info()
        names = [c["name"] for c in bi]

        def _scalar(v):
            return float(v[0]) if isinstance(v, (list, np.ndarray)) else float(v)

        fs = _scalar(bi[0]["fsamp"])
        nsamp = int(_scalar(bi[0]["nsamp"]))
        data = np.asarray(ms.read_ts_channels_sample(names, [[0, nsamp]]), dtype=float)
        ms.close()
        return names, data, fs
    vhdr = sorted(glob.glob(os.path.join(ieeg_dir, "*_ieeg.vhdr")))
    if vhdr:
        import mne
        raw = mne.io.read_raw_brainvision(vhdr[0], preload=True, verbose="ERROR")
        return raw.ch_names, raw.get_data() * 1e6, float(raw.info["sfreq"])  # V->uV
    raise FileNotFoundError(f"no MEF3 or BrainVision signal in {ieeg_dir}")


# ----------------------------------------------------------------------- build one


def _coord_space(ieeg_dir: str) -> str:
    """iEEGCoordinateSystem from coordsystem.json, or "" when absent.

    Distances in mm are comparable across datasets only when their coordinate systems agree.
    """
    import glob as _glob
    for pat in ("*coordsystem.json", "*_coordsystem.json"):
        for f in sorted(_glob.glob(os.path.join(ieeg_dir, pat))):
            try:
                with open(f) as fh:
                    d = json.load(fh)
                for k in ("iEEGCoordinateSystem", "IntendedFor", "iEEGCoordinateUnits"):
                    if k in d and k == "iEEGCoordinateSystem":
                        return str(d[k])
            except Exception:
                continue
    return ""


def build_subject(dataset_root: str, sub: str, verbose: bool = True,
                  robust: bool = None, n_trials_cap: int = None) -> CCEPSubject:
    """Build the CCEPSubject for one subject.

    robust=True (default CCEP_ROBUST): reject gross-artifact trials (post-stimulus RMS above
    median + 4 * 1.4826 * MAD, when >= 4 trials remain) and average trials with the median instead
    of the mean. n_trials_cap: if set, use only the first N trials per stimulation site."""
    ieeg = _find_ieeg_dir(dataset_root, sub)
    if robust is None:
        robust = ROBUST_DEFAULT
    _ev_path = _sidecar(ieeg, "_events.tsv")
    # only the first events file (run) is used; its id and the number of runs are recorded
    _run_id = os.path.basename(_ev_path).replace("_events.tsv", "")
    _n_runs = len(glob.glob(os.path.join(ieeg, "*_events.tsv")))
    ev = pd.read_csv(_ev_path, sep="\t")
    ch = pd.read_csv(_sidecar(ieeg, "_channels.tsv"), sep="\t")
    el = pd.read_csv(_sidecar(ieeg, "_electrodes.tsv"), sep="\t")

    names, data, fs = _load_signal(ieeg)
    name2row = {n: i for i, n in enumerate(names)}

    # good recording contacts with coords (intersection of channels<->electrodes<->signal)
    good = set(ch[ch["status"] == "good"]["name"]) if "status" in ch else set(ch["name"])
    # restrict to non-ECG/EKG signal-bearing electrodes
    badtype = {"ECG", "EKG"}
    if "type" in ch:
        good &= set(ch[~ch["type"].isin(badtype)]["name"])
    el = el[el["name"].isin(good) & el["name"].isin(names)].copy()
    el = el.dropna(subset=["x", "y", "z"])
    contacts = list(el["name"])
    contact_xyz = el[["x", "y", "z"]].to_numpy(dtype=float)
    cidx = {n: i for i, n in enumerate(contacts)}
    n_c = len(contacts)
    if verbose:
        print(f"  {sub}: {len(names)} signal chans -> {n_c} good contacts w/ coords")

    fs = float(fs)
    n_pre, n_post = int(-EPOCH[0] * fs), int(EPOCH[1] * fs)
    t = np.arange(-n_pre, n_post) / fs
    base_m = (t >= BASE_WIN[0]) & (t <= BASE_WIN[1])
    blank_m = (t >= BLANK_WIN[0]) & (t <= BLANK_WIN[1])
    n1_m = (t >= N1_WIN[0]) & (t <= N1_WIN[1])
    n2_m = (t >= N2_WIN[0]) & (t <= N2_WIN[1])
    crp_m = (t >= CRP_WIN[0]) & (t <= CRP_WIN[1])

    ev = ev[ev["status"] == "good"].copy() if "status" in ev else ev
    ev = ev[ev["electrical_stimulation_site"].notna()]

    sites, responses, responses_signed, n2v = [], [], [], []
    resp_h1, resp_h2 = [], []
    latv, lat_h1v, lat_h2v = [], [], []
    crp_v, crp_h1v, crp_h2v, reliab_crp = [], [], [], []
    stim_xyz, stim_idx, reliab, ntrials = [], [], [], []

    contact_rows = np.array([name2row[c] for c in contacts])  # signal rows of the contacts

    base_sd_v, onset_v, run_v, cur_v, pw_v, retain_v = [], [], [], [], [], []
    # per-trial block, CSR layout: one [total_trials, n_contacts] array plus per-site offsets
    trial_n1_v, trial_pre_n1_v, trial_bsd_v = [], [], []
    trial_onset_v, trial_run_v, trial_peak_idx_v = [], [], []
    trial_offsets, run_names = [0], []
    pre_h1v, pre_h2v, pre_lh1v, pre_lh2v, pre_relv = [], [], [], [], []
    i1v, i2v, sel1v, sel2v, rep1v, rep2v = [], [], [], [], [], []

    def _med(g, col, to_milli=False):
        """Median of a numeric events column, parsing unit-suffixed strings.

        Formats differ by dataset (ds004774: strings such as "6.0 mA"; ds004080: bare floats in A).
        With to_milli, values in amps (median < 0.5, or an "A" unit without "mA") are converted to mA.
        """
        if col not in g:
            return np.nan
        raw = g[col].astype(str)
        num = raw.str.extract(r"([-+]?\d*\.?\d+)", expand=False)
        v = pd.to_numeric(num, errors="coerce").to_numpy(dtype=float)
        unit_a = raw.str.contains(r"\bA\b", case=True, regex=True) & ~raw.str.contains("mA")
        v = v[np.isfinite(v)]
        if not len(v):
            return np.nan
        m = float(np.median(v))
        if to_milli:
            # bare floats below 0.5 are amps (0.007 A = 7 mA); explicit "A" without "mA" likewise
            if m < 0.5 or bool(unit_a.any()):
                m *= 1000.0
        return m

    for site, grp in ev.groupby("electrical_stimulation_site"):
        pair = str(site).split("-")
        onsets_s = grp["onset"].to_numpy(dtype=float)
        n_presented = len(onsets_s)
        onsets = (onsets_s * fs).astype(int)
        if n_trials_cap is not None:
            onsets = onsets[:n_trials_cap]
        # epoch [n_trials, n_c, win]
        win = n_pre + n_post
        ep = np.full((len(onsets), n_c, win), np.nan)
        for i, o in enumerate(onsets):
            s0, s1 = o - n_pre, o + n_post
            if s0 < 0 or s1 > data.shape[1]:
                continue
            ep[i] = data[contact_rows, s0:s1]
        # Re-reference before the baseline SD is taken (re-referencing changes the baseline noise).
        # Applied per stimulation site: the car_excl radius is measured from this site's pair.
        if CCEP_REF != "asis":
            _pair_idx = [cidx[q] for q in pair if q in cidx]
            if CCEP_REF == "car_excl":
                if _pair_idx:
                    _sxyz = np.mean([contact_xyz[q] for q in _pair_idx], axis=0)
                    _d = np.linalg.norm(contact_xyz - _sxyz[None], axis=1)
                    _ok = np.isfinite(_d) & (_d >= CAR_EXCL_MM)
                else:
                    _ok = np.ones(n_c, bool)
                for q in _pair_idx:
                    _ok[q] = False
                if _ok.sum() >= 8:
                    ep = ep - np.nanmean(ep[:, _ok, :], axis=1, keepdims=True)
            elif CCEP_REF == "bipolar":
                # difference each contact with the next contact sharing its alphabetic prefix;
                # the last of each group has no partner and is set to NaN
                _pref = [re.match(r"^([A-Za-z_]*)", c).group(1).upper() for c in contacts]
                _num = [int(m.group(1)) if (m := re.search(r"(\d+)$", c)) else -1 for c in contacts]
                _nxt = np.full(n_c, -1, int)
                for a in range(n_c):
                    for b in range(n_c):
                        if a != b and _pref[a] == _pref[b] and _num[b] == _num[a] + 1:
                            _nxt[a] = b
                            break
                _new = np.full_like(ep, np.nan)
                _has = _nxt >= 0
                _new[:, _has, :] = ep[:, _has, :] - ep[:, _nxt[_has], :]
                ep = _new
        # baseline SD per contact (SD over the baseline window, averaged over trials), taken before
        # the baseline mean is removed
        _bsd = np.nanmean(np.nanstd(ep[:, :, base_m], axis=2), axis=0)
        # Pre-stimulus slice, taken before the post-stimulus baseline mean is subtracted: the
        # mirror's measurement window lies inside the post-stimulus baseline window.
        pre_hi = PRE_N1_WIN[1] + 0.05
        pre_slice = t <= pre_hi
        # The mirror requires its baseline window to be essentially fully sampled (>= 95% of the
        # nominal samples). This is counted in samples, not by comparing t[0] with the window
        # bound: n_pre = int(-EPOCH[0]*fs), so for a non-integral fs the axis starts up to one
        # sample after EPOCH[0] (ds004080: fs = 2048.0002097152214, t[0] = -0.9999998976).
        _nominal_pb = int(round((PRE_BASE_WIN[1] - PRE_BASE_WIN[0]) * fs))
        _pb_samples = int(((t >= PRE_BASE_WIN[0] - 0.5 / fs) & (t <= PRE_BASE_WIN[1])).sum())
        have_pre = bool(pre_slice.any()) and _pb_samples >= 0.95 * _nominal_pb
        ep_pre = ep[:, :, pre_slice].copy() if have_pre else None
        # baseline correct + blank artifact
        ep = ep - np.nanmean(ep[:, :, base_m], axis=2, keepdims=True)
        ep[:, :, blank_m] = np.nan
        valid = ~np.all(np.isnan(ep[:, 0, :]), axis=1)
        ep = ep[valid]
        if ep_pre is not None:
            ep_pre = ep_pre[valid]
        if ep.shape[0] < 4:
            continue
        if robust:
            # drop gross-artifact trials by post-stim RMS (robust z via MAD)
            post = (t >= 0.01) & (t <= 0.3)
            trms = np.sqrt(np.nanmean(ep[:, :, post] ** 2, axis=(1, 2)))
            med = np.nanmedian(trms); mad = np.nanmedian(np.abs(trms - med)) + 1e-9
            gt = trms < med + 4 * 1.4826 * mad
            if gt.sum() >= 4:
                ep = ep[gt]
                if ep_pre is not None:
                    ep_pre = ep_pre[gt]

        _avg = np.nanmedian if robust else np.nanmean

        # np.nanargmax raises on an all-NaN row. Such rows (e.g. the unpaired last contact of each
        # electrode group under bipolar re-referencing) get ok=False and a NaN amplitude/latency.
        def _peak_idx(seg):
            ok = np.isfinite(seg).any(axis=1)
            j = np.zeros(seg.shape[0], int)
            if ok.any():
                j[ok] = np.nanargmax(np.abs(seg[ok]), axis=1)
            return j, ok

        def _amp(ep_set, mask):
            avg = _avg(ep_set, axis=0)                  # [n_c, win]
            seg = avg[:, mask]
            j, ok = _peak_idx(seg)
            signed = seg[np.arange(seg.shape[0]), j]
            return np.where(ok, signed, np.nan)

        def _lat(ep_set, mask):
            avg = _avg(ep_set, axis=0)                  # [n_c, win]
            seg = avg[:, mask]
            tmask = t[mask]
            j, ok = _peak_idx(seg)
            return np.where(ok, tmask[j] * 1000.0, np.nan)   # peak latency in ms

        n1_signed = _amp(ep, n1_m)
        n2_signed = _amp(ep, n2_m)
        n1_lat = _lat(ep, n1_m)

        # ---- per-trial N1 amplitudes, read at the trial average's peak sample ----
        # For each (site, contact) every trial is read at the same sample, the N1 peak of the trial
        # average, so per-trial values are exchangeable between sites in the trial-exchange null
        # and no peak is re-selected inside it. On the non-robust path
        #
        #     mean_over_trials( trial_n1[:, c] ) == n1_signed[c]
        #
        # exactly; on the robust path (_avg = nanmedian) only approximately. Waveforms are not
        # stored. Values are float64 (amplitudes reach thousands of uV, so float32 round-trip error
        # is ~1e-3); ~1 MB per subject.
        if EMIT_TRIALS:
            _seg = _avg(ep, axis=0)[:, n1_m]
            _j, _ok = _peak_idx(_seg)
            _n1_cols = np.where(n1_m)[0][_j]                       # sample index per contact
            _tn1 = ep[:, np.arange(n_c), _n1_cols]                 # [n_trials, n_c] at the peak sample
            _tn1 = np.where(_ok[None, :], _tn1, np.nan).astype(np.float64)
            trial_n1_v.append(_tn1)
            trial_peak_idx_v.append(_n1_cols.astype(np.int32))
            if ep_pre is not None and ep_pre.shape[2] > 0:
                _pseg = _avg(ep_pre, axis=0)
                _pj, _pok = _peak_idx(_pseg)
                _tp = ep_pre[:, np.arange(n_c), _pj]
                trial_pre_n1_v.append(np.where(_pok[None, :], _tp, np.nan).astype(np.float64))
            else:
                trial_pre_n1_v.append(np.full((_tn1.shape[0], n_c), np.nan, np.float64))
            # per-trial baseline SD, pooled across contacts: one scalar per trial rather than a
            # second [T, n_c] block, which would double the file for a nuisance descriptor.
            trial_bsd_v.append(
                np.nanstd(ep[:, :, base_m], axis=2).mean(axis=1).astype(np.float64))
            # onsets/runs for the trials that SURVIVED filtering, in the same order as the rows
            _kept_on = onsets_s[:len(valid)][valid]
            if robust and 'gt' in dir() and len(_kept_on) == len(gt):
                _kept_on = _kept_on[gt]
            trial_onset_v.append(np.asarray(_kept_on, float)[:_tn1.shape[0]])
            if _run_id not in run_names:
                run_names.append(_run_id)
            trial_run_v.append(np.full(_tn1.shape[0], run_names.index(_run_id), np.int32))
            trial_offsets.append(trial_offsets[-1] + _tn1.shape[0])

        # ---- waveform-shape (CRP) amplitude: project each contact's evoked waveform onto the
        # canonical response shape (1st temporal SVD component of responsive contacts). Uses the
        # full post-stim trace -> higher SNR than a single N1 peak. ----
        def _crp(ep_set, canonical=None):
            avg = _avg(ep_set, axis=0)                 # [n_c, win]
            W = np.nan_to_num(avg[:, crp_m])           # [n_c, T]
            if canonical is None:
                amp = np.nanmax(np.abs(W), axis=1)
                thr = np.nanpercentile(amp, 75)
                M = W[amp >= thr]
                if M.shape[0] >= 3:
                    _, _, Vt = np.linalg.svd(M, full_matrices=False)
                    canonical = Vt[0]
                else:
                    k = int(np.nanargmax(amp)); canonical = W[k]
                canonical = canonical / (np.linalg.norm(canonical) + 1e-9)
                if (W @ canonical).sum() < 0:
                    canonical = -canonical
            return W @ canonical, canonical

        crp_signed, canon = _crp(ep)

        # split-half reliability of the N1 topography across trials
        n = ep.shape[0]
        h1 = _amp(ep[: n // 2], n1_m)
        h2 = _amp(ep[n // 2:], n1_m)
        lh1 = _lat(ep[: n // 2], n1_m)
        lh2 = _lat(ep[n // 2:], n1_m)
        # CRP half-splits projected onto the SAME (full-data) canonical shape
        ch1, _ = _crp(ep[: n // 2], canon)
        ch2, _ = _crp(ep[n // 2:], canon)
        # interleaved halves: time-matched, so slow drift affects both halves equally
        i1 = _amp(ep[0::2], n1_m)
        i2 = _amp(ep[1::2], n1_m)
        # four quarter-blocks: sites can be selected on blocks 1-2 and reliability reported on
        # blocks 3-4, so the reported reliability does not reuse the trials used for selection
        q = max(n // 4, 1)
        s1 = _amp(ep[:q], n1_m); s2 = _amp(ep[q:2 * q], n1_m)
        p1 = _amp(ep[2 * q:3 * q], n1_m); p2 = _amp(ep[3 * q:], n1_m)
        # pre-stimulus mirror, measured on its own baseline
        if ep_pre is not None:
            tp = t[pre_slice]
            pb = (tp >= PRE_BASE_WIN[0]) & (tp <= PRE_BASE_WIN[1])
            pn = (tp >= PRE_N1_WIN[0]) & (tp <= PRE_N1_WIN[1])
            epp = ep_pre - np.nanmean(ep_pre[:, :, pb], axis=2, keepdims=True)

            def _amp_pre(es):
                seg = _avg(es, axis=0)[:, pn]
                j, ok = _peak_idx(seg)
                return np.where(ok, seg[np.arange(seg.shape[0]), j], np.nan)

            def _lat_pre(es):
                seg = _avg(es, axis=0)[:, pn]
                j, ok = _peak_idx(seg)
                return np.where(ok, (tp[pn][j] - PRE_ONSET) * 1000.0, np.nan)
            m = epp.shape[0]
            ph1, ph2 = _amp_pre(epp[: m // 2]), _amp_pre(epp[m // 2:])
            plh1, plh2 = _lat_pre(epp[: m // 2]), _lat_pre(epp[m // 2:])
        else:
            ph1 = ph2 = plh1 = plh2 = np.full(n_c, np.nan)
        excl = [cidx[p] for p in pair if p in cidx]
        keep = np.ones(n_c, bool)
        for e in excl:
            keep[e] = False
        # Spearman-Brown split-half reliability over pairwise-complete contacts (>= 10 needed);
        # np.corrcoef alone would return NaN if any contact were NaN.
        def _sb_pair(a, b):
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() < 10 or np.std(a[ok]) < 1e-12 or np.std(b[ok]) < 1e-12:
                return np.nan
            r = float(np.corrcoef(a[ok], b[ok])[0, 1])
            return (2 * r) / (1 + r) if np.isfinite(r) and r > -1 else np.nan

        sb = _sb_pair(np.abs(h1[keep]), np.abs(h2[keep]))
        sbc = _sb_pair(np.abs(ch1[keep]), np.abs(ch2[keep]))

        abs_n1 = np.abs(n1_signed)
        abs_n1[~keep] = np.nan
        sn = n1_signed.copy(); sn[~keep] = np.nan
        an2 = np.abs(n2_signed); an2[~keep] = np.nan
        # half-split abs-N1 topographies (for distance-stratified noise-ceiling diagnostics)
        ah1 = np.abs(h1); ah1[~keep] = np.nan
        ah2 = np.abs(h2); ah2[~keep] = np.nan
        # CRP amplitude topographies (abs = response strength along canonical shape)
        acrp = np.abs(crp_signed); acrp[~keep] = np.nan
        ach1 = np.abs(ch1); ach1[~keep] = np.nan
        ach2 = np.abs(ch2); ach2[~keep] = np.nan
        _mk = lambda v: (lambda a: (a.__setitem__(~keep, np.nan), a)[1])(np.abs(np.asarray(v, float)).copy())
        api1, api2 = _mk(i1), _mk(i2)
        aps1, aps2, apr1, apr2 = _mk(s1), _mk(s2), _mk(p1), _mk(p2)
        aph1, aph2 = _mk(ph1), _mk(ph2)
        _pl1 = np.asarray(plh1, float).copy(); _pl1[~keep] = np.nan
        _pl2 = np.asarray(plh2, float).copy(); _pl2[~keep] = np.nan
        _rp = np.corrcoef(aph1[keep], aph2[keep])[0, 1] if np.isfinite(aph1[keep]).sum() > 5 else np.nan
        pre_sb = (2 * _rp) / (1 + _rp) if np.isfinite(_rp) and _rp > -1 else np.nan
        pre_h1v.append(aph1); pre_h2v.append(aph2)
        pre_lh1v.append(_pl1); pre_lh2v.append(_pl2); pre_relv.append(pre_sb)
        i1v.append(api1); i2v.append(api2)
        sel1v.append(aps1); sel2v.append(aps2); rep1v.append(apr1); rep2v.append(apr2)

        # stim location = mean coord of pair contacts present in electrodes
        pair_xyz = [contact_xyz[cidx[p]] for p in pair if p in cidx]
        sx = np.mean(pair_xyz, axis=0) if pair_xyz else np.array([np.nan] * 3)
        si = [cidx.get(p, -1) for p in pair]
        si = (si + [-1, -1])[:2]

        lat = n1_lat.copy(); lat[~keep] = np.nan
        lath1 = lh1.copy(); lath1[~keep] = np.nan
        lath2 = lh2.copy(); lath2[~keep] = np.nan

        sites.append(str(site))
        responses.append(abs_n1)
        responses_signed.append(sn)
        resp_h1.append(ah1)
        resp_h2.append(ah2)
        latv.append(lat); lat_h1v.append(lath1); lat_h2v.append(lath2)
        crp_v.append(acrp)
        crp_h1v.append(ach1)
        crp_h2v.append(ach2)
        reliab_crp.append(sbc)
        n2v.append(an2)
        stim_xyz.append(sx)
        stim_idx.append(si)
        reliab.append(sb)
        ntrials.append(ep.shape[0])
        base_sd_v.append(_bsd)
        onset_v.append(float(np.median(onsets_s)) if len(onsets_s) else np.nan)
        run_v.append(_run_id)
        cur_v.append(_med(grp, "electrical_stimulation_current", to_milli=True))
        pw_v.append(_med(grp, "electrical_stimulation_pulsewidth"))
        retain_v.append(ep.shape[0] / n_presented if n_presented else np.nan)

    # Assemble the per-trial CSR block. Every list was appended once per kept site, in the order
    # of `sites`, so the offsets align with the site axis.
    _t_n1 = _t_pre = _t_bsd = _t_off = _t_on = _t_run = _t_names = _t_pk = None
    if EMIT_TRIALS and trial_n1_v:
        _t_n1 = np.concatenate(trial_n1_v, axis=0).astype(np.float64)
        _t_pre = np.concatenate(trial_pre_n1_v, axis=0).astype(np.float64)
        _t_bsd = np.concatenate(trial_bsd_v).astype(np.float64)
        _t_on = np.concatenate(trial_onset_v).astype(float)
        _t_run = np.concatenate(trial_run_v).astype(np.int32)
        _t_off = np.asarray(trial_offsets, dtype=np.int64)
        _t_names = np.array(run_names, dtype=object)
        _t_pk = np.array(trial_peak_idx_v, dtype=np.int32)
        # Consistency: the last offset equals the number of stored trials, there is one offset
        # per site plus one, and the per-trial arrays have equal length.
        assert _t_off[-1] == _t_n1.shape[0], (_t_off[-1], _t_n1.shape[0])
        assert len(_t_off) == len(sites) + 1, (len(_t_off), len(sites))
        assert _t_n1.shape[0] == _t_on.shape[0] == _t_bsd.shape[0]

    return CCEPSubject(
        subject=sub,
        contacts=contacts,
        contact_xyz=contact_xyz,
        sites=sites,
        responses=np.array(responses),
        responses_signed=np.array(responses_signed),
        n2=np.array(n2v),
        stim_xyz=np.array(stim_xyz),
        stim_idx=np.array(stim_idx, dtype=int),
        reliability=np.array(reliab),
        n_trials=np.array(ntrials, dtype=int),
        fs=fs,
        baseline_sd=np.array(base_sd_v),
        site_onset_s=np.array(onset_v),
        site_run=np.array(run_v, dtype=object),
        stim_current_ma=np.array(cur_v),
        stim_pulsewidth_s=np.array(pw_v),
        retained_frac=np.array(retain_v),
        trial_n1=_t_n1,
        trial_pre_n1=_t_pre,
        trial_baseline_sd=_t_bsd,
        trial_site_offsets=_t_off,
        trial_onset_s=_t_on,
        trial_run=_t_run,
        trial_run_names=_t_names,
        trial_peak_idx=_t_pk,
        coord_space=_coord_space(ieeg) + (f" [{_n_runs} runs, used {_run_id}]"
                                          if _n_runs > 1 else ""),
        responses_pre_h1=np.array(pre_h1v) if pre_h1v else None,
        responses_pre_h2=np.array(pre_h2v) if pre_h2v else None,
        latency_pre_h1=np.array(pre_lh1v) if pre_lh1v else None,
        latency_pre_h2=np.array(pre_lh2v) if pre_lh2v else None,
        reliability_pre=np.array(pre_relv) if pre_relv else None,
        responses_i1=np.array(i1v) if i1v else None,
        responses_i2=np.array(i2v) if i2v else None,
        responses_sel1=np.array(sel1v) if sel1v else None,
        responses_sel2=np.array(sel2v) if sel2v else None,
        responses_rep1=np.array(rep1v) if rep1v else None,
        responses_rep2=np.array(rep2v) if rep2v else None,
        split_scheme=(f"h1/h2=temporal ep[:n//2],ep[n//2:]; i1/i2=interleaved ep[0::2],ep[1::2]; "
                      f"sel1/sel2=blocks1-2, rep1/rep2=blocks3-4; "
                      f"pre_h1/h2=mirror at pseudo-onset {PRE_ONSET}s, "
                      f"base{PRE_BASE_WIN} n1{PRE_N1_WIN}, epoch{EPOCH}"),
        responses_h1=np.array(resp_h1),
        responses_h2=np.array(resp_h2),
        responses_crp=np.array(crp_v),
        crp_h1=np.array(crp_h1v),
        crp_h2=np.array(crp_h2v),
        reliability_crp=np.array(reliab_crp),
        latency=np.array(latv),
        latency_h1=np.array(lat_h1v),
        latency_h2=np.array(lat_h2v),
    )
