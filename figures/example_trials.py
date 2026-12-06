"""Single-trial epochs of the Figure 1 example site (not an analysis input).

Same epoching as example_patient.py: epoch -1..+1 s, baseline -0.50..-0.05 s,
artifact blanked -2..+10 ms. Keeps -50..+300 ms of every trial of the example site at every
contact; the trial average must reproduce example_patient.npz. Output:
reports/figwork/example_trials.npz.

    python3 figures/example_trials.py <ds004080 sub-ccepAgeUMCU14 ieeg dir>
"""
import sys, pathlib
import numpy as np, pandas as pd, mne
D = pathlib.Path(sys.argv[1])
here = pathlib.Path(__file__).resolve().parents[1] / "reports" / "figwork"
Z = np.load(here / "example_patient.npz", allow_pickle=False)
site, names = str(Z["site"]), [str(n) for n in Z["names"]]
stem = "sub-ccepAgeUMCU14_ses-1_task-SPESclin_run-021404"
raw = mne.io.read_raw_brainvision(D / f"{stem}_ieeg.vhdr", preload=False, verbose="ERROR")
ev = pd.read_csv(D / f"{stem}_events.tsv", sep="\t")
stim = ev[(ev["trial_type"] == "electrical_stimulation") & (ev["electrical_stimulation_site"] == site)]
fs = raw.info["sfreq"]
picks = [raw.ch_names.index(n) for n in names]
t = np.arange(int(-1.0 * fs), int(1.0 * fs)) / fs
keep = (t >= -0.05) & (t <= 0.30)
ep = []
for s in stim["sample_start"].to_numpy(int):
    seg = raw.get_data(picks=picks, start=s + int(-1.0 * fs), stop=s + int(1.0 * fs))
    if seg.shape[1] != t.size:
        continue
    seg = seg - seg[:, (t >= -0.5) & (t <= -0.05)].mean(axis=1, keepdims=True)
    seg[:, (t >= -0.002) & (t <= 0.010)] = np.nan
    ep.append(seg[:, keep] * 1e6)
ep = np.array(ep)
# the trial average must reproduce example_patient.npz exactly
avg = np.nanmean(ep, axis=0)
assert np.allclose(avg, Z["avg"][:, keep], equal_nan=True), "trial average does not reproduce example_patient.npz"
np.savez_compressed(here / "example_trials.npz", site=site, names=np.array(names), t=t[keep], trials=ep)
print("site", site, "trials", ep.shape)
