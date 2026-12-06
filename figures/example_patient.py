"""Example-patient data for Figure 1, from one ds004080 patient (sub-ccepAgeUMCU14).

Response definition of the paper: epoch -1..+1 s, baseline -0.50..-0.05 s, artifact
blanked -2..+10 ms, N1 = absolute peak of the trial average 10-100 ms after the pulse. Candidate
sites have >= 10 trials and both stimulated contacts in the montage; the example site is the one
whose distant (>= 40 mm) split-half N1 correlation is closest to the patient's median over the
candidates. Output: reports/figwork/example_patient.npz (contacts, coordinates, distances, N1
amplitudes of the whole average and of each half, trial average). Not an analysis input.

    python3 figures/example_patient.py <ds004080 sub-ccepAgeUMCU14 ieeg dir>
"""
import sys, json, pathlib
import numpy as np, pandas as pd, mne
D = pathlib.Path(sys.argv[1])
out = pathlib.Path(__file__).resolve().parents[1] / "reports" / "figwork" / "example_patient.npz"
out.parent.mkdir(parents=True, exist_ok=True)
stem = "sub-ccepAgeUMCU14_ses-1_task-SPESclin_run-021404"
raw = mne.io.read_raw_brainvision(D / f"{stem}_ieeg.vhdr", preload=False, verbose="ERROR")
ch = pd.read_csv(D / f"{stem}_channels.tsv", sep="\t")
el = pd.read_csv(D / "sub-ccepAgeUMCU14_ses-1_electrodes.tsv", sep="\t")
ev = pd.read_csv(D / f"{stem}_events.tsv", sep="\t")
good = ch[(ch["type"].str.upper().isin(["ECOG", "SEEG"])) & (ch["status"] == "good")]["name"].tolist()
el = el[el["name"].isin(good) & np.isfinite(el["x"])]
names = el["name"].tolist(); xyz = el[["x", "y", "z"]].to_numpy(float)
stim = ev[ev["trial_type"] == "electrical_stimulation"]
counts = stim["electrical_stimulation_site"].value_counts()
fs = raw.info["sfreq"]; picks = [raw.ch_names.index(n) for n in names]
t = np.arange(int(-1.0 * fs), int(1.0 * fs)) / fs


def site_epochs(site):
    on = stim[stim["electrical_stimulation_site"] == site]["sample_start"].to_numpy(int)
    ep = []
    for s in on:
        seg = raw.get_data(picks=picks, start=s + int(-1.0 * fs), stop=s + int(1.0 * fs))
        if seg.shape[1] != t.size:
            continue
        seg = seg - seg[:, (t >= -0.5) & (t <= -0.05)].mean(axis=1, keepdims=True)
        seg[:, (t >= -0.002) & (t <= 0.010)] = np.nan
        ep.append(seg * 1e6)   # microvolts
    return np.array(ep)


def n1(avg):
    w = (t >= 0.010) & (t <= 0.100)
    return np.nanmax(np.abs(avg[:, w]), axis=1)
# candidate sites: >= 10 trials and both stimulated contacts in the montage
cands = [s for s, n in counts.items() if n >= 10 and all(p in names for p in s.split("-"))]
# the example: the site whose distant split-half correlation is closest to this patient's
# median over all candidate sites (representative, not best)
res = {}
for s in cands:
    e = site_epochs(s); a_, b_ = s.split("-")
    sx = (xyz[names.index(a_)] + xyz[names.index(b_)]) / 2; dd = np.linalg.norm(xyz - sx, axis=1)
    ex = np.array([n in (a_, b_) for n in names]); f = (dd >= 40) & ~ex
    r = np.corrcoef(n1(np.nanmean(e[: len(e) // 2], 0))[f], n1(np.nanmean(e[len(e) // 2:], 0))[f])[0, 1]
    res[s] = (r, e, sx, dd, ex)
med = np.median([v[0] for v in res.values()])
site = min(res, key=lambda s: abs(res[s][0] - med))
r_site, ep, sxyz, dist, excl = res[site]
a, b = site.split("-")
avg = np.nanmean(ep, axis=0); h1 = np.nanmean(ep[: len(ep) // 2], axis=0); h2 = np.nanmean(ep[len(ep) // 2:], axis=0)
amp, amp1, amp2 = n1(avg), n1(h1), n1(h2)
print("n candidate sites", len(res), "median far r", med)
np.savez(out, names=np.array(names), xyz=xyz, sxyz=sxyz, dist=dist, amp=amp, amp1=amp1, amp2=amp2,
         excl=excl, t=t, avg=avg, site=site, n_trials=len(ep), group=el["group"].to_numpy(str),
         hemi=el["hemisphere"].to_numpy(str))
far = (dist >= 40) & ~excl
print("site", site, "trials", len(ep), "contacts", len(names), "far", far.sum(),
      "far split-half r", np.corrcoef(amp1[far], amp2[far])[0, 1], "groups", pd.Series(el["group"]).value_counts().to_dict())
