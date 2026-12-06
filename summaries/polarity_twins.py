"""Which ds004080 patients have stimulated pairs released as two opposite-polarity sites.

Reads the BIDS events.tsv of the analyzed run of each ds004080 patient (downloaded next to this
repository by scripts/fetch_ds004080_subset.py, or the directory given as argument) with the
pipeline's event filter: trial_type electrical_stimulation, grouped by electrical_stimulation_site,
rows with status != good dropped when a status column exists. A patient is a twin patient if any
site string X-Y has its reverse Y-X. Output: reports/summaries/polarity_twins.json (twin patients,
share of twin sites, median trials per site).

    python3 summaries/polarity_twins.py
"""
import glob, json, pathlib, sys
import pandas as pd, numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "summaries"
OUT.mkdir(parents=True, exist_ok=True)
EV = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "Open Neuro ds004080"
per = {}
for f in sorted(EV.glob("sub-*/**/*_events.tsv")):
    sub = f.relative_to(EV).parts[0]
    ev = pd.read_csv(f, sep="\t")
    if "status" in ev:
        ev = ev[ev["status"] == "good"]
    ev = ev[ev["electrical_stimulation_site"].notna() & (ev["trial_type"] == "electrical_stimulation")]
    per.setdefault(sub, []).append(ev)
rows = {}
for sub, evs in per.items():
    ev = pd.concat(evs); c = ev["electrical_stimulation_site"].value_counts(); s = set(c.index)
    rev = sorted(x for x in s if "-".join(x.split("-")[::-1]) in s)
    rows[sub] = {"n_sites": len(s), "n_twin_sites": len(rev), "median_trials_per_site": float(np.median(c.values))}
twin = sorted(s for s, r in rows.items() if r["n_twin_sites"] > 0)
out = {"_what": __doc__.strip(), "n_patients": len(rows), "twin_subjects": twin, "n_twin": len(twin),
       "twin_fraction_of_sites_median": float(np.median([rows[s]["n_twin_sites"] / rows[s]["n_sites"] for s in twin])),
       "median_trials_twin": float(np.median([rows[s]["median_trials_per_site"] for s in twin])),
       "median_trials_other": float(np.median([rows[s]["median_trials_per_site"] for s in rows if s not in twin])),
       "per_subject": rows}
(OUT / "polarity_twins.json").write_text(json.dumps(out, indent=1))
print(out["n_patients"], out["n_twin"], out["twin_fraction_of_sites_median"], out["median_trials_twin"], out["median_trials_other"])
