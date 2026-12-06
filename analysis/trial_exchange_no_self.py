#!/usr/bin/env python
"""Trial-exchange null in which a probe may not keep its own trials.

Uses the time-local windows of trial_exchange.py: a patient's retained trials sorted by acquisition
onset and cut into consecutive windows of W = 2 x the cohort-median trials per site.

  time_local_other           each of site i's trials in a window is replaced by a trial drawn from
                             the other sites' trials in that window: without replacement when there
                             are enough, with replacement when there are fewer, and from the nearest
                             other-site trials in acquisition order when the window holds none
                             (counts in replacement_trial_counts)
  time_local_other_noshared  as above, also excluding every site that shares a stimulating contact
                             with site i (in the ds004080 twin patients, the opposite-polarity twin)
  time_local_W2x             the time-local scheme of trial_exchange.py, under the RNG design below

Templates keep the true partition; `prepare`, `score`, `_displacement`, the group median and
p = (1 + #{null >= obs}) / (1 + N) come from trial_exchange.py. Each draw re-seeds every patient's
subsample stream from (patient, draw), so draws are independent and run in parallel (CCEP_PROCS
workers, default 16). Also reported: the expected fraction of a probe's exchanged trials that are
its own under time_local_W2x (analytic, sum over windows of k_iw^2 / |w| divided by n_i, and as
measured in the draws).

Input: data/cache_long_epoch_trials. Output: reports/results/TRIAL_EXCHANGE_NO_SELF.json.
Optional positional argument: number of draws per scheme (default 500).

    python3 analysis/trial_exchange_no_self.py
"""
from __future__ import annotations

import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import shared_utils as C  # noqa: E402
import trial_exchange as TE  # noqa: E402
import rng_streams as RNG  # noqa: E402

OUT = C.RESULTS_DIR / "TRIAL_EXCHANGE_NO_SELF.json"
PREPS = []


def _set_subsample_rng(pr, rng):
    """Point the `halves` closure of a `prepare` result at a new generator."""
    for cell in pr["halves"].__closure__:
        if isinstance(cell.cell_contents, np.random.Generator):
            cell.cell_contents = rng
            return
    raise RuntimeError("could not find the subsample generator in halves()")


def exchange_other(prep, rng, W, stats=None, no_shared=False):
    cs, trials = prep["cs"], prep["trials"]
    if no_shared and "_shared" not in prep:
        kp = prep["keep"]
        prep["_shared"] = {i: {j for j in range(prep["n"]) if C.shares_contact(cs, kp[i], kp[j])}
                           for i in range(prep["n"])}
    flat = np.concatenate(trials)
    owner = np.concatenate([np.full(len(t), i) for i, t in enumerate(trials)])
    order = np.argsort(cs.trial_onset_s[flat], kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    new = [[] for _ in range(prep["n"])]
    for a in range(0, len(order), W):
        w = order[a:a + W]
        for i in np.unique(owner[w]):
            mine = w[owner[w] == i]
            bad = prep["_shared"][i] if no_shared else {i}
            others = w[~np.isin(owner[w], list(bad))]
            k = len(mine)
            if len(others) >= k:
                pick = rng.choice(others, size=k, replace=False)
                if stats is not None:
                    stats["no_replacement"] += k
            elif len(others) > 0:
                pick = rng.choice(others, size=k, replace=True)
                if stats is not None:
                    stats["with_replacement"] += k
            else:
                # nearest other-site trials in acquisition order, outside the window
                cand = np.flatnonzero(~np.isin(owner, list(bad)))
                if not len(cand):
                    continue
                dist = np.abs(rank[cand] - rank[mine].mean())
                pick = cand[np.argsort(dist, kind="stable")[:k]]
                if stats is not None:
                    stats["window_expanded"] += k
            new[i].extend(flat[pick].tolist())
    return [np.array(sorted(s), dtype=int) for s in new]


def own_retention_expected(prep, W):
    """Analytic expected fraction of a probe's exchanged trials that are its own (time-local scheme)."""
    cs, trials = prep["cs"], prep["trials"]
    flat = np.concatenate(trials)
    owner = np.concatenate([np.full(len(t), i) for i, t in enumerate(trials)])
    order = np.argsort(cs.trial_onset_s[flat], kind="stable")
    own = np.zeros(prep["n"])
    for a in range(0, len(order), W):
        w = order[a:a + W]
        for i in np.unique(owner[w]):
            kk = int((owner[w] == i).sum())
            own[i] += kk * kk / len(w)
    n_i = np.array([len(t) for t in trials], float)
    return own / n_i


def one_draw(args):
    d, scheme, W = args
    vals, own = [], []
    stats = {"no_replacement": 0, "with_replacement": 0, "window_expanded": 0}
    rng = RNG.stream(f"draw{d}", "permute", f"rev_{scheme}")
    for pr in PREPS:
        _set_subsample_rng(pr, RNG.stream(pr["key"], "subsample", f"p6draw{d}"))
        if scheme == "time_local_W2x":
            assign = TE.exchange(pr, "time_local", rng, W)
            own.append(float(np.mean([np.isin(assign[i], pr["trials"][i]).mean()
                                      for i in range(pr["n"]) if len(assign[i])])))
        else:
            assign = exchange_other(pr, rng, W, stats, no_shared=(scheme == "time_local_other_noshared"))
        v = TE._displacement(TE.score(pr, assign))
        if v is not None:
            vals.append(v)
    return d, scheme, float(np.median(vals)) if vals else None, (float(np.mean(own)) if own else None), stats


def main():
    global PREPS
    t0 = time.time()
    draws = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    cache = C.CACHES["cache_long_epoch_trials"]
    files = [(ds, p) for ds, p in C.cache_files(cache) if C.key_of(ds, p) not in C.DUP]
    PREPS = []
    d_obs_per = {}
    for ds, p in files:
        key = C.key_of(ds, p)
        pr = TE.prepare(C.CCEPSubject.load(str(p)), key)
        if pr:
            d_obs_per[key] = TE._displacement(TE.score(pr, pr["trials"]))
            PREPS.append(pr)
    d_obs_vals = [v for v in d_obs_per.values() if v is not None]
    d_obs = float(np.median(d_obs_vals))
    med_trials = float(np.median([np.median([len(t) for t in pr["trials"]]) for pr in PREPS]))
    W = max(2, int(round(2 * med_trials)))
    print(f"prepared {len(PREPS)}  d_obs {d_obs:+.4f}  W {W}  {time.time()-t0:.0f}s", flush=True)
    ret = {pr["key"]: own_retention_expected(pr, W) for pr in PREPS}
    ret_site = np.concatenate(list(ret.values()))
    ctx = mp.get_context("fork")
    SCHEMES = ("time_local_other", "time_local_other_noshared", "time_local_W2x")
    jobs = [(d, s, W) for s in SCHEMES for d in range(draws)]
    with ctx.Pool(int(os.environ.get("CCEP_PROCS", "16"))) as pool:
        res = []
        for i, r in enumerate(pool.imap_unordered(one_draw, jobs, chunksize=4)):
            res.append(r)
            if (i + 1) % 100 == 0:
                print(f"  {i+1}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    out = {}
    for s in SCHEMES:
        nulls = np.array(sorted([r[2] for r in res if r[1] == s and r[2] is not None]))
        own = [r[3] for r in res if r[1] == s and r[3] is not None]
        st = {}
        for r in res:
            if r[1] == s:
                for k, v in r[4].items():
                    st[k] = st.get(k, 0) + v
        out[s] = {"W_trials": W, "n_draws": int(len(nulls)),
                  "d_null_p50": float(np.percentile(nulls, 50)),
                  "d_null_p95": float(np.percentile(nulls, 95)),
                  "d_null_p99": float(np.percentile(nulls, 99)),
                  "p_group": float((1 + int((nulls >= d_obs).sum())) / (1 + len(nulls))),
                  "margin_obs_minus_p99": float(d_obs - np.percentile(nulls, 99)),
                  "measured_own_trial_fraction_mean": (float(np.mean(own)) if own else None),
                  "replacement_trial_counts": st or None}
    doc = C.provenance(__file__, "Time-local trial-exchange null (W = 2 x median trials per site) "
                       "with replacement trials drawn only from other sites inside the window, with "
                       "and without contact-sharing sites, next to the time-local scheme under the "
                       "same RNG design; observed displacement, null percentiles, group p, and the "
                       "own-site retention of the time-local scheme.", [cache], len(PREPS),
                       extra={"wall_s": round(time.time() - t0, 1), "draws": draws})
    doc["d_obs"] = d_obs
    doc["reference_values"] = {"d_obs": 0.3940, "time_local_W2x": {"p50": 0.2457, "p99": 0.2592,
                                                                       "p_group": 0.0020}}
    doc["schemes"] = out
    doc["expected_own_site_retention_time_local_W2x"] = {
        "site_level_mean": float(ret_site.mean()), "site_level_median": float(np.median(ret_site)),
        "patient_median_of_means": C.nanmed([float(np.mean(v)) for v in ret.values()]),
        "_formula": "for site i: sum over windows w of k_iw^2/|w|, divided by n_i"}
    doc["per_subject_observed"] = d_obs_per
    C.jdump(OUT, doc)
    print(f"-> {OUT}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
