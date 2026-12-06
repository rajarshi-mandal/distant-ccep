#!/usr/bin/env python
"""Trial-exchange null for stimulation-site decoding.

Per patient, sites with split-half reliability >= REL_MIN and >= 8 distant contacts (>= 40 mm) are
kept; a patient needs >= 6 such sites with >= 4 trials each. Templates and probes are rebuilt from
the trials: a template is the mean |N1| over a random half of its site's trials, a probe the mean
|N1| over an independently drawn random half. Probe i is correlated (Pearson) with template j on a
count-equalized contact subset sel(i, j) that is drawn once and reused by every draw. The statistic
is the displacement, 0.5 - mean normalized rank of the true template (0 = chance), summarized as
the cohort median over patients.

A null draw keeps the templates on the true partition, rebuilds the probes from exchanged trials,
and applies one exchange to every patient:

  free_exchange     site labels of all retained trials permuted within the patient
  time_local_W{k}x  trials sorted by acquisition onset and cut into consecutive windows of
                    W = k x the cohort-median trials per site (k = 2, 5); labels permuted only
                    inside each window, so every trial keeps its acquisition time

Per scheme: null 50th/95th/99th percentiles, p_group = (1 + #{d_null >= d_obs}) / (1 + N) and
margin = d_obs - null 99th percentile; `most_severe` names the time-local scheme with the highest
p_group (then the smallest margin). Draws are checkpointed and resumed when the configuration matches.

Input: data/cache_long_epoch_trials (built with CCEP_EMIT_TRIALS=1).
Output: reports/results/TRIAL_EXCHANGE.json.

    python3 analysis/trial_exchange.py --draws 500
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

import loso as L  # noqa: E402
import propagation_operator as OP  # noqa: E402
import provenance_stamp as P  # noqa: E402
import rng_streams as RNG  # noqa: E402
from data.ccep_pipeline import CCEPSubject  # noqa: E402
from count_equalization import count_equalised_floor  # noqa: E402
from cache_contract import declare_path  # noqa: E402

OUT = ROOT / "reports" / "results"
DUP = {"4457/sub-1", "4457/sub-2", "4457/sub-4", "3708/sub-01"}   # re-released recordings
CUT, MIN_C = 40.0, 8
MIN_COHORT = 60          # fewer prepared patients than this is an error (without --subjects)
DEGRADE_FLOOR = 500      # fewer draws than this sets draws_below_floor


def _r(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 4:
        return np.nan
    x, y = a[ok], b[ok]
    x, y = x - x.mean(), y - y.mean()
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    if nx <= 1e-10 * max(np.linalg.norm(a[ok]), 1.0) or ny <= 1e-10 * max(np.linalg.norm(b[ok]), 1.0):
        return np.nan
    return float((x @ y) / (nx * ny))


def _displacement(S):
    """0.5 - mean normalized rank of the true template over probes. Chance is 0; larger is better."""
    n = S.shape[0]
    ranks = []
    for i in range(n):
        if not np.isfinite(S[i]).any():
            continue
        o = np.argsort(-np.where(np.isfinite(S[i]), S[i], -np.inf))
        ranks.append(int(np.where(o == i)[0][0]) / max(n - 1, 1))
    if not ranks:
        return None
    return 0.5 - float(np.mean(ranks))


def prepare(cs, key):
    """Everything that does not change between draws: masks, frozen index sets, trial blocks."""
    if cs.trial_n1 is None:
        return None
    sites = np.arange(len(cs.sites))
    rel = sites[(np.isfinite(cs.reliability)) & (cs.reliability >= OP.REL_MIN)]
    keep, masks = [], []
    for s in rel:
        D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[s][None], axis=1)
        m = L._valid_mask(cs, int(s), []) & np.isfinite(D) & (D >= CUT)
        if m.sum() >= MIN_C:
            keep.append(int(s))
            masks.append(m)
    if len(keep) < 6:
        return None
    n = len(keep)
    off = cs.trial_site_offsets
    trials = [np.arange(off[s], off[s + 1]) for s in keep]
    if any(len(t) < 4 for t in trials):
        return None

    # Observed halves are rebuilt from the trials by a random split (not the cache's temporal one),
    # so the observation and the null are produced by the same operation.
    rng = RNG.stream(key, "subsample")

    def halves(assign_t, assign_p):
        """Templates from a random half of `assign_t`, probes from an independent random half of
        `assign_p`. The null passes the true partition as `assign_t` and exchanged trials as
        `assign_p`; with both equal to the true partition this is the observed construction.
        """
        nc = cs.trial_n1.shape[1]
        T = np.full((n, nc), np.nan)
        Pm = np.full((n, nc), np.nan)
        for i, idx in enumerate(assign_t):
            if len(idx) >= 4:
                perm = rng.permutation(len(idx))
                T[i] = np.nanmean(np.abs(cs.trial_n1[idx[perm[: len(idx) // 2]]]), axis=0)
        for i, idx in enumerate(assign_p):
            if len(idx) >= 4:
                perm = rng.permutation(len(idx))
                Pm[i] = np.nanmean(np.abs(cs.trial_n1[idx[perm[len(idx) // 2:]]]), axis=0)
        return T, Pm

    T0, P0 = halves(trials, trials)
    T0 = np.array([np.where(L._valid_mask(cs, s, []), T0[i], np.nan) for i, s in enumerate(keep)])
    P0 = np.array([np.where(L._valid_mask(cs, s, []), P0[i], np.nan) for i, s in enumerate(keep)])

    # Frozen index sets: drawn once from the observed halves' finiteness pattern and reused by every
    # draw, so the observation and every draw are scored on the same contact subsets.
    sel = {}
    for i in range(n):
        fl = count_equalised_floor(i, masks, P0, T0, MIN_C)
        for j in range(n):
            both = masks[i] & masks[j] & np.isfinite(P0[i]) & np.isfinite(T0[j])
            idx = np.flatnonzero(both)
            sel[(i, j)] = rng.choice(idx, size=fl, replace=False) if len(idx) >= fl else None

    onset = np.array([np.nanmedian(cs.trial_onset_s[trials[i]]) for i in range(n)])
    return {"key": key, "n": n, "keep": keep, "masks": masks, "trials": trials,
            "sel": sel, "halves": halves, "cs": cs, "onset": onset,
            "n_contacts": cs.trial_n1.shape[1]}


def score(prep, assign_probe):
    """Probe x template similarity matrix on the frozen index sets.

    Templates come from the true partition, probes from `assign_probe` (see `halves`).
    """
    cs, n, keep, sel = prep["cs"], prep["n"], prep["keep"], prep["sel"]
    T, Pm = prep["halves"](prep["trials"], assign_probe)
    T = np.array([np.where(L._valid_mask(cs, s, []), T[i], np.nan) for i, s in enumerate(keep)])
    Pm = np.array([np.where(L._valid_mask(cs, s, []), Pm[i], np.nan) for i, s in enumerate(keep)])
    S = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            s = sel[(i, j)]
            if s is None:
                continue
            sub = np.zeros(prep["n_contacts"], bool)
            sub[s] = True
            S[i, j] = _r(np.where(sub, Pm[i], np.nan), np.where(sub, T[j], np.nan))
    return S


def exchange(prep, kind, rng, W=None):
    """Reassign trials to sites. `free` permutes labels across the patient; `time_local` permutes
    only inside consecutive windows of W trials in acquisition order, so each trial keeps its time."""
    cs, trials = prep["cs"], prep["trials"]
    flat = np.concatenate(trials)
    owner = np.concatenate([np.full(len(t), i) for i, t in enumerate(trials)])
    if kind == "free":
        new_owner = rng.permutation(owner)
    else:
        order = np.argsort(cs.trial_onset_s[flat], kind="stable")
        new_owner = owner.copy()
        for a in range(0, len(order), W):
            w = order[a:a + W]
            new_owner[w] = rng.permutation(new_owner[w])
    return [flat[new_owner == i] for i in range(prep["n"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--subjects", type=int, default=0)
    ap.add_argument("--cache", default=str(ROOT / "data" / "cache_long_epoch_trials"))
    args = ap.parse_args()
    # The cache contract is checked on --cache, which this script reads instead of CCEP_PROCESSED.
    declare_path(args.cache, "cache_long_epoch_trials", script="trial_exchange.py")
    OUT.mkdir(parents=True, exist_ok=True)
    base = Path(args.cache)
    if not base.exists():
        raise SystemExit(f"{base} missing. Build it with CCEP_EMIT_TRIALS=1 first.")

    preps, t0 = [], time.time()
    for ds in L.DATASETS:
        for p in sorted((base / ds).glob("sub-*.npz")):
            key = f"{ds[-4:]}/{p.stem}"
            if key in DUP:
                continue
            pr = prepare(CCEPSubject.load(str(p)), key)
            if pr:
                preps.append(pr)
            if args.subjects and len(preps) >= args.subjects:
                break
        if args.subjects and len(preps) >= args.subjects:
            break
    print(f"  prepared {len(preps)} subjects in {time.time()-t0:.0f}s", flush=True)
    if not args.subjects and len(preps) < MIN_COHORT:
        raise SystemExit(f"REFUSING TO WRITE: prepared {len(preps)}, expected >= {MIN_COHORT}")

    # observed: the true assignment
    d_obs_per = [(_displacement(score(pr, pr["trials"])), pr["key"]) for pr in preps]
    d_obs_per = [(d, k) for d, k in d_obs_per if d is not None]
    d_obs = float(np.median([d for d, _ in d_obs_per]))

    med_trials = float(np.median([np.median([len(t) for t in pr["trials"]]) for pr in preps]))
    print(f"  observed cohort-median displacement {d_obs:+.4f}   "
          f"median trials/site {med_trials:.0f}", flush=True)

    schemes = {"free_exchange": ("free", None)}
    for mult in (2, 5):
        schemes[f"time_local_W{mult}x"] = ("time_local", max(2, int(round(mult * med_trials))))

    # Checkpoint, written every 25 draws. The permutation stream of each draw is keyed by its index
    # (`RNG.stream(f"draw{d}", ...)`); the stamp holds cohort size, draw count, d_obs and the schemes
    # with their windows, and a checkpoint whose stamp differs is discarded.
    ck = OUT / ".trial_exchange.ckpt.json"
    stamp = {"n_subjects": len(preps), "draws": args.draws, "d_obs": d_obs,
             "schemes": {k: list(v) for k, v in schemes.items()}}
    saved = {}
    if ck.exists():
        try:
            blob = json.loads(ck.read_text())
            if blob.get("stamp") == stamp:
                saved = blob.get("nulls", {})
                print(f"  [resume] {sum(len(v) for v in saved.values())} draws already done",
                      flush=True)
            else:
                print("  [checkpoint discarded: configuration differs]", flush=True)
        except Exception:
            saved = {}

    results = {}
    for name, (kind, W) in schemes.items():
        nulls = list(saved.get(name, []))
        for d in range(len(nulls), args.draws):
            rng = RNG.stream(f"draw{d}", "permute", name)
            vals = []
            for pr in preps:
                s = score(pr, exchange(pr, kind, rng, W))
                v = _displacement(s)
                if v is not None:
                    vals.append(v)
            if vals:
                nulls.append(float(np.median(vals)))
            if (d + 1) % 25 == 0:
                saved[name] = nulls
                ck.write_text(json.dumps({"stamp": stamp, "nulls": saved}))
                print(f"    [{name}] {d+1}/{args.draws} {time.time()-t0:.0f}s", flush=True)
        saved[name] = nulls
        ck.write_text(json.dumps({"stamp": stamp, "nulls": saved}))
        nulls = np.array(nulls)
        p_group = (1 + int((nulls >= d_obs).sum())) / (1 + len(nulls))
        p99 = float(np.percentile(nulls, 99)) if len(nulls) else None
        results[name] = {
            "W_trials": W, "n_draws": len(nulls),
            "d_null_p50": float(np.percentile(nulls, 50)) if len(nulls) else None,
            "d_null_p95": float(np.percentile(nulls, 95)) if len(nulls) else None,
            "d_null_p99": p99,
            "p_group": p_group,
            "margin": (d_obs - p99) if p99 is not None else None,
        }
        print(f"  {name:20s} p_group {p_group:.4f}  null p99 {p99:+.4f}  "
              f"margin {d_obs - p99:+.4f}", flush=True)

    # Most severe time-local scheme: highest p_group; ties (e.g. every scheme at 1/(1+N)) are broken
    # by the smallest margin.
    _tl = [k for k in results if k.startswith("time_local")]
    severe = max(_tl, key=lambda k: (results[k]["p_group"],
                                     -(results[k]["margin"] if results[k]["margin"] is not None
                                       else -1e9))) if _tl else None


    # trial_time_quality: trials stored out of acquisition order and onset near-ties (< 1 ms).
    # `exchange()` sorts by onset, so storage order does not matter, but a trial with a wrong onset
    # falls in the wrong window; these counts bound how many trials that could affect. Trials are
    # counted, not removed.
    n_out_of_order, n_near_ties, n_trials_seen, where = 0, 0, 0, []
    for pr in preps:
        c, tr = pr["cs"], pr["trials"]
        for i, idx in enumerate(tr):
            o = c.trial_onset_s[idx]
            n_trials_seen += len(o)
            k = int((np.diff(o) < 0).sum())
            t = int((np.diff(np.sort(o)) < 1e-3).sum())
            if k or t:
                n_out_of_order += k
                n_near_ties += t
                if len(where) < 20:
                    where.append({"subject": pr.get("key"), "site": int(i),
                                  "out_of_order": k, "near_ties_under_1ms": t})

    doc = {
        "trial_time_quality": {
            "n_trials": n_trials_seen,
            "n_stored_out_of_acquisition_order": n_out_of_order,
            "n_near_ties_under_1ms": n_near_ties,
            "sites": where,
            "_effect_on_the_null": ("exchange() sorts by onset, so storage order does not matter; a "
                                    "trial whose onset is wrong falls in the wrong window, and these "
                                    "counts bound how many trials that could be."),
        },
        "_design": {
            "adjudication": "group level: one draw applies one exchange to every patient and is "
                            "summarized as the cohort median displacement",
            "frozen_sel": "contact index sets depend only on the masks, which no trial exchange "
                          "changes, so they are drawn once and reused by every draw",
            "degradation_floor": DEGRADE_FLOOR,
        },
        "n_subjects": len(preps),
        "n_draws": args.draws,
        "draws_below_floor": bool(args.draws < DEGRADE_FLOOR),
        "median_trials_per_site": med_trials,
        "d_obs": d_obs,
        "per_subject_observed": {k: d for d, k in d_obs_per},
        "schemes": results,
        "most_severe": severe,
        "provenance": P.provenance(__file__, n_loaded=len(preps), n_scored=len(preps), cache=base),
    }
    (OUT / "TRIAL_EXCHANGE.json").write_text(json.dumps(doc, indent=2))
    ck.unlink(missing_ok=True)      # consumed on success, so a later run starts clean
    print(f"\n  most severe scheme: {severe}")
    if args.draws < DEGRADE_FLOOR:
        print(f"  note: {args.draws} draws is below the minimum of {DEGRADE_FLOOR}; "
              f"draws_below_floor is set.")
    print(f"\n-> {OUT / 'TRIAL_EXCHANGE.json'}")


if __name__ == "__main__":
    main()
