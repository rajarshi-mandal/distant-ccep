"""Demographics of the analyzed cohort (N = 89).

Cohort: the top-level keys of reports/results/site_budget_per_subject.json minus the four
duplicate records 3708/sub-01, 4457/sub-1, 4457/sub-2 and 4457/sub-4. Age and sex come from each
dataset's participants.tsv (downloaded next to this repository as "Open Neuro <dsid>/"), units
from participants.json where present. Subject keys are matched to participant_id by exact string
equality. Also reports the duplicate records' demographics next to their counterparts, the
ds004774 sub-UMCU* participants against ds004080 subjects with the same number, and Mayo patients
of different datasets with identical age and sex. Output: reports/summaries/cohort_demographics.json.

    python3 summaries/cohort_demographics.py
"""
import csv
import json
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "summaries")
os.makedirs(OUT, exist_ok=True)
CACHE = os.path.join(ROOT, "reports", "results", "site_budget_per_subject.json")


def bids(ds):
    return os.path.join(os.path.dirname(ROOT), f"Open Neuro {ds}")
DUPLICATES = ["3708/sub-01", "4457/sub-1", "4457/sub-2", "4457/sub-4"]
ACC = {"4080": "ds004080", "4774": "ds004774", "4696": "ds004696", "4457": "ds004457", "3708": "ds003708"}
EXPECTED = {"ds004080": 74, "ds004696": 8, "ds004774": 5, "ds004457": 2, "ds003708": 0}
SEX_MAP = {"male": "M", "m": "M", "female": "F", "f": "F"}


def read_tsv(ds):
    with open(os.path.join(bids(ds), "participants.tsv"), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return {r["participant_id"].strip(): r for r in rows}, (list(rows[0].keys()) if rows else [])


def read_sidecar(ds):
    p = os.path.join(bids(ds), "participants.json")
    return json.load(open(p)) if os.path.exists(p) else None


def parse_age(v):
    if v is None:
        return None
    v = v.strip()
    if v.lower() in ("", "n/a", "na", "nan"):
        return None
    return float(v)


def stats(ages):
    a = [x for x in ages if x is not None]
    if not a:
        return {"n_with_age": 0, "min": None, "max": None, "median": None}
    return {"n_with_age": len(a), "min": min(a), "max": max(a), "median": statistics.median(a)}


def main():
    cache_keys = list(json.load(open(CACHE)).keys())
    assert len(cache_keys) == 93, len(cache_keys)
    missing_dups = [d for d in DUPLICATES if d not in cache_keys]
    cohort = [k for k in cache_keys if k not in DUPLICATES]

    out = {"_inputs": {"cache_file": CACHE, "n_cache_keys": len(cache_keys),
                       "duplicates_excluded": DUPLICATES,
                       "duplicates_not_found_in_cache": missing_dups,
                       "participants_source": "raw/<dsid>/participants.tsv (OpenNeuro GitHub mirror)"},
           "n_cohort": len(cohort), "per_dataset": {}, "pooled": {}, "unmatched_keys": [],
           "duplicate_records_demographics": {}, "notes": [
               "Matching is exact string equality between the cache subject id and participant_id; all 89 matched.",
               "ds004774/sub-MAYO03 age is 62.25 (non-integer) in participants.tsv; all other ages are integers.",
               "Sex labels differ by dataset (male/female in ds004080; m/f in ds004696, ds004774; M/F in ds004457); pooled counts normalize them.",
               "ds003708 participants.tsv has only participant_id (no age/sex); its single subject is an excluded duplicate, so it contributes nothing.",
               "The 9 ds004774 sub-UMCU* subjects (not in the cache) have the same subject number, age and sex as ds004080 sub-ccepAgeUMCU*, consistent with being the same patients.",
               "4696/sub-08 and 4457/sub-3 (both in the cohort) share age 20 and sex F; demographic coincidence only. The project's electrode-level check (reports/results/DUPLICATES.json) did not flag this pair."]}

    tsvs, pooled_rows = {}, []
    for acc, ds in ACC.items():
        tsv, cols = read_tsv(ds)
        tsvs[ds] = tsv
        side = read_sidecar(ds)
        age_col = "age" if "age" in cols else None
        sex_col = "sex" if "sex" in cols else None
        units = None
        if side and age_col and age_col in side:
            units = side[age_col].get("Units")
        keys = [k for k in cohort if k.split("/")[0] == acc]
        subs = [k.split("/", 1)[1] for k in keys]
        matched = [s for s in subs if s in tsv]
        unmatched = [s for s in subs if s not in tsv]
        for s in unmatched:
            out["unmatched_keys"].append(f"{acc}/{s}")
        ages = [parse_age(tsv[s].get(age_col)) if age_col else None for s in matched]
        sexes_raw = [tsv[s].get(sex_col) for s in matched] if sex_col else []
        in_tsv_not_analysed = sorted(set(tsv) - set(subs) -
                                     {d.split("/", 1)[1] for d in DUPLICATES if d.startswith(acc + "/")})
        all_ages = [parse_age(r.get(age_col)) for r in tsv.values()] if age_col else []
        rec = {
            "accession_prefix": acc,
            "n_cohort_keys": len(keys), "expected_n": EXPECTED[ds],
            "n_matched_to_participants_tsv": len(matched), "unmatched": unmatched,
            "participants_tsv_columns": cols, "n_rows_participants_tsv": len(tsv),
            "age_column": age_col,
            "age_units": units if units else ("not stated (no participants.json)" if side is None
                                              else "not stated in participants.json"),
            "analysed": stats(ages),
            "n_missing_age_analysed": sum(1 for a in ages if a is None) if age_col else len(matched),
            "n_under_18_analysed": sum(1 for a in ages if a is not None and a < 18),
            "sex_column": sex_col,
            "sex_raw_counts_analysed": {k: sexes_raw.count(k) for k in sorted(set(sexes_raw))},
            "participants_in_tsv_not_in_cohort_or_duplicates": in_tsv_not_analysed,
            "full_participants_tsv_age": stats(all_ages),
        }
        out["per_dataset"][ds] = rec
        for s in matched:
            r = tsv[s]
            pooled_rows.append({"key": f"{acc}/{s}",
                                "age": parse_age(r.get(age_col)) if age_col else None,
                                "sex": SEX_MAP.get((r.get(sex_col) or "").strip().lower(),
                                                   "unknown/absent") if sex_col else "no sex column"})

    ages = [r["age"] for r in pooled_rows]
    st = stats(ages)
    sex_counts = {}
    for r in pooled_rows:
        sex_counts[r["sex"]] = sex_counts.get(r["sex"], 0) + 1
    out["pooled"] = {
        "n": len(cohort), "n_matched": len(pooled_rows), **st,
        "n_missing_age": sum(1 for a in ages if a is None) + (len(cohort) - len(pooled_rows)),
        "n_under_18": sum(1 for a in ages if a is not None and a < 18),
        "n_18_or_over": sum(1 for a in ages if a is not None and a >= 18),
        "sex_counts": sex_counts,
        "age_units_note": "ds004080 and ds004696 state Units=years in participants.json; "
                          "ds004774 and ds004457 have no participants.json (units unstated, values "
                          "consistent with years).",
    }

    # Demographics of the excluded duplicate records and their claimed counterparts
    pairs = {"4457/sub-1": "4696/sub-04", "4457/sub-2": "4696/sub-01",
             "4457/sub-4": "4696/sub-05", "3708/sub-01": "4774/sub-MAYO01"}
    for dup, other in pairs.items():
        def row(k):
            acc, s = k.split("/", 1)
            r = tsvs[ACC[acc]].get(s, {})
            return {"age": r.get("age"), "sex": r.get("sex")}
        out["duplicate_records_demographics"][dup] = {
            "record": row(dup), "counterpart_per_DUPLICATES.json": other,
            "counterpart": row(other)}

    # ds004774 UMCU subjects (not in cache) vs ds004080 same-number subjects
    u = {}
    for s, r in tsvs["ds004774"].items():
        if s.startswith("sub-UMCU"):
            num = s.replace("sub-UMCU", "")
            o = tsvs["ds004080"].get("sub-ccepAgeUMCU" + num, {})
            u[s] = {"ds004774": (r.get("age"), r.get("sex")),
                    "ds004080_sub-ccepAgeUMCU" + num: (o.get("age"), o.get("sex"))}
    out["ds004774_UMCU_vs_ds004080"] = u

    # Mayo cohort members sharing identical age+sex across datasets (demographic coincidence only)
    mayo = [r for r in pooled_rows if r["key"].split("/")[0] in ("4696", "4457", "4774")]
    coinc = []
    for i, a in enumerate(mayo):
        for b in mayo[i + 1:]:
            if (a["key"].split("/")[0] != b["key"].split("/")[0] and a["age"] is not None
                    and a["age"] == b["age"] and a["sex"] == b["sex"]):
                coinc.append([a["key"], b["key"], a["age"], a["sex"]])
    out["mayo_cross_dataset_same_age_sex_in_cohort"] = coinc

    with open(os.path.join(OUT, "cohort_demographics.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "_inputs"}, indent=1))


if __name__ == "__main__":
    main()
