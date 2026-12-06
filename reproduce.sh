#!/usr/bin/env bash
# Every result and figure of the paper, from the public OpenNeuro recordings.
#
# Raw recordings are downloaded next to this repository ("../Open Neuro <dataset>", ~150 GB; needs the
# AWS CLI, no account), per-recording caches are built in data/, results are written to reports/ and
# figures to reports/figs/. The analyses take several days of single-core CPU time.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
BIDS=..

# ---- 1. recordings ---------------------------------------------------------------------------------
$PY scripts/fetch_ds004080_subset.py 74          # the largest stimulation run of each ds004080 patient
for ds in ds004080 ds004774 ds004696 ds004457 ds003708; do
  mkdir -p "$BIDS/Open Neuro $ds"
  aws s3 cp --no-sign-request "s3://openneuro.org/$ds/participants.tsv" "$BIDS/Open Neuro $ds/"
  aws s3 cp --no-sign-request "s3://openneuro.org/$ds/participants.json" "$BIDS/Open Neuro $ds/" || true
done

subjects() {
  case $1 in
    ds004774) echo sub-MAYO01 sub-MAYO02 sub-MAYO03 sub-MAYO04 sub-MAYO05 ;;
    ds004696) echo sub-01 sub-02 sub-03 sub-04 sub-05 sub-06 sub-07 sub-08 ;;
    ds004457) echo sub-1 sub-2 sub-3 sub-4 sub-5 ;;
    ds003708) echo sub-01 ;;
    ds004080) ls "$BIDS/Open Neuro ds004080" | grep '^sub-' ;;
  esac
}
DATASETS="ds004774 ds004696 ds004457 ds003708 ds004080"

# ---- 2. caches (one per preprocessing variant; the Mayo recordings are fetched on first build) ---------
build() {   # build <cache> [VAR=value ...]
  local cache=$1; shift
  for ds in $DATASETS; do
    env "$@" CCEP_PROCESSED="$PWD/data/$cache" $PY scripts/build_ccep.py "$ds" $(subjects "$ds")
  done
}
build cache_main
build cache_long_epoch CCEP_EPOCH=-1.0,1.0
build cache_long_epoch_trials CCEP_EPOCH=-1.0,1.0 CCEP_EMIT_TRIALS=1
build cache_n1_15ms CCEP_N1_WIN=0.015,0.100
build cache_n1_20ms CCEP_N1_WIN=0.020,0.100
build cache_ref_bipolar CCEP_REF=bipolar
build cache_ref_car_excl CCEP_REF=car_excl

for ds in $DATASETS; do
  for sub in $(subjects "$ds"); do
    $PY analysis/extract_trials.py "$ds" "$sub"
    $PY analysis/extract_trials.py "$ds" "$sub" --avgbsd
    CCEP_EPOCH=-1.0,1.0 $PY analysis/extract_trials.py "$ds" "$sub" --prestim
  done
done

export CCEP_PROCESSED="$PWD/data/cache_main"   # the analysis cache unless a step names another

# ---- 3. cohort: re-released recordings ---------------------------------------------------------------
$PY analysis/duplicates.py
mkdir -p reports/results
$PY - <<'EOF'
import json
d = json.load(open("reports/results/DUPLICATES.json"))
dropped = sorted(d["claimed_duplicates"])
assert d["n_flagged_not_already_dropped"] == 0 and not d["claimed_drops_with_no_supporting_pair"], d["summary"]
json.dump({"N93": 93, "N89": 93 - len(dropped), "dropped": dropped}, open("reports/results/dedup.json", "w"), indent=1)
EOF

# ---- 4. reliability, decoding and their controls (count-equalized decoders: 50 subsampling draws) ----------
MAIN="CCEP_PROCESSED=$PWD/data/cache_main CCEP_CE_DRAWS=50"
LONG="CCEP_PROCESSED=$PWD/data/cache_long_epoch CCEP_CE_DRAWS=50"
env $MAIN $PY analysis/split_half_reliability.py
env $MAIN $PY analysis/site_decoding.py
env $MAIN $PY analysis/block_null.py
env $MAIN $PY analysis/decoding_floors.py
env $MAIN $PY analysis/cross_patient_floor.py
env $MAIN $PY analysis/model_ladder.py
env $MAIN $PY analysis/reliability_ceiling.py
env $MAIN $PY analysis/decoder_example.py
env $LONG $PY analysis/prestimulus_decoding.py
env $LONG $PY analysis/site_budget.py
CCEP_PROCESSED="$PWD/data/cache_long_epoch" $PY analysis/contact_audit.py
CCEP_PROCESSED="$PWD/data/cache_long_epoch" CCEP_CE_DRAWS=1 $PY analysis/reference_schemes.py --tag asis
CCEP_PROCESSED="$PWD/data/cache_ref_bipolar" CCEP_CE_DRAWS=1 $PY analysis/reference_schemes.py --tag bipolar
CCEP_PROCESSED="$PWD/data/cache_ref_car_excl" CCEP_CE_DRAWS=1 $PY analysis/reference_schemes.py --tag car_excl
$PY analysis/reference_schemes.py --merge

# ---- 5. model comparison and nulls ----------------------------------------------------------------------
$PY analysis/tuning_budget.py
$PY analysis/model_comparison.py --equalised 0
$PY analysis/model_comparison.py --equalised 1
$PY analysis/mask_composition.py --draws 200
$PY analysis/trial_exchange.py --draws 500
$PY analysis/seed_stability.py --draws 50

# ---- 6. artifact, polarity, decoding variants and blocked evaluation ------------------------------------
$PY analysis/artifact_controls.py
$PY analysis/artifact_twins.py
$PY analysis/trial_exchange_no_self.py
$PY analysis/residualized_decoder.py
$PY analysis/restricted_contacts.py
$PY analysis/leave_two_out_decoder.py
$PY analysis/polarity_shares.py
$PY analysis/controls_unscored_excluded.py
$PY analysis/count_matched.py
$PY analysis/prestimulus_leave_two_out.py
CCEP_EQUALIZED=1 $PY analysis/blocked_cv.py
CCEP_EQUALIZED=0 $PY analysis/blocked_cv.py
$PY analysis/bipolar_comparison.py
$PY analysis/inner_blocked_cv.py
CCEP_EQUALIZED=0 $PY analysis/inner_blocked_cv.py
CCEP_EQUALIZED=0 CCEP_CACHE=cache_ref_bipolar $PY analysis/inner_blocked_cv.py
$PY analysis/bipolar_vs_mean.py
$PY analysis/distant_tuning.py
CCEP_CACHE=cache_ref_bipolar $PY analysis/distant_tuning.py
$PY analysis/distance_matched.py
$PY analysis/distance_matched_tuned.py
$PY analysis/operator_variants.py
$PY analysis/interpolation_parts.py
$PY analysis/oracle_bracket.py
$PY analysis/reference_cohorts.py
$PY analysis/cohort_ledger.py

# ---- 7. summaries ---------------------------------------------------------------------------------------
$PY summaries/polarity_twins.py
$PY summaries/cohort_demographics.py
$PY summaries/blocked_cv_summary.py
$PY summaries/unequalized_budget.py
$PY summaries/sensitivity.py
$PY summaries/si_aggregates.py

# ---- 8. figures -----------------------------------------------------------------------------------------
EXAMPLE=$(dirname "$(find "$BIDS/Open Neuro ds004080/sub-ccepAgeUMCU14" -name '*_ieeg.vhdr' | head -1)")
$PY figures/example_patient.py "$EXAMPLE"
$PY figures/example_trials.py "$EXAMPLE"
$PY figures/brain_render.py
for f in figure1 figure2 figure3 figure4 supp_figure1 supp_figure2 supp_figure3; do
  (cd figures && $PY $f.py)
done
