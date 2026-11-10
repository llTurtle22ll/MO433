#!/usr/bin/env bash
# Extra experiments (spec Section 9, stretch goals) and report material, AFTER run_all.sh:
#   bash run_extras.sh configs/stl10.yaml
#   EXTRAS="sizes epochs" bash run_extras.sh configs/eurosat.yaml   # a subset
#   bash run_extras.sh configs/smoke.yaml                           # CPU smoke test
# Idempotent like run_all.sh: finished trainings, features and probes are skipped.
set -euo pipefail
CFG=${1:-configs/stl10.yaml}
EXTRAS=${EXTRAS:-sizes epochs patch mae}
py() { python -m "mo433.$1" --config "$CFG" "${@:2}"; }
RES=$(python -c "import sys;from mo433.config import load_config;print(load_config(sys.argv[1])['paths']['results'])" "$CFG")
[ -f "$RES/probe_hparams.json" ] || { echo "run run_all.sh $CFG first (frozen probe hyper-parameters missing)"; exit 1; }
mkdir -p "$RES/extras" "$RES/report"

echo "== 1. model profile: extra sizes and teachers (GPU), CPU latency with 1 and 16 threads"
[ -f "$RES/extras/model_profile_extras.csv" ] || py profile_models --extras --out "$RES/extras/model_profile_extras.csv"
for T in 1 16; do
  [ -f "$RES/report/model_profile_cpu_t$T.csv" ] || py profile_models --extras --device cpu --threads "$T" \
      --set eval.latency_batch=64 eval.latency_warmup=3 eval.latency_iters=10 --out "$RES/report/model_profile_cpu_t$T.csv"
done

for EXTRA in $EXTRAS; do
  echo "== 2. extra '$EXTRA': trainings"
  if [ "$EXTRA" = mae ]; then
    py sanity --encoder D-mae   # the second teacher must pass the same check as D
  fi
  py extras plan --extra "$EXTRA" | while read -r ROW SIZE SEED SETS; do
    # shellcheck disable=SC2086
    py train --row "$ROW" --size "$SIZE" --seed "$SEED" --set $SETS < /dev/null
  done
  echo "== 3. extra '$EXTRA': features, collapse check of row B, probes, diagnostics"
  py extras evaluate --extra "$EXTRA"
done

echo "== 4. tables and figures of the extras; CKA, per-class accuracy, CPU latency"
py extras report
py compare
echo "done: see $RES/extras/ and $RES/report/"
