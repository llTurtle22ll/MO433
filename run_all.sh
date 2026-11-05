#!/usr/bin/env bash
# Regenerates every table and figure from scratch:
#   bash run_all.sh configs/stl10.yaml            # full study (GPU)
#   bash run_all.sh configs/smoke.yaml            # CPU smoke test (~10 min)
# Every step is idempotent: finished trainings / cached features are skipped,
# interrupted trainings resume from their last checkpoint.
set -euo pipefail
CFG=${1:-configs/stl10.yaml}
SKIP_THROUGHPUT=${SKIP_THROUGHPUT:-0}
py() { python -m "mo433.$1" --config "$CFG" "${@:2}"; }

echo "== 1. data cache + labeled subsets (generated once)"
py make_subsets

echo "== 2. teacher sanity check (k-NN, embedding std, k-means NMI) — must pass"
py sanity --encoder D

if [ "$SKIP_THROUGHPUT" != "1" ]; then
  echo "== 3. throughput (loader / student step / teacher forward)"
  py throughput
fi

echo "== 4. trainings: main comparison (rows B and C), then the ablation"
py registry --main-only | while read -r ROW SIZE SEED FRAC; do
  py train --row "$ROW" --size "$SIZE" --seed "$SEED" < /dev/null
done
py registry --ablation-only | while read -r ROW SIZE SEED FRAC; do
  py train --row "$ROW" --size "$SIZE" --seed "$SEED" --set "train.data_frac=$FRAC" < /dev/null
done

echo "== 5. features (deterministic eval transform, all encoders A/B/C/D)"
py extract --all

echo "== 6. collapse check of every row-B run"
B_RUNS=$(python - "$CFG" <<'PY'
import sys
from mo433.config import load_config
from mo433.registry import all_encoders
print(" ".join(n for n in all_encoders(load_config(sys.argv[1])) if n.startswith("B-")))
PY
)
# shellcheck disable=SC2086
py sanity --encoder $B_RUNS || echo "WARNING: at least one row-B run failed the collapse check (see above)"

echo "== 7. probes: tune C/gamma once on B, freeze; then evaluate every encoder"
py probes tune
py probes evaluate
py probes diagnose
py probes project --method tsne

echo "== 8. model profile, tables, figures"
py profile_models
py analyze
py plots
echo "done: see $(python -c "import sys;from mo433.config import load_config;print(load_config(sys.argv[1])['paths']['results'])" "$CFG")"
