#!/bin/bash
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
eval "$(grep -E '^(export|unset) ' "$REPO/notebook/launch_run.sh")"
D=$REPO/trace_budget; OUT=$D/results; PY=$ICTEVAL_HOME/venv_main/bin/python; cd $D
while ! [ -s $OUT/notrace/kfold5/oof_seed42.parquet ]; do sleep 120; done
for V in notrace orig alltests; do
  $PY run_tb.py --variant $V --kfold 5 --seeds 43 44 --device cuda --out "$OUT" >> "$OUT/kfold_${V}_s4344.log" 2>&1
  for S in 43 44; do [ -s $OUT/$V/kfold5/oof_seed$S.parquet ] || { echo "MISSING $V oof seed $S"; exit 1; }; done
done
echo "OOF SEEDS 43/44 ALL DONE"
