#!/bin/bash
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
eval "$(grep -E '^(export|unset) ' "$REPO/notebook/launch_run.sh")"
D=$REPO/trace_budget; OUT=$D/results; PY=$ICTEVAL_HOME/venv_main/bin/python; cd $D
$PY run_tb.py --variant notrace --seeds 42 43 44 --device cuda --out "$OUT" >> "$OUT/train_notrace.log" 2>&1
$PY run_tb.py --variant notrace --kfold 5 --seeds 42 --device cuda --out "$OUT" >> "$OUT/kfold_notrace.log" 2>&1
for S in 42 43 44; do [ -s $OUT/notrace/preds_seed$S.parquet ] || { echo MISSING seed $S; exit 1; }; done
[ -s $OUT/notrace/kfold5/oof_seed42.parquet ] || { echo MISSING oof; exit 1; }
echo "NOTRACE ALL DONE"
