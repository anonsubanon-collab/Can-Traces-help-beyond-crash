#!/bin/bash
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
eval "$(grep -E '^(export|unset) ' "$REPO/notebook/launch_run.sh")"
cd $REPO/baselines
B=$ICTEVAL_ROOT/baselines; F=$B/folds; FEATS=$B/openia_feats
LOG=$ICTEVAL_WORK/logs/openia.log
PY=$ICTEVAL_HOME/venv_main/bin/python
mkdir -p "$FEATS" "$F" "$(dirname "$LOG")"
echo "=== $(date -u +%FT%TZ) OPENIA job start" >> "$LOG"

for g in Llama Qwen; do
  if [ -s "$FEATS/$g.npy" ] && [ -s "$FEATS/$g.meta.json" ] && [ -s "$FEATS/$g.index.parquet" ]; then
    echo "$(date -u +%FT%TZ) features $g exist, skipping" >> "$LOG"; continue
  fi
  echo "$(date -u +%FT%TZ) extract $g" >> "$LOG"
  $PY openia.py extract --gen "$g" --device cuda --dtype bf16 --feats-dir "$FEATS" --wait-hours 6 >> "$LOG" 2>&1
done
echo "OPENIA small-generator features DONE"
