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

while pgrep -f "[p]apermill.*ICTEval_ICPC" >/dev/null; do sleep 120; done
for g in Llama Qwen; do [ -s "$FEATS/$g.npy" ] || { echo "missing $g features (run 40_openia.sh)" >> "$LOG"; exit 1; }; done
for g in DeepSeek; do
  if [ -s "$FEATS/$g.npy" ] && [ -s "$FEATS/$g.meta.json" ] && [ -s "$FEATS/$g.index.parquet" ]; then
    echo "$(date -u +%FT%TZ) features $g exist, skipping" >> "$LOG"; continue
  fi
  echo "$(date -u +%FT%TZ) extract $g" >> "$LOG"
  $PY openia.py extract --gen "$g" --device cuda --dtype bf16 --feats-dir "$FEATS" --wait-hours 6 >> "$LOG" 2>&1
done

if [ ! -s "$B/openia.parquet" ]; then
  echo "$(date -u +%FT%TZ) probes: seeds 42 43 44 on splits.json" >> "$LOG"
  $PY openia.py train --splits "$B/splits.json" --feats-dir "$FEATS" --out "$B/openia.parquet" \
    --seeds 42 43 44 >> "$LOG" 2>&1
fi
for k in 0 1 2 3 4; do
  [ -s "$F/openia_fold$k.parquet" ] && continue
  echo "$(date -u +%FT%TZ) probes: fold $k seed 42" >> "$LOG"
  $PY openia.py train --splits "$F/splits_fold$k.json" --split-report '' --feats-dir "$FEATS" \
    --out "$F/openia_fold$k.parquet" --seeds 42 >> "$LOG" 2>&1
done
echo "$(date -u +%FT%TZ) OPENIA DONE" >> "$LOG"
echo "OPENIA DONE"
