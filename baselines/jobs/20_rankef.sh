#!/bin/bash
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
eval "$(grep -E '^(export|unset) ' "$REPO/notebook/launch_run.sh")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd $REPO/baselines
B=$ICTEVAL_ROOT/baselines; F=$B/folds; LOG=$ICTEVAL_WORK/logs/rankef.log
mkdir -p "$(dirname "$LOG")"
if [ ! -s $B/rankef.parquet ]; then
  echo "[$(date -u +%FT%TZ)] RankEF seeds 42 43 44 on splits.json" >> $LOG
  $ICTEVAL_HOME/venv_main/bin/python rankef.py --splits $B/splits.json --out $B/rankef.parquet \
    --device cuda --seeds 42 43 44 --batch-size 32 >> $LOG 2>&1
fi
for k in 0 1 2 3 4; do
  [ -s $F/rankef_fold$k.parquet ] && continue
  echo "[$(date -u +%FT%TZ)] RankEF fold $k seed 42" >> $LOG
  $ICTEVAL_HOME/venv_main/bin/python rankef.py --splits $F/splits_fold$k.json --split-report '' \
    --out $F/rankef_fold$k.parquet --device cuda --seeds 42 --batch-size 32 >> $LOG 2>&1
done
echo "RANKEF DONE" | tee -a $LOG
