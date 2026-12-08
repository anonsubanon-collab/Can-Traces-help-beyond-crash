#!/bin/bash
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
eval "$(grep -E '^(export|unset) ' "$REPO/notebook/launch_run.sh")"
cd $REPO/baselines; F=$ICTEVAL_ROOT/baselines/folds
for k in 0 1 2 3 4; do
  [ -s $F/lever_noexec_fold$k.parquet ] && continue
  $ICTEVAL_HOME/venv_main/bin/python lever.py --no-exec --splits $F/splits_fold$k.json --split-report '' \
    --out $F/lever_noexec_fold$k.parquet --device cuda --seeds 42 >> $ICTEVAL_WORK/logs/lever_noexec_oof.log 2>&1
done
echo "LEVER NO-EXEC OOF DONE"
