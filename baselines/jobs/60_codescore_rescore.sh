#!/bin/bash
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
eval "$(grep -E '^(export|unset) ' "$REPO/notebook/launch_run.sh")"
cd $REPO/baselines
$ICTEVAL_HOME/venv_main/bin/python codescore_nl_score.py >> $ICTEVAL_WORK/logs/codescore_rescore.log 2>&1
