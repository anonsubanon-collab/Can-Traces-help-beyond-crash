#!/bin/bash
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
eval "$(grep -E '^(export|unset) ' "$REPO/notebook/launch_run.sh")"
OUT=$ICTEVAL_ROOT/baselines; B=$REPO/baselines; cd $B
IN=$(ls ${ICTEVAL_ROOT}_pre/rich_*_v3fresh.parquet | sed "s#${ICTEVAL_ROOT}_pre#${ICTEVAL_ROOT}#")
$ICTEVAL_HOME/venv_main/bin/python code_diting.py prepare --inputs $IN --prompts $OUT/cd_prompts_part1.jsonl
$ICTEVAL_HOME/venv_vllm/bin/python code_diting.py generate --model 7B --max-model-len 16384 --prompts $OUT/cd_prompts_part1.jsonl --out $OUT/cd7b_raw.jsonl
echo "CD_PART1_EXIT $?"
