#!/bin/bash
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
eval "$(grep -E '^(export|unset) ' "$REPO/notebook/launch_run.sh")"
OUT=$ICTEVAL_ROOT/baselines; cd $REPO/baselines
IN=$(ls $ICTEVAL_ROOT/rich_*_v3fresh.parquet)
echo "inputs: $IN"
$ICTEVAL_HOME/venv_main/bin/python code_diting.py prepare --inputs $IN --prompts $OUT/cd_prompts_part2.jsonl
$ICTEVAL_HOME/venv_vllm/bin/python code_diting.py generate --model 7B --max-model-len 16384 --chunk 256 --prompts $OUT/cd_prompts_part2.jsonl --out $OUT/cd7b_raw.jsonl
echo "CD7B_PART2_EXIT $?"
$ICTEVAL_HOME/venv_vllm/bin/python code_diting.py generate --model 1.5B --max-model-len 16384 --chunk 256 --prompts $OUT/cd_prompts_part2.jsonl --out $OUT/cd1p5b_raw.jsonl
echo "CD1P5B_PART2_EXIT $?"
