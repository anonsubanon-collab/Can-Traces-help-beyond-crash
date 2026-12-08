#!/bin/bash
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ICTEVAL_HOME=${ICTEVAL_HOME:-$HOME}
export ICTEVAL_ROOT=${ICTEVAL_ROOT:-$ICTEVAL_HOME/ICTEVAL}
export ICTEVAL_GEN_DTYPE=bf16
export ICTEVAL_VLLM_PY=$ICTEVAL_HOME/venv_vllm/bin/python
export ICTEVAL_REUSE_CKPT=0
export ICTEVAL_LABEL_WORKERS=18
export ICTEVAL_VLLM_UTIL=0.90
export ICTEVAL_R1_QUANT=fp8
export NLTK_DATA=$ICTEVAL_HOME/nltk_data
export ICTEVAL_BCB_PY=$ICTEVAL_HOME/venv_bcb/bin/python
export HF_TOKEN=${HF_TOKEN:-$(cat "$ICTEVAL_HOME/.cache/huggingface/token" 2>/dev/null || true)}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export CUDA_HOME=$ICTEVAL_HOME/venv_vllm/lib/python3.12/site-packages/nvidia/cu13
export PATH=$PATH:$CUDA_HOME/bin:$ICTEVAL_HOME/venv_vllm/bin
export VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CONFIG_HOME=$ICTEVAL_HOME/.xdgconfig
export MPLBACKEND=Agg
export ARROW_DEFAULT_MEMORY_POOL=system

D=$REPO/trace_budget
OUT=${OUT:-$D/results}
PY=$ICTEVAL_HOME/venv_main/bin/python
SEEDS="42 43 44"
mkdir -p "$OUT"
cd "$D"

$PY run_tb.py --stats-only --out "$OUT" 2>&1 | tee "$OUT/stats.log"

CK="$ICTEVAL_ROOT/C_unix+unix_ft_NLcode__trace_Huma+MBPP+BigC|Dee+Lla+Qwe_v3fresh.pt"
if [ -f "$CK" ] && [ ! -f "$OUT/verify_ckpt.json" ]; then
  $PY run_tb.py --variant orig --device cuda --verify-ckpt "$CK" --out "$OUT" 2>&1 | tee "$OUT/verify.log"
fi

KFOLD=5; KSEED=42
run_variant(){ local V=$1; local BUD=$( [ $V = alltests ] && echo "--trc-budget 510" || true )
  $PY run_tb.py --variant $V --seeds $SEEDS --device cuda $BUD --out "$OUT" >> "$OUT/train_$V.log" 2>&1 &&
  $PY run_tb.py --variant $V --kfold $KFOLD --seeds $KSEED --device cuda $BUD --out "$OUT" >> "$OUT/kfold_$V.log" 2>&1; }
run_variant orig & P1=$!; run_variant alltests & P2=$!
R1=0; wait $P1 || R1=$?; R2=0; wait $P2 || R2=$?   # (set -e safe)
[ $R1 -eq 0 ] && [ $R2 -eq 0 ] || { echo "VARIANT FAILED orig=$R1 alltests=$R2"; exit 1; }

for V in orig alltests; do
  for S in $SEEDS; do
    for F in "$OUT/$V/preds_seed$S.parquet" "$OUT/$V/metrics_seed$S.json"; do
      [ -s "$F" ] || { echo "MISSING $F"; exit 1; }
    done
  done
  for F in oof_seed$KSEED.parquet lcb_seed$KSEED.parquet metrics_seed$KSEED.json; do
    [ -s "$OUT/$V/kfold$KFOLD/$F" ] || { echo "MISSING $OUT/$V/kfold$KFOLD/$F"; exit 1; }
  done
  for K in $(seq 0 $((KFOLD - 1))); do
    for F in "$OUT/$V/kfold$KFOLD/fold${K}_seed$KSEED.parquet" "$OUT/$V/kfold$KFOLD/fold${K}_seed$KSEED.json"; do
      [ -s "$F" ] || { echo "MISSING $F"; exit 1; }
    done
  done
done
echo "ALL DONE: $OUT"
