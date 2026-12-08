#!/bin/bash
# Runs the pipeline notebook. Every location can be set from the environment:
#   ICTEVAL_HOME     folder that holds the virtual environments and caches (default: $HOME)
#   ICTEVAL_ROOT     data folder the notebook reads and writes (default: $ICTEVAL_HOME/ICTEVAL)
#   ICTEVAL_WORK     folder for the executed notebook and the log (default: $ICTEVAL_HOME/icteval_work)
#   ICTEVAL_OFFLINE  1 uses only the local Hugging Face cache, 0 downloads models and datasets (default: 1)
#   ICTEVAL_REUSE_CKPT  1 reuses a trained checkpoint found in ICTEVAL_ROOT, 0 trains again (default: 1)
#   HF_TOKEN         Hugging Face token (default: the token saved by `huggingface-cli login`)
set -e
export ICTEVAL_HOME=${ICTEVAL_HOME:-$HOME}
export ICTEVAL_ROOT=${ICTEVAL_ROOT:-$ICTEVAL_HOME/ICTEVAL}
export ICTEVAL_WORK=${ICTEVAL_WORK:-$ICTEVAL_HOME/icteval_work}
export ICTEVAL_GEN_DTYPE=bf16
export ICTEVAL_VLLM_PY=${ICTEVAL_VLLM_PY:-$ICTEVAL_HOME/venv_vllm/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export ICTEVAL_REUSE_CKPT=${ICTEVAL_REUSE_CKPT:-1}
export ICTEVAL_LABEL_WORKERS=${ICTEVAL_LABEL_WORKERS:-18}
export ICTEVAL_VLLM_UTIL=0.85
export ICTEVAL_R1_QUANT=fp8
export NLTK_DATA=${NLTK_DATA:-$ICTEVAL_HOME/nltk_data}
export ICTEVAL_BCB_PY=${ICTEVAL_BCB_PY:-$ICTEVAL_HOME/venv_bcb/bin/python}
export HF_TOKEN=${HF_TOKEN:-$(cat "$ICTEVAL_HOME/.cache/huggingface/token" 2>/dev/null || true)}
export ICTEVAL_OFFLINE=${ICTEVAL_OFFLINE:-1}
export HF_HUB_OFFLINE=$ICTEVAL_OFFLINE TRANSFORMERS_OFFLINE=$ICTEVAL_OFFLINE HF_DATASETS_OFFLINE=$ICTEVAL_OFFLINE
unset ICTEVAL_CLOSED_JUDGES
export CUDA_HOME=${CUDA_HOME:-$ICTEVAL_HOME/venv_vllm/lib/python3.12/site-packages/nvidia/cu13}
export PATH=$PATH:$CUDA_HOME/bin:$ICTEVAL_HOME/venv_vllm/bin
export VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CONFIG_HOME=$ICTEVAL_HOME/.xdgconfig
export MPLBACKEND=Agg
export ARROW_DEFAULT_MEMORY_POOL=system
NB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/ICTEval_ICPC_v3fresh.ipynb"
mkdir -p "$ICTEVAL_WORK/run" "$ICTEVAL_WORK/logs"
cd "$ICTEVAL_WORK/run"
"${ICTEVAL_MAIN_PY_BIN:-$ICTEVAL_HOME/venv_main/bin}/papermill" --log-output --kernel icteval-main \
  "$NB" "$ICTEVAL_WORK/run/run_icpc.ipynb" > "$ICTEVAL_WORK/logs/run.log" 2>&1
