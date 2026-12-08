# ICT-Eval: do execution traces help beyond a crash detector?

Replication package for the negative-results study of ICT-Eval, a reference-free correctness predictor for
LLM-generated code that reads the task description, the code and execution traces on exposed tests.

It contains the code that produced the results in the paper and the results themselves.

## Layout

| Folder | Contents |
|---|---|
| `notebook/` | The pipeline notebook that generated the solutions, labels, crash flags, traces and the 27 LLM-judge outputs, and trained CodeScore-NL. `launch_run.sh` is the command that ran it, and `efficiency_output.txt` is the token table its efficiency cell printed. |
| `trace_budget/` | `run_tb.py` trains and scores ICT-Eval, the No-trace model and the all-tests variant (fixed split, three seeds, and 5-fold out of fold). |
| `baselines/` | LEVER, RankEF, OPENIA, CODE-DiTing and the CodeScore-NL scorer, with the job scripts that ran them (`jobs/`). |
| `timing/` | Standalone inference-time measurement for ICT-Eval. |
| `analysis/` | Statistical analysis scripts (see the mapping below). |
| `figures/` | Script and PDFs for the result figures. |
| `checks/` | BigCodeBench label agreement with the official evaluator for all 3,396 solutions, the LiveCodeBench crash-cause count, and the LiveCodeBench within-problem ranking check. |
| `results/` | Frozen analysis outputs, per-solution scores of every predictor, and timing results. |
| `docs/` | A one-page website that presents the study and its results. |
| `env/` | Package versions of the three Python environments and the hardware description. |

## Paper research questions and analysis scripts

The analysis scripts are numbered differently from the paper.

| Paper | Script | Results folder |
|---|---|---|
| RQ1, comparison with the crash detector | `analysis/rq1.py` | `results/rq1_vs_crash_detector/` |
| RQ1, what the trace adds (crash-gated comparison) | `analysis/rq2.py` | `results/rq1_trace_contribution/` |
| RQ1, upper bounds, minimum detectable effects, equivalence | `analysis/power.py` | `results/rq1_power_equivalence/` |
| RQ1, LEVER no-exec control | `analysis/lever_noexec_prelim.py` | `results/rq1_lever_noexec_control/` |
| RQ2, LiveCodeBench transfer and cost | `analysis/rq3.py` | `results/rq2_livecodebench_transfer_cost/`, `results/timing/` |
| RQ3, judges: backbone, scaffold, evidence | `analysis/rq4.py` | `results/rq3_judges/` |

Each results folder holds a long-format CSV with every estimate, interval and p-value, plus the log and summary
written by the script.

## Per-solution scores

`results/scores/` holds the score of every predictor for every solution:

- `icteval/{orig,notrace,alltests}/`: ICT-Eval, No-trace and all-tests predictions. `preds_seed*.parquet` are the
  fixed-split models (also scored on LiveCodeBench); `kfold5/oof_seed*.parquet` are the out-of-fold predictions.
  These files also carry the label (`label_full`) and the crash flag (`crashed`) of each solution.
- `baselines/`: LEVER, RankEF, OPENIA, CODE-DiTing and CodeScore-NL scores, the out-of-fold runs in `folds/`, and
  the task split in `splits.json`. `cd7b_raw.jsonl` and `cd1p5b_raw.jsonl` hold the token counts of the CODE-DiTing
  runs, and `openia_feats/` the description of the OPENIA features.
- `rows.parquet`: one row per solution with the label, the crash flag, the exposed-test pass rate and the
  LiveCodeBench difficulty tag.
- `judges/`: the outputs of the 27 judge configurations (3 backbones, 3 scaffolds, 3 evidence levels).

## Running

### Statistical analysis

The analysis scripts read the per-solution scores in `results/scores/` and need only `numpy`, `pandas`, `scipy` and
`scikit-learn`. Run them from the repository root. They write to `out/`, so the frozen tables in `results/` are left
untouched.

```bash
python analysis/rq1.py                    # results/rq1_vs_crash_detector/
python analysis/rq2.py                    # results/rq1_trace_contribution/
python analysis/power.py                  # results/rq1_power_equivalence/
python analysis/lever_noexec_prelim.py    # results/rq1_lever_noexec_control/
python analysis/rq3.py                    # results/rq2_livecodebench_transfer_cost/
python analysis/rq4.py                    # results/rq3_judges/
```

The scripts use a paired bootstrap over problems with the base seed 20261121 and 10,000 draws (2,000 in `rq4.py`),
which are the settings of the frozen tables. `--B` sets the number of draws and `--workers` the number of processes; `rq2.py` and
`rq3.py` also take `--smoke` for a quick run with 200 draws. Set `ICTEVAL_SCORES` to read the scores from another folder.

### Pipeline, training and baselines

These steps need a GPU and the three Python environments listed in `env/`. Locations are taken from the environment.

| Variable | Meaning | Default |
|---|---|---|
| `ICTEVAL_HOME` | Folder that holds the virtual environments (`venv_main`, `venv_vllm`, `venv_bcb`) and caches | `$HOME` |
| `ICTEVAL_ROOT` | Data folder the pipeline reads and writes | `$ICTEVAL_HOME/ICTEVAL` |
| `ICTEVAL_WORK` | Folder for the executed notebook and logs | `$ICTEVAL_HOME/icteval_work` |
| `ICTEVAL_OFFLINE` | `1` uses only the local Hugging Face cache, `0` downloads models and datasets | `1` |
| `ICTEVAL_REUSE_CKPT` | `1` reuses a trained checkpoint found in `ICTEVAL_ROOT`, `0` trains again | `1` |
| `HF_TOKEN` | Hugging Face token | the token saved by `huggingface-cli login` |

For a first run on a new machine set `ICTEVAL_OFFLINE=0` and `ICTEVAL_REUSE_CKPT=0`. The order is
`notebook/launch_run.sh` (solutions, labels, crash flags, traces and judges), then `trace_budget/run_all.sh` and
`trace_budget/run_notrace.sh` (ICT-Eval and its variants), then the scripts in `baselines/jobs/` in numeric order.
All models are open weights from Hugging Face.
