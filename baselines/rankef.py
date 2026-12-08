#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C
import lever as L

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DEFAULT_BACKBONE = "Salesforce/codet5p-770m"
LAMBDA = 0.9
LR = 1e-4
EPOCHS = 5
BATCH_SIZE = 256
WEIGHT_DECAY = 0.05
WARMUP_FRAC = 0.05
GRAD_CLIP = 1.0
MAX_SRC_LEN = 1024
MAX_TGT_LEN = 150
HEAD_HIDDEN = 128
NUM_LABELS = 3
CLASS_NAMES = ("Correct", "Execution Error", "Intent Error")
CLS_TAG, GEN_TAG = "<CLASSIFICATION>", "<GENERATION>"
EXTRA_IDS = [f"<extra_id_{i}>" for i in range(99, -1, -1)]


def input_segments(row, task: str) -> List[str]:
    tag, tail = (CLS_TAG, "\nResult:\n") if task == "cls" else (GEN_TAG, "\nEVAL_MESSAGE:\n")
    return [tag + "\nQUESTION:\n", str(row.get("docstring") or ""), "\nCODE:\n", str(row.get("code") or ""), tail]


def encode_input(tok, segs: List[str], max_len: int, mode: str = "balanced",
                 nl_cap: Optional[int] = None) -> Tuple[List[int], bool]:
    ids = tok("".join(segs), add_special_tokens=True)["input_ids"]
    if len(ids) <= max_len:
        return ids, False
    if mode == "repo":
        return ids[:max_len], True
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    eos = [tok.eos_token_id] if tok.eos_token_id is not None else []
    h, q, m, c, t = (tok(s, add_special_tokens=False)["input_ids"] for s in segs)
    budget = max_len - len(bos) - len(eos) - len(h) - len(m) - len(t)
    if budget <= 0:
        return ids[:max_len], True
    cap = nl_cap if nl_cap is not None else (max_len * 3) // 8
    nq = min(len(q), cap, budget)
    nc = min(len(c), budget - nq)
    nq = min(len(q), nq + (budget - nq - nc))
    return bos + h + q[:nq] + m + c[:nc] + t + eos, True


TRACING_FAILED = "ERROR: tracing failed"


def _exposed_traces(row) -> List[str]:
    try:
        traces = json.loads(row["traces_json"]) if row.get("traces_json") else None
    except Exception:
        traces = None
    if row["benchmark"] == "BigCodeBench":
        return [traces[0] if traces else row.get("trace")]
    return list(traces) if traces else [row.get("trace")]


def _raise_line(trace: str, etype: str) -> Optional[int]:
    m = re.search(r"^EXC:[^\n]*?:L(\d+):" + re.escape(etype) + r"\s*$", str(trace or ""), re.M)
    return int(m.group(1)) if m else None


def observed_behaviour(row) -> Dict:
    results = L.exec_results(row)
    traces = _exposed_traces(row)
    real = [r for r in results if r != TRACING_FAILED]
    errs = [r for r in real if r.startswith("ERROR: ")]
    out = dict(results=results, n_results=len(results), n_errors=len(errs), crashed=bool(errs),
               etype=None, line_no=None, line_code=None, outputs=[r for r in real if not r.startswith("ERROR: ")])
    if errs:
        e = errs[0][len("ERROR: "):]
        out["etype"] = "TimeoutException" if e == "Time out" else e
        if e != "Time out":
            tr = traces[results.index(errs[0])] if len(traces) == len(results) else traces[0]
            ln = _raise_line(tr, e)
            lines = str(row.get("code") or "").split("\n")
            if ln is not None and 1 <= ln <= len(lines):
                out["line_no"], out["line_code"] = ln, lines[ln - 1]
    return out


def feedback_class(label: int, obs: Dict) -> int:
    if int(label) == 1:
        return 0
    return 1 if obs["crashed"] else 2


def feedback_text(cls: int, obs: Dict, max_outputs: int = 3, max_chars: int = 60) -> str:
    if cls == 0:
        return "This code is correct.\nResult:\nCorrect(0)"
    n, k = obs["n_results"], obs["n_errors"]
    if cls == 1:
        et = obs["etype"]
        where = (f"There is an error in the code at line {obs['line_no']}:{obs['line_code']}"
                 if obs["line_no"] is not None else "There is an error in the code.")
        msg = (f"Time out on {k} of {n} exposed inputs" if et == "TimeoutException"
               else f"{et} raised on {k} of {n} exposed inputs")
        return f"{where}\nError_Message:\n{msg}\nError_TYPE:\n{et}\nResult:\nExecution Error(1)"
    outs = [o[:max_chars] for o in obs["outputs"][:max_outputs]]
    msg = ("Got " + "; ".join(outs)) if outs else "Got no observable output"
    return f"This code is wrong.\nError_Message:\n{msg}\nError_TYPE:\nOutputMismatch\nResult:\nIntent Error(2)"


def load_tokenizer(backbone: str):
    from transformers import AutoTokenizer, RobertaTokenizer
    try:
        tok = AutoTokenizer.from_pretrained(backbone)
    except TypeError:
        tok = RobertaTokenizer.from_pretrained(backbone, additional_special_tokens=EXTRA_IDS)
    tok.model_max_length = 10 ** 9
    return tok


def build_model(backbone: str, device: str, grad_ckpt: bool):
    import torch
    from torch import nn
    from transformers import T5ForConditionalGeneration

    class RankEFModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.t5 = T5ForConditionalGeneration.from_pretrained(backbone, dtype=torch.float32)
            self.t5.config.use_cache = False
            d = self.t5.config.d_model
            self.class_head = nn.Sequential(nn.Linear(d, HEAD_HIDDEN), nn.ReLU(), nn.Linear(HEAD_HIDDEN, NUM_LABELS))

        def cls_logits(self, ids, att):
            h = self.t5.encoder(input_ids=ids, attention_mask=att).last_hidden_state
            return self.class_head(h[:, 0, :]).float()

        def gen_token_ce(self, ids, att, labels):
            dec = self.t5._shift_right(labels)
            lg = self.t5(input_ids=ids, attention_mask=att, decoder_input_ids=dec).logits.float()
            ce = torch.nn.functional.cross_entropy(lg.transpose(1, 2), labels, ignore_index=-100, reduction="none")
            n = (labels != -100).sum(1).clamp(min=1)
            return ce.sum(1) / n

    m = RankEFModel()
    if grad_ckpt:
        m.t5.gradient_checkpointing_enable()
    return m.to(device)


def _pad(seqs: List[List[int]], pad_id: int, device):
    import torch
    Lm = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), Lm), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), Lm), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long); att[i, :len(s)] = 1
    return ids.to(device), att.to(device)


def score_rows(model, enc: List[Optional[List[int]]], pad_id, device, amp_dtype, batch_size: int = 32) -> np.ndarray:
    import torch
    model.eval()
    out = np.full(len(enc), np.nan)
    idx = [i for i, e in enumerate(enc) if e is not None]
    idx.sort(key=lambda i: (len(enc[i]), i))
    with torch.no_grad():
        for s in range(0, len(idx), batch_size):
            b = idx[s:s + batch_size]
            ids, att = _pad([enc[i] for i in b], pad_id, device)
            with torch.autocast(device_type=ids.device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                lg = model.cls_logits(ids, att)
            out[b] = torch.softmax(lg.float(), dim=1)[:, 0].cpu().numpy()
    return out


def _param_groups(model, wd: float):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if ("bias" in n or "layer_norm" in n or "LayerNorm" in n) else decay).append(p)
    return [dict(params=decay, weight_decay=wd), dict(params=no_decay, weight_decay=0.0)]


def train_one_seed(seed: int, df: pd.DataFrame, cls_enc, gen_enc, gen_lab, ycls, tok, a, log) -> Dict:
    import torch
    from transformers import get_constant_schedule_with_warmup
    C.set_all_seeds(seed, deterministic=True, warn_only=a.determinism_warn_only)
    device = a.device
    amp = {"bf16": torch.bfloat16, "fp32": None}[a.precision] if device != "cpu" else None
    model = build_model(a.backbone, device, a.grad_ckpt)
    pad_id = tok.pad_token_id

    lab = df[C.LABEL_COL].astype(int).values
    tr_idx = np.array([i for i in range(len(df)) if df.split.values[i] == "train" and gen_lab[i] is not None
                       and cls_enc[i] is not None], dtype=int)
    va_mask = (df.split.values == "val")
    rng = np.random.RandomState(seed)
    B = a.batch_size
    steps_per_epoch = max(1, len(tr_idx) // B)
    total_steps = steps_per_epoch * a.epochs
    warmup = a.warmup if a.warmup is not None else int(math.ceil(a.warmup_frac * total_steps))
    opt = torch.optim.AdamW(_param_groups(model, a.weight_decay), lr=a.lr, betas=(0.9, 0.999), eps=1e-8)
    sch = get_constant_schedule_with_warmup(opt, num_warmup_steps=min(warmup, total_steps))
    log(f"[seed {seed}] train rows={len(tr_idx)} (classes {np.bincount(ycls[tr_idx], minlength=3).tolist()}) "
        f"val rows={int(va_mask.sum())} batch={B} steps/epoch={steps_per_epoch} total={total_steps} warmup={warmup}")

    def val_tau():
        s = score_rows(model, [cls_enc[i] if va_mask[i] else None for i in range(len(cls_enc))], pad_id,
                       device, amp, a.eval_batch_size)
        return C.per_problem_kendall(df[va_mask].assign(score=s[va_mask]), "score")[0]

    best = dict(tau=-np.inf, epoch=0, step=0, state=None)
    hist = []
    step = 0
    lam = a.lam
    for ep in range(1, a.epochs + 1):
        model.train()
        order = tr_idx[rng.permutation(len(tr_idx))]
        sums = dict(loss=0.0, cls=0.0, gen=0.0)
        for s0 in range(steps_per_epoch):
            batch = order[s0 * B:(s0 + 1) * B] if len(order) >= B else order
            opt.zero_grad(set_to_none=True)
            for m0 in range(0, len(batch), a.micro_batch):
                mb = batch[m0:m0 + a.micro_batch]
                ids, att = _pad([cls_enc[i] for i in mb], pad_id, device)
                gids, gatt = _pad([gen_enc[i] for i in mb], pad_id, device)
                glab, _ = _pad([gen_lab[i] for i in mb], -100, device)
                y = torch.tensor(ycls[mb], dtype=torch.long, device=device)
                with torch.autocast(device_type=ids.device.type, dtype=amp, enabled=amp is not None):
                    lc = torch.nn.functional.cross_entropy(model.cls_logits(ids, att), y, reduction="none")
                    lg = model.gen_token_ce(gids, gatt, glab)
                loss = ((1 - lam) * lc + lam * lg).sum() / len(batch)
                loss.backward()
                sums["loss"] += float(loss.detach()); sums["cls"] += float(lc.detach().sum()) / len(batch)
                sums["gen"] += float(lg.detach().sum()) / len(batch)
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
            opt.step(); sch.step(); step += 1
        tau = val_tau()
        h = dict(seed=seed, epoch=ep, step=step, val_tau=tau, **{f"train_{k}": v / steps_per_epoch for k, v in sums.items()})
        hist.append(h)
        log(f"[seed {seed}] epoch {ep} step {step} loss {h['train_loss']:.4f} (cls {h['train_cls']:.4f} "
            f"gen {h['train_gen']:.4f}) val_tau {tau:.4f}")
        if np.isfinite(tau) and tau > best["tau"]:
            best.update(tau=tau, epoch=ep, step=step,
                        state={k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()})
    if best["state"] is None:
        best.update(epoch=a.epochs, step=step, tau=float("nan"),
                    state={k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()})
    model.load_state_dict(best["state"])
    scores = score_rows(model, cls_enc, pad_id, device, amp, a.eval_batch_size)
    thr = C.youden_threshold(scores[va_mask], lab[va_mask])
    if a.save_ckpt_dir:
        p = os.path.join(a.save_ckpt_dir, f"rankef_seed{seed}")
        os.makedirs(p, exist_ok=True)
        model.t5.save_pretrained(p); tok.save_pretrained(p)
        torch.save(model.class_head.state_dict(), os.path.join(p, "class_head.pt"))
    peak = torch.cuda.max_memory_allocated() / 2**30 if device != "cpu" and torch.cuda.is_available() else float("nan")
    del model, opt, sch, best["state"]
    if device != "cpu":
        torch.cuda.empty_cache()
    return dict(seed=seed, scores=scores, threshold=thr, best_epoch=best["epoch"], best_step=best["step"],
                best_val_tau=best["tau"], history=hist, peak_gpu_gib=peak)


def build_inputs(df: pd.DataFrame, tok, a):
    view = C.model_input_view(df)
    enc, err, trunc = [], [], []
    for r in view.to_dict("records"):
        try:
            ids, t = encode_input(tok, input_segments(r, "cls"), a.max_len, a.truncation)
            enc.append(ids); err.append(None); trunc.append(t)
        except Exception as ex:
            enc.append(None); err.append(f"input_build:{type(ex).__name__}:{ex}"[:300]); trunc.append(None)
    return enc, err, trunc


def build_train_targets(df: pd.DataFrame, tok, a):
    view = C.model_input_view(df)
    lab = df[C.LABEL_COL].values
    is_train = (df.split.values == "train")
    gen_enc, gen_lab, ycls, fb_txt, nres, nerr = [], [], [], [], [], []
    for i, r in enumerate(view.to_dict("records")):
        try:
            obs = observed_behaviour(r)
            nres.append(obs["n_results"]); nerr.append(obs["n_errors"])
        except Exception:
            obs = None; nres.append(None); nerr.append(None)
        if not is_train[i] or obs is None:
            gen_enc.append(None); gen_lab.append(None); ycls.append(-1); fb_txt.append(None)
            continue
        k = feedback_class(int(lab[i]), obs)
        txt = feedback_text(k, obs)
        gen_enc.append(encode_input(tok, input_segments(r, "gen"), a.max_len, a.truncation)[0])
        gen_lab.append(tok(txt, add_special_tokens=True)["input_ids"][:a.max_target_len])
        ycls.append(k); fb_txt.append(txt)
    return gen_enc, gen_lab, np.array(ycls, dtype=int), fb_txt, nres, nerr


def run(a) -> pd.DataFrame:
    t0 = time.time()
    log_lines: List[str] = []

    def log(s):
        print(s, flush=True); log_lines.append(s)

    paths = a.inputs or C.discover_parquets(a.data_dir)
    df = C.load_rows(paths, max_rows=a.max_rows)
    splits = C.load_splits(a.splits, a.problems_csv)
    df["split"] = C.assign_splits(df, splits, allow_missing=a.allow_missing_splits).values
    if C.LABEL_COL not in df:
        raise ValueError("label_full is required (training targets / validation)")
    log(f"[data] {len(df)} rows; " + ", ".join(f"{k}={v}" for k, v in df.split.value_counts().sort_index().items()))
    rep = C.check_split_report(splits, a.split_report) if a.split_report else []
    for m in rep:
        log(f"[warn] split report: {m}")
    assert not ((df.benchmark.isin(C.HELDOUT)) & (df.split.isin(["train", "val"]))).any()

    tok = load_tokenizer(a.backbone)
    cls_enc, err, trunc = build_inputs(df, tok, a)
    gen_enc, gen_lab, ycls, fb_txt, nres, nerr = build_train_targets(df, tok, a)
    tr = df.split.values == "train"
    lens = np.array([len(e) for e in cls_enc if e is not None])
    log(f"[inputs] built {sum(e is not None for e in cls_enc)}/{len(cls_enc)}; truncated "
        f"{int(sum(bool(x) for x in trunc if x is not None))}; cls tokens mean {lens.mean():.0f} p50 "
        f"{np.median(lens):.0f} p95 {np.percentile(lens, 95):.0f} max {lens.max()}")
    log(f"[feedback] train classes {dict(zip(CLASS_NAMES, np.bincount(ycls[tr], minlength=3).tolist()))}; "
        f"targets truncated at {a.max_target_len}: {sum(1 for t in gen_lab if t is not None and len(t) >= a.max_target_len)}")
    for k in range(3):
        ex = [fb_txt[i] for i in range(len(df)) if tr[i] and ycls[i] == k][:2]
        for e in ex:
            log(f"[feedback example class {k}] {e!r}")

    out = df[["row_id"] + C.KEY_COLS + ["split"]].copy()
    out["error"] = err
    out["input_tokens"] = [len(e) if e is not None else np.nan for e in cls_enc]
    out["input_truncated"] = trunc
    out["n_exposed_results"] = nres
    out["n_exposed_errors"] = nerr
    out["train_fb_class"] = np.where(tr, ycls, -1)
    out["code_contains_assert"] = df["code"].map(C.code_contains_assert).values
    meta = dict(config={k: v for k, v in vars(a).items()}, seeds={}, inputs=[os.path.abspath(p) for p in paths])
    for seed in a.seeds:
        r = train_one_seed(seed, df, cls_enc, gen_enc, gen_lab, ycls, tok, a, log)
        out[f"score_seed{seed}"] = r["scores"]
        out[f"threshold_seed{seed}"] = r["threshold"]
        out[f"pred_seed{seed}"] = np.where(np.isnan(r["scores"]), np.nan, (r["scores"] >= r["threshold"]).astype(float))
        ev = {}
        for b in sorted(df.benchmark.unique()):
            sp = "heldout" if b in C.HELDOUT else "test"
            m = (df.benchmark.values == b) & (df.split.values == sp)
            ev[f"{b}/{sp}"] = C.per_problem_kendall(df[m].assign(score=r["scores"][m]), "score")[0]
        meta["seeds"][str(seed)] = dict(threshold=r["threshold"], best_epoch=r["best_epoch"], best_step=r["best_step"],
                                        best_val_tau=r["best_val_tau"], history=r["history"], eval_tau=ev,
                                        peak_gpu_gib=r["peak_gpu_gib"])
        log(f"[seed {seed}] best epoch {r['best_epoch']} val_tau {r['best_val_tau']:.4f} thr {r['threshold']:.4f} "
            f"peak GPU {r['peak_gpu_gib']:.1f} GiB eval tau {ev}")
    sc = [f"score_seed{s}" for s in a.seeds]
    out["score"] = out[sc].mean(axis=1, skipna=False)
    out["method"] = "RankEF"
    C.check_coverage(df, out)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_parquet(a.out, index=False)
    meta["runtime_s"] = time.time() - t0
    meta["log"] = log_lines
    json.dump(meta, open(a.out + ".meta.json", "w"), indent=1, default=str)
    log(f"[done] {len(out)} rows -> {a.out} ({time.time() - t0:.0f}s)")
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=C.DEFAULT_DATA_DIR)
    ap.add_argument("--inputs", nargs="*", help="explicit parquet paths (default: all 4 benchmarks in --data-dir)")
    ap.add_argument("--splits", help="JSON {benchmark: {task_id: train|val|test}}")
    ap.add_argument("--problems-csv", help="alternative split source: dump_v3fresh/problems.csv")
    ap.add_argument("--split-report", default=C.DEFAULT_SPLIT_REPORT, help="'' to skip the count check")
    ap.add_argument("--allow-missing-splits", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--backbone", default=DEFAULT_BACKBONE)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--lam", type=float, default=LAMBDA, help="generation-loss weight lambda (paper Eq. 3)")
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="effective batch (sequences per optimizer step)")
    ap.add_argument("--micro-batch", type=int, default=8, help="sequences per forward/backward (memory only)")
    ap.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    ap.add_argument("--warmup", type=int, default=None, help="warm-up steps (default: ceil(warmup-frac * total))")
    ap.add_argument("--warmup-frac", type=float, default=WARMUP_FRAC)
    ap.add_argument("--grad-clip", type=float, default=GRAD_CLIP)
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=MAX_SRC_LEN)
    ap.add_argument("--max-target-len", type=int, default=MAX_TGT_LEN)
    ap.add_argument("--truncation", choices=["balanced", "repo"], default="balanced")
    ap.add_argument("--precision", choices=["bf16", "fp32"], default="bf16", help="autocast dtype on GPU; CPU is fp32")
    ap.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--determinism-warn-only", action="store_true",
                    help="if a CUDA op has no deterministic kernel, warn instead of raising (report it!)")
    ap.add_argument("--max-rows", type=int, default=None, help="first N rows PER INPUT FILE (testing)")
    ap.add_argument("--save-ckpt-dir", default=None)
    a = ap.parse_args(argv)
    if not a.splits and not a.problems_csv:
        ap.error("give --splits or --problems-csv")
    return a


if __name__ == "__main__":
    run(parse_args())
