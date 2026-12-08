#!/usr/bin/env python
from __future__ import annotations

import argparse
import copy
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

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

LR, BETAS, EPS, WEIGHT_DECAY = 5e-5, (0.9, 0.999), 1e-8, 0.1
WARMUP_STEPS, GRAD_CLIP = 100, 1.0
PROGRAMS_PER_TASK = 4
TASKS_PER_STEP = 16
MAX_LEN = 512
DEFAULT_BACKBONE = "google-t5/t5-large"


def fmt_value(v: str) -> str:
    v = (v or "").strip()
    if v == "None":
        return "(NoneType)=None"
    if ":" in v:
        t, rest = v.split(":", 1)
        return f"({t})={rest}"
    return f"({v})=<object>"


def _err(name: str) -> str:
    name = (name or "").strip()
    if name in ("TimeoutError", "Timeout", "BCB_TIMEOUT"):
        return "ERROR: Time out"
    return f"ERROR: {name}" if name else "ERROR: unknown"


def _events(trace: str) -> List[str]:
    return [l for l in str(trace or "").split("\n") if l]


def function_results(trace: str, entry: Optional[str] = None, max_results: int = 50) -> List[str]:
    ev = _events(trace)
    out: List[str] = []
    stack: List[Tuple[str, str]] = []
    for e in ev:
        kind, _, rest = e.partition(":")
        if kind == "CALL":
            fn = rest.split(":", 1)[0]
            stack.append((fn, "CALL"))
        elif kind in ("LINE", "EXC"):
            fn = rest.split(":", 1)[0]
            if stack and fn == stack[-1][0]:
                stack[-1] = (fn, "EXC:" + rest.rsplit(":", 1)[-1]) if kind == "EXC" else (fn, "LINE")
        elif kind == "RET":
            fn, _, val = rest.partition(":")
            if not stack:
                continue
            top_fn, last = stack.pop()
            if stack:
                continue
            if top_fn in ("<module>",) or (entry and top_fn != entry):
                continue
            out.append(_err(last[4:]) if last.startswith("EXC:") else fmt_value(val))
            if len(out) >= max_results:
                break
    return out


def exec_results_function_test(trace: str) -> str:
    t = str(trace or "")
    m = re.findall(r"^CALLEXC:(\S+)", t, re.M)
    if m:
        return _err(m[-1])
    if t.strip() in ("", "no_events", "no_calls", "empty_trace"):
        return "ERROR: tracing failed"
    r = function_results(t)
    return r[-1] if r else "ERROR: tracing failed"


def exec_results_lcb_test(trace: str) -> str:
    t = str(trace or "")
    m = re.search(r"^ERROR:(\S+)", t, re.M)
    if m:
        return _err(m.group(1))
    runerr = re.findall(r"^RUNERR:(\d)", t, re.M)
    if runerr and runerr[-1] == "1":
        exc = re.findall(r"^EXC:<module>:(?:L\d+:)?(\S+)", t, re.M)
        return _err(exc[-1] if exc else "runtime error")
    so = re.findall(r"^STDOUT:(.*?)(?::len\d+)?$", t, re.M)
    if so:
        return f"(stdout)={so[-1]}"
    return "ERROR: tracing failed"


def exec_results_bcb(trace: str, max_results: int = 20) -> List[str]:
    lines = str(trace or "").split("\n")
    first = lines[0]
    m = re.search(r"IMPORT_FAIL:?(\w*)", first)
    if m:
        return [_err(m.group(1) or "ImportError")]
    body = "\n".join(lines[1:]) if first.startswith("BCB entry=") else "\n".join(lines)
    b = body.strip()
    if b.startswith("BCB_TIMEOUT"):
        return ["ERROR: Time out"]
    m = re.match(r"ERROR:(\S+)", b)
    if m:
        return [_err(m.group(1))]
    em = re.search(r"entry=(\S+)", first)
    entry = em.group(1) if em else "task_func"
    r = function_results(body, entry=entry, max_results=max_results)
    hx = re.findall(r"^HARNESS_EXC:(\S+)", body, re.M)
    if hx:
        r.append(_err(hx[-1]))
    return r or ["ERROR: tracing failed"]


def exec_results(row) -> List[str]:
    b = row["benchmark"]
    try:
        traces = json.loads(row["traces_json"]) if row.get("traces_json") else None
    except Exception:
        traces = None
    if b == "BigCodeBench":
        return exec_results_bcb(traces[0] if traces else row.get("trace"))
    if not traces:
        traces = [row.get("trace")]
    if b == "LiveCodeBench":
        return [exec_results_lcb_test(t) for t in traces]
    return [exec_results_function_test(t) for t in traces]


def verifier_segments(row) -> Tuple[str, str, str]:
    desc = f"# description\n{row.get('docstring') or ''}\n\n"
    prog = f"# program\n{row.get('code') or ''}\n\n"
    exe = "# execution\n" + "".join(f"# return: {r}\n\n" for r in exec_results(row))
    return desc, prog, exe


def encode(tok, segs: Tuple[str, str, str], max_len: int, mode: str = "balanced",
           desc_cap: int = 128, exec_cap: int = 128) -> Tuple[List[int], bool]:
    eos = [tok.eos_token_id] if tok.eos_token_id is not None else []
    budget = max_len - len(eos)
    if mode == "lever":
        ids = tok("".join(segs), add_special_tokens=False)["input_ids"]
        return ids[:budget] + eos, len(ids) > budget
    d, p, e = (tok(s, add_special_tokens=False)["input_ids"] for s in segs)
    nd, ne = min(len(d), desc_cap), min(len(e), exec_cap)
    npg = min(len(p), budget - nd - ne)
    left = budget - nd - ne - npg
    add = min(left, len(d) - nd); nd += add; left -= add
    add = min(left, len(e) - ne); ne += add; left -= add
    trunc = (nd < len(d)) or (npg < len(p)) or (ne < len(e))
    return d[:nd] + p[:npg] + e[:ne] + eos, trunc


def label_token_ids(tok) -> Tuple[int, int]:
    n = tok("no", add_special_tokens=False)["input_ids"]
    y = tok("yes", add_special_tokens=False)["input_ids"]
    return n[0], y[0]


def load_fresh(backbone: str, device: str, grad_ckpt: bool):
    from transformers import T5ForConditionalGeneration
    import torch
    m = T5ForConditionalGeneration.from_pretrained(backbone, dtype=torch.float32)
    m.config.use_cache = False
    if grad_ckpt:
        m.gradient_checkpointing_enable()
    return m.to(device)


def _pad(seqs: List[List[int]], pad_id: int, device):
    import torch
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long); att[i, :len(s)] = 1
    return ids.to(device), att.to(device)


def first_step_logits(model, ids, att, no_id, yes_id, amp_dtype):
    import torch
    start = model.config.decoder_start_token_id
    dec = torch.full((ids.shape[0], 1), start, dtype=torch.long, device=ids.device)
    with torch.autocast(device_type=ids.device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
        out = model(input_ids=ids, attention_mask=att, decoder_input_ids=dec)
    lg = out.logits[:, 0, :].float()
    return torch.stack([lg[:, no_id], lg[:, yes_id]], dim=1)


def score_rows(model, enc: List[Optional[List[int]]], pad_id, no_id, yes_id, device, amp_dtype,
               batch_size: int = 64) -> np.ndarray:
    import torch
    model.eval()
    out = np.full(len(enc), np.nan)
    idx = [i for i, e in enumerate(enc) if e is not None]
    idx.sort(key=lambda i: (len(enc[i]), i))
    with torch.no_grad():
        for s in range(0, len(idx), batch_size):
            b = idx[s:s + batch_size]
            ids, att = _pad([enc[i] for i in b], pad_id, device)
            p = torch.softmax(first_step_logits(model, ids, att, no_id, yes_id, amp_dtype), dim=1)[:, 1]
            out[b] = p.cpu().numpy()
    return out


def train_one_seed(seed: int, df: pd.DataFrame, enc: List[Optional[List[int]]], tok, a, log) -> Dict:
    import torch
    from transformers import get_linear_schedule_with_warmup
    C.set_all_seeds(seed, deterministic=True, warn_only=a.determinism_warn_only)
    device = a.device
    amp = {"bf16": torch.bfloat16, "fp32": None}[a.precision] if device != "cpu" else None
    model = load_fresh(a.backbone, device, a.grad_ckpt)
    pad_id = tok.pad_token_id
    no_id, yes_id = label_token_ids(tok)

    lab = df[C.LABEL_COL].astype(int).values
    ok = np.array([e is not None for e in enc])
    tr_mask = (df.split.values == "train") & ok
    va_mask = (df.split.values == "val")
    tr = df[tr_mask]
    groups = [np.array(g.index.values) for _, g in
              tr.groupby(["benchmark", tr.task_id.astype(str)], sort=True)]
    rng = np.random.RandomState(seed)
    steps_per_epoch = math.ceil(len(groups) / a.tasks_per_step)
    total_steps = steps_per_epoch * a.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=BETAS, eps=EPS, weight_decay=WEIGHT_DECAY)
    sch = get_linear_schedule_with_warmup(opt, num_warmup_steps=min(a.warmup, total_steps),
                                          num_training_steps=total_steps)
    log(f"[seed {seed}] train tasks={len(groups)} rows={int(tr_mask.sum())} val rows={int(va_mask.sum())} "
        f"steps/epoch={steps_per_epoch} total={total_steps}")

    def val_tau():
        s = score_rows(model, [enc[i] if va_mask[i] else None for i in range(len(enc))], pad_id, no_id, yes_id,
                       device, amp, a.eval_batch_size)
        v = df[va_mask].assign(score=s[va_mask])
        return C.per_problem_kendall(v, "score")[0]

    best = dict(tau=-np.inf, epoch=0, step=0, state=None)
    hist = []
    step = 0
    for ep in range(1, a.epochs + 1):
        model.train()
        order = rng.permutation(len(groups))
        ep_loss, n_loss = 0.0, 0
        for s0 in range(0, len(order), a.tasks_per_step):
            tasks = [groups[j] for j in order[s0:s0 + a.tasks_per_step]]
            seqs, ys, w = [], [], []
            for g in tasks:
                g = g if len(g) <= a.programs_per_task else rng.permutation(g)[:a.programs_per_task]
                for i in g:
                    seqs.append(enc[i]); ys.append(lab[i]); w.append(1.0 / (len(g) * len(tasks)))
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for m0 in range(0, len(seqs), a.micro_batch):
                ids, att = _pad(seqs[m0:m0 + a.micro_batch], pad_id, device)
                lg = first_step_logits(model, ids, att, no_id, yes_id, amp)
                y = torch.tensor(ys[m0:m0 + a.micro_batch], dtype=torch.long, device=device)
                ww = torch.tensor(w[m0:m0 + a.micro_batch], dtype=torch.float32, device=device)
                loss = (torch.nn.functional.cross_entropy(lg, y, reduction="none") * ww).sum()
                loss.backward()
                step_loss += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step(); sch.step(); step += 1
            ep_loss += step_loss; n_loss += 1
        tau = val_tau()
        hist.append(dict(seed=seed, epoch=ep, step=step, train_loss=ep_loss / max(n_loss, 1), val_tau=tau))
        log(f"[seed {seed}] epoch {ep} step {step} loss {ep_loss / max(n_loss, 1):.4f} val_tau {tau:.4f}")
        if np.isfinite(tau) and tau > best["tau"]:
            best.update(tau=tau, epoch=ep, step=step,
                        state={k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()})
    if best["state"] is None:
        best.update(epoch=a.epochs, step=step, tau=float("nan"),
                    state={k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()})
    model.load_state_dict(best["state"])
    scores = score_rows(model, enc, pad_id, no_id, yes_id, device, amp, a.eval_batch_size)
    thr = C.youden_threshold(scores[va_mask], lab[va_mask])
    if a.save_ckpt_dir:
        p = os.path.join(a.save_ckpt_dir, f"lever_seed{seed}")
        model.save_pretrained(p); tok.save_pretrained(p)
    del model, opt, sch, best["state"]
    if device != "cpu":
        torch.cuda.empty_cache()
    return dict(seed=seed, scores=scores, threshold=thr, best_epoch=best["epoch"], best_step=best["step"],
                best_val_tau=best["tau"], history=hist)


def build_inputs(df: pd.DataFrame, tok, a):
    view = C.model_input_view(df)
    enc, err, trunc, nres, nerr = [], [], [], [], []
    for r in view.to_dict("records"):
        try:
            segs = verifier_segments(r)
            if getattr(a, "no_exec", False):
                segs = (segs[0], segs[1], "")
            ids, t = encode(tok, segs, a.max_len, a.truncation)
            res = segs[2].count("# return: ")
            enc.append(ids); err.append(None); trunc.append(t); nres.append(res)
            nerr.append(segs[2].count("# return: ERROR"))
        except Exception as ex:
            enc.append(None); err.append(f"input_build:{type(ex).__name__}:{ex}"[:300])
            trunc.append(None); nres.append(None); nerr.append(None)
    return enc, err, trunc, nres, nerr


def run(a) -> pd.DataFrame:
    from transformers import AutoTokenizer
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

    tok = AutoTokenizer.from_pretrained(a.backbone)
    enc, err, trunc, nres, nerr = build_inputs(df, tok, a)
    log(f"[inputs] built {sum(e is not None for e in enc)}/{len(enc)}; truncated "
        f"{int(np.nansum([bool(x) for x in trunc if x is not None]))}; no/yes ids {label_token_ids(tok)}")

    out = df[["row_id"] + C.KEY_COLS + ["split"]].copy()
    out["error"] = err
    out["input_tokens"] = [len(e) if e is not None else np.nan for e in enc]
    out["input_truncated"] = trunc
    out["n_exec_results"] = nres
    out["n_exec_errors"] = nerr
    out["code_contains_assert"] = df["code"].map(C.code_contains_assert).values
    meta = dict(config={k: v for k, v in vars(a).items()}, seeds={}, inputs=[os.path.abspath(p) for p in paths])
    lab = df[C.LABEL_COL].astype(int).values
    for seed in a.seeds:
        r = train_one_seed(seed, df, enc, tok, a, log)
        out[f"score_seed{seed}"] = r["scores"]
        out[f"threshold_seed{seed}"] = r["threshold"]
        out[f"pred_seed{seed}"] = np.where(np.isnan(r["scores"]), np.nan, (r["scores"] >= r["threshold"]).astype(float))
        ev = {}
        for b in sorted(df.benchmark.unique()):
            sp = "heldout" if b in C.HELDOUT else "test"
            m = (df.benchmark.values == b) & (df.split.values == sp)
            ev[f"{b}/{sp}"] = C.per_problem_kendall(df[m].assign(score=r["scores"][m]), "score")[0]
        meta["seeds"][str(seed)] = dict(threshold=r["threshold"], best_epoch=r["best_epoch"], best_step=r["best_step"],
                                        best_val_tau=r["best_val_tau"], history=r["history"], eval_tau=ev)
        log(f"[seed {seed}] best epoch {r['best_epoch']} val_tau {r['best_val_tau']:.4f} thr {r['threshold']:.4f} eval tau {ev}")
    sc = [f"score_seed{s}" for s in a.seeds]
    out["score"] = out[sc].mean(axis=1, skipna=False)
    out["method"] = "LEVER"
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
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--warmup", type=int, default=WARMUP_STEPS)
    ap.add_argument("--tasks-per-step", type=int, default=TASKS_PER_STEP)
    ap.add_argument("--programs-per-task", type=int, default=PROGRAMS_PER_TASK)
    ap.add_argument("--micro-batch", type=int, default=16, help="sequences per forward/backward (memory only)")
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--truncation", choices=["balanced", "lever"], default="balanced")
    ap.add_argument("--precision", choices=["bf16", "fp32"], default="bf16", help="autocast dtype on GPU; CPU is fp32")
    ap.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--determinism-warn-only", action="store_true",
                    help="if a CUDA op has no deterministic kernel, warn instead of raising (report it!)")
    ap.add_argument("--max-rows", type=int, default=None, help="first N rows PER INPUT FILE (testing)")
    ap.add_argument("--save-ckpt-dir", default=None)
    ap.add_argument("--no-exec", action="store_true",
                    help="control: drop the '# execution' segment (description + program only; its token budget goes to the program)")
    a = ap.parse_args(argv)
    if not a.splits and not a.problems_csv:
        ap.error("give --splits or --problems-csv")
    return a


if __name__ == "__main__":
    run(parse_args())
