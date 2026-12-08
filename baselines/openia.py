#!/usr/bin/env python
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

METHOD = "OPENIA probe"
DEFAULT_FEATS_DIR = os.environ.get("ICTEVAL_ROOT", os.path.expanduser("~/ICTEVAL")) + "/baselines/openia_feats"

GENERATORS = {
    "Llama": dict(
        hf_id="meta-llama/Meta-Llama-3-8B-Instruct", cache_stem="Llama-3-8B",
        template=("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n"
                  "{instruction}<|eot_id|>"
                  "<|start_header_id|>assistant<|end_header_id|>\n"),
        reasoning=False),
    "Qwen": dict(
        hf_id="Qwen/Qwen2.5-Coder-7B-Instruct", cache_stem="Qwen2.5-Coder-7B",
        template=("<|im_start|>system\nYou are a Python coding assistant.<|im_end|>\n"
                  "<|im_start|>user\n{instruction}<|im_end|>\n"
                  "<|im_start|>assistant\n"),
        reasoning=False),
    "DeepSeek": dict(
        hf_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-32B", cache_stem="DeepSeek-R1-Distill",
        template="<｜begin▁of▁sentence｜><｜User｜>{instruction}<｜Assistant｜>",
        reasoning=True),
}
PROMPT_MAX_TOKENS = 4096

TOKENS = ("last", "last_code", "first", "first_code")
REL_LAYERS = (1 / 32, 16 / 32, 20 / 32, 24 / 32, 28 / 32, 1.0)

HIDDEN = (128, 64)
EPOCHS, BATCH, LR = 50, 32, 1e-3


def instruction_for(bench: str, prompt: str) -> str:
    if bench == "MBPP":
        return ("Write a Python function that solves the following task and passes "
                "the tests shown. Return the complete function in a ```python block.\n\n"
                f"{prompt.rstrip()}")
    if bench == "LiveCodeBench":
        return ("Solve the following competitive-programming problem in Python. "
                "Read from standard input and write to standard output. "
                "Return the complete program in a ```python block.\n\n"
                f"{prompt.rstrip()}")
    return ("Complete the following Python function. "
            "Return the complete function in a ```python block.\n\n"
            f"{prompt.rstrip()}")


def prompt_from_docstring(bench: str, docstring: str) -> str:
    d = str(docstring or "")
    if bench == "MBPP":
        return f'"""\n{d}\n"""\n'
    if bench == "LiveCodeBench":
        return d.split("\n", 1)[1] if "\n" in d else d
    return d


def prompt_consistent(bench: str, prompt: str, docstring: str) -> bool:
    p, d = str(prompt or ""), str(docstring or "").strip()
    if bench == "MBPP":
        return p.strip().strip('"').strip() == d
    if bench == "LiveCodeBench":
        ps = p.strip()
        if not ps or not d.endswith(ps):
            return False
        head = d[:len(d) - len(ps)]
        return head == "" or (head.endswith("\n") and "\n" not in head[:-1])
    return p.strip() == d


def load_generation_prompts(problems_csv: Optional[str]) -> Dict[Tuple[str, str], str]:
    if not problems_csv or not os.path.exists(problems_csv):
        return {}
    p = pd.read_csv(problems_csv, usecols=["benchmark", "task_id", "prompt"], dtype={"task_id": str},
                    keep_default_na=False)
    return {(b, str(t)): str(s) for b, t, s in zip(p.benchmark, p.task_id, p.prompt)}


def load_generation_cache(data_dir: str, bench: str, gen: str) -> Dict[str, List[str]]:
    fp = os.path.join(data_dir, f"{bench}_{GENERATORS[gen]['cache_stem']}_v3fresh.json")
    return json.load(open(fp)) if os.path.exists(fp) else {}


def answer_text(code: str, reasoning: bool, r1_think: str = "empty") -> Tuple[str, int, int]:
    pre = "```python\n"
    if reasoning and r1_think == "empty":
        pre = "<think>\n\n</think>\n\n" + pre
    return pre + code + "\n```", len(pre), len(pre) + len(code)


def token_positions(offsets: List[Tuple[int, int]], c0: int, c1: int) -> Dict[str, int]:
    m = len(offsets)
    inside = [j for j, (a, b) in enumerate(offsets) if b > c0 and a < c1]
    s_code = inside[0] if inside else 0
    e_code = (inside[-1] + 1) if inside else m
    clip = lambda j: int(min(max(j, 0), m - 1))
    return dict(last=clip(m - 2), last_code=clip(max(e_code - 2, s_code)), first=0, first_code=clip(s_code))


def build_example(tok, gen: str, row: dict, gen_prompts: Dict, gen_cache: Dict, r1_think: str) -> dict:
    cfg = GENERATORS[gen]
    b, tid = row["benchmark"], str(row["task_id"])
    p = gen_prompts.get((b, tid))
    if p is not None and prompt_consistent(b, p, row.get("docstring")):
        prompt_src = "problems_csv"
    else:
        prompt_src = "docstring_reconstructed" if p is None else "docstring_reconstructed(inconsistent_csv)"
        p = prompt_from_docstring(b, row.get("docstring"))
    full_prompt = cfg["template"].format(instruction=instruction_for(b, p))
    pids = tok(full_prompt, truncation=True, max_length=PROMPT_MAX_TOKENS)["input_ids"]
    n_untrunc = len(tok(full_prompt)["input_ids"])
    sols = gen_cache.get(tid)
    si = int(row["sol_idx"])
    if sols is not None and si < len(sols):
        code, code_src = str(sols[si]), "generation_cache"
    else:
        code, code_src = str(row.get("code") or ""), "parquet_code"
    text, c0, c1 = answer_text(code, cfg["reasoning"], r1_think)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    rids, offs = enc["input_ids"], [tuple(o) for o in enc["offset_mapping"]]
    pos = token_positions(offs, c0, c1)
    P = len(pids)
    return dict(input_ids=list(pids) + list(rids), n_prompt=P, n_response=len(rids),
                prompt_truncated=n_untrunc > len(pids), prompt_source=prompt_src, code_source=code_src,
                code_equals_parquet=(code == str(row.get("code") or "")),
                abs_pos={k: P + v for k, v in pos.items()}, rel_pos=pos)


def layer_indices(n_layers: int) -> List[int]:
    out = []
    for r in REL_LAYERS:
        i = int(min(n_layers, max(1, round(r * n_layers))))
        if i not in out:
            out.append(i)
    return out


def gpu_memory_mib() -> Optional[Tuple[int, int]]:
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60)
        rows = [[int(x) for x in l.split(",")] for l in q.stdout.strip().splitlines() if l.strip()]
    except Exception:
        return None
    if not rows:
        return None
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if vis and vis.split(",")[0].strip().isdigit():
        want = int(vis.split(",")[0])
        rows = [r for r in rows if r[0] == want] or rows
    return rows[0][1], rows[0][2]


def model_weight_gb(model_id: str) -> float:
    if os.path.isdir(model_id):
        dirs = [model_id]
    else:
        from huggingface_hub.constants import HF_HUB_CACHE
        dirs = sorted(glob.glob(os.path.join(HF_HUB_CACHE, "models--" + model_id.replace("/", "--"), "snapshots", "*")),
                      key=os.path.getmtime, reverse=True)
    for d in dirs:
        fs = glob.glob(os.path.join(d, "*.safetensors")) or glob.glob(os.path.join(d, "*.bin"))
        if fs:
            return sum(os.path.getsize(os.path.realpath(f)) for f in fs) / 1e9
    return float("nan")


def wait_for_gpu(max_used_gb: Optional[float], min_free_gb: Optional[float], wait_hours: float,
                 poll_s: int, log) -> None:
    t0 = time.time()
    last_msg = -1e9
    while True:
        mem = gpu_memory_mib()
        if mem is None:
            log("[gpu] nvidia-smi unavailable; not waiting")
            return
        used, total = mem[0] / 1024, mem[1] / 1024
        ok = (max_used_gb is None or used <= max_used_gb) and (min_free_gb is None or total - used >= min_free_gb)
        if ok:
            log(f"[gpu] {used:.1f}/{total:.1f} GB in use -> starting")
            return
        if time.time() - t0 > wait_hours * 3600:
            log(f"[gpu] still {used:.1f}/{total:.1f} GB in use after {wait_hours} h "
                f"(need used <= {max_used_gb} GB / free >= {min_free_gb} GB); giving up")
            sys.exit(1)
        if time.time() - last_msg > 600:
            log(f"[gpu] {used:.1f}/{total:.1f} GB in use; need used <= {max_used_gb} GB / free >= {min_free_gb} GB; "
                f"waiting (polling every {poll_s}s, up to {wait_hours} h)")
            last_msg = time.time()
        time.sleep(poll_s)


def hidden_at(model, input_ids: List[int], pos: List[int], layers: List[int], use_hooks: bool = True
              ) -> Dict[int, np.ndarray]:
    import torch
    ids = torch.tensor([input_ids], dtype=torch.long, device=model.device)
    pidx = torch.tensor(pos, dtype=torch.long, device=model.device)
    n_layers = model.config.num_hidden_layers
    base = getattr(model, "model", None)
    blocks = getattr(base, "layers", None)
    norm = getattr(base, "norm", None)
    if not use_hooks or blocks is None or norm is None or len(blocks) != n_layers:
        with torch.no_grad():
            out = model(input_ids=ids, output_hidden_states=True, use_cache=False, logits_to_keep=1)
        return {L: out.hidden_states[L][0, pidx, :].float().cpu().numpy() for L in layers}
    got: Dict[int, np.ndarray] = {}

    def mk(L):
        def hook(_m, _inp, out):
            h = out[0] if isinstance(out, (tuple, list)) else out
            got[L] = h[0, pidx, :].float().cpu().numpy()
        return hook
    hs = [(norm if L == n_layers else blocks[L - 1]).register_forward_hook(mk(L)) for L in layers if L >= 1]
    try:
        with torch.no_grad():
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
    finally:
        for h in hs:
            h.remove()
    if 0 in layers:
        with torch.no_grad():
            got[0] = model.get_input_embeddings()(ids)[0, pidx, :].float().cpu().numpy()
    return got


def _atomic_save_npz(path: str, **arrs) -> None:
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrs)
    os.replace(tmp, path)


def _atomic_write(path: str, write_fn) -> None:
    tmp = path + ".tmp"
    write_fn(tmp)
    os.replace(tmp, path)


def extract(a) -> int:
    def log(s):
        print(time.strftime("%H:%M:%S ") + s, flush=True)

    gen = a.gen
    cfg = GENERATORS[gen]
    model_id = a.model_id or cfg["hf_id"]
    paths = a.inputs or [p for p in C.discover_parquets(a.data_dir) if f"_{gen}_v3fresh" in os.path.basename(p)]
    if not paths:
        raise FileNotFoundError(f"no parquets for generator {gen}")
    df = C.load_rows(paths, max_rows=a.max_rows, keep_eval_cols=False)
    assert set(df.model) == {gen}, f"parquets hold other generators: {set(df.model)}"
    view = C.model_input_view(df)
    os.makedirs(a.feats_dir, exist_ok=True)
    out_npy = os.path.join(a.feats_dir, f"{gen}.npy")
    out_idx = os.path.join(a.feats_dir, f"{gen}.index.parquet")
    out_meta = os.path.join(a.feats_dir, f"{gen}.meta.json")
    parts = os.path.join(a.feats_dir, f"{gen}.parts")
    config = dict(gen=gen, model_id=model_id, rows=hashlib.sha256("\n".join(view.row_id).encode()).hexdigest(),
                  n_rows=len(view), r1_think=a.r1_think, dtype=a.dtype, tokens=list(TOKENS),
                  rel_layers=list(REL_LAYERS), prompt_max_tokens=PROMPT_MAX_TOKENS)
    if os.path.exists(out_npy) and os.path.exists(out_meta) and os.path.exists(out_idx):
        meta = json.load(open(out_meta))
        if meta.get("config") == config:
            log(f"[extract {gen}] already complete: {out_npy}")
            return 0
        raise SystemExit(f"{out_npy} exists with a different config; move it away to re-extract\n"
                         f"  have {meta.get('config')}\n  want {config}")
    os.makedirs(parts, exist_ok=True)
    cfg_fp = os.path.join(parts, "config.json")
    if os.path.exists(cfg_fp):
        if json.load(open(cfg_fp)) != config:
            raise SystemExit(f"{parts} holds chunks of a different config; remove it to restart")
    else:
        json.dump(config, open(cfg_fp, "w"), indent=1)

    chunks = [(s, min(s + a.chunk, len(view))) for s in range(0, len(view), a.chunk)]
    todo = [c for c in chunks if not os.path.exists(os.path.join(parts, f"part_{c[0]:06d}.npz"))]
    log(f"[extract {gen}] model {model_id}; {len(view)} rows; {len(chunks) - len(todo)}/{len(chunks)} chunks done")

    if todo:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        device = a.device
        if device.startswith("cuda"):
            if not torch.cuda.is_available():
                raise SystemExit("--device cuda but CUDA is not available (CUDA_VISIBLE_DEVICES?)")
            wgb = model_weight_gb(model_id)
            big = not (wgb <= 30)
            max_used = a.max_used_gb if a.max_used_gb is not None else (10.0 if big else None)
            min_free = a.min_free_gb if a.min_free_gb is not None else (None if big else wgb + 8.0)
            log(f"[gpu] weights {wgb:.1f} GB -> wait condition used <= {max_used} GB, free >= {min_free} GB")
            wait_for_gpu(max_used, min_free, a.wait_hours, a.poll_seconds, log)
        dtype = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}[a.dtype]
        tok = AutoTokenizer.from_pretrained(model_id)
        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map=device).eval()
        n_layers = model.config.num_hidden_layers
        layers = layer_indices(n_layers)
        max_ctx = int(getattr(model.config, "max_position_embeddings", 10 ** 9) or 10 ** 9)
        log(f"[extract {gen}] loaded in {time.time() - t0:.0f}s; {n_layers} layers, d={model.config.hidden_size}, "
            f"saving hidden_states{layers} at tokens {TOKENS}")
        gen_prompts = load_generation_prompts(a.problems_csv)
        caches = {b: load_generation_cache(a.data_dir, b, gen) for b in sorted(set(view.benchmark))}
        recs = view.to_dict("records")
        t_run = time.time(); n_done = 0
        for (s0, s1) in todo:
            feats = np.zeros((s1 - s0, len(TOKENS), len(layers), model.config.hidden_size), dtype=np.float16)
            info = []
            for k, r in enumerate(recs[s0:s1]):
                rid = r["row_id"]
                try:
                    ex = build_example(tok, gen, r, gen_prompts, caches.get(r["benchmark"], {}), a.r1_think)
                    pos = [ex["abs_pos"][t] for t in TOKENS]
                    hs = hidden_at(model, ex["input_ids"], pos, layers)
                    for li, L in enumerate(layers):
                        feats[k, :, li, :] = hs[L].astype(np.float16)
                    if a.check_hooks and k == 0 and len(ex["input_ids"]) <= 4096:
                        ref = hidden_at(model, ex["input_ids"], pos, layers, use_hooks=False)
                        dev = max(float(np.max(np.abs(ref[L] - hs[L]))) for L in layers)
                        log(f"[extract {gen}] hook vs output_hidden_states max |diff| = {dev:.3g}")
                        assert dev <= 1e-3 * max(1.0, max(float(np.max(np.abs(ref[L]))) for L in layers)), dev
                    del hs
                    info.append(dict(row_id=rid, n_prompt_tokens=ex["n_prompt"], n_response_tokens=ex["n_response"],
                                     prompt_truncated=ex["prompt_truncated"],
                                     over_context=(ex["n_prompt"] + ex["n_response"]) > max_ctx,
                                     prompt_source=ex["prompt_source"], code_source=ex["code_source"],
                                     code_equals_parquet=ex["code_equals_parquet"],
                                     **{f"pos_{t}": ex["rel_pos"][t] for t in TOKENS}, error=None))
                except Exception as e:
                    if device.startswith("cuda"):
                        torch.cuda.empty_cache()
                    feats[k] = np.nan
                    info.append(dict(row_id=rid, error=f"extract:{type(e).__name__}:{e}"[:300]))
                    log(f"[extract {gen}] row {rid}: {info[-1]['error']}")
            _atomic_save_npz(os.path.join(parts, f"part_{s0:06d}.npz"), feats=feats,
                             info=np.array(json.dumps(info, default=str)), layers=np.array(layers))
            n_done += s1 - s0
            el = time.time() - t_run
            log(f"[extract {gen}] rows {s1}/{len(view)}  {n_done / max(el, 1e-9):.2f} rows/s  "
                f"eta {(sum(c[1] - c[0] for c in todo) - n_done) / max(n_done / max(el, 1e-9), 1e-9) / 60:.1f} min"
                + (f"  peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB" if device.startswith("cuda") else ""))
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    feats, info, layers = [], [], None
    for (s0, _) in chunks:
        z = np.load(os.path.join(parts, f"part_{s0:06d}.npz"))
        feats.append(z["feats"]); info += json.loads(str(z["info"]))
        layers = z["layers"].tolist()
    F = np.concatenate(feats, axis=0)
    idx = pd.DataFrame(info)
    assert list(idx.row_id) == list(view.row_id), "chunk rows do not match the row order"
    idx = view[["row_id"] + C.KEY_COLS].merge(idx, on="row_id", how="left")
    _atomic_write(out_idx, lambda p: idx.to_parquet(p, index=False))
    with open(out_npy + ".tmp", "wb") as f:
        np.save(f, F)
    os.replace(out_npy + ".tmp", out_npy)
    meta = dict(config=config, layers_hidden_states_index=layers, shape=list(F.shape), dtype="float16",
                axes=["row", "token", "layer", "hidden"], token_names=list(TOKENS),
                n_errors=int(idx.error.notna().sum()),
                prompt_source=idx.prompt_source.value_counts().to_dict() if "prompt_source" in idx else {},
                code_source=idx.code_source.value_counts().to_dict() if "code_source" in idx else {},
                n_prompt_truncated=int(idx.get("prompt_truncated", pd.Series(dtype=bool)).fillna(False).sum()),
                n_over_context=int(idx.get("over_context", pd.Series(dtype=bool)).fillna(False).sum()),
                inputs=[os.path.abspath(p) for p in paths])
    _atomic_write(out_meta, lambda p: json.dump(meta, open(p, "w"), indent=1, default=str))
    shutil.rmtree(parts)
    log(f"[extract {gen}] done: {out_npy} {F.shape}; errors {meta['n_errors']}; prompt {meta['prompt_source']}; "
        f"code {meta['code_source']}; truncated {meta['n_prompt_truncated']}; over ctx {meta['n_over_context']}")
    return 0


def load_features(feats_dir: str, gen: str, token: str, layer: str) -> Tuple[pd.DataFrame, np.ndarray, dict]:
    meta = json.load(open(os.path.join(feats_dir, f"{gen}.meta.json")))
    idx = pd.read_parquet(os.path.join(feats_dir, f"{gen}.index.parquet"))
    F = np.load(os.path.join(feats_dir, f"{gen}.npy"), mmap_mode="r")
    ti = meta["token_names"].index(token)
    layers = meta["layers_hidden_states_index"]
    li = len(layers) - 1 if layer == "last" else layers.index(int(layer))
    X = np.asarray(F[:, ti, li, :], dtype=np.float32)
    return idx, X, dict(token=token, hidden_states_index=layers[li], model_id=meta["config"]["model_id"])


def make_probe(d: int):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(d, HIDDEN[0]), nn.ReLU(), nn.Linear(HIDDEN[0], HIDDEN[1]), nn.ReLU(),
                         nn.Linear(HIDDEN[1], 1))


def predict(model, X: np.ndarray, bs: int = 1024) -> np.ndarray:
    import torch
    model.eval()
    out = np.full(len(X), np.nan)
    ok = np.isfinite(X).all(axis=1)
    idx = np.where(ok)[0]
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            b = idx[s:s + bs]
            out[b] = torch.sigmoid(model(torch.from_numpy(X[b])).squeeze(-1)).double().numpy()
    return out


def train_one_seed(seed: int, df: pd.DataFrame, X: Dict[str, np.ndarray], gens: List[str], a, log) -> Dict:
    import copy
    import torch
    torch.set_num_threads(a.threads)
    C.set_all_seeds(seed, deterministic=True)
    lab = df[C.LABEL_COL].astype(int).values
    split = df.split.values
    gmask = {g: df.model.values == g for g in gens}
    models, opts, trs, rngs = {}, {}, {}, {}
    for g in gens:
        Xg = X[g]
        ok = np.isfinite(Xg).all(axis=1)
        trs[g] = np.where(gmask[g] & (split == "train") & ok)[0]
        models[g] = make_probe(Xg.shape[1])
        opts[g] = torch.optim.Adam(models[g].parameters(), lr=a.lr)
        rngs[g] = np.random.RandomState(seed)
        log(f"[seed {seed}] {g}: train rows {len(trs[g])} (pos {int(lab[trs[g]].sum())}), "
            f"val rows {int((gmask[g] & (split == 'val')).sum())}")
    va = split == "val"
    lossf = torch.nn.BCEWithLogitsLoss()

    def all_scores():
        s = np.full(len(df), np.nan)
        for g in gens:
            m = gmask[g]
            s[m] = predict(models[g], X[g][m])
        return s

    best = dict(tau=-np.inf, epoch=0, states=None)
    hist = []
    for ep in range(1, a.epochs + 1):
        ep_loss = {}
        for g in gens:
            models[g].train()
            order = trs[g][rngs[g].permutation(len(trs[g]))]
            tot, n = 0.0, 0
            for s0 in range(0, len(order), a.batch_size):
                b = order[s0:s0 + a.batch_size]
                xb = torch.from_numpy(X[g][b]); yb = torch.from_numpy(lab[b].astype(np.float32))
                opts[g].zero_grad(set_to_none=True)
                loss = lossf(models[g](xb).squeeze(-1), yb)
                loss.backward(); opts[g].step()
                tot += float(loss.detach()) * len(b); n += len(b)
            ep_loss[g] = tot / max(n, 1)
        s = all_scores()
        tau = C.per_problem_kendall(df[va].assign(score=s[va]), "score")[0]
        hist.append(dict(seed=seed, epoch=ep, train_loss=ep_loss, val_tau=tau))
        if ep == 1 or ep % 10 == 0 or ep == a.epochs:
            log(f"[seed {seed}] epoch {ep} loss " + " ".join(f"{g}={v:.4f}" for g, v in ep_loss.items())
                + f" val_tau {tau:.4f}")
        if np.isfinite(tau) and tau > best["tau"]:
            best.update(tau=tau, epoch=ep, states={g: copy.deepcopy(models[g].state_dict()) for g in gens})
    if best["states"] is None:
        best.update(tau=float("nan"), epoch=a.epochs, states={g: copy.deepcopy(models[g].state_dict()) for g in gens})
    for g in gens:
        models[g].load_state_dict(best["states"][g])
    scores = all_scores()
    thr = C.youden_threshold(scores[va], lab[va])
    return dict(seed=seed, scores=scores, threshold=thr, best_epoch=best["epoch"], best_val_tau=best["tau"],
                history=hist)


def train(a) -> pd.DataFrame:
    t0 = time.time()
    log_lines: List[str] = []

    def log(s):
        print(s, flush=True); log_lines.append(s)

    paths = a.inputs or C.discover_parquets(a.data_dir)
    df = C.load_rows(paths, max_rows=a.max_rows)
    splits = C.load_splits(a.splits, a.problems_csv_splits)
    df["split"] = C.assign_splits(df, splits, allow_missing=a.allow_missing_splits).values
    if C.LABEL_COL not in df:
        raise ValueError("label_full is required (training targets / validation)")
    assert not ((df.benchmark.isin(C.HELDOUT)) & (df.split.isin(["train", "val"]))).any()
    log(f"[data] {len(df)} rows; " + ", ".join(f"{k}={v}" for k, v in df.split.value_counts().sort_index().items()))
    for m in (C.check_split_report(splits, a.split_report) if a.split_report else []):
        log(f"[warn] split report: {m}")

    gens = sorted(df.model.unique())
    X, err, ntok, trunc, feat_info = {}, pd.Series([None] * len(df), index=df.index, dtype=object), \
        np.full(len(df), np.nan), np.full(len(df), None, dtype=object), {}
    for g in gens:
        if not os.path.exists(os.path.join(a.feats_dir, f"{g}.npy")):
            raise FileNotFoundError(f"no features for generator {g} in {a.feats_dir} (run `openia.py extract --gen {g}`)")
        idx, Xg, fi = load_features(a.feats_dir, g, a.token, a.layer)
        feat_info[g] = fi
        pos = pd.Series(np.arange(len(idx)), index=idx.row_id.values)
        m = (df.model == g).values
        rid = df.row_id.values[m]
        have = pd.Index(pos.index).get_indexer(rid)
        full = np.full((len(df), Xg.shape[1]), np.nan, dtype=np.float32)
        rows_m = np.where(m)[0]
        hit = have >= 0
        full[rows_m[hit]] = Xg[have[hit]]
        X[g] = full
        ii = idx.set_index("row_id")
        e = ii["error"].reindex(rid).values
        e = np.where(hit, e, "no_features")
        err.iloc[rows_m] = [x if isinstance(x, str) else None for x in e]
        if "n_prompt_tokens" in ii:
            ntok[rows_m] = (ii["n_prompt_tokens"] + ii["n_response_tokens"]).reindex(rid).values
            tr = (ii["prompt_truncated"].fillna(False).astype(bool) | ii["over_context"].fillna(False).astype(bool))
            trunc[rows_m] = tr.reindex(rid).values
        log(f"[features] {g}: {fi}; {int(hit.sum())}/{len(rid)} rows with features, "
            f"{int((~np.isfinite(full[rows_m]).all(axis=1)).sum())} unusable")

    out = df[["row_id"] + C.KEY_COLS + ["split"]].copy()
    out["error"] = err.values
    out["input_tokens"] = ntok
    out["input_truncated"] = trunc
    out["n_exec_results"] = np.nan
    out["n_exec_errors"] = np.nan
    out["code_contains_assert"] = df["code"].map(C.code_contains_assert).values
    meta = dict(config={k: v for k, v in vars(a).items()}, features=feat_info, seeds={},
                inputs=[os.path.abspath(p) for p in paths],
                probe=dict(hidden=HIDDEN, activation="ReLU", loss="BCEWithLogits", optimizer="Adam",
                           per_generator=True))
    for seed in a.seeds:
        r = train_one_seed(seed, df, X, gens, a, log)
        sc = r["scores"]
        out[f"score_seed{seed}"] = sc
        out[f"threshold_seed{seed}"] = r["threshold"]
        out[f"pred_seed{seed}"] = np.where(np.isnan(sc), np.nan, (sc >= r["threshold"]).astype(float))
        ev = {}
        for b in sorted(df.benchmark.unique()):
            sp = "heldout" if b in C.HELDOUT else "test"
            m = (df.benchmark.values == b) & (df.split.values == sp)
            ev[f"{b}/{sp}"] = C.per_problem_kendall(df[m].assign(score=sc[m]), "score")[0]
        meta["seeds"][str(seed)] = dict(threshold=r["threshold"], best_epoch=r["best_epoch"],
                                        best_val_tau=r["best_val_tau"], history=r["history"], eval_tau=ev)
        log(f"[seed {seed}] best epoch {r['best_epoch']} val_tau {r['best_val_tau']:.4f} thr {r['threshold']:.4f} "
            f"eval tau {ev}")
    sc = [f"score_seed{s}" for s in a.seeds]
    out["score"] = out[sc].mean(axis=1, skipna=False)
    out["method"] = METHOD
    C.check_coverage(df, out)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_parquet(a.out + ".tmp", index=False)
    os.replace(a.out + ".tmp", a.out)
    meta["runtime_s"] = time.time() - t0
    meta["log"] = log_lines
    json.dump(meta, open(a.out + ".meta.json", "w"), indent=1, default=str)
    log(f"[done] {len(out)} rows -> {a.out} ({time.time() - t0:.0f}s)")
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract", help="GPU pass: hidden states of one generator")
    e.add_argument("--gen", required=True, choices=sorted(GENERATORS))
    e.add_argument("--model-id", default=None, help="override the generator's HF id (smoke tests only)")
    e.add_argument("--data-dir", default=C.DEFAULT_DATA_DIR)
    e.add_argument("--inputs", nargs="*", help="explicit parquet paths (default: the 4 benchmarks of --gen)")
    e.add_argument("--problems-csv", default=C.DEFAULT_PROBLEMS_CSV,
                   help="source of the exact generation prompts (only benchmark, task_id, prompt are read)")
    e.add_argument("--feats-dir", default=DEFAULT_FEATS_DIR)
    e.add_argument("--device", default="cuda")
    e.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    e.add_argument("--r1-think", choices=["empty", "none"], default="empty")
    e.add_argument("--chunk", type=int, default=64, help="rows per resumable chunk")
    e.add_argument("--max-rows", type=int, default=None, help="first N rows PER INPUT FILE (testing)")
    e.add_argument("--check-hooks", action=argparse.BooleanOptionalAction, default=True,
                   help="on the first row of every chunk, compare the hook features with output_hidden_states")
    e.add_argument("--wait-hours", type=float, default=6.0)
    e.add_argument("--poll-seconds", type=int, default=60)
    e.add_argument("--max-used-gb", type=float, default=None,
                   help="start only when the GPU has at most this much in use (default: 10 for >30 GB models)")
    e.add_argument("--min-free-gb", type=float, default=None,
                   help="start only when this much is free (default: weights + 8 GB for smaller models)")
    t = sub.add_parser("train", help="probe training / scoring from saved features")
    t.add_argument("--data-dir", default=C.DEFAULT_DATA_DIR)
    t.add_argument("--inputs", nargs="*")
    t.add_argument("--splits", help="JSON {benchmark: {task_id: train|val|test}}")
    t.add_argument("--problems-csv-splits", default=None, help="alternative split source (problems.csv)")
    t.add_argument("--split-report", default=C.DEFAULT_SPLIT_REPORT, help="'' to skip the count check")
    t.add_argument("--allow-missing-splits", action="store_true")
    t.add_argument("--feats-dir", default=DEFAULT_FEATS_DIR)
    t.add_argument("--out", required=True)
    t.add_argument("--token", choices=list(TOKENS), default="last")
    t.add_argument("--layer", default="last", help="'last' or a hidden_states index present in the features")
    t.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    t.add_argument("--epochs", type=int, default=EPOCHS)
    t.add_argument("--batch-size", type=int, default=BATCH)
    t.add_argument("--lr", type=float, default=LR)
    t.add_argument("--threads", type=int, default=1, help="torch CPU threads for the probe")
    t.add_argument("--max-rows", type=int, default=None, help="first N rows PER INPUT FILE (testing)")
    a = ap.parse_args(argv)
    if a.cmd == "train" and not a.splits and not a.problems_csv_splits:
        ap.error("give --splits or --problems-csv-splits")
    return a


def main(argv=None):
    a = parse_args(argv)
    if a.cmd == "extract":
        return extract(a)
    train(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
