#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))

TEMPLATE = ("Determine the correctness of the code snippet. \n"
            "Please reason step by step within <think></think>, and put your final answer within <answer></answer>.\n"
            "\n"
            "Problem Statement:\n"
            "{{PROBLEM}}\n"
            "\n"
            "Code Snippet:\n"
            "{{CODE}}\n"
            "\n")

K_SAMPLES = 7
TEMPERATURE = 0.6
MAX_TOKENS = 4096 * 2
MAX_MODEL_LEN = 4096 * 2
GPU_MEM_UTIL = 0.85
MODEL_IDS = {"1.5B": "Code-DiTing/Code-DiTing-1.5B", "7B": "Code-DiTing/Code-DiTing-7B"}


def build_prompt(problem, code) -> str:
    return TEMPLATE.replace("{{PROBLEM}}", str(problem)).replace("{{CODE}}", str(code))


_ANS = re.compile(r"<answer>(.*?)</answer>", re.S | re.I)


def parse_answer(text: str):
    m = _ANS.findall(text or "")
    if not m:
        return None
    a = re.sub(r"[^a-z ]", " ", m[-1].lower()).split()
    if not a:
        return None
    if a[0] == "yes":
        return 1
    if a[0] == "no":
        return 0
    return None


def vote(samples):
    parsed = [parse_answer(s.get("text", "")) for s in samples]
    n_yes = sum(1 for p in parsed if p == 1)
    n_no = sum(1 for p in parsed if p == 0)
    n_unp = sum(1 for p in parsed if p is None)
    n_trunc = sum(1 for s in samples if s.get("finish_reason") == "length")
    n_votes = n_yes + n_no
    score = n_yes / n_votes if n_votes else float("nan")
    maj = 1.0 if n_yes > n_no else (0.0 if n_no > n_yes else float("nan"))
    return dict(score=score, n_votes=n_votes, n_yes=n_yes, n_no=n_no, n_unparsed=n_unp,
                n_truncated=n_trunc, majority=maj,
                score_all=(n_yes / len(samples)) if samples else float("nan"),
                n_samples=len(samples))


def cmd_prepare(a):
    sys.path.insert(0, HERE)
    import common as C
    paths = a.inputs or C.discover_parquets(a.data_dir, a.benchmarks)
    df = C.load_rows(paths, max_rows=a.max_rows, keep_eval_cols=False)
    view = C.model_input_view(df)
    os.makedirs(os.path.dirname(os.path.abspath(a.prompts)), exist_ok=True)
    with open(a.prompts, "w") as f:
        for r in view.itertuples(index=False):
            f.write(json.dumps({"row_id": r.row_id, "content": build_prompt(r.docstring, r.code)}) + "\n")
    json.dump({"inputs": [os.path.abspath(p) for p in paths], "n_rows": len(view), "max_rows": a.max_rows},
              open(a.prompts + ".manifest.json", "w"), indent=1)
    print(f"[prepare] {len(view)} rows from {len(paths)} files -> {a.prompts}")


def _read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def _done_ids(p):
    if not os.path.exists(p):
        return set()
    out = set()
    with open(p) as f:
        for l in f:
            try:
                out.add(json.loads(l)["row_id"])
            except Exception:
                pass
    return out


def _row_seed(base, row_id):
    return (base * 1000003 + zlib.crc32(row_id.encode())) % (2 ** 31 - 1)


def cmd_generate(a):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    model = MODEL_IDS.get(a.model, a.model)
    rows = _read_jsonl(a.prompts)
    done = _done_ids(a.out)
    todo = [r for r in rows if r["row_id"] not in done]
    print(f"[generate] {len(rows)} prompts, {len(done)} already done, {len(todo)} to do, model={model}, "
          f"backend={a.backend}, k={a.k}, T={a.temperature}, max_tokens={a.max_tokens}, max_model_len={a.max_model_len}")
    if not todo:
        return
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    meta = dict(judge_model=model, k=a.k, temperature=a.temperature, max_tokens=a.max_tokens,
                max_model_len=a.max_model_len, backend=a.backend, seed=a.seed)

    if a.backend == "mock":
        gen = _MockGen(a)
    elif a.backend == "hf":
        gen = _HFGen(model, a)
    else:
        gen = _VLLMGen(model, a)

    t0 = time.time()
    with open(a.out, "a") as f:
        for i in range(0, len(todo), a.chunk):
            chunk = todo[i:i + a.chunk]
            for rec in gen(chunk):
                rec.update(meta)
                f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"[generate] {min(i + a.chunk, len(todo))}/{len(todo)} rows, {time.time() - t0:.0f}s", flush=True)


class _MockGen:
    def __init__(self, a):
        self.a = a

    def __call__(self, chunk):
        outs = []
        for r in chunk:
            h = zlib.crc32(r["row_id"].encode())
            samples = []
            for j in range(self.a.k):
                v = (h >> j) & 3
                txt = ["<think>x</think>\n<answer>Yes</answer>", "<think>x</think>\n<answer>No</answer>",
                       "<think>x</think>\n<answer>Yes</answer>", "<think>never finished"][v]
                samples.append({"text": txt, "finish_reason": "length" if v == 3 else "stop", "n_tokens": 5})
            outs.append({"row_id": r["row_id"], "prompt_tokens": len(r["content"]) // 4, "samples": samples, "error": None})
        return outs


class _HFGen:
    def __init__(self, model, a):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.a = torch, a
        self.tok = AutoTokenizer.from_pretrained(model)
        self.dev = a.device
        self.m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32).to(self.dev).eval()

    def __call__(self, chunk):
        outs = []
        for r in chunk:
            prompt = self.tok.apply_chat_template([{"role": "user", "content": r["content"]}],
                                                  tokenize=False, add_generation_prompt=True)
            ids = self.tok(prompt, return_tensors="pt").to(self.dev)
            n_prompt = int(ids["input_ids"].shape[1])
            if n_prompt >= self.a.max_model_len:
                outs.append({"row_id": r["row_id"], "prompt_tokens": n_prompt, "samples": [],
                             "error": f"prompt_too_long({n_prompt}>={self.a.max_model_len})"}); continue
            self.torch.manual_seed(_row_seed(self.a.seed, r["row_id"]))
            max_new = min(self.a.max_tokens, self.a.max_model_len - n_prompt)
            with self.torch.no_grad():
                g = self.m.generate(**ids, do_sample=True, temperature=self.a.temperature, top_p=1.0, top_k=0,
                                    max_new_tokens=max_new, num_return_sequences=self.a.k,
                                    pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
            samples = []
            for seq in g:
                new = seq[n_prompt:]
                eos = (new == self.tok.eos_token_id).nonzero()
                n_new = int(eos[0]) if len(eos) else len(new)
                samples.append({"text": self.tok.decode(new[:n_new], skip_special_tokens=True),
                                "finish_reason": "stop" if len(eos) else "length", "n_tokens": n_new})
            outs.append({"row_id": r["row_id"], "prompt_tokens": n_prompt, "samples": samples, "error": None})
        return outs


class _VLLMGen:
    def __init__(self, model, a):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        self.SP, self.a = SamplingParams, a
        self.tok = AutoTokenizer.from_pretrained(model)
        self.llm = LLM(model=model, trust_remote_code=True, max_model_len=a.max_model_len,
                       gpu_memory_utilization=a.gpu_memory_utilization, seed=a.seed)

    def __call__(self, chunk):
        prompts, keep, outs = [], [], {}
        for r in chunk:
            p = self.tok.apply_chat_template([{"role": "user", "content": r["content"]}],
                                             tokenize=False, add_generation_prompt=True)
            n = len(self.tok(p)["input_ids"])
            if n >= self.a.max_model_len:
                outs[r["row_id"]] = {"row_id": r["row_id"], "prompt_tokens": n, "samples": [],
                                     "error": f"prompt_too_long({n}>={self.a.max_model_len})"}
            else:
                prompts.append(p); keep.append((r["row_id"], n))
        if prompts:
            sps = [self.SP(temperature=self.a.temperature, max_tokens=self.a.max_tokens, n=self.a.k,
                           seed=_row_seed(self.a.seed, rid)) for rid, _ in keep]
            res = self.llm.generate(prompts, sps)
            for (rid, n), o in zip(keep, res):
                outs[rid] = {"row_id": rid, "prompt_tokens": n, "error": None,
                             "samples": [{"text": c.text, "finish_reason": c.finish_reason,
                                          "n_tokens": len(c.token_ids)} for c in o.outputs]}
        return [outs[r["row_id"]] for r in chunk]


def cmd_aggregate(a):
    sys.path.insert(0, HERE)
    import numpy as np
    import pandas as pd
    import common as C
    man = json.load(open(a.prompts + ".manifest.json"))
    df = C.load_rows(man["inputs"], max_rows=man["max_rows"], keep_eval_cols=False)
    raw = {}
    if os.path.exists(a.raw):
        with open(a.raw) as f:
            for l in f:
                try:
                    r = json.loads(l)
                except Exception:
                    continue
                raw[r["row_id"]] = r
    recs = []
    for rid in df.row_id:
        r = raw.get(rid)
        if r is None:
            recs.append(dict(row_id=rid, score=np.nan, n_votes=0, n_yes=0, n_no=0, n_unparsed=0, n_truncated=0,
                             majority=np.nan, score_all=np.nan, n_samples=0, prompt_tokens=np.nan,
                             error="not_generated", judge_model=None, k=np.nan, temperature=np.nan))
            continue
        v = vote(r.get("samples") or [])
        err = r.get("error")
        if err is None and v["n_samples"] == 0:
            err = "no_samples"
        elif err is None and v["n_votes"] == 0:
            err = "all_unparsed"
        recs.append(dict(row_id=rid, **v, prompt_tokens=r.get("prompt_tokens"), error=err,
                         judge_model=r.get("judge_model"), k=r.get("k"), temperature=r.get("temperature")))
    res = pd.DataFrame(recs)
    out = df[["row_id"] + C.KEY_COLS].merge(res, on="row_id", how="left", validate="one_to_one")
    out["code_contains_assert"] = df["code"].map(C.code_contains_assert).values
    out["method"] = "CODE-DiTing-" + a.tag if a.tag else "CODE-DiTing"
    C.check_coverage(df, out)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_parquet(a.out, index=False)
    print(f"[aggregate] {len(out)} rows -> {a.out}; score NaN: {int(out.score.isna().sum())}; "
          f"unparsed samples: {int(out.n_unparsed.sum())}; errors: {out.error.value_counts().to_dict()}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--data-dir", default=os.environ.get("ICTEVAL_ROOT", os.path.expanduser("~/ICTEVAL")))
    p.add_argument("--inputs", nargs="*", help="explicit parquet paths (default: all 4 benchmarks in --data-dir)")
    p.add_argument("--benchmarks", nargs="*", default=["HumanEvalPlus", "MBPP", "BigCodeBench", "LiveCodeBench"])
    p.add_argument("--max-rows", type=int, default=None, help="first N rows PER INPUT FILE (testing)")
    p.add_argument("--prompts", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--prompts", required=True)
    g.add_argument("--out", required=True, help="raw samples JSONL (appended; resumable)")
    g.add_argument("--model", default="7B", help="1.5B | 7B | HF id or local path")
    g.add_argument("--backend", choices=["vllm", "hf", "mock"], default="vllm")
    g.add_argument("--k", type=int, default=K_SAMPLES)
    g.add_argument("--temperature", type=float, default=TEMPERATURE)
    g.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    g.add_argument("--max-model-len", type=int, default=MAX_MODEL_LEN)
    g.add_argument("--gpu-memory-utilization", type=float, default=GPU_MEM_UTIL)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--chunk", type=int, default=2048, help="rows per vLLM call (results flushed after each)")
    g.add_argument("--device", default="cpu", help="hf backend only")
    r = sub.add_parser("aggregate")
    r.add_argument("--prompts", required=True)
    r.add_argument("--raw", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--tag", default="", help="e.g. 7B / 1.5B, stored in the method column")
    a = ap.parse_args(argv)
    {"prepare": cmd_prepare, "generate": cmd_generate, "aggregate": cmd_aggregate}[a.cmd](a)


if __name__ == "__main__":
    main()
