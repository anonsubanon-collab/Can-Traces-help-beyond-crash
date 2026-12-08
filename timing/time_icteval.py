#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import platform
import re
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
for _k in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
    os.environ.setdefault(_k, "1")
sys.path.insert(0, HERE)
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "trace_budget"))
sys.path.insert(0, os.path.join(REPO, "baselines"))

import harness_nb as H

DATA_DIR = os.environ.get("ICTEVAL_ROOT", os.path.expanduser("~/ICTEVAL"))
SPLITS_JSON = f"{DATA_DIR}/baselines/splits.json"
PROBLEMS_CSV = f"{DATA_DIR}/dump_v3fresh/problems.csv"
MBPP_ASSERTS = f"{DATA_DIR}/mbppplus_asserts_v3fresh.json"
CKPT = f"{DATA_DIR}/C_unix+unix_ft_NLcode__trace_Huma+MBPP+BigC|Dee+Lla+Qwe_v3fresh.pt"
VERIFY_JSON = os.path.join(REPO, "trace_budget", "results", "verify_ckpt.json")
BENCHES = ["HumanEvalPlus", "MBPP", "BigCodeBench", "LiveCodeBench"]
GENS = ["DeepSeek", "Llama", "Qwen"]
SEED = 20261121
FRAC = 0.5
BATCH = 32
BOOT_B = 2000
ROW_WATCHDOG_S = 3600
COLS = ["benchmark", "model", "task_id", "sol_idx", "coverage_r", "docstring", "code", "trace", "traces_json",
        "inputs_json", "n_total", "n_used", "label_full", "crashed"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_population(benches):
    import common
    sp_json = common.load_splits(splits_json=SPLITS_JSON)
    sp_csv = common.load_splits(problems_csv=PROBLEMS_CSV)
    for b in ("HumanEvalPlus", "MBPP", "BigCodeBench"):
        tj = {t for (bb, t), s in sp_json.items() if bb == b and s == "test"}
        tc = {t for (bb, t), s in sp_csv.items() if bb == b and s == "test"}
        assert tj == tc, f"splits.json and problems.csv disagree on the {b} test split"
    frames = []
    for b in benches:
        for g in GENS:
            d = pd.read_parquet(f"{DATA_DIR}/rich_{b}_{g}_v3fresh.parquet", columns=COLS)
            d = d[np.isclose(d.coverage_r.astype(float), FRAC)].copy()
            d["split"] = common.assign_splits(d, sp_json).values
            frames.append(d if b == "LiveCodeBench" else d[d.split == "test"])
    df = pd.concat(frames, ignore_index=True)
    df["task_id"] = df.task_id.astype(str)
    assert not df.duplicated(["benchmark", "model", "task_id", "sol_idx"]).any()
    return df


def draw_sample(pop, n_per_bench, seed=SEED):
    out = []
    for bi, b in enumerate(BENCHES):
        rng = np.random.default_rng([seed, bi])
        d = pop[pop.benchmark == b]
        if not len(d):
            continue
        full = d.groupby("task_id").model.nunique()
        tasks = np.array(sorted(full[full == len(GENS)].index))
        k = min(len(tasks), int(math.ceil(n_per_bench / len(GENS))))
        pick = set(rng.choice(tasks, size=k, replace=False).tolist())
        s = d[d.task_id.isin(pick)]
        out.append(s.sample(frac=1.0, random_state=int(rng.integers(2**31))))
    return pd.concat(out, ignore_index=True)


def load_specs(sample):
    need = {b: set(sample.task_id[sample.benchmark == b]) for b in BENCHES}
    specs = {}
    prob = pd.read_csv(PROBLEMS_CSV, dtype={"task_id": str})
    prob = prob.set_index(["benchmark", "task_id"])
    if need["HumanEvalPlus"] or need["MBPP"]:
        mp_asserts = json.load(open(MBPP_ASSERTS))["asserts"]
    for t in need["HumanEvalPlus"]:
        p = prob.loc[("HumanEvalPlus", t)]
        a = json.loads(p.assertions)
        n_use = max(1, int(round(int(p.n_assertions) * FRAC)))
        assert n_use <= len(a) and all(len(x) < 4000 for x in a[:n_use]), f"problems.csv truncation hits {t}"
        specs[("HumanEvalPlus", t)] = dict(entry=p.entry_point, prompt=p.prompt, n_all=int(p.n_assertions),
                                           exposed=a[:n_use])
    for t in need["MBPP"]:
        p = prob.loc[("MBPP", t)]
        a = list(mp_asserts[t.replace("MBPP/", "Mbpp/")])
        n_use = max(1, int(round(len(a) * FRAC)))
        specs[("MBPP", t)] = dict(entry=p.entry_point, prompt=p.prompt, n_all=len(a), exposed=a[:n_use])
    if need["BigCodeBench"] or need["LiveCodeBench"]:
        from datasets import load_dataset
    if need["BigCodeBench"]:
        bcb = {r["task_id"]: r for r in load_dataset("bigcode/bigcodebench", split="v0.1.4")
               if r["task_id"] in need["BigCodeBench"]}
        for t in need["BigCodeBench"]:
            r = bcb[t]
            test_src = r.get("test", "") or ""
            meths = H._bcb_methods(test_src)
            n_use = max(1, int(round(len(meths) * FRAC)))
            specs[("BigCodeBench", t)] = dict(entry=r.get("entry_point", "task_func"), test_src=test_src,
                                              code_prompt=(r.get("code_prompt") or r.get("complete_prompt") or ""),
                                              n_all=len(meths), exposed=meths[:n_use])
    if need["LiveCodeBench"]:
        ds = load_dataset("livecodebench/code_generation_lite", "release_v6", split="test", trust_remote_code=True)
        want = {t.split("/", 1)[1] for t in need["LiveCodeBench"]}
        for r in ds:
            if r["question_id"] not in want:
                continue
            r = dict(r)
            tests = H._lcb_parse_tests(r)
            ev = tests[:H.MAX_IO_TESTS]
            n_use = max(1, int(round(len(ev) * FRAC)))
            specs[("LiveCodeBench", "LCB/" + r["question_id"])] = dict(entry="__lcb_run__", n_all=len(ev),
                                                                       exposed=ev[:n_use])
    missing = [(b, t) for b in BENCHES for t in need[b] if (b, t) not in specs]
    assert not missing, f"no problem spec for {missing[:5]}"
    return specs


def exposed_inputs(bench, spec):
    if bench in ("HumanEvalPlus", "MBPP"):
        return [c for c in (H._strip_assert_to_call(a, spec["entry"]) for a in spec["exposed"]) if c]
    if bench == "LiveCodeBench":
        return [i[:2000] for i, _ in spec["exposed"]]
    return H._bcb_calls(spec["test_src"], spec["exposed"], spec["entry"])


def full_solution(bench, row, spec):
    code = row["code"]
    if bench == "HumanEvalPlus":
        return code
    if bench == "MBPP":
        return H.build_full_solution({"prompt": spec["prompt"]}, code)
    if bench == "BigCodeBench":
        body = code
        if "def task_func" in body:
            return body
        if spec["code_prompt"]:
            return spec["code_prompt"].rstrip() + "\n" + H._bcb_fix_body(body)
        return H.build_full_solution({"prompt": spec.get("prompt", "")}, body)
    return code


def collect_traces(bench, row, spec, verbatim):
    fs = full_solution(bench, row, spec)
    n_to = 0
    if bench in ("HumanEvalPlus", "MBPP"):
        trs = []
        for a in spec["exposed"]:
            if verbatim:
                tr, _ = H.collect_trace_safe(fs, [a], spec["entry"])
            else:
                tr = H._collect_trace_only_impl(fs, [a], spec["entry"])
            trs.append(tr)
        n_to = sum(t.count("CALLEXC:TimeoutError") for t in trs)
    elif bench == "LiveCodeBench":
        trs = []
        for inp_str, exp_str in spec["exposed"]:
            tc_tr, _ = H.collect_trace_lcb(row["code"], [(inp_str, exp_str)])
            trs.append(tc_tr)
        n_to = sum(t.count("ERROR:Timeout") for t in trs)
    else:
        _rt = H.bcb_exposed(fs, spec["test_src"], spec["exposed"], "trace")
        if _rt.get("timeout"):
            trs = ["TRACE_TIMEOUT"]; n_to = 1
        elif not _rt.get("import_ok", False):
            trs = [str(_rt.get("harness_exc") or "IMPORT_FAIL")]
        else:
            trs = _rt.get("traces") or ["no_events"]
    return trs, n_to


def _child(conn, bench, row, spec, verbatim):
    try:
        t0 = time.perf_counter()
        trs, n_to = collect_traces(bench, row, spec, verbatim)
        dt = time.perf_counter() - t0
        conn.send(("ok", trs, n_to, dt, None))
    except BaseException as e:
        conn.send(("err", None, 0, float("nan"), f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"))
    finally:
        conn.close()
        os._exit(0)


def run_trace_child(bench, row, spec, verbatim):
    ctx = mp.get_context("fork")
    a, b = ctx.Pipe(duplex=False)
    t0 = time.perf_counter()
    p = ctx.Process(target=_child, args=(b, bench, row, spec, verbatim))
    p.start(); b.close()
    res = None
    if a.poll(ROW_WATCHDOG_S):
        try:
            res = a.recv()
        except EOFError:
            res = None
    wall = time.perf_counter() - t0
    if p.is_alive():
        p.kill()
    p.join(10)
    if res is None:
        return dict(status="watchdog" if wall >= ROW_WATCHDOG_S else "child_died", traces=None, n_timeouts=0,
                    t_trace=float("nan"), t_trace_wall=wall, error=None)
    st, trs, n_to, dt, err = res
    return dict(status=st, traces=trs, n_timeouts=n_to, t_trace=dt, t_trace_wall=wall, error=err)


_NORM = [(re.compile(r"bcb_exp_[A-Za-z0-9_]{0,8}"), "bcb_exp_XXXXXXXX"),
         (re.compile(r"/tmp/tmp[A-Za-z0-9_]{0,8}"), "/tmp/tmpXXXXXXXX"),
         (re.compile(r"/tmp/[A-Za-z0-9_]{8}\b"), "/tmp/XXXXXXXX"),
         (re.compile(r"0x[0-9a-fA-F]{6,16}"), "0xADDR")]


def normalize(t):
    for rx, rep in _NORM:
        t = rx.sub(rep, t)
    return t


def trace_text(traces):
    import run_tb
    return run_tb.orig_trace_text({"traces_json": json.dumps(traces), "trace": ""})


def phase_traces(sample, specs, verbatim, logf):
    import run_tb
    recs = []
    for i, r in enumerate(sample.to_dict("records")):
        b = r["benchmark"]; spec = specs[(b, r["task_id"])]
        exp_in = exposed_inputs(b, spec)
        same_tests = (exp_in == json.loads(r["inputs_json"])) and (spec["n_all"] == int(r["n_total"])) \
            and (len(spec["exposed"]) == int(r["n_used"]))
        res = run_trace_child(b, r, spec, verbatim)
        cached_list = run_tb._trace_list(r)
        rec = dict(benchmark=b, generator=r["model"], task_id=r["task_id"], sol_idx=int(r["sol_idx"]),
                   n_exposed_tests=len(spec["exposed"]), n_total_tests=spec["n_all"], same_tests=bool(same_tests),
                   status=res["status"], error=res["error"], t_trace=res["t_trace"], t_trace_wall=res["t_trace_wall"],
                   timeouts_hit=int(res["n_timeouts"]), label_full=int(r["label_full"]), crashed=int(r["crashed"]))
        if res["traces"] is not None:
            txt = trace_text(res["traces"]); ctxt = run_tb.orig_trace_text(r)
            rec.update(trace_text=txt, cached_text=ctxt, trace_chars=len(txt), trace_chars_full=len(" [SEP] ".join(res["traces"])),
                       n_traces=len(res["traces"]), match_text=(txt == ctxt),
                       match_full=(res["traces"] == cached_list),
                       match_norm=(normalize(txt) == normalize(ctxt)))
        else:
            rec.update(trace_text=None, cached_text=run_tb.orig_trace_text(r), trace_chars=np.nan, trace_chars_full=np.nan, n_traces=0, match_text=False,
                       match_full=False, match_norm=False)
        recs.append(rec)
        logf(f"[trace {i+1}/{len(sample)}] {b}/{r['model']}/{r['task_id']} n_exp={rec['n_exposed_tests']} "
             f"t={rec['t_trace']:.3f}s to={rec['timeouts_hit']} match={rec['match_text']}/{rec['match_norm']} {res['status']}"
             + (f" ERR {res['error'][:200]}" if res["error"] else ""))
    return pd.DataFrame(recs)


def load_model(device):
    import torch
    import run_tb
    t0 = time.perf_counter()
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    tok = run_tb.load_encoder("cpu")[0]
    mdl = run_tb.GroupingModel([run_tb.load_encoder("cpu")[1] for _ in run_tb.ENC_NAMES],
                               freeze=ck.get("freeze", False))
    mdl.load_state_dict(ck["state_dict"]); mdl = mdl.to(device).eval()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return tok, mdl, time.perf_counter() - t0, float(ck.get("tau", float("nan")))


def tokenize(tok, texts):
    import run_tb
    return tok(texts, max_length=run_tb.MAX_CODE_LEN, truncation=True, padding="max_length", return_tensors="pt")


def phase_model(sample, tr, tok, mdl, device, warmup, batch, logf):
    import torch
    import run_tb
    sync = (lambda: torch.cuda.synchronize()) if device.startswith("cuda") else (lambda: None)
    rows = sample.to_dict("records")
    g1 = [run_tb.nlcode_text(r) for r in rows]
    g2 = [t if isinstance(t, str) else "" for t in tr.trace_text]

    def fwd(e1, e2):
        b = {"ids_0": e1["input_ids"].to(device), "mask_0": e1["attention_mask"].to(device),
             "ids_1": e2["input_ids"].to(device), "mask_1": e2["attention_mask"].to(device)}
        return mdl(**b)

    with torch.inference_mode():
        for k in range(warmup):
            fwd(tokenize(tok, [g1[k % len(g1)]]), tokenize(tok, [g2[k % len(g2)]])); sync()
        nb = min(batch, len(g1))
        for _ in range(max(1, warmup // 5)):
            fwd(tokenize(tok, (g1 * batch)[:nb]), tokenize(tok, (g2 * batch)[:nb])); sync()
        t_tok, t_fwd, ntok1, ntok2, score = [], [], [], [], []
        for i in range(len(rows)):
            t0 = time.perf_counter()
            e1 = tokenize(tok, [g1[i]]); e2 = tokenize(tok, [g2[i]])
            t1 = time.perf_counter()
            sync(); t2 = time.perf_counter()
            s = fwd(e1, e2); sync()
            t3 = time.perf_counter()
            sv = float(s.float().cpu().item())
            t_tok.append(t1 - t0); t_fwd.append(t3 - t2); score.append(sv)
            ntok1.append(int(e1["attention_mask"].sum())); ntok2.append(int(e2["attention_mask"].sum()))
        bt_tok, bt_fwd, bidx, brows = [], [], [], []
        for j, s0 in enumerate(range(0, len(rows), batch)):
            sl = slice(s0, min(len(rows), s0 + batch)); n = sl.stop - sl.start
            t0 = time.perf_counter()
            e1 = tokenize(tok, g1[sl]); e2 = tokenize(tok, g2[sl])
            t1 = time.perf_counter(); sync(); t2 = time.perf_counter()
            fwd(e1, e2); sync()
            t3 = time.perf_counter()
            bt_tok += [(t1 - t0) / n] * n; bt_fwd += [(t3 - t2) / n] * n; bidx += [j] * n
            brows.append(dict(batch=j, n_rows=n, t_tok_batch=t1 - t0, t_fwd_batch=t3 - t2))
            logf(f"  batch {j}: n={n} tok={t1-t0:.3f}s fwd={t3-t2:.3f}s")
    out = pd.DataFrame(dict(t_tok=t_tok, t_fwd_bs1=t_fwd, score=score, ntok_nlcode=ntok1, ntok_trace=ntok2,
                            t_tok_batched=bt_tok, t_fwd_batched=bt_fwd, batch_id=bidx))
    return out, pd.DataFrame(brows)


def _sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:
        return f"ERR {e}"


def gpu_snapshot():
    q = _sh("nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader")
    apps = _sh("nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader")
    procs = []
    for ln in apps.splitlines():
        parts = [x.strip() for x in ln.split(",")]
        if len(parts) >= 3 and parts[0].isdigit():
            procs.append(dict(pid=int(parts[0]), name=parts[1], mem=parts[2]))
    me = os.getpid()
    others = [p for p in procs if p["pid"] != me]
    return dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), uptime=_sh("uptime"), loadavg=list(os.getloadavg()),
                gpu=q, gpu_procs=procs, other_gpu_procs=others)


def env_info(device):
    import torch
    import transformers
    lscpu = _sh("lscpu")
    def lf(k):
        for ln in lscpu.splitlines():
            if ln.split(":")[0].strip() == k:
                return ln.split(":", 1)[1].strip()
        return None
    info = dict(host=platform.node(), python=sys.version.split()[0], platform=platform.platform(),
                cpu_model=lf("Model name"), logical_cpus=os.cpu_count(),
                cores_per_socket=lf("Core(s) per socket"), sockets=lf("Socket(s)"), threads_per_core=lf("Thread(s) per core"),
                mem_total=_sh("grep MemTotal /proc/meminfo"), torch=torch.__version__, cuda=torch.version.cuda,
                cudnn=(torch.backends.cudnn.version() if torch.cuda.is_available() else None),
                transformers=transformers.__version__, torch_threads=torch.get_num_threads(), device=device,
                gpu_name=(torch.cuda.get_device_name(0) if device.startswith("cuda") else _sh(
                    "nvidia-smi --query-gpu=name --format=csv,noheader")),
                nvidia_driver=_sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader"),
                bcb_python=H.BCB_PY, bcb_python_version=_sh(f"{H.BCB_PY} -V"), lcb_python=sys.executable,
                ckpt=CKPT, harness_module=os.path.join(HERE, "harness_nb.py"),
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    return info


def _stats(x, rng, B=BOOT_B):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if not len(x):
        return dict(n=0, mean=np.nan, median=np.nan, p90=np.nan, ci_lo=np.nan, ci_hi=np.nan)
    bm = x[rng.integers(0, len(x), size=(B, len(x)))].mean(1)
    return dict(n=len(x), mean=x.mean(), median=np.median(x), p90=np.percentile(x, 90),
                ci_lo=np.percentile(bm, 2.5), ci_hi=np.percentile(bm, 97.5))


METRICS = ["t_trace", "t_tok", "t_fwd_bs1", "t_e2e_bs1", "t_tok_batched", "t_fwd_batched", "t_e2e_batched",
           "t_model_bs1", "t_model_batched"]


def summarize(rows):
    rng = np.random.default_rng(SEED)
    out = []
    groups = [(b, rows[rows.benchmark == b]) for b in BENCHES if (rows.benchmark == b).any()] + [("ALL", rows)]
    for b, d in groups:
        for m in METRICS:
            out.append(dict(benchmark=b, level="solution", metric=m, **_stats(d[m], rng)))
        prob = d.groupby(["benchmark", "task_id"])
        full = prob.size() == len(GENS)
        pd_ = prob[METRICS].sum(min_count=len(GENS))[full]
        for m in METRICS:
            out.append(dict(benchmark=b, level=f"problem_x{len(GENS)}", metric=m, **_stats(pd_[m], rng)))
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["time", "verify"], default="time")
    ap.add_argument("--n-per-bench", type=int, default=None, help="rows per benchmark (rounded up to whole problems "
                    "x 3 generators; capped at the population). default 100 (smoke: 4)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--require-idle", action="store_true", help="abort if another GPU process is present at start; "
                    "mark the run INVALID (exit 3) if one appears later")
    ap.add_argument("--out", required=True)
    ap.add_argument("--benchmarks", nargs="+", default=BENCHES, choices=BENCHES)
    ap.add_argument("--smoke", action="store_true", help="tiny run, results flagged smoke (not for the paper)")
    ap.add_argument("--threads", type=int, default=None, help="torch intra-op threads (default: torch default)")
    ap.add_argument("--warmup", type=int, default=None, help="bs1 warm-up forwards (default 20; smoke 2)")
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)
    if a.smoke and a.require_idle:
        ap.error("--smoke and --require-idle are exclusive")
    n_per = a.n_per_bench or (4 if a.smoke else 100)
    warm = a.warmup if a.warmup is not None else (2 if a.smoke else 20)
    os.makedirs(a.out, exist_ok=True)
    logfh = open(os.path.join(a.out, "run.log"), "a")

    def logf(*m):
        s = time.strftime("%H:%M:%S") + " " + " ".join(str(x) for x in m)
        print(s, flush=True); logfh.write(s + "\n"); logfh.flush()

    snaps = {"start": gpu_snapshot()}
    invalid = []
    logf(f"start: {snaps['start']['uptime']} | GPU {snaps['start']['gpu']} | procs {snaps['start']['gpu_procs']}")
    if a.require_idle and snaps["start"]["other_gpu_procs"]:
        logf("!!! --require-idle: other GPU processes present, refusing to measure: "
             f"{snaps['start']['other_gpu_procs']}")
        sys.exit(3)
    if a.require_idle and snaps["start"]["loadavg"][0] > 1.0:
        logf(f"!!! WARNING: 1-min load average {snaps['start']['loadavg'][0]:.2f} > 1.0 at start (CPU not idle)")
        invalid.append(f"loadavg1 {snaps['start']['loadavg'][0]:.2f} > 1.0 at start")

    def check_idle(tag):
        s = gpu_snapshot(); snaps[tag] = s
        if a.require_idle and s["other_gpu_procs"]:
            msg = f"other GPU process present at '{tag}': {s['other_gpu_procs']}"
            invalid.append(msg); logf("!!! RUN INVALID: " + msg)

    pop = load_population(a.benchmarks)
    sample = draw_sample(pop, n_per, a.seed)
    logf(f"population rows {pop.groupby('benchmark').size().to_dict()}; sample "
         f"{sample.groupby(['benchmark', 'model']).size().to_dict()}")
    specs = load_specs(sample)
    logf("problem specs loaded")

    tr = phase_traces(sample, specs, verbatim=(a.mode == "verify"), logf=logf)
    check_idle("after_traces")
    tr.drop(columns=["trace_text", "cached_text"]).to_parquet(os.path.join(a.out, f"{a.mode}_traces.parquet"),
                                                              index=False)
    with open(os.path.join(a.out, f"{a.mode}_mismatches.jsonl"), "w") as fh:
        for r in tr[~tr.match_text].to_dict("records"):
            x, y = r["trace_text"] or "", r["cached_text"] or ""
            k = next((i for i in range(min(len(x), len(y))) if x[i] != y[i]), min(len(x), len(y)))
            fh.write(json.dumps(dict(benchmark=r["benchmark"], generator=r["generator"], task_id=r["task_id"],
                                     match_norm=bool(r["match_norm"]), status=r["status"], error=r["error"],
                                     first_diff=k, new=x[max(0, k - 150):k + 250], cached=y[max(0, k - 150):k + 250]))
                     + "\n")
    match = tr.groupby("benchmark").agg(n=("match_text", "size"), same_tests=("same_tests", "mean"),
                                        match_text=("match_text", "mean"), match_full=("match_full", "mean"),
                                        match_norm=("match_norm", "mean"),
                                        errors=("status", lambda s: int((s != "ok").sum())))
    logf("trace match vs cached rich parquets:\n" + match.to_string())
    match.to_csv(os.path.join(a.out, f"{a.mode}_match.csv"))
    if a.mode == "verify":
        return 0

    import torch
    if a.threads:
        torch.set_num_threads(a.threads)
    env = env_info(a.device)
    tok, mdl, t_load, ck_tau = load_model(a.device)
    env.update(model_load_s=t_load, ckpt_val_tau=ck_tau,
               ckpt_verified=json.load(open(VERIFY_JSON)).get("reimpl_val_tau") == ck_tau)
    logf(f"model loaded in {t_load:.1f}s (ckpt val tau {ck_tau:.6f}, verified={env['ckpt_verified']}) on {a.device}")
    mo, batches = phase_model(sample, tr, tok, mdl, a.device, warm, a.batch, logf)
    check_idle("end")
    rows = pd.concat([tr.reset_index(drop=True), mo], axis=1)
    rows["t_model_bs1"] = rows.t_tok + rows.t_fwd_bs1
    rows["t_model_batched"] = rows.t_tok_batched + rows.t_fwd_batched
    rows["t_e2e_bs1"] = rows.t_trace + rows.t_model_bs1
    rows["t_e2e_batched"] = rows.t_trace + rows.t_model_batched
    rows.drop(columns=["trace_text", "cached_text"]).to_parquet(os.path.join(a.out, "rows.parquet"), index=False)
    batches.to_csv(os.path.join(a.out, "batches.csv"), index=False)
    summ = summarize(rows[rows.status == "ok"])
    summ.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    env.update(smoke=a.smoke, require_idle=a.require_idle, valid=(not invalid) and (not a.smoke) and a.require_idle,
               invalid_reasons=invalid, snapshots=snaps, n_per_bench=n_per, warmup=warm, batch=a.batch, seed=a.seed,
               argv=sys.argv, trace_errors=int((rows.status != "ok").sum()))
    json.dump(env, open(os.path.join(a.out, "env.json"), "w"), indent=1, default=str)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        logf("summary (seconds):\n" + summ[summ.metric.isin(["t_trace", "t_tok", "t_fwd_bs1", "t_e2e_bs1",
                                                             "t_fwd_batched", "t_e2e_batched"])].to_string(
            index=False, float_format=lambda v: f"{v:.4f}"))
    if invalid:
        logf("!!! RUN INVALID: " + "; ".join(invalid))
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
