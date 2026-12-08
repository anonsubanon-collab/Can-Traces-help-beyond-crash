#!/usr/bin/env python
from __future__ import annotations

import argparse
import ast
import copy
import json
import math
import os
import random
import re
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "baselines"))
import common

BATCH_SIZE = 32
EPOCHS = 30
LR = 1e-4
ENC_LR = 2e-5
WEIGHT_DECAY = 0.05
DS = 128
HIDDEN = 512
DROPOUT = 0.3
MAX_CODE_LEN = 512
MAX_TRC_LEN = 384
ES_PATIENCE = 5
POS_W_CAP = 6.0
ENC_ID = "microsoft/unixcoder-base"
ENC_NAMES = ["unixcoder", "unixcoder"]
GROUPS = [["nl", "code"], ["trace"]]

DATA_DIR = os.environ.get("ICTEVAL_ROOT", os.path.expanduser("~/ICTEVAL"))
PROBLEMS_CSV = f"{DATA_DIR}/dump_v3fresh/problems.csv"
BENCHES = ["HumanEvalPlus", "MBPP", "BigCodeBench", "LiveCodeBench"]
TRAIN_BENCHES = ["HumanEvalPlus", "MBPP", "BigCodeBench"]
GENS = ["DeepSeek", "Llama", "Qwen"]
COLS = ["benchmark", "model", "task_id", "sol_idx", "coverage_r", "docstring", "code", "trace", "traces_json",
        "inputs_json", "label_full", "crashed", "no_code"]
INPUT_COLS = ("docstring", "code", "trace", "traces_json", "inputs_json")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_data(max_rows=None):
    splits = common.load_splits(problems_csv=PROBLEMS_CSV)
    frames = []
    for b in BENCHES:
        for g in GENS:
            d = pd.read_parquet(f"{DATA_DIR}/rich_{b}_{g}_v3fresh.parquet", columns=COLS)
            d = d[np.isclose(d.coverage_r.astype(float), 0.5)].copy()
            d["split"] = common.assign_splits(d, splits).values
            if max_rows:
                d = d.groupby("split", sort=False, group_keys=False).head(max_rows)
            frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    assert not df.duplicated(["benchmark", "model", "task_id", "sol_idx"]).any()
    assert (df.loc[df.benchmark == "LiveCodeBench", "split"] == "heldout").all()
    df["label_full"] = df.label_full.astype(int)
    df["crashed"] = df.crashed.astype(int)
    return df


def _trace_list(r):
    try:
        tl = json.loads(r["traces_json"])
    except Exception:
        tl = [str(r.get("trace", ""))]
    return [str(t) for t in (tl or [str(r.get("trace", ""))])]


def orig_trace_text(r):
    return " [SEP] ".join(_trace_list(r))[:MAX_TRC_LEN * 4]


def nlcode_text(r):
    return "\n".join([(r.get("docstring", "") or ""), str(r.get("code", ""))])


_R_STR = re.compile(r"\bstr:('(?:[^'\\]|\\.)*'(~)?)(?::len(\d+))?")
_R_NUM = re.compile(r"\b(?:int|float):(-?[0-9][^,\]\s]*|-?inf|nan)")
_R_BOOL = re.compile(r"\bbool:([01])\b")
_R_SEQ = re.compile(r"\b(list|tuple|set):len(\d+):\[")
_R_DICT = re.compile(r"\bdict:len(\d+):keys=")


def compact_value(v: str) -> str:
    v = str(v)
    v = _R_STR.sub(lambda m: m.group(1) + (f":len{m.group(3)}" if m.group(2) and m.group(3) else ""), v)
    v = _R_BOOL.sub(lambda m: "True" if m.group(1) == "1" else "False", v)
    v = _R_NUM.sub(lambda m: m.group(1), v)

    def seq(m):
        kind, n = m.group(1), int(m.group(2))
        pre = "" if kind == "list" else kind
        return f"{pre}len{n}[" if n > 6 else f"{pre}["
    v = _R_SEQ.sub(seq, v)
    v = _R_DICT.sub(lambda m: "dict", v)
    return v


def _events(t):
    return [l for l in str(t).split("\n") if l]


def _exc_name(s):
    s = (s or "").strip()
    return "TIMEOUT" if s in ("Timeout", "TimeoutError", "BCB_TIMEOUT", "TRACE_TIMEOUT") else f"EXC:{s or 'unknown'}"


def summarize_function_test(t, entry=None, n_states=3):
    s = str(t or "").strip()
    if s in ("", "no_events", "no_calls", "empty_trace"):
        return "no_events", [], ""
    if s.startswith("NO_OUTPUT"):
        return "no_output", [], ""
    if s.startswith("TRACE_TIMEOUT") or s.startswith("BCB_TIMEOUT"):
        return "TIMEOUT", [], ""
    m = re.search(r"IMPORT_FAIL:?(\w*)", s.split("\n", 1)[0])
    if m:
        return f"EXC:{m.group(1) or 'ImportError'}", [], ""
    m = re.match(r"ERROR:(\S+)", s)
    if m:
        return _exc_name(m.group(1)), [], ""
    out, states, first = None, [], ""
    stack = []
    for e in _events(s):
        kind, _, rest = e.partition(":")
        if kind == "CALL":
            stack.append([rest.split(":", 1)[0], "CALL", [], None])
        elif kind in ("LINE", "EXC"):
            fn = rest.split(":", 1)[0]
            if stack and fn == stack[-1][0]:
                if kind == "EXC":
                    stack[-1][1] = "EXC:" + rest.rsplit(":", 1)[-1]
                else:
                    stack[-1][1] = "LINE"
                    if len(stack) == 1:
                        parts = rest.split(":", 2)
                        st = parts[2] if len(parts) > 2 else ""
                        if stack[-1][3] is None:
                            stack[-1][3] = st
                        if st and (not stack[-1][2] or stack[-1][2][-1] != st):
                            stack[-1][2].append(st)
        elif kind == "RET":
            fn, _, val = rest.partition(":")
            if not stack:
                continue
            top = stack.pop()
            if stack or top[0] == "<module>" or (entry and top[0] != entry):
                continue
            out = _exc_name(top[1][4:]) if top[1].startswith("EXC:") else compact_value(val)
            st = list(dict.fromkeys(reversed(top[2])))[:n_states]
            states, first = st, (top[3] or "")
        elif kind == "CALLEXC":
            out = _exc_name(rest.strip())
    cx = re.findall(r"^CALLEXC:(\S+)", s, re.M)
    if cx:
        out = _exc_name(cx[-1])
    if out is None:
        out = "no_ret"
        if stack:
            top = stack[0]
            states = list(dict.fromkeys(reversed(top[2])))[:n_states]
            first = top[3] or ""
    return out, [compact_value(x) for x in states], compact_value(first)


def summarize_lcb_test(t, n_states=3):
    s = str(t or "")
    m = re.search(r"^ERROR:(\S+)", s, re.M)
    st_all = [l.split(":", 3)[3] if l.count(":") >= 3 else "" for l in _events(s) if l.startswith("LINE:<module>:")]
    st_all = [x for x in st_all if x]
    states = [compact_value(x) for x in list(dict.fromkeys(reversed(st_all)))[:n_states]]
    if m:
        return _exc_name(m.group(1)), states
    runerr = re.findall(r"^RUNERR:(\d)", s, re.M)
    if runerr and runerr[-1] == "1":
        exc = re.findall(r"^EXC:<module>:(?:L\d+:)?(\S+)", s, re.M)
        return _exc_name(exc[-1] if exc else "RuntimeError"), states
    so = re.findall(r"^STDOUT:(.*?)(?::len(\d+))?$", s, re.M)
    if so:
        val, n = so[-1]
        return (val + (f":len{n}" if val.endswith("~") and n else "")), states
    return "no_events", states


def bare_call_args(x):
    xs = str(x).strip()
    try:
        node = ast.parse(xs, mode="eval").body
    except Exception:
        return None
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in ("candidate", "task_func")):
        return None
    for a in list(node.args) + [k.value for k in node.keywords]:
        for n in ast.walk(a):
            if isinstance(n, ast.Name) and n.id in ("candidate", "task_func"):
                return None
    i, j = xs.index("("), xs.rindex(")")
    return xs[i + 1:j].strip()


def per_test_fields(r, n_states=3):
    traces = _trace_list(r)
    try:
        inputs = json.loads(r.get("inputs_json") or "[]")
    except Exception:
        inputs = []
    b = r["benchmark"]
    aligned = len(inputs) == len(traces)
    rejected = 0
    rows = []
    for i, t in enumerate(traces):
        if b == "LiveCodeBench":
            out, st = summarize_lcb_test(t, n_states)
            inp = str(inputs[i]).strip().replace("\n", " / ") if aligned else ""
        else:
            out, st, first = summarize_function_test(t, entry="task_func" if b == "BigCodeBench" else None,
                                                     n_states=n_states)
            if aligned:
                inp = bare_call_args(inputs[i])
                if inp is None:
                    rejected += 1
                    inp = ""
            else:
                inp = first
        rows.append((inp, out, " ; ".join(st)))
    return rows, aligned, rejected


class AllTestsBuilder:

    def __init__(self, tok, budget=MAX_TRC_LEN, n_states=3):
        self.tok, self.B, self.n_states = tok, budget, n_states
        enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
        self.ARROW, self.NL, self.BAR = enc(" ->"), enc("\n"), enc(" |")
        self.cut = 16 * budget

    def _ids(self, texts):
        return self.tok([t[:self.cut] for t in texts], add_special_tokens=False)["input_ids"]

    @staticmethod
    def _waterfill(demand, weight, budget):
        demand = np.asarray(demand, int); weight = np.asarray(weight, float)
        if budget <= 0 or demand.sum() == 0:
            return np.zeros_like(demand)
        if demand.sum() <= budget:
            return demand.copy()
        lo, hi = 0.0, float(demand.max() / weight.min()) + 1
        for _ in range(60):
            mid = (lo + hi) / 2
            if np.minimum(demand, np.floor(weight * mid)).sum() <= budget:
                lo = mid
            else:
                hi = mid
        a = np.minimum(demand, np.floor(weight * lo)).astype(int)
        left = budget - a.sum()
        for k in np.argsort(-weight, kind="stable"):
            if left <= 0:
                break
            if a[k] < demand[k]:
                a[k] += 1; left -= 1
        return a

    def build(self, fields, budget=None):
        B = self.B if budget is None else budget
        n = len(fields)
        if n == 0:
            return "", dict(n_tests=0, n_repr=0, in_cut=False, out_cut=False, states=False)
        ins = self._ids([f[0] for f in fields])
        outs = self._ids([" " + f[1] for f in fields])
        sts = self._ids([" " + f[2] if f[2] else "" for f in fields])
        overhead = n * len(self.ARROW) + (n - 1) * len(self.NL)
        keep = list(range(n))
        if B - overhead < n:
            m = max(1, (B + len(self.NL)) // (len(self.ARROW) + len(self.NL) + 1))
            keep = sorted(set(np.linspace(0, n - 1, m).round().astype(int).tolist()))
            ins, outs, sts = [ins[k] for k in keep], [outs[k] for k in keep], [sts[k] for k in keep]
            n2 = len(keep); overhead = n2 * len(self.ARROW) + (n2 - 1) * len(self.NL)
        m = len(keep)
        demand = [len(x) for x in outs] + [len(x) for x in ins]
        weight = [2.0] * m + [1.0] * m
        a = self._waterfill(demand, weight, B - overhead)
        a_out, a_in = a[:m], a[m:]
        left = B - overhead - int(a.sum())
        a_st = np.zeros(m, int)
        full = (a_out == [len(x) for x in outs]).all() and (a_in == [len(x) for x in ins]).all()
        has_st = np.array([len(x) > 0 for x in sts])
        if full and has_st.any() and left >= has_st.sum() * (len(self.BAR) + 1):
            left -= int(has_st.sum()) * len(self.BAR)
            a_st = self._waterfill([len(x) for x in sts], [1.0] * m, left)
        ids = []
        for k in range(m):
            if k:
                ids += self.NL
            ids += ins[k][:a_in[k]] + self.ARROW + outs[k][:a_out[k]]
            if a_st[k] > 0:
                ids += self.BAR + sts[k][:a_st[k]]
        text = self.tok.decode(ids, clean_up_tokenization_spaces=False)
        info = dict(n_tests=n, n_repr=m,
                    in_cut=bool((a_in < [len(x) for x in ins]).any()),
                    out_cut=bool((a_out < [len(x) for x in outs]).any()),
                    states=bool((a_st > 0).any()))
        return text, info

    def __call__(self, r):
        fields, aligned, rejected = per_test_fields(r, self.n_states)
        B = self.B
        for _ in range(8):
            text, info = self.build(fields, B)
            ntok = len(self.tok(text, add_special_tokens=False)["input_ids"])
            if ntok <= self.B:
                break
            B -= (ntok - self.B)
        info.update(ntok=ntok, aligned=aligned, rejected_inputs=rejected)
        return text, info


import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset


class GroupingModel(nn.Module):
    def __init__(self, encoders, freeze=True):
        super().__init__()
        self.encs = nn.ModuleList(encoders); self.freeze = freeze
        for e in self.encs:
            for p in e.parameters(): p.requires_grad = (not freeze)
        proj = lambda: nn.Sequential(nn.Linear(768, DS), nn.LayerNorm(DS), nn.ReLU())
        self.projs = nn.ModuleList([proj() for _ in encoders])
        self.fusion = nn.Sequential(
            nn.Linear(len(encoders) * DS, HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN, 1))

    def _cls(self, enc, ids, mask):
        if self.freeze:
            with torch.no_grad():
                return enc(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0, :]
        return enc(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0, :]

    def forward(self, **batch):
        vecs = []
        for gi, (enc, proj) in enumerate(zip(self.encs, self.projs)):
            cls = self._cls(enc, batch[f"ids_{gi}"], batch[f"mask_{gi}"])
            vecs.append(proj(cls))
        return torch.sigmoid(self.fusion(torch.cat(vecs, dim=-1))).squeeze(-1)


def wbce(pred, tgt, pos_w):
    w = torch.where(tgt == 1, pos_w, torch.ones_like(tgt))
    return -(w * (tgt * torch.log(pred + 1e-8) + (1 - tgt) * torch.log(1 - pred + 1e-8))).mean()


class PreTokDS(Dataset):
    def __init__(self, enc, idx, labels):
        self.enc, self.idx, self.y = enc, np.asarray(idx), labels

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]; out = {}
        for gi in range(len(GROUPS)):
            out[f"ids_{gi}"] = self.enc[gi][0][j]
            out[f"mask_{gi}"] = self.enc[gi][1][j]
        out["label"] = torch.tensor(self.y[j], dtype=torch.float)
        return out


def tokenize_groups(tok, df, trace_texts):
    texts = [[nlcode_text(r) for r in df.to_dict("records")], list(trace_texts)]
    enc = []
    for gi in range(len(GROUPS)):
        e = tok(texts[gi], max_length=MAX_CODE_LEN, truncation=True, padding="max_length", return_tensors="pt")
        enc.append((e["input_ids"], e["attention_mask"]))
    return enc


_PRISTINE = {}


def load_encoder(device):
    from transformers import AutoModel, AutoTokenizer
    if "u" not in _PRISTINE:
        tok = AutoTokenizer.from_pretrained(ENC_ID)
        enc = AutoModel.from_pretrained(ENC_ID).to(device).eval()
        for p in enc.parameters(): p.requires_grad = False
        _PRISTINE["u"] = (tok, enc)
    tok, enc = _PRISTINE["u"]
    return tok, copy.deepcopy(enc).eval()


@torch.no_grad()
def score_rows(mdl, enc, idx, labels, device, bs=BATCH_SIZE):
    from scipy.stats import kendalltau
    if len(idx) == 0:
        return float("nan"), np.array([])
    mdl.eval(); sc = []
    for bt in DataLoader(PreTokDS(enc, idx, labels), batch_size=bs):
        bt = {k: v.to(device) for k, v in bt.items()}
        sc.extend(mdl(**bt).cpu().tolist())
    y = labels[np.asarray(idx)]
    tau = kendalltau(sc, y).correlation if len(set(y)) > 1 else float("nan")
    return (tau if tau == tau else 0.0), np.asarray(sc, float)


def train_seed(enc, labels, tr_idx, va_idx, seed, device, epochs, logf):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    encs = [load_encoder(device)[1] for _ in ENC_NAMES]
    mdl = GroupingModel(encs, freeze=False).to(device)
    ytr = labels[tr_idx]
    n_pos = int((ytr == 1).sum()); n_neg = int((ytr == 0).sum())
    pos_w = torch.tensor(min(n_neg / max(n_pos, 1), POS_W_CAP), dtype=torch.float).to(device)
    tr = DataLoader(PreTokDS(enc, tr_idx, labels), batch_size=BATCH_SIZE, shuffle=True)
    _enc_p = [p for p in mdl.encs.parameters() if p.requires_grad]
    _ids = {id(p) for p in _enc_p}
    _head_p = [p for p in mdl.parameters() if p.requires_grad and id(p) not in _ids]
    opt = AdamW([{"params": _head_p, "lr": LR}, {"params": _enc_p, "lr": ENC_LR}])
    best_tau, best_state, bad, ep_run, hist = -1, None, 0, 0, []
    t0 = time.time()
    logf(f"  seed {seed}: training {len(tr_idx)} rows x <= {epochs} ep, pos_w={pos_w.item():.3f}")
    for ep in range(epochs):
        ep_run = ep + 1
        mdl.train(); tl = 0.
        for bt in tr:
            bt = {k: v.to(device) for k, v in bt.items()}
            pred = mdl(**bt); loss = wbce(pred, bt["label"], pos_w)
            opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item()
        tau = score_rows(mdl, enc, va_idx, labels, device)[0] if len(va_idx) else 0.0
        hist.append(dict(epoch=ep + 1, loss_sum=tl, val_tau=float(tau), t=time.time() - t0))
        logf(f"    Ep{ep + 1:02d} loss={tl:.2f} val_tau={tau:.4f} ({time.time() - t0:.0f}s)")
        bad = 0 if tau > best_tau else bad + 1
        if tau >= best_tau:
            best_tau = tau; best_state = {k: v.cpu().clone() for k, v in mdl.state_dict().items()}
        if bad >= ES_PATIENCE:
            logf(f"    early stop at Ep{ep + 1:02d}"); break
    if best_state:
        mdl.load_state_dict(best_state)
    sel = max((h for h in hist if h["val_tau"] == best_tau), key=lambda h: h["epoch"])["epoch"] if hist else 0
    return mdl, dict(best_val_tau=float(best_tau), selected_epoch=int(sel), epochs_run=ep_run, history=hist,
                     train_wall_s=time.time() - t0, pos_w=float(pos_w.item()), n_pos=n_pos, n_neg=n_neg)


from scipy.stats import kendalltau, pearsonr, spearmanr
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score, roc_curve


def youden_tau(probs, labels):
    if len(np.unique(labels)) < 2: return 0.5
    fpr, tpr, thresh = roc_curve(labels, probs)
    thresh = np.clip(np.where(np.isinf(thresh) | np.isnan(thresh), 1., thresh), 0, 1)
    return float(thresh[np.argmax(tpr - fpr)])


def fit_threshold_youden(scores, gt):
    scores = np.asarray(scores, float); gt = np.asarray(gt, int); ok = ~np.isnan(scores)
    return youden_tau(scores[ok], gt[ok]) if ok.sum() >= 5 and len(set(gt[ok])) > 1 else 0.5


def _safe_corr(fn, a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) < 3 or np.all(a == a[0]) or np.all(b == b[0]): return float("nan")
    try:
        r = fn(a, b)[0]; return float(r) if r == r else float("nan")
    except Exception:
        return float("nan")


def baseline_metrics(scores, gt, task_ids, tau=None):
    scores = np.asarray(scores, float); gt = np.asarray(gt, int)
    keys = ["tau", "rho", "pear", "tau_sol", "rho_sol", "pear_sol", "tau_ex", "rho_ex", "pear_ex", "auc", "ap",
            "acc", "n_sol", "n_prob"]
    out = {k: float("nan") for k in keys}
    out["n_sol"] = len(scores); out["n_prob"] = int(len(set(task_ids))); out["n_prob_ex"] = 0
    out["n_pos"] = int(gt.sum())
    if len(scores) < 5 or len(np.unique(gt)) < 2: return out
    out["tau_sol"] = _safe_corr(kendalltau, scores, gt)
    out["rho_sol"] = _safe_corr(spearmanr, scores, gt)
    out["pear_sol"] = _safe_corr(pearsonr, scores, gt)
    try: out["auc"] = float(roc_auc_score(gt, scores))
    except Exception: pass
    try: out["ap"] = float(average_precision_score(gt, scores))
    except Exception: pass
    t = youden_tau(scores, gt) if tau is None else tau
    out["acc"] = float(accuracy_score(gt, (scores >= t).astype(int)))
    out["tau_used"] = float(t) if np.ndim(t) == 0 else float(np.mean(t))
    dfp = pd.DataFrame({"s": scores, "gt": gt, "tid": task_ids})
    g = dfp.groupby("tid").agg(sm=("s", "mean"), gm=("gt", "mean")).reset_index()
    out["n_prob"] = len(g)
    if len(g) >= 5:
        out["tau"] = _safe_corr(kendalltau, g.sm, g.gm)
        out["rho"] = _safe_corr(spearmanr, g.sm, g.gm)
        out["pear"] = _safe_corr(pearsonr, g.sm, g.gm)
    ex_t, ex_r, ex_p = [], [], []
    for _tid, grp in dfp.groupby("tid"):
        if len(grp) < 3 or grp["gt"].nunique() < 2: continue
        ex_t.append(_safe_corr(kendalltau, grp["s"].values, grp["gt"].values))
        ex_r.append(_safe_corr(spearmanr, grp["s"].values, grp["gt"].values))
        ex_p.append(_safe_corr(pearsonr, grp["s"].values, grp["gt"].values))
    _avg = lambda L: (float(np.nanmean(L)) if len([x for x in L if x == x]) else float("nan"))
    out["tau_ex"] = _avg(ex_t); out["rho_ex"] = _avg(ex_r); out["pear_ex"] = _avg(ex_p)
    out["n_prob_ex"] = int(sum(1 for x in ex_t if x == x))
    return out


def subset_metrics(scores, gt, tids, crashed, thr):
    scores = np.asarray(scores, float); gt = np.asarray(gt, int); crashed = np.asarray(crashed, int)
    tids = np.asarray(tids); crash_score = 1.0 - crashed
    thr = thr if np.ndim(thr) == 0 else np.asarray(thr, float)
    res = {"ict": baseline_metrics(scores, gt, tids, tau=thr),
           "crash": baseline_metrics(crash_score, gt, tids, tau=0.5)}
    for name, keep in (("silent_strict", crashed == 0), ("silent_nb", (gt == 1) | (crashed == 0))):
        res[f"ict_{name}"] = baseline_metrics(scores[keep], gt[keep], tids[keep],
                                              tau=thr if np.ndim(thr) == 0 else thr[keep])
        res[f"crash_{name}"] = baseline_metrics(crash_score[keep], gt[keep], tids[keep], tau=0.5)
    res["n_silent_neg"] = int(((gt == 0) & (crashed == 0)).sum())
    res["n_crash_neg"] = int(((gt == 0) & (crashed == 1)).sum())
    res["n_crash_pos"] = int(((gt == 1) & (crashed == 1)).sum())
    return res


def eval_sets(df):
    out = {}
    for b in BENCHES:
        m = (df.benchmark == b) & (df.split == ("heldout" if b == "LiveCodeBench" else "test"))
        out[b] = np.where(m.values)[0]
    return out


def build_trace_texts(df, variant, tok, budget):
    recs = df.to_dict("records")
    if variant == "orig":
        return [orig_trace_text(r) for r in recs], None
    b = AllTestsBuilder(tok, budget)
    texts, infos = [], []
    for r in recs:
        t, i = b(r)
        texts.append(t); infos.append(i)
    return texts, pd.DataFrame(infos)


def _seg_counts(r, vis_chars):
    pos, started, complete = 0, 0, 0
    for k, t in enumerate(_trace_list(r)):
        start = pos + (7 if k else 0); end = start + len(t); pos = end
        started += start < vis_chars; complete += end <= vis_chars
    return started, complete


def token_stats(df, tok, budget, out_dir):
    recs = df.to_dict("records")
    n_tests = np.array([len(_trace_list(r)) for r in recs])
    rows = []
    joined = [" [SEP] ".join(_trace_list(r)) for r in recs]
    cut = [j[:MAX_TRC_LEN * 4] for j in joined]
    ids = tok(cut, add_special_tokens=False)["input_ids"]
    vis_ids = [x[:MAX_CODE_LEN - 2] for x in ids]
    vis_txt = tok.batch_decode(vis_ids, clean_up_tokenization_spaces=False)
    o = pd.DataFrame({
        "benchmark": df.benchmark.values, "n_tests": n_tests,
        "ntok": [len(x) for x in vis_ids],
        "char_cut": [len(j) > MAX_TRC_LEN * 4 for j in joined],
        "tok_cut": [len(x) > MAX_CODE_LEN - 2 for x in ids],
        "started": [_seg_counts(r, len(v))[0] for r, v in zip(recs, vis_txt)],
        "complete": [_seg_counts(r, len(v))[1] for r, v in zip(recs, vis_txt)],
    })
    o["trunc"] = o.char_cut | o.tok_cut
    texts, a = build_trace_texts(df, "alltests", tok, budget)
    a["benchmark"] = df.benchmark.values
    for b in BENCHES:
        ob, ab = o[o.benchmark == b], a[a.benchmark == b]
        if not len(ob): continue
        rows.append(dict(
            benchmark=b, n_rows=len(ob), median_exposed_tests=float(np.median(ob.n_tests)),
            orig_pct_truncated=100 * ob.trunc.mean(), orig_median_trace_tokens=float(np.median(ob.ntok)),
            orig_median_tests_started=float(np.median(ob.started)),
            orig_median_tests_complete=float(np.median(ob.complete)),
            alltests_pct_truncated=100 * (ab.in_cut | ab.out_cut).mean(),
            alltests_pct_out_cut=100 * ab.out_cut.mean(), alltests_pct_in_cut=100 * ab.in_cut.mean(),
            alltests_pct_with_states=100 * ab.states.mean(),
            alltests_median_trace_tokens=float(np.median(ab.ntok)), alltests_max_trace_tokens=int(ab.ntok.max()),
            alltests_median_tests_represented=float(np.median(ab.n_repr)),
            alltests_pct_all_tests_represented=100 * (ab.n_repr == ab.n_tests).mean(),
            alltests_unaligned_inputs_rows=int((~ab.aligned).sum()),
            alltests_rejected_inputs=int(ab.rejected_inputs.sum())))
    st = pd.DataFrame(rows)
    st.to_csv(f"{out_dir}/token_stats.csv", index=False)
    with open(f"{out_dir}/token_stats.md", "w") as f:
        f.write(f"# Token statistics (trace group; alltests budget = {budget} content tokens)\n\n")
        t = st.round(1).set_index("benchmark").T
        f.write("| metric | " + " | ".join(t.columns) + " |\n|---|" + "---|" * len(t.columns) + "\n")
        for k, row in t.iterrows():
            f.write(f"| {k} | " + " | ".join(str(x) for x in row.values) + " |\n")
    ex = []
    for b in BENCHES:
        for k in np.where(df.benchmark.values == b)[0][:2]:
            ex.append({"benchmark": b, "task_id": str(df.task_id.iloc[k]), "model": df.model.iloc[k],
                       "orig": orig_trace_text(recs[k])[:600], "alltests": texts[k]})
    json.dump(ex, open(f"{out_dir}/alltests_examples.json", "w"), indent=1)
    return st


KFOLD_BENCHES = TRAIN_BENCHES
NB_SEED = 42
OOF_KEYS = ["benchmark", "model", "task_id", "sol_idx"]


def nb_fold_of(K, fold_seed=NB_SEED):
    p = pd.read_csv(PROBLEMS_CSV, usecols=["benchmark", "task_id"], dtype={"task_id": str})
    fold_of = {}
    for b in KFOLD_BENCHES:
        tids = sorted(set(p.task_id[p.benchmark == b]))
        rng = random.Random(fold_seed + 7); rng.shuffle(tids)
        for i, t in enumerate(tids):
            assert t not in fold_of, f"task id {t} in two benchmarks"
            fold_of[t] = i % K
    return fold_of


def nb_fold_split(df, fold, k, fold_seed=NB_SEED):
    tid = df.task_id.astype(str).values
    inb = df.benchmark.isin(KFOLD_BENCHES).values
    pool = np.where(inb & (fold != k))[0]
    tr_tids = sorted(pd.unique(tid[pool]))
    rng = random.Random(fold_seed + 100 + k); rng.shuffle(tr_tids)
    val_tids = set(tr_tids[:max(1, len(tr_tids) // 10)])
    isval = np.array([t in val_tids for t in tid[pool]], bool)
    va_idx, tr_idx = pool[isval], pool[~isval]
    te_idx = np.where(inb & (fold == k))[0]
    bm = df.benchmark.values
    seen = set(zip(bm[tr_idx], tid[tr_idx])) | set(zip(bm[va_idx], tid[va_idx]))
    scored = set(zip(bm[te_idx], tid[te_idx]))
    assert not (seen & scored), f"fold {k}: {len(seen & scored)} tasks both trained/validated and scored"
    assert not (set(tid[tr_idx]) | set(tid[va_idx])) & set(tid[te_idx]), f"fold {k}: task-id overlap"
    assert not set(tid[tr_idx]) & set(tid[va_idx]), f"fold {k}: task in both train and inner val"
    for name, ix in (("train", tr_idx), ("inner-val", va_idx)):
        assert not (bm[ix] == "LiveCodeBench").any(), f"fold {k}: LiveCodeBench rows in {name}"
        assert set(bm[ix]) <= set(KFOLD_BENCHES)
    assert len(set(tr_idx) | set(va_idx) | set(te_idx)) == len(tr_idx) + len(va_idx) + len(te_idx) == inb.sum()
    return tr_idx, va_idx, te_idx


def boot_tau_ci(scores, gt, tids, B=1000, seed=0):
    scores = np.asarray(scores, float); gt = np.asarray(gt, int); tids = np.asarray(tids)
    ok = ~np.isnan(scores); scores, gt, tids = scores[ok], gt[ok], tids[ok]
    g = pd.DataFrame({"s": scores, "g": gt, "t": tids}).groupby("t").agg(s=("s", "mean"), g=("g", "mean"))
    out = {"tau": _safe_corr(kendalltau, g.s.values, g.g.values) if len(g) >= 5 else float("nan"),
           "lo": float("nan"), "hi": float("nan"), "n_prob": int(len(g)), "n_sol": int(len(scores))}
    uniq = np.array(sorted(set(tids)))
    if len(uniq) < 5 or out["tau"] != out["tau"]:
        return out
    gs, gg = g.s.reindex(uniq).values, g.g.reindex(uniq).values
    rng = np.random.RandomState(seed); vals = []
    for _ in range(B):
        pick = rng.choice(np.arange(len(uniq)), size=len(uniq), replace=True)
        v = _safe_corr(kendalltau, gs[pick], gg[pick])
        if v == v: vals.append(v)
    if vals:
        out["lo"], out["hi"] = float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
    return out


def nb_kfold_summary(sc, gt, tids, crashed):
    sc0 = np.nan_to_num(np.asarray(sc, float), nan=0.0); gt = np.asarray(gt, int); crashed = np.asarray(crashed, int)
    r = boot_tau_ci(sc, gt, tids)
    keep = (gt == 1) | (crashed == 0)
    r["silent_tau"] = (baseline_metrics(sc0[keep], gt[keep], np.asarray(tids)[keep])["tau"]
                       if keep.sum() >= 5 and len(np.unique(gt[keep])) > 1 else float("nan"))
    r["n_silent"] = int(((gt == 0) & (crashed == 0)).sum())
    r["auc"] = float(roc_auc_score(gt, sc0)) if len(np.unique(gt)) > 1 else float("nan")
    return r


def run_kfold(a, df, enc, labels, info, vdir, logf, device):
    K = a.kfold
    kdir = os.path.join(vdir, f"kfold{K}"); os.makedirs(kdir, exist_ok=True)
    fold_of = nb_fold_of(K, a.fold_seed)
    tid = df.task_id.astype(str).values
    inb = df.benchmark.isin(KFOLD_BENCHES).values
    fold = np.array([fold_of.get(t, np.nan) if f else np.nan for t, f in zip(tid, inb)], float)
    assert not np.isnan(fold[inb]).any(), "k-fold benchmark rows without a fold (task missing from problems.csv)"
    lcb_idx = np.where(df.benchmark.values == "LiveCodeBench")[0]
    keycols = ["benchmark", "model", "task_id", "sol_idx", "split", "label_full", "crashed", "no_code"]
    base = df[keycols].copy(); base["task_id"] = base.task_id.astype(str)
    if info is not None:
        base["trace_ntok"] = info.ntok.values; base["n_tests"] = info.n_tests.values
    cfg = {"variant": a.variant, "K": K, "fold_seed": a.fold_seed, "max_rows": a.max_rows, "epochs_max": a.epochs,
           "trc_budget": a.trc_budget, "n_rows": int(len(df))}
    folds_split = [nb_fold_split(df, fold, k, a.fold_seed) for k in range(K)]
    allte = np.concatenate([s[2] for s in folds_split])
    assert len(allte) == len(set(allte)) == inb.sum(), "folds do not partition the k-fold rows"
    logf(f"k-fold K={K} (fold_seed={a.fold_seed}): " + "; ".join(
        f"fold {k}: train {len(s[0])} / inner-val {len(s[1])} / scored {len(s[2])} rows" for k, s in enumerate(folds_split)))

    for seed in a.seeds:
        op = os.path.join(kdir, f"oof_seed{seed}.parquet"); lp = os.path.join(kdir, f"lcb_seed{seed}.parquet")
        mp = os.path.join(kdir, f"metrics_seed{seed}.json")
        if all(os.path.exists(x) for x in (op, lp, mp)):
            logf(f"k-fold seed {seed}: outputs exist, skipping"); continue
        flogs = []
        for k, (tr_idx, va_idx, te_idx) in enumerate(folds_split):
            fp = os.path.join(kdir, f"fold{k}_seed{seed}.parquet"); fj = os.path.join(kdir, f"fold{k}_seed{seed}.json")
            if os.path.exists(fp) and os.path.exists(fj):
                fl = json.load(open(fj))
                assert fl["config"] == {**cfg, "seed": seed}, f"fold {k}: existing outputs were made with {fl['config']}"
                logf(f"  fold {k} seed {seed}: outputs exist, reusing"); flogs.append(fl); continue
            if device.type == "cuda": torch.cuda.reset_peak_memory_stats()
            ts = time.time()
            logf(f"  fold {k}/{K} seed {seed}: train {len(tr_idx)} rows ({len(set(tid[tr_idx]))} tasks), "
                 f"inner-val {len(va_idx)} rows ({len(set(tid[va_idx]))} tasks), scored {len(te_idx)} rows")
            mdl, tlog = train_seed(enc, labels, tr_idx, va_idx, seed, device, a.epochs, logf)
            _, vs = score_rows(mdl, enc, va_idx, labels, device)
            thr = fit_threshold_youden(vs, labels[va_idx])
            _, te_sc = score_rows(mdl, enc, te_idx, labels, device)
            _, lcb_sc = score_rows(mdl, enc, lcb_idx, labels, device)
            fr = pd.concat([base.iloc[te_idx].assign(role="oof", score=te_sc),
                            base.iloc[lcb_idx].assign(role="lcb", score=lcb_sc)], ignore_index=True)
            fr["fold"] = k; fr["threshold"] = thr; fr["seed"] = seed; fr["variant"] = a.variant
            fl = {"config": {**cfg, "seed": seed}, "fold": k, "threshold_innerval_youden": thr,
                  **{kk: vv for kk, vv in tlog.items()},
                  "val_tau_curve": [h["val_tau"] for h in tlog["history"]],
                  "n_train": int(len(tr_idx)), "n_val": int(len(va_idx)), "n_scored": int(len(te_idx)),
                  "n_train_tasks": int(len(set(tid[tr_idx]))), "n_val_tasks": int(len(set(tid[va_idx]))),
                  "n_scored_tasks": int(len(set(tid[te_idx]))), "leak_assertions": "passed",
                  "wall_s": time.time() - ts,
                  "peak_gpu_gb": (torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None),
                  "innerval": subset_metrics(vs, labels[va_idx], tid[va_idx], df.crashed.values[va_idx], thr)}
            tmp = fp + ".tmp"; fr.to_parquet(tmp, index=False); os.replace(tmp, fp)
            _jdump(fl, fj); flogs.append(fl)
            logf(f"  fold {k} seed {seed}: done in {fl['wall_s']:.0f}s, epochs_run={tlog['epochs_run']}, "
                 f"best inner-val tau={tlog['best_val_tau']:.4f} (ep {tlog['selected_epoch']}), thr={thr:.4f}")
            del mdl
            if device.type == "cuda": torch.cuda.empty_cache()

        pos = {key: i for i, key in enumerate(zip(*[base[c].values for c in OOF_KEYS]))}
        oof_sc = np.full(len(df), np.nan); oof_thr = np.full(len(df), np.nan); oof_fold = np.full(len(df), -1)
        cnt = np.zeros(len(df), int)
        lcb_pos = {i: j for j, i in enumerate(lcb_idx)}
        lcb_sc = np.full((len(lcb_idx), K), np.nan); lcb_thr = np.full(K, np.nan)
        for k in range(K):
            fr = pd.read_parquet(os.path.join(kdir, f"fold{k}_seed{seed}.parquet"))
            ii = np.array([pos[key] for key in zip(*[fr[c].values for c in OOF_KEYS])], int)
            o = (fr.role == "oof").values
            assert set(ii[o]) == set(folds_split[k][2]), f"fold {k}: scored rows differ from the fold"
            assert (fold[ii[o]] == k).all()
            np.add.at(cnt, ii[o], 1)
            oof_sc[ii[o]] = fr.score.values[o]; oof_thr[ii[o]] = fr.threshold.values[o]; oof_fold[ii[o]] = k
            jj = np.array([lcb_pos[i] for i in ii[~o]], int)
            assert len(jj) == len(lcb_idx)
            lcb_sc[jj, k] = fr.score.values[~o]; lcb_thr[k] = fr.threshold.values[~o][0] if (~o).any() else np.nan
        assert (cnt[inb] == 1).all() and (cnt[~inb] == 0).all(), "OOF does not cover every k-fold row exactly once"
        assert not np.isnan(oof_sc[inb]).any() and not np.isnan(lcb_sc).any()
        ix = np.where(inb)[0]
        oof = base.iloc[ix].copy()
        oof["score"] = oof_sc[ix]; oof["fold"] = oof_fold[ix]; oof["threshold"] = oof_thr[ix]
        oof["pred"] = (oof.score >= oof.threshold).astype(int); oof["variant"] = a.variant; oof["seed"] = seed
        lcb = base.iloc[lcb_idx].copy()
        for k in range(K): lcb[f"score_fold{k}"] = lcb_sc[:, k]
        lcb["score"] = lcb_sc.mean(1); lcb["threshold"] = float(np.nanmean(lcb_thr))
        lcb["pred"] = (lcb.score >= lcb.threshold).astype(int); lcb["variant"] = a.variant; lcb["seed"] = seed

        met = {"config": {**cfg, "seed": seed},
               "protocol": "notebook PATCH K (nb_code.py 5565-5617): folds by task over " + "/".join(KFOLD_BENCHES)
                           + f"; fold = position % K after random.Random({a.fold_seed}+7).shuffle(sorted task ids); "
                           f"inner val = first 10% of random.Random({a.fold_seed}+100+k)-shuffled training tasks; "
                           "early stopping (patience 5, <= epochs_max) + Youden threshold on the inner val set; "
                           "LiveCodeBench never in train/inner-val",
               "folds": [{kk: fl[kk] for kk in ("fold", "epochs_run", "selected_epoch", "best_val_tau",
                                                 "val_tau_curve", "threshold_innerval_youden", "n_train", "n_val",
                                                 "n_scored", "n_train_tasks", "n_val_tasks", "n_scored_tasks",
                                                 "train_wall_s", "wall_s", "peak_gpu_gb", "pos_w")} for fl in flogs],
               "oof": {}, "oof_nb_summary": {}, "lcb": {}}
        for b in KFOLD_BENCHES:
            d = oof[oof.benchmark == b]
            if not len(d): continue
            met["oof"][b] = subset_metrics(d.score.values, d.label_full.values, d.task_id.values,
                                           d.crashed.values, d.threshold.values)
            met["oof_nb_summary"][b] = nb_kfold_summary(d.score.values, d.label_full.values, d.task_id.values,
                                                        d.crashed.values)
        if len(lcb):
            g, t, c = lcb.label_full.values, lcb.task_id.values, lcb.crashed.values
            met["lcb"]["note"] = ("the notebook does not score LiveCodeBench with the fold models (PATCH K scores only "
                                  "KFOLD_BENCHES; PATCH M nb 5629-5634 takes LCB from the single final model). "
                                  "'notebook_rule' = this script's non-k-fold run with the same seed (if present); "
                                  "'fold_mean' (mean of the K fold models' scores, threshold = mean inner-val "
                                  "threshold) and 'per_fold' are supplementary.")
            met["lcb"]["fold_mean"] = subset_metrics(lcb.score.values, g, t, c, float(np.nanmean(lcb_thr)))
            met["lcb"]["fold_mean_nb_summary"] = nb_kfold_summary(lcb.score.values, g, t, c)
            met["lcb"]["per_fold"] = [{kk: subset_metrics(lcb_sc[:, k], g, t, c, lcb_thr[k])["ict"][kk]
                                       for kk in ("tau", "tau_ex", "n_prob_ex", "auc", "tau_sol")} for k in range(K)]
            sp = os.path.join(vdir, f"preds_seed{seed}.parquet")
            if os.path.exists(sp):
                s1 = pd.read_parquet(sp); s1 = s1[s1.benchmark == "LiveCodeBench"]
                s1 = lcb[OOF_KEYS].merge(s1.assign(task_id=s1.task_id.astype(str)), on=OOF_KEYS, how="left")
                if len(s1) == len(lcb) and not s1.score.isna().any():
                    met["lcb"]["notebook_rule"] = {"source": sp, **subset_metrics(
                        s1.score.values, s1.label_full.values, s1.task_id.values, s1.crashed.values,
                        float(s1.threshold.iloc[0]))}
            if "notebook_rule" not in met["lcb"]:
                met["lcb"]["notebook_rule"] = f"not available ({sp} missing or does not cover these rows)"
        for x, path in ((oof, op), (lcb, lp)):
            tmp = path + ".tmp"; x.to_parquet(tmp, index=False); os.replace(tmp, path)
        _jdump(met, mp)
        logf(f"k-fold seed {seed}: OOF {len(oof)} rows, each scored once; epochs_run per fold "
             f"{[f['epochs_run'] for f in met['folds']]}")
        for b, m in met["oof"].items():
            s = met["oof_nb_summary"][b]
            logf(f"  OOF {b:14s} tau={m['ict']['tau']:.4f} [{s['lo']:.3f},{s['hi']:.3f}] (n={m['ict']['n_prob']}) "
                 f"tau_ex={m['ict']['tau_ex']:.4f} (n={m['ict']['n_prob_ex']}) auc={m['ict']['auc']:.4f} | "
                 f"crash tau={m['crash']['tau']:.4f} auc={m['crash']['auc']:.4f} | "
                 f"silent auc={m['ict_silent_strict']['auc']:.4f}")
        if len(lcb):
            m = met["lcb"]["fold_mean"]
            logf(f"  LCB fold-mean   tau={m['ict']['tau']:.4f} tau_ex={m['ict']['tau_ex']:.4f} auc={m['ict']['auc']:.4f}"
                 f" | crash tau={m['crash']['tau']:.4f} auc={m['crash']['auc']:.4f}")
    return 0


def _jdump(obj, path):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"), indent=1, default=lambda o: float(o) if isinstance(o, np.floating)
              else int(o) if isinstance(o, np.integer) else str(o))
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["orig", "alltests", "notrace"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-rows", type=int, default=None, help="smoke: first N rows per (file, split)")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--trc-budget", type=int, default=MAX_TRC_LEN, help="alltests content-token budget")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats-only", action="store_true")
    ap.add_argument("--verify-ckpt", default=None, help="score val/test with a notebook GroupingModel checkpoint")
    ap.add_argument("--save-ckpt", action="store_true")
    ap.add_argument("--kfold", type=int, default=0, help="K>0: the notebook's k-fold-by-task protocol (PATCH K)")
    ap.add_argument("--fold-seed", type=int, default=NB_SEED,
                    help="notebook SEED for fold assignment (+7) and inner-val carve-out (+100+k); model seed = --seeds")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    device = torch.device(a.device)
    try: torch.backends.cuda.enable_cudnn_sdp(False)
    except Exception: pass
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ENC_ID)

    df = load_data(a.max_rows)
    log(f"rows: {len(df)}  " + ", ".join(f"{k}={v}" for k, v in df.split.value_counts().items()))
    if a.stats_only:
        st = token_stats(df, tok, a.trc_budget, a.out)
        print(st.round(1).to_string(index=False)); return 0
    if not a.variant:
        ap.error("--variant required")

    if a.variant == "notrace":
        global GROUPS, ENC_NAMES
        GROUPS = [["nl", "code"]]; ENC_NAMES = ["unixcoder"]
        assert not a.verify_ckpt
    vdir = os.path.join(a.out, a.variant); os.makedirs(vdir, exist_ok=True)
    logpath = os.path.join(vdir, "run.log")

    def logf(s):
        log(s)
        with open(logpath, "a") as f: f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + s + "\n")

    labels = df.label_full.values.astype(int)
    tr_idx = np.where((df.split == "train").values & df.benchmark.isin(TRAIN_BENCHES).values)[0]
    va_idx = np.where((df.split == "val").values & df.benchmark.isin(TRAIN_BENCHES).values)[0]
    if a.max_rows is None:
        assert len(tr_idx) == 4005 and len(va_idx) == 498, (len(tr_idx), len(va_idx))
    assert not (df.benchmark.values[tr_idx] == "LiveCodeBench").any()
    assert not (df.benchmark.values[va_idx] == "LiveCodeBench").any()
    sets = eval_sets(df)

    t0 = time.time()
    if a.variant == "notrace":
        texts, info = None, None
        e = tok([nlcode_text(r) for r in df.to_dict("records")], max_length=MAX_CODE_LEN, truncation=True,
                padding="max_length", return_tensors="pt")
        enc = [(e["input_ids"], e["attention_mask"])]
        logf(f"variant=notrace: tokenised {len(df)} rows (group [nl+code] only) in {time.time() - t0:.0f}s")
    else:
        texts, info = build_trace_texts(df, a.variant, tok, a.trc_budget)
        enc = tokenize_groups(tok, df, texts)
        logf(f"variant={a.variant}: built + tokenised {len(df)} rows in {time.time() - t0:.0f}s; "
             f"trace-group tokens median={int(enc[1][1].sum(1).median())} max={int(enc[1][1].sum(1).max())}")
    if info is not None:
        if (info.ntok > a.trc_budget).any():
            raise RuntimeError("alltests text exceeds the token budget")
        if (info.n_repr < info.n_tests).any():
            logf(f"WARNING: {(info.n_repr < info.n_tests).sum()} rows could not show every test")

    if a.verify_ckpt:
        ck = torch.load(a.verify_ckpt, map_location="cpu", weights_only=False)
        mdl = GroupingModel([load_encoder(device)[1] for _ in ENC_NAMES], freeze=ck.get("freeze", False)).to(device)
        mdl.load_state_dict(ck["state_dict"]); mdl.eval()
        vt, vs = score_rows(mdl, enc, va_idx, labels, device)
        res = {"ckpt": a.verify_ckpt, "ckpt_val_tau": float(ck["tau"]), "reimpl_val_tau": float(vt), "test": {}}
        for b in TRAIN_BENCHES:
            idx = sets[b]
            _, sc = score_rows(mdl, enc, idx, labels, device)
            res["test"][b] = baseline_metrics(sc, labels[idx], df.task_id.values[idx])
        _jdump(res, os.path.join(a.out, "verify_ckpt.json"))
        logf(f"verify: ckpt val tau {ck['tau']:.6f}  reimpl val tau {vt:.6f}")
        for b, m in res["test"].items():
            logf(f"  {b}: tau={m['tau']:.4f} tau_ex={m['tau_ex']:.4f} auc={m['auc']:.4f} n_sol={m['n_sol']}")
        return 0

    if a.kfold:
        assert a.kfold >= 2
        return run_kfold(a, df, enc, labels, info, vdir, logf, device)

    for seed in a.seeds:
        pp = os.path.join(vdir, f"preds_seed{seed}.parquet"); mp = os.path.join(vdir, f"metrics_seed{seed}.json")
        if os.path.exists(pp) and os.path.exists(mp):
            logf(f"seed {seed}: outputs exist, skipping"); continue
        if device.type == "cuda": torch.cuda.reset_peak_memory_stats()
        ts = time.time()
        mdl, tlog = train_seed(enc, labels, tr_idx, va_idx, seed, device, a.epochs, logf)
        _, all_sc = score_rows(mdl, enc, np.arange(len(df)), labels, device)
        thr = fit_threshold_youden(all_sc[va_idx], labels[va_idx])
        preds = df[["benchmark", "model", "task_id", "sol_idx", "split", "label_full", "crashed", "no_code"]].copy()
        preds["task_id"] = preds.task_id.astype(str)
        preds["score"] = all_sc; preds["threshold"] = thr; preds["pred"] = (all_sc >= thr).astype(int)
        preds["variant"] = a.variant; preds["seed"] = seed
        if info is not None:
            preds["trace_ntok"] = info.ntok.values; preds["n_tests"] = info.n_tests.values
        met = {"variant": a.variant, "seed": seed, "threshold_val_youden": thr, **{k: v for k, v in tlog.items()},
               "wall_s_total": time.time() - ts,
               "peak_gpu_gb": (torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None),
               "n_train": int(len(tr_idx)), "n_val": int(len(va_idx)), "trc_budget": a.trc_budget,
               "max_rows": a.max_rows, "epochs_max": a.epochs,
               "val": subset_metrics(all_sc[va_idx], labels[va_idx], df.task_id.values[va_idx],
                                     df.crashed.values[va_idx], thr),
               "eval": {}}
        for b, idx in sets.items():
            if len(idx):
                met["eval"][b] = subset_metrics(all_sc[idx], labels[idx], df.task_id.values[idx],
                                                df.crashed.values[idx], thr)
        tmp = pp + ".tmp"; preds.to_parquet(tmp, index=False); os.replace(tmp, pp)
        _jdump(met, mp)
        if a.save_ckpt:
            torch.save({"state_dict": mdl.state_dict(), "tau": tlog["best_val_tau"]},
                       os.path.join(vdir, f"model_seed{seed}.pt"))
        logf(f"seed {seed}: done in {met['wall_s_total']:.0f}s, epochs_run={tlog['epochs_run']}, "
             f"best val tau={tlog['best_val_tau']:.4f} (ep {tlog['selected_epoch']}), thr={thr:.4f}, "
             f"peak_gpu_gb={met['peak_gpu_gb']}")
        for b, m in met["eval"].items():
            logf(f"  {b:14s} tau={m['ict']['tau']:.4f} (n={m['ict']['n_prob']}) tau_ex={m['ict']['tau_ex']:.4f} "
                 f"(n={m['ict']['n_prob_ex']}) auc={m['ict']['auc']:.4f} | crash tau={m['crash']['tau']:.4f} "
                 f"auc={m['crash']['auc']:.4f} | silent auc={m['ict_silent_strict']['auc']:.4f}")
        del mdl
        if device.type == "cuda": torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
