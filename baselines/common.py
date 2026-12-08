from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import sys
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

TRAINABLE = ("HumanEvalPlus", "MBPP", "BigCodeBench")
HELDOUT = ("LiveCodeBench",)
ALL_BENCHMARKS = TRAINABLE + HELDOUT
COVERAGE = 0.5
DEFAULT_DATA_DIR = os.environ.get("ICTEVAL_ROOT", os.path.expanduser("~/ICTEVAL"))
DEFAULT_GLOB = "rich_{bench}_*_v3fresh.parquet"
DEFAULT_SPLIT_REPORT = f"{DEFAULT_DATA_DIR}/split_report_v3fresh.json"
DEFAULT_PROBLEMS_CSV = f"{DEFAULT_DATA_DIR}/dump_v3fresh/problems.csv"

KEY_COLS = ["benchmark", "model", "task_id", "sol_idx"]
ALLOWED_INPUT_COLS = ("docstring", "code", "trace", "traces_json", "inputs_json")
LABEL_COL = "label_full"
EVAL_ONLY_COLS = ("label_full", "crashed")


def row_key(benchmark, model, task_id, sol_idx) -> str:
    return f"{benchmark}|{model}|{task_id}|{int(sol_idx)}"


def discover_parquets(data_dir: str = DEFAULT_DATA_DIR, benchmarks: Iterable[str] = ALL_BENCHMARKS,
                      pattern: str = DEFAULT_GLOB) -> List[str]:
    paths = []
    for b in benchmarks:
        paths += sorted(glob.glob(os.path.join(data_dir, pattern.format(bench=b))))
    return paths


def load_rows(paths: List[str], coverage: float = COVERAGE, max_rows: Optional[int] = None,
              keep_eval_cols: bool = True) -> pd.DataFrame:
    if not paths:
        raise FileNotFoundError("no input parquet files")
    frames = []
    for p in paths:
        import pyarrow.parquet as pq
        have = set(pq.read_schema(p).names)
        want = KEY_COLS + ["coverage_r"] + [c for c in ALLOWED_INPUT_COLS if c in have]
        if keep_eval_cols:
            want += [c for c in EVAL_ONLY_COLS if c in have]
        missing = [c for c in KEY_COLS + ["coverage_r"] if c not in have]
        if missing:
            raise ValueError(f"{p}: missing required columns {missing}")
        d = pd.read_parquet(p, columns=want)
        d = d[np.isclose(d["coverage_r"].astype(float), coverage)].copy()
        d["source_file"] = os.path.basename(p)
        d["_tid_str"] = d["task_id"].astype(str)
        d = d.sort_values(["benchmark", "model", "_tid_str", "sol_idx"], kind="mergesort")
        if max_rows is not None:
            d = d.head(max_rows)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    for c in ALLOWED_INPUT_COLS:
        if c not in df.columns:
            df[c] = None
    df["row_id"] = [row_key(b, m, t, s) for b, m, t, s in
                    zip(df.benchmark, df.model, df.task_id, df.sol_idx)]
    dup = df.row_id[df.row_id.duplicated()]
    if len(dup):
        raise ValueError(f"duplicate (benchmark, model, task_id, sol_idx) rows at coverage {coverage}: "
                         f"{dup.head().tolist()}")
    df = df.sort_values(["benchmark", "model", "_tid_str", "sol_idx"], kind="mergesort").reset_index(drop=True)
    return df.drop(columns=["_tid_str"])


def model_input_view(df: pd.DataFrame) -> pd.DataFrame:
    return df[["row_id"] + KEY_COLS + list(ALLOWED_INPUT_COLS)].copy()


_ASSERT_EQ = re.compile(r"^\s*assert\s+.*==", re.M)


def code_contains_assert(code) -> bool:
    return bool(_ASSERT_EQ.search(str(code or "")))


def load_splits(splits_json: Optional[str] = None, problems_csv: Optional[str] = None
                ) -> Dict[Tuple[str, str], str]:
    out: Dict[Tuple[str, str], str] = {}
    if splits_json:
        raw = json.load(open(splits_json))
        for b, m in raw.items():
            for t, s in m.items():
                out[(b, str(t))] = str(s)
    elif problems_csv:
        p = pd.read_csv(problems_csv, usecols=["benchmark", "task_id", "split"], dtype={"task_id": str})
        for b, t, s in zip(p.benchmark, p.task_id, p.split):
            out[(b, str(t))] = str(s)
    else:
        raise ValueError("give --splits (JSON) or --problems-csv")
    bad = {s for s in out.values() if s not in ("train", "val", "test", "all")}
    if bad:
        raise ValueError(f"unknown split names {bad}")
    return out


def assign_splits(df: pd.DataFrame, splits: Dict[Tuple[str, str], str],
                  allow_missing: bool = False) -> pd.Series:
    res, missing = [], set()
    for b, t in zip(df.benchmark, df.task_id):
        if b in HELDOUT:
            res.append("heldout"); continue
        s = splits.get((b, str(t)))
        if s not in ("train", "val", "test"):
            missing.add((b, str(t))); s = "unknown"
        res.append(s)
    if missing and not allow_missing:
        raise KeyError(f"{len(missing)} tasks of trainable benchmarks have no train/val/test split, "
                       f"e.g. {sorted(missing)[:5]}")
    out = pd.Series(res, index=df.index, name="split")
    chk = pd.DataFrame({"b": df.benchmark, "t": df.task_id.astype(str), "s": out}).groupby(["b", "t"]).s.nunique()
    assert (chk <= 1).all(), "a task appears in more than one split"
    return out


def check_split_report(splits: Dict[Tuple[str, str], str], report_path: str = DEFAULT_SPLIT_REPORT) -> List[str]:
    if not os.path.exists(report_path):
        return [f"split report not found: {report_path}"]
    rep = json.load(open(report_path))
    msgs = []
    for b in TRAINABLE:
        if b not in rep:
            continue
        for s in ("train", "val", "test"):
            n = sum(1 for (bb, _), ss in splits.items() if bb == b and ss == s)
            if n != rep[b].get(f"n_{s}"):
                msgs.append(f"{b}/{s}: splits map has {n} tasks, split report says {rep[b].get(f'n_{s}')}")
    return msgs


def per_problem_kendall(df: pd.DataFrame, score_col: str = "score", label_col: str = LABEL_COL,
                        group_cols=("benchmark", "task_id")) -> Tuple[float, float, int]:
    from scipy.stats import kendalltau
    df = df[df[score_col].notna()]
    g = df.groupby(list(group_cols), sort=True).agg(s=(score_col, "mean"), y=(label_col, "mean"))
    g = g.dropna()
    if len(g) < 2 or g.s.nunique() < 2 or g.y.nunique() < 2:
        return float("nan"), float("nan"), int(len(g))
    r = kendalltau(g.s.values, g.y.values)
    return float(r.statistic if hasattr(r, "statistic") else r[0]), float(r.pvalue), int(len(g))


def youden_threshold(scores, labels) -> float:
    from sklearn.metrics import roc_curve
    s = np.asarray(scores, dtype=float); y = np.asarray(labels, dtype=int)
    ok = ~np.isnan(s)
    s, y = s[ok], y[ok]
    if len(np.unique(y)) < 2:
        return float("nan")
    fpr, tpr, thr = roc_curve(y, s)
    i = int(np.argmax(tpr - fpr))
    t = float(thr[i])
    if not np.isfinite(t):
        t = float(np.max(s)) + 1e-12
    return t


def set_all_seeds(seed: int, deterministic: bool = True, warn_only: bool = False) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=warn_only)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def check_coverage(inputs: pd.DataFrame, out: pd.DataFrame) -> None:
    a, b = set(inputs.row_id), list(out.row_id)
    if len(b) != len(set(b)):
        raise AssertionError("duplicate rows in output")
    if set(b) != a:
        raise AssertionError(f"output rows != input rows: missing {len(a - set(b))}, extra {len(set(b) - a)}")


def _cli(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-splits", help="build a splits JSON from the notebook's problems.csv dump")
    m.add_argument("--problems-csv", default=DEFAULT_PROBLEMS_CSV)
    m.add_argument("--out", required=True)
    c = sub.add_parser("check-splits", help="compare a splits JSON with split_report_v3fresh.json")
    c.add_argument("--splits", required=True)
    c.add_argument("--split-report", default=DEFAULT_SPLIT_REPORT)
    a = ap.parse_args(argv)
    if a.cmd == "make-splits":
        sp = load_splits(problems_csv=a.problems_csv)
        out: Dict[str, Dict[str, str]] = {}
        for (b, t), s in sorted(sp.items()):
            out.setdefault(b, {})[t] = s
        json.dump(out, open(a.out, "w"), indent=1, sort_keys=True)
        print(f"wrote {a.out}: " + ", ".join(f"{b}={len(v)}" for b, v in out.items()))
        msgs = check_split_report(sp)
    else:
        msgs = check_split_report(load_splits(splits_json=a.splits), a.split_report)
    print("split report check:", "OK" if not msgs else "\n  " + "\n  ".join(msgs))
    return 0 if not msgs else 1


if __name__ == "__main__":
    sys.exit(_cli())
