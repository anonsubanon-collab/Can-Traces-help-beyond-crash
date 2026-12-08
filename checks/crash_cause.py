import json, os, subprocess, time, sys
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
PY = sys.executable; OUT = os.path.dirname(os.path.abspath(__file__))
TD = os.environ.get("ICTEVAL_ROOT", os.path.expanduser("~/ICTEVAL")) + "/lcb_tests"


def run(code, inp, to=8):
    t = time.time()
    try:
        p = subprocess.run([PY, "-c", code], input=inp, capture_output=True, text=True, timeout=to)
        return p.returncode, False, time.time() - t, p.stderr[-200:]
    except subprocess.TimeoutExpired:
        return None, True, time.time() - t, ""


def job(g, tid, code, n_used, n_lab):
    T = json.load(open(f"{TD}/{tid.replace('/', '_')}.json"))
    r = dict(g=g, task_id=tid, n_tests_file=len(T), n_total_label=n_lab, cause="none", test_i=None)
    for i, (inp, exp) in enumerate(T[:n_used]):
        rc, to, el, err = run(code, inp)
        if to or rc not in (0, None):
            r.update(cause="timeout" if to else "exit", test_i=i, secs=round(el, 2),
                     exc=(err.strip().splitlines() or [""])[-1][:120]); break
    return r


if __name__ == "__main__":
    jobs = []
    for g in ["DeepSeek", "Llama", "Qwen"]:
        d = pd.read_parquet(os.environ.get("ICTEVAL_ROOT", os.path.expanduser("~/ICTEVAL")) + f"/rich_LiveCodeBench_{g}_v3fresh.parquet")
        d = d[(d.coverage_r == 0.5) & (d.crashed == 1)]
        for r in d.itertuples():
            if int(r.no_code): continue
            jobs.append((g, r.task_id, r.code, int(r.n_used), int(r.n_total_label)))
    print(len(jobs), "jobs", flush=True)
    with ProcessPoolExecutor(2) as ex:
        res = list(ex.map(job, *zip(*jobs), chunksize=4))
    pd.DataFrame(res).to_csv(f"{OUT}/crash_cause.csv", index=False)
    df = pd.DataFrame(res)
    print(pd.crosstab(df.g, df.cause, margins=True))
