import os, sys, glob, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import rq1
from scipy.stats import kendalltau
F = f"{rq1.R}/baselines/folds"
rows = rq1.load_rows(); rows = rows[rows.benchmark.isin(rq1.BENCH)]
def load(prefix):
    parts = []
    for k in range(5):
        d = pd.read_parquet(f"{F}/{prefix}_fold{k}.parquet")
        d = d[(d.split == "test") & d.benchmark.isin(rq1.BENCH)]
        parts.append(d.set_index("row_id")["score_seed42"])
    s = pd.concat(parts); assert s.index.is_unique; return s.reindex(rows.index).values
lv, nx = load("lever"), load("lever_noexec")
assert not np.isnan(lv).any() and not np.isnan(nx).any(), "missing OOF scores"
y = rows.label_full.values.astype(int); cr = rows.crashed.values.astype(int); bench = rows.benchmark.values
pid0 = pd.factorize(rows.benchmark + "|" + rows.task_id)[0]; cell = pd.factorize(rows.benchmark + "|" + rows.model)[0]
gate = lambda s: (1 - cr) * 10 * (np.nanmax(s) - np.nanmin(s) + 1) + s
S = {"LEVER": lv, "LEVER no-exec": nx, "gated LEVER": gate(lv), "gated LEVER no-exec": gate(nx), "Crash detector": 1.0 - cr}
CMP = [("LEVER", "Crash detector"), ("LEVER no-exec", "Crash detector"), ("LEVER", "LEVER no-exec"),
       ("gated LEVER", "gated LEVER no-exec"), ("gated LEVER no-exec", "Crash detector"), ("LEVER", "gated LEVER no-exec")]
def tied(v): _, c = np.unique(v, return_counts=True); return float(np.sum(c * (c - 1) / 2))
def pw(s, ii, pid):
    num = den = 0.0
    for b in rq1.BENCH:
        k = bench[ii] == b; p = pid[k]; u, inv = np.unique(p, return_inverse=True); c = np.bincount(inv)
        ms = np.round(np.bincount(inv, s[ii][k]) / c, 9); my = np.round(np.bincount(inv, y[ii][k]) / c, 9)
        n = len(ms); N = n * (n - 1) / 2; tx, ty = tied(ms), tied(my)
        if np.unique(ms).size > 1: num += kendalltau(ms, my).correlation * np.sqrt((N - tx) * (N - ty))
        den += N - ty
    return num / den
def met(s, ii, pid):
    out = {b: rq1.somers_prob(s[ii][bench[ii] == b], y[ii][bench[ii] == b], pid[bench[ii] == b]) for b in rq1.BENCH}
    out["pooled_within"] = pw(s, ii, pid)
    k = cr[ii] == 0
    out["auc_w"] = rq1.auc_within(s[ii], y[ii], cell[ii]); out["auc_sil_w"] = rq1.auc_within(s[ii][k], y[ii][k], cell[ii][k])
    return out
probs = {b: np.unique(pid0[bench == b]) for b in rq1.BENCH}
idx = pd.Series(np.arange(len(y))).groupby(pid0).apply(np.array)
def rep(seed):
    rng = np.random.default_rng(seed); parts, newp, c = [], [], 0
    for b in rq1.BENCH:
        for p in rng.choice(probs[b], len(probs[b])): parts.append(idx[p]); newp.append(np.full(len(idx[p]), c)); c += 1
    ii = np.concatenate(parts); pid = np.concatenate(newp)
    M = {n: met(s, ii, pid) for n, s in S.items()}
    return {(a, b, k): M[a][k] - M[b][k] for a, b in CMP for k in M[a]}
if __name__ == "__main__":
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    ii = np.arange(len(y)); P = {n: met(s, ii, pid0) for n, s in S.items()}
    with Pool(6) as pool: R = pool.map(rep, np.random.SeedSequence(20261121).generate_state(B), chunksize=100)
    out = []
    for a, b in CMP:
        for k in P[a]:
            v = np.array([r[(a, b, k)] for r in R]); v = v[~np.isnan(v)]; se = v.std(ddof=1)
            out.append(dict(a=a, b=b, metric=k, a_val=P[a][k], b_val=P[b][k], diff=P[a][k] - P[b][k],
                            lo95=np.percentile(v, 2.5), hi95=np.percentile(v, 97.5), ub95_1s=np.percentile(v, 95),
                            mde=(1.645 + 0.842) * se, p_two=min(1, 2 * min((v <= 0).mean(), (v >= 0).mean())), B_valid=len(v)))
    os.makedirs(f"{rq1.REPO}/out", exist_ok=True)
    df = pd.DataFrame(out); df.to_csv(f"{rq1.REPO}/out/lever_noexec_prelim.csv", index=False)
    pd.set_option("display.width", 200); print(df.round(3).to_string(index=False))
