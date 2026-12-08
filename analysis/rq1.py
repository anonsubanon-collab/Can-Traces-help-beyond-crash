import argparse, glob, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import kendalltau
from sklearn.metrics import roc_auc_score

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.environ.get("ICTEVAL_SCORES", f"{REPO}/results/scores")   # per-solution scores of every predictor
JD = f"{R}/judges"; TB = f"{R}/icteval"


def rich(b, m, columns=None):
    """Rows of one benchmark x generator: label, crash flag, exposed pass rate, difficulty."""
    d = pd.read_parquet(f"{R}/rows.parquet"); d = d[(d.benchmark == b) & (d.model == m)]
    return d[columns] if columns else d

BENCH = ["HumanEvalPlus", "MBPP", "BigCodeBench"]
JUDGES = {"DeepSeek": "R1-Distill-32B", "Llama": "Llama-3-8B", "Qwen": "Qwen2.5-Coder-7B"}
FW = {"vanilla": "Vanilla", "codejudge": "CodeJudge", "icescore": "ICE-Score"}
SEEDS = [42, 43, 44]


def rid(b, m, t, s): return f"{b}|{m}|{t}|{int(s)}"


def load_rows():
    out = []
    for b in BENCH + ["LiveCodeBench"]:
        for m in JUDGES:
            d = rich(b, m)
            d = d[d.coverage_r == 0.5][["benchmark", "model", "task_id", "sol_idx", "label_full", "crashed", "no_code",
                                         "exposed_pass_frac"]]
            out.append(d)
    d = pd.concat(out, ignore_index=True)
    d["row_id"] = [rid(*x) for x in d[["benchmark", "model", "task_id", "sol_idx"]].values]
    assert d.row_id.is_unique and len(d) == 6843, len(d)
    sp = json.load(open(f"{R}/baselines/splits.json"))
    d["split"] = [sp.get(b, {}).get(t, "heldout") for b, t in d[["benchmark", "task_id"]].values]
    return d.set_index("row_id")


def judge_scores(rows, log):
    S = {}
    for fw, fwn in FW.items():
        for j, jn in JUDGES.items():
            f = f"{JD}/{fw}_{j}_wo_ref_v3fresh.json"
            if not os.path.exists(f): log.append(f"MISSING {f}"); continue
            d = json.load(open(f)); sc = {}; n_abs = 0; n_abs3 = 0
            for b, v in d.items():
                for k, e in v.items():
                    m, t, s = k.split("::")
                    if fw == "icescore":
                        x = e.get("score_norm"); x = None if (x is None or x < 0) else float(x)
                    else: x = e.get("verdict"); x = None if x in (-1, None) else float(x)
                    if x is None or (isinstance(x, float) and np.isnan(x)): x = 0.5; n_abs += 1; n_abs3 += b in BENCH
                    sc[rid(b, m, t, s)] = float(x)
            need = rows.index[rows.benchmark.isin(BENCH)]
            miss = need.difference(pd.Index(list(sc)))
            if len(miss): log.append(f"INCOMPLETE {fwn}/{jn}: {len(miss)} of {len(need)} rows missing -> skipped"); continue
            S[f"{fwn} ({jn})"] = pd.Series(sc).reindex(rows.index); log.append(f"{fwn} ({jn}): abstentions in RQ1 population (HE+/MBPP/BCB)={n_abs3} (all 4 benchmarks incl. LCB={n_abs})")
    return S


def baseline_scores(rows, log):
    S, SS = {}, {}
    for f, name in [("code_diting_7b", "CODE-DiTing-7B"), ("code_diting_1p5b", "CODE-DiTing-1.5B")]:
        d = pd.read_parquet(f"{R}/baselines/{f}.parquet").set_index("row_id")
        s = d.score.reindex(rows.index); log.append(f"{name}: abstentions(NaN->0.5) in RQ1 population={int(s[rows.benchmark.isin(BENCH)].isna().sum())} (incl. LCB={int(s.isna().sum())})")
        S[name] = s.fillna(0.5)
    lv = pd.read_parquet(f"{R}/baselines/lever.parquet").set_index("row_id").reindex(rows.index)
    k = rows.benchmark.isin(BENCH)
    assert (lv.split[k] == rows.split[k]).all(), "LEVER split mismatch"
    SS["LEVER"] = {s: lv[f"score_seed{s}"] for s in SEEDS}
    for s in SEEDS: PRED[("LEVER", s)] = lv[f"pred_seed{s}"]
    k3t = k & (rows.split == "test")
    for f, name, optional in [("rankef", "RankEF", False), ("codescore_nl", "CodeScore-NL", False),
                              ("openia", "OPENIA", True)]:
        fp = f"{R}/baselines/{f}.parquet"
        if not os.path.exists(fp):
            if optional: log.append(f"{name}: {fp} not found -> skipped (TEST)"); continue
            raise FileNotFoundError(fp)
        d = pd.read_parquet(fp).set_index("row_id"); assert d.index.is_unique
        d = d.reindex(rows.index)
        have = d.split.notna()
        assert (d.split[have & k] == rows.split[have & k]).all(), f"{name} split mismatch"
        for s in SEEDS:
            assert not d.loc[k3t, f"score_seed{s}"].isna().any() and not d.loc[k3t, f"pred_seed{s}"].isna().any(), \
                f"{name} seed {s}: missing TEST scores"
        SS[name] = {s: d[f"score_seed{s}"].astype(float) for s in SEEDS}
        for s in SEEDS: PRED[(name, s)] = d[f"pred_seed{s}"].astype(float)
        log.append(f"{name} [TEST seeds 42/43/44]: {int(k3t.sum())} test rows scored" +
                   ("; no OOF run exists -> TEST only" if name == "CodeScore-NL" else ""))
    return S, SS


FOLD_BASELINES = [("lever", "LEVER [OOF]", False), ("lever_noexec", "LEVER no-exec (control) [OOF]", False),
                  ("rankef", "RankEF [OOF]", False), ("openia", "OPENIA [OOF]", True)]


def fold_baselines(rows, fold_ref, log):
    out = {}
    oof_ix = rows.index[rows.benchmark.isin(BENCH)]
    for f, name, optional in FOLD_BASELINES:
        fs = [f"{R}/baselines/folds/{f}_fold{k}.parquet" for k in range(5)]
        if not all(os.path.exists(x) for x in fs):
            msg = f"{name}: fold files missing ({sum(not os.path.exists(x) for x in fs)} of 5) -> skipped (OOF)"
            if optional: log.append(msg); continue
            raise FileNotFoundError(msg)
        parts = []
        for k, x in enumerate(fs):
            d = pd.read_parquet(x)
            d = d[d.benchmark.isin(BENCH) & (d.split == "test")].set_index("row_id")
            parts.append(d[["score_seed42", "pred_seed42"]].assign(fold=k))
        p = pd.concat(parts)
        assert p.index.is_unique, f"{name}: a row is held out in more than one fold"
        assert len(p) == len(oof_ix) == 5010 and p.index.sort_values().equals(oof_ix.sort_values()), \
            f"{name}: OOF coverage {len(p)} rows != 5010"
        assert not p.score_seed42.isna().any() and not p.pred_seed42.isna().any(), f"{name}: NaN OOF scores"
        if fold_ref is not None:
            assert (p.fold.reindex(fold_ref.index).values == fold_ref.values).all(), f"{name}: folds != ICT-Eval folds"
        out[name] = p.score_seed42.astype(float).reindex(rows.index)
        PRED[(name, 0)] = p.pred_seed42.astype(float).reindex(rows.index)
        log.append(f"{name}: 5 folds, {len(p)} OOF rows (each exactly once; folds == ICT-Eval OOF folds"
                   f"{'' if fold_ref is not None else ' NOT CHECKED'})")
    return out


def ict_scores(rows, log):
    seeded, oof = {}, {}
    for v, name in [("orig", "ICT-Eval"), ("alltests", "ICT-Eval (all tests)")]:
        fs = {s: f"{TB}/{v}/preds_seed{s}.parquet" for s in SEEDS}
        if all(os.path.exists(f) for f in fs.values()):
            dd = {}
            for s, f in fs.items():
                p = pd.read_parquet(f); p.index = [rid(*x) for x in p[["benchmark", "model", "task_id", "sol_idx"]].values]
                tst = p[p.split == "test"]
                assert (rows.loc[tst.index, "split"] == "test").all(), f"{name} seed {s}: split mismatch"
                assert (rows.loc[tst.index, "label_full"].values == tst.label_full.values).all(), "label mismatch"
                dd[s] = p.score.reindex(rows.index); PRED[(name, s)] = p.pred.reindex(rows.index)
            seeded[name] = dd
        else: log.append(f"MISSING seeds for {name}")
        f = f"{TB}/{v}/kfold5/oof_seed42.parquet"
        if os.path.exists(f):
            p = pd.read_parquet(f); p.index = [rid(*x) for x in p[["benchmark", "model", "task_id", "sol_idx"]].values]
            assert p.index.is_unique; oof[name + " [OOF]"] = p.score.reindex(rows.index)
            PRED[(name + " [OOF]", 0)] = p.pred.reindex(rows.index)
            if v == "orig": oof["__fold__"] = p.fold
        else: log.append(f"MISSING OOF for {name}")
    return seeded, oof


def tau_prob(s, y, pid):
    if pid.dtype.kind not in "iu": _, pid = np.unique(pid, return_inverse=True)
    c = np.bincount(pid); k = c > 0
    ms = np.round((np.bincount(pid, s) / np.maximum(c, 1))[k], 9); my = np.round((np.bincount(pid, y) / np.maximum(c, 1))[k], 9)
    if np.unique(ms).size < 2 or np.unique(my).size < 2: return np.nan
    return kendalltau(ms, my).correlation


def _pairs_tied(v):
    _, c = np.unique(v, return_counts=True); return float(np.sum(c * (c - 1) / 2.0))


def somers_prob(s, y, pid):
    if pid.dtype.kind not in "iu": _, pid = np.unique(pid, return_inverse=True)
    c = np.bincount(pid); k = c > 0
    ms = np.round((np.bincount(pid, s) / np.maximum(c, 1))[k], 9); my = np.round((np.bincount(pid, y) / np.maximum(c, 1))[k], 9)
    if np.unique(my).size < 2: return np.nan
    if np.unique(ms).size < 2: return 0.0
    n = len(ms); N = n * (n - 1) / 2.0; tx, ty = _pairs_tied(ms), _pairs_tied(my)
    return float(kendalltau(ms, my).correlation * np.sqrt((N - tx) / (N - ty)))


def auc(s, y):
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def auc_within(s, y, cell):
    num = den = 0.0
    for c in np.unique(cell):
        k = cell == c; a = auc(s[k], y[k])
        if a == a: num += a * k.sum(); den += k.sum()
    return num / den if den else np.nan


def metrics(s, y, pid, cr, cell, p=None):
    k = cr == 0
    m = {"tau": tau_prob(s, y, pid), "auc": auc(s, y), "auc_sil": auc(s[k], y[k]),
         "auc_w": auc_within(s, y, cell), "auc_sil_w": auc_within(s[k], y[k], cell[k]),
         "tau_sil": tau_prob(s[k], y[k], pid[k]),
         "somers": somers_prob(s, y, pid), "somers_sil": somers_prob(s[k], y[k], pid[k])}
    if p is None: m["acc"] = m["bacc"] = np.nan
    else:
        m["acc"] = float((p == y).mean())
        tpr = (p[y == 1] == 1).mean() if (y == 1).any() else np.nan; tnr = (p[y == 0] == 0).mean() if (y == 0).any() else np.nan
        m["bacc"] = float(0.5 * (tpr + tnr))
    return m


PRED = {}


def youden_pred(score, rows):
    v = rows.benchmark.isin(BENCH) & (rows.split == "val")
    sv, yv = score[v].values.astype(float), rows.label_full[v].values.astype(int)
    best, thr = -1, 0.5
    for t in np.unique(sv):
        pr = sv >= t; j = pr[yv == 1].mean() + (~pr[yv == 0]).mean() - 1
        if j > best + 1e-12: best, thr = j, t
    return (score >= thr).astype(float), float(thr)


def _chance_fix(r, m):
    if r == "crash": m["tau_sil"] = 0.0
    return m


_G = {}


def _rep(ss):
    g = _G; rng = np.random.default_rng(ss); parts = []
    for u in g["groups"]:
        parts.append(rng.choice(u, len(u), replace=True))
    pick = np.concatenate(parts)
    ix = np.concatenate([g["rows_of"][p] for p in pick])
    npid = np.repeat(np.arange(len(pick)), g["nrow"][pick])
    y, cr, ce = g["y"][ix], g["cr"][ix], g["cell"][ix]
    refm = {r: _chance_fix(r, metrics(v[ix], y, npid, cr, ce, g["refP"][r][ix])) for r, v in g["refs"].items()}
    out = {}
    for n, L in g["M"].items():
        ms = [metrics(x[ix], y, npid, cr, ce, None if q is None else q[ix]) for x, q in zip(L, g["P"][n])]
        mean = {k: np.nanmean([m[k] for m in ms]) for k in ms[0]}
        out[n] = {r: {k: mean[k] - rm[k] for k in rm} for r, rm in refm.items()}
    return out


REFS = {"crash": "Crash detector (1-crashed)", "prior_nc": "Prior x not-crashed"}
EXPOSED = "Exposed-test pass rate [uses expected outputs]"
TRIVIAL = {"Prior (bench x gen pass rate)", "Prior x not-crashed", EXPOSED}
CONTROLS = {"LEVER no-exec (control) [OOF]"}


def analyse(rows, methods, prior, B, seed, tag, workers, preds, refpreds):
    import multiprocessing as mp
    out = []
    for bi, bench in enumerate(BENCH + ["pooled"]):
        R0 = rows if bench == "pooled" else rows[rows.benchmark == bench]
        lab = (R0.benchmark + "/" + R0.task_id).values
        ulab, pid = np.unique(lab, return_inverse=True)
        y = R0.label_full.values.astype(int); cr = R0.crashed.values.astype(int)
        _, cell = np.unique((R0.benchmark + "|" + R0.model).values, return_inverse=True)
        refs = {"crash": 1.0 - cr, "prior_nc": prior.reindex(R0.index).values * (1.0 - cr)}
        assert not np.isnan(refs["prior_nc"]).any()
        rows_of = [np.flatnonzero(pid == i) for i in range(len(ulab))]
        pbench = np.array([l.split("/")[0] for l in ulab])
        groups = [np.flatnonzero(pbench == b) for b in BENCH if (pbench == b).any()]
        M = {n: [x.reindex(R0.index).values.astype(float) for x in L] for n, L in methods.items()}
        for n, L in M.items():
            for x in L: assert not np.isnan(x).any(), f"{tag}/{bench}/{n}: NaN scores on population"
        P = {n: [None if q is None else q.reindex(R0.index).values.astype(float) for q in preds[n]] for n in M}
        refP = {r: refpreds[r].reindex(R0.index).values.astype(float) for r in refs}
        for n, L in P.items():
            for q in L: assert q is None or not np.isnan(q).any(), f"{tag}/{bench}/{n}: NaN predictions"
        point = {n: [metrics(x, y, pid, cr, cell, q) for x, q in zip(L, P[n])] for n, L in M.items()}
        rpt = {r: _chance_fix(r, metrics(v, y, pid, cr, cell, refP[r])) for r, v in refs.items()}
        _G.clear(); _G.update(groups=groups, rows_of=rows_of, nrow=np.array([len(r) for r in rows_of]), y=y, cr=cr,
                              cell=cell, refs=refs, M=M, P=P, refP=refP)
        kids = np.random.SeedSequence([seed, bi]).spawn(B)
        with mp.get_context("fork").Pool(workers) as pool:
            reps = pool.map(_rep, kids, chunksize=max(1, B // (workers * 8)))
        for n in M:
            for r in refs:
                if REFS[r] == n: continue
                for k in rpt[r]:
                    if r == "prior_nc" and k.endswith("_w"): continue
                    if r == "prior_nc" and n in TRIVIAL: continue
                    d = np.array([x[n][r][k] for x in reps], float); d = d[~np.isnan(d)]
                    vals = [p[k] for p in point[n]]
                    out.append(dict(pop=tag, bench=bench, method=n, ref=r, metric=k, value=float(np.nanmean(vals)),
                                    sd_seeds=float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan, n_seeds=len(vals),
                                    ref_value=float(rpt[r][k]), diff=float(np.nanmean(vals) - rpt[r][k]),
                                    lo=float(np.percentile(d, 2.5)) if len(d) else np.nan,
                                    hi=float(np.percentile(d, 97.5)) if len(d) else np.nan,
                                    p=float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))) if len(d) else np.nan,
                                    n_rows=len(y), n_prob=len(ulab), n_sil=int((cr == 0).sum()), B_valid=len(d), B=B))
    df = pd.DataFrame(out)
    df["p_holm"] = np.nan
    for _, g in df[~df.method.isin(TRIVIAL | CONTROLS) & df.p.notna()].groupby(["pop", "bench", "metric", "ref"]):
        o = g.p.sort_values(); m = len(o); adj = np.maximum.accumulate([min(1, (m - i) * p) for i, p in enumerate(o.values)])
        df.loc[o.index, "p_holm"] = adj
    k = df.method.isin(CONTROLS) & df.p.notna(); df.loc[k, "p_holm"] = df.loc[k, "p"]
    return df


def priors(rows):
    k3 = rows[rows.benchmark.isin(BENCH)]
    tr = k3[k3.split == "train"].groupby(["benchmark", "model"]).label_full.mean()
    return pd.Series([tr[(b, m)] for b, m in k3[["benchmark", "model"]].values], index=k3.index)


def fmt_p(p, B):
    return f"<{1 / B:.0e}" if p == 0 else f"{p:.3g}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=10000); ap.add_argument("--seed", type=int, default=20261121)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default=f"{REPO}/out/rq1"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); log = []
    rows = load_rows()
    J = judge_scores(rows, log); C, CS = baseline_scores(rows, log); IS, IO = ict_scores(rows, log)
    FB = fold_baselines(rows, IO.pop("__fold__", None), log)
    pt = po = priors(rows)
    test = rows[rows.benchmark.isin(BENCH) & (rows.split == "test")]
    oof = rows[rows.benchmark.isin(BENCH)]
    log.append(f"TEST rows={len(test)} problems={test.task_id.nunique()} ; OOF rows={len(oof)}")
    exp = rows.exposed_pass_frac.astype(float)
    assert not exp[rows.benchmark.isin(BENCH)].isna().any(), "exposed_pass_frac missing"
    trivial = lambda pr: {"Prior (bench x gen pass rate)": [pr], REFS["prior_nc"]: [pr * (1.0 - rows.crashed.reindex(pr.index))],
                          EXPOSED: [exp]}
    mt = {**trivial(pt), **{n: list(v.values()) for n, v in IS.items()}, **{n: list(v.values()) for n, v in CS.items()},
          **{n: [v] for n, v in C.items()}, **{n: [v] for n, v in J.items()}}
    mo = {**trivial(po), **{n: [v] for n, v in IO.items()}, **{n: [v] for n, v in C.items()}, **{n: [v] for n, v in J.items()},
          **{n: [v] for n, v in FB.items()}}
    thr_log = {}
    def preds_for(M, seeded_names):
        out = {}
        for n, L in M.items():
            if n in seeded_names: out[n] = [PRED[(n, s)] for s in SEEDS]
            elif (n, 0) in PRED: out[n] = [PRED[(n, 0)]]
            else:
                q, t = youden_pred(L[0], rows); out[n] = [q]; thr_log[n] = t
        return out
    seeded = set(IS) | set(CS)
    crash_s = 1.0 - rows.crashed.astype(float); pnc = pt * (1.0 - rows.crashed.reindex(pt.index))
    refp = {"crash": youden_pred(crash_s, rows)[0], "prior_nc": youden_pred(pnc, rows)[0]}
    res = [analyse(test, mt, pt, a.B, a.seed, "TEST", a.workers, preds_for(mt, seeded), refp)]
    if IO:
        res.append(analyse(oof, mo, po, a.B, a.seed + 1, "OOF", a.workers, preds_for(mo, seeded), refp))
    log.append("Youden thresholds on val-split rows (zero-shot methods / references): " +
               "; ".join(f"{n}={t:.4g}" for n, t in thr_log.items()))
    df = pd.concat(res, ignore_index=True)
    df["p_holm_str"] = [fmt_p(p, B) if p == p else "" for p, B in zip(df.p_holm, df.B_valid.clip(lower=1))]
    df.to_csv(f"{a.out}/rq1_long.csv", index=False)
    open(f"{a.out}/rq1_log.txt", "w").write("\n".join(log) + "\n")
    print("\n".join(log))
    tf = open(f"{a.out}/rq1_tables.txt", "w")
    tf.write("Cells: value [95% CI of (method - reference)]; * = Holm-adjusted p < .05; n.e. = not estimable "
             "(CI n.e.: < 95% of bootstrap replicates defined, e.g. the reference is constant after resampling).\n"
             "Metrics: somers = PRIMARY: Somers' D(x|y) over problems on the same per-problem means as tau ((C-D)/pairs untied in the label; tie-neutral); somers_sil = somers on non-crashing rows; tau = per-problem Kendall tau-b (secondary; its tie correction favours heavily tied predictors); auc = solution AUC; auc_sil = AUC on non-crashing rows; tau_sil = tau "
             "on non-crashing rows; acc / bacc = (balanced) accuracy at the method's validation-selected threshold; "
             "*_w = n-weighted mean within benchmark x generator cells. "
             "Holm family: non-trivial methods within (population, benchmark, metric, reference), EXCLUDING references and the "
             "control 'LEVER no-exec (control) [OOF]' (its p_holm = its raw p, no family); p = 0 means p < 1/B. "
             "* marks a Holm-significant difference in EITHER direction: read the sign of the difference (negative = worse "
             "than the reference). Pooled Somers' D / tau also rank benchmark base rates (cross-benchmark pairs): never read a "
             "pooled win without the prior x not-crashed comparison (prior x not-crashed alone beats the crash detector pooled).\n"
             "Trained baselines: TEST = seed runs 42/43/44 on the test split (LEVER, RankEF, CodeScore-NL, OPENIA); OOF = "
             "5-fold runs (seed 42, ICT-Eval's task folds; fold-val thresholds): LEVER [OOF], LEVER no-exec (control) [OOF] "
             "(LEVER without the execution-result segment; a control, not a separate baseline), RankEF [OOF], OPENIA [OOF]. "
             "CodeScore-NL has no OOF run (TEST only).\n")
    for pop in df["pop"].unique():
        for r, rn in REFS.items():
            for k in ["somers", "tau", "auc", "auc_w", "auc_sil", "auc_sil_w", "somers_sil", "tau_sil", "acc", "bacc"]:
                t = df[(df["pop"] == pop) & (df.metric == k) & (df.ref == r)]
                if t.empty: continue
                cells = [(f"{v:.3f} (CI n.e.)" if bv < 0.95 * B else f"{v:.3f} [{l:+.3f},{h:+.3f}]{'*' if ph < .05 else ''}")
                         for v, l, h, ph, bv, B in zip(t.value, t.lo, t.hi, t.p_holm, t.B_valid, t.B)]
                w = t.assign(cell=cells).pivot(index="method", columns="bench", values="cell")[BENCH + ["pooled"]]
                rv = t.groupby("bench").ref_value.first()[BENCH + ["pooled"]]
                w.loc[f"[ref] {rn}"] = [f"{x:.3f}" for x in rv]
                hdr = f"\n== {pop} / {k} / vs {rn} ==\n"
                print(hdr + w.to_string()); tf.write(hdr + w.to_string() + "\n")
    tf.close()


if __name__ == "__main__":
    main()
