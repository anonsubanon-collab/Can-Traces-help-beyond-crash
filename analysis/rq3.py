import argparse, glob, json, os, re, sys, time
import multiprocessing as mp
import numpy as np, pandas as pd
from scipy.stats import kendalltau, rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rq1, rq2

OUT = f"{rq1.REPO}/out/rq3"
TB = rq1.TB; R = rq1.R; B3 = rq1.BENCH; LCB = "LiveCodeBench"
SEED = 20261121; SEEDS = [42, 43, 44]; Z = 1.645 + 0.842
SESOI = {"somers": 0.04, "somers_sil": 0.04, "auc": 0.02, "auc_w": 0.02, "auc_sil_w": 0.02}
VARS = {"ICT-Eval": "orig", "No-trace": "notrace", "All-tests": "alltests"}
CRASH = "Crash detector"; EXPOSED = "Exposed-test pass rate [uses expected outputs]"
CRASH_NT = "Crash detector w/o timeouts [sensitivity]"; DIFF = "[diag] difficulty only (LCB metadata)"
CAUSE = f"{rq1.REPO}/checks/crash_cause.csv"
JKEYS, FWK, EVS = rq2.JKEYS, rq2.FWK, rq2.EVS
TIMING = f"{rq1.REPO}/results/timing"
NB = f"{rq1.REPO}/notebook/ICTEval_ICPC_v3fresh.ipynb"
HARNESS = f"{rq1.REPO}/timing/harness_nb.py"
INFO = {}


def jname(fw, j, ev): return rq2.jname(fw, j, ev)


def load_judge_all(rows, fw, j, cond):
    f = f"{rq1.JD}/{fw}_{j}_wo_ref{cond}_v3fresh.json"
    d = json.load(open(f)); sc = {}; ab = {}
    for b, v in d.items():
        for k, e in v.items():
            m, t, s = k.split("::")
            if fw == "icescore":
                x = e.get("score_norm"); x = None if (x is None or x < 0) else float(x)
            else:
                x = e.get("verdict"); x = None if x in (-1, None) else float(x)
            if x is None or (isinstance(x, float) and np.isnan(x)): x = 0.5; ab[b] = ab.get(b, 0) + 1
            sc[rq1.rid(b, m, t, s)] = float(x)
    s = pd.Series(sc); miss = rows.index.difference(s.index)
    assert len(miss) == 0, (f, len(miss))
    return s.reindex(rows.index), ab


def read_full(f, rows, log, name):
    p = pd.read_parquet(f)
    p.index = [rq1.rid(*x) for x in p[["benchmark", "model", "task_id", "sol_idx"]].values]
    assert p.index.is_unique
    q = p.reindex(rows.index)
    k = q.score.notna()
    assert (q.label_full[k].values == rows.label_full[k].values).all(), f"{f}: label mismatch"
    assert (q.crashed[k].values.astype(int) == rows.crashed[k].values.astype(int)).all(), f"{f}: crashed mismatch"
    return p, q


def load_all(rows, log):
    M = {}; cr = rows.crashed.astype(float)
    isl = rows.benchmark == LCB
    for name, v in VARS.items():
        d = {}
        for s in SEEDS:
            f = f"{TB}/{v}/preds_seed{s}.parquet"
            p, q = read_full(f, rows, log, name)
            assert q.score.notna().all(), f"{f}: missing rows"
            assert (p[p.benchmark == LCB].split == "heldout").all()
            mj = json.load(open(f"{TB}/{v}/metrics_seed{s}.json"))
            assert mj["n_train"] == 4005 and mj["n_val"] == 498, (f, mj["n_train"], mj["n_val"])
            d[s] = q.score.astype(float)
        M[name] = d
        log.append(f"[data] {name}: seed-split seeds {sorted(d)}; every metrics json n_train=4005 n_val=498 "
                   f"(= train/val split rows of HE+/MBPP+/BCB only; LCB rows are split 'heldout')")
        dk, do = {}, {}
        for s in SEEDS:
            f = f"{TB}/{v}/kfold5/lcb_seed{s}.parquet"; p = pd.read_parquet(f)
            fm = p[[f"score_fold{k}" for k in range(5)]].mean(1).values
            assert np.allclose(fm, p.score.values, atol=1e-6), f"{f}: score != mean of fold scores"
            p.index = [rq1.rid(*x) for x in p[["benchmark", "model", "task_id", "sol_idx"]].values]
            assert set(p.benchmark) == {LCB} and len(p) == 1833 and p.index.is_unique
            q = p.reindex(rows.index)
            assert (q.label_full[isl].values == rows.label_full[isl].values).all()
            assert (q.crashed[isl].values.astype(int) == rows.crashed[isl].values.astype(int)).all()
            dk[s] = q.score.astype(float)
            for k in range(5):
                fj = json.load(open(f"{TB}/{v}/kfold5/fold{k}_seed{s}.json"))
                assert fj["leak_assertions"] == "passed" and fj["n_train"] + fj["n_val"] + fj["n_scored"] == 5010, (f, k)
                assert fj["n_train_tasks"] + fj["n_val_tasks"] + fj["n_scored_tasks"] == 1670, (f, k)
            fo = f"{TB}/{v}/kfold5/oof_seed{s}.parquet"
            p, q = read_full(fo, rows, log, name)
            assert not (p.benchmark == LCB).any()
            do[s] = q.score.astype(float)
        M[f"{name} [k-fold mean]"] = dk; M[f"{name} [OOF]"] = do
        log.append(f"[data] {name}: k-fold seeds {sorted(dk)}; every fold json: leak_assertions=passed, train+val+scored "
                   f"tasks = 1,670 (= HE+/MBPP+/BCB tasks; no LCB task)")
    for f, name in [("lever", "LEVER"), ("rankef", "RankEF")]:
        d = pd.read_parquet(f"{R}/baselines/{f}.parquet").set_index("row_id").reindex(rows.index)
        assert (d.split[isl] == "heldout").all() and (d.split[~isl] == rows.split[~isl]).all(), f"{name} split mismatch"
        meta = json.load(open(f"{R}/baselines/{f}.parquet.meta.json"))
        tl = [l for l in meta["log"] if re.search(r"^\[seed \d+\] train (tasks=\d+ )?rows=\d+", l)]
        assert len(tl) == 3, (name, len(tl))
        for l in tl: assert "rows=4005" in l and "val rows=498" in l, l
        dl = [l for l in meta["log"] if l.startswith("[data]")]
        assert dl and "heldout=1833" in dl[0] and "train=4005" in dl[0], dl
        log.append(f"[data] {name}: 3 seed training lines all 'train rows=4005 ... val rows=498' and data line '{dl[0]}' "
                   f"(train = train split of HE+/MBPP+/BCB; the 1,833 LCB rows are 'heldout'); "
                   f"LCB score NaN: {int(d.loc[isl, [f'score_seed{s}' for s in SEEDS]].isna().sum().sum())}")
        M[name] = {s: d[f"score_seed{s}"].astype(float) for s in SEEDS}
        if "error" in d: log.append(f"[data] {name}: rows with error on LCB = {int(d.error[isl].notna().sum())}; "
                                    f"input_truncated on LCB = {float(d.input_truncated[isl].mean()):.3f} "
                                    f"(TEST {float(d.input_truncated[rows.split == 'test'].mean()):.3f})")
    d = pd.read_parquet(f"{R}/baselines/openia.parquet").set_index("row_id").reindex(rows.index)
    assert (d.split[isl] == "heldout").all() and (d.split[~isl] == rows.split[~isl]).all(), "OPENIA split mismatch"
    meta = json.load(open(f"{R}/baselines/openia.parquet.meta.json"))
    assert [int(x) for x in meta["config"]["seeds"]] == SEEDS, meta["config"]["seeds"]
    tl = [re.match(r"^\[seed (\d+)\] (\w+): train rows (\d+) \(pos \d+\), val rows (\d+)$", l) for l in meta["log"]]
    tl = [m.groups() for m in tl if m]
    assert len(tl) == 9, len(tl)
    for s in SEEDS:
        g = [x for x in tl if int(x[0]) == s]
        assert len(g) == 3 and sum(int(x[2]) for x in g) == 4005 and sum(int(x[3]) for x in g) == 498, (s, g)
    dl = [l for l in meta["log"] if l.startswith("[data]")]
    assert dl and "heldout=1833" in dl[0] and "train=4005" in dl[0], dl
    log.append(f"[data] OPENIA: per seed the 3 generator probes' train/val rows sum to 4005/498 "
               f"({'; '.join(f'seed {s} {g} train {a} val {v}' for s, g, a, v in tl)}); data line '{dl[0]}'; "
               f"LCB score NaN: {int(d.loc[isl, [f'score_seed{s}' for s in SEEDS]].isna().sum().sum())}; "
               f"rows with error on LCB = {int(d.error[isl].notna().sum())}; input_truncated on LCB = "
               f"{float(d.input_truncated[isl].mean()):.3f} (TEST {float(d.input_truncated[rows.split == 'test'].mean()):.3f})")
    M["OPENIA"] = {s: d[f"score_seed{s}"].astype(float) for s in SEEDS}
    for f, name in [("code_diting_7b", "CODE-DiTing-7B"), ("code_diting_1p5b", "CODE-DiTing-1.5B")]:
        d = pd.read_parquet(f"{R}/baselines/{f}.parquet").set_index("row_id")
        s = d.score.reindex(rows.index)
        log.append(f"[data] {name}: abstentions (NaN -> 0.5): LCB {int(s[isl].isna().sum())}, HE+/MBPP+/BCB "
                   f"{int(s[~isl].isna().sum())}")
        M[name] = {None: s.fillna(0.5)}
    for j in JKEYS:
        for fw in FWK:
            for ev, cond in EVS.items():
                s, ab = load_judge_all(rows, fw, j, cond)
                M[jname(fw, j, ev)] = {None: s}
                log.append(f"[data] {jname(fw, j, ev)}: abstentions (-> 0.5) LCB {ab.get(LCB, 0)} / 1833; "
                           f"HE+/MBPP+/BCB {sum(v for b, v in ab.items() if b != LCB)}")
    M[CRASH] = {None: 1.0 - cr}
    cc = pd.read_csv(CAUSE); cc.index = [rq1.rid(LCB, g, t, 0) for g, t in cc[["g", "task_id"]].values]
    assert cc.index.is_unique and set(cc.index) <= set(rows.index[isl & (rows.crashed == 1)])
    to = pd.Series(0.0, index=rows.index); to[cc.index[cc.cause == "timeout"]] = 1.0
    crnt = rows.crashed.astype(float) * (1 - to)
    M[CRASH_NT] = {None: (1.0 - crnt).where(isl)}
    dmap = {"easy": 1.0, "medium": 0.5, "hard": 0.0}
    dif = pd.concat([rq1.rich(LCB, m, ["model", "task_id", "sol_idx", "coverage_r", "difficulty"])
                     .query("coverage_r == 0.5") for m in rq1.JUDGES])
    dif.index = [rq1.rid(LCB, m, t, s) for m, t, s in dif[["model", "task_id", "sol_idx"]].values]
    M[DIFF] = {None: dif.difficulty.map(dmap).reindex(rows.index)}
    M[EXPOSED] = {None: rows.exposed_pass_frac.astype(float)}
    assert not M[EXPOSED][None].isna().any()
    return M


def add_gated(M, rows):
    cr = rows.crashed.values.astype(float); G = {}
    for n in ["ICT-Eval", "No-trace", "ICT-Eval [k-fold mean]", "No-trace [k-fold mean]", "ICT-Eval [OOF]", "No-trace [OOF]"]:
        G["gated " + n] = {s: x for s, x in M[n].items()}
    for j in JKEYS:
        for fw in FWK:
            G["gated " + jname(fw, j, "base")] = M[jname(fw, j, "base")]
    out = {}
    for n, d in G.items():
        out[n] = {}
        for s, x in d.items():
            k = x.notna().values; g = np.full(len(x), np.nan)
            g[k] = rq2.gate(x.values[k], cr[k])
            out[n][s] = pd.Series(g, index=x.index)
    M.update(out)


def _tied(v):
    _, c = np.unique(v, return_counts=True); return float(np.sum(c * (c - 1) / 2.0))


def prob_parts(s, y, pid):
    c = np.bincount(pid); k = c > 0
    ms = np.round((np.bincount(pid, s) / np.maximum(c, 1))[k], 9); my = np.round((np.bincount(pid, y) / np.maximum(c, 1))[k], 9)
    n = len(ms); N = n * (n - 1) / 2.0
    if np.unique(my).size < 2: return 0.0, 0.0, np.nan
    ty = _tied(my)
    if np.unique(ms).size < 2: return 0.0, N - ty, np.nan
    tx = _tied(ms); t = kendalltau(ms, my).correlation
    return float(t * np.sqrt((N - tx) * (N - ty))), N - ty, float(t)


def auc_cells(S, y, cellidx):
    num = np.zeros(S.shape[0]); den = 0.0
    for ix in cellidx:
        yy = y[ix]; n1 = yy.sum(); n0 = len(yy) - n1
        if n1 == 0 or n0 == 0: continue
        rk = rankdata(S[:, ix], axis=1)
        num += (rk[:, yy == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0) * len(ix); den += len(ix)
    return num / den if den else np.full(S.shape[0], np.nan)


def mcols(benches):
    c = []
    for met in ["somers", "tau", "somers_sil", "tau_sil"]:
        c += [(met, b) for b in benches]
        if len(benches) > 1 and met in ("somers", "somers_sil"): c.append((met, "pooled_within"))
    c += [("auc", "pooled"), ("auc_w", "pooled"), ("auc_sil_w", "pooled")]
    c += [("somers_wp", b) for b in benches] + ([("somers_wp", "pooled_within")] if len(benches) > 1 else [])
    return c


def within_pairs(pid):
    order = np.argsort(pid, kind="stable"); p = pid[order]
    starts = np.flatnonzero(np.r_[True, p[1:] != p[:-1]]); sizes = np.diff(np.r_[starts, len(p)])
    I, J = [], []
    for a in range(sizes.max()):
        for b in range(a + 1, sizes.max()):
            k = sizes > b; I.append(order[starts[k] + a]); J.append(order[starts[k] + b])
    return (np.concatenate(I), np.concatenate(J)) if I else (np.zeros(0, int), np.zeros(0, int))


def within_D(S, y, pid):
    i, j = within_pairs(pid); k = y[i] != y[j]; i, j = i[k], j[k]
    sg = np.sign(S[:, i] - S[:, j]) * np.sign(y[i] - y[j])[None, :]
    return sg.sum(1), float(len(i))


def all_metrics(S, y, cr, cell, bench, pid, benches, crash_row):
    C = mcols(benches); MI = {m: i for i, m in enumerate(C)}; V = S.shape[0]
    out = np.full((V, len(C)), np.nan); sil = cr == 0
    for suf, mask in (("", np.ones(len(y), bool)), ("_sil", sil)):
        num = np.zeros(V); den = np.zeros(V)
        for b in benches:
            kb = (bench == b) & mask; _, pb = np.unique(pid[kb], return_inverse=True)
            for v in range(V):
                cd, nt, t = prob_parts(S[v, kb], y[kb], pb)
                out[v, MI[("somers" + suf, b)]] = cd / nt if nt > 0 else np.nan
                out[v, MI[("tau" + suf, b)]] = t
                num[v] += cd; den[v] += nt
            if suf == "_sil" and crash_row is not None: out[crash_row, MI[("tau_sil", b)]] = 0.0
        if ("somers" + suf, "pooled_within") in MI:
            out[:, MI[("somers" + suf, "pooled_within")]] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    allix = np.arange(len(y))
    out[:, MI[("auc", "pooled")]] = auc_cells(S, y, [allix])
    out[:, MI[("auc_w", "pooled")]] = auc_cells(S, y, [allix[cell == c] for c in np.unique(cell)])
    si = allix[sil]
    out[:, MI[("auc_sil_w", "pooled")]] = auc_cells(S, y, [si[cell[si] == c] for c in np.unique(cell[si])])
    num = np.zeros(V); den = 0.0
    for b in benches:
        kb = bench == b; cd, nt = within_D(S[:, kb], y[kb], pid[kb])
        out[:, MI[("somers_wp", b)]] = cd / nt if nt > 0 else np.nan; num += cd; den += nt
    if ("somers_wp", "pooled_within") in MI: out[:, MI[("somers_wp", "pooled_within")]] = num / den if den > 0 else np.nan
    return out


_G = {}


def _rep(ss):
    g = _G; rng = np.random.default_rng(ss)
    pick = np.concatenate([rng.choice(u, len(u), replace=True) for u in g["groups"]])
    ix = np.concatenate([g["rows_of"][p] for p in pick])
    npid = np.repeat(np.arange(len(pick)), g["nrow"][pick])
    return all_metrics(g["S"][:, ix], g["y"][ix], g["cr"][ix], g["cell"][ix], g["bench"][ix], npid, g["benches"],
                       g["crash_row"]).astype(np.float32)


def run_pop(tag, pi, R0, methods, B, workers, log):
    benches = [b for b in B3 + [LCB] if (R0.benchmark == b).any()]
    y = R0.label_full.values.astype(int); cr = R0.crashed.values.astype(int); bench = R0.benchmark.values
    ulab, pid = np.unique((R0.benchmark + "|" + R0.task_id).values, return_inverse=True)
    _, cell = np.unique((R0.benchmark + "|" + R0.model).values, return_inverse=True)
    keys = [(n, s) for n, d in methods.items() for s in d]
    S = np.vstack([methods[n][s].reindex(R0.index).values.astype(float) for n, s in keys])
    bad = [keys[i] for i in np.flatnonzero(np.isnan(S).any(1))]
    assert not bad, f"{tag}: NaN scores for {bad[:5]}"
    crash_row = keys.index((CRASH, None))
    point = all_metrics(S, y, cr, cell, bench, pid, benches, crash_row)
    cols = mcols(benches); MI = {m: i for i, m in enumerate(cols)}
    worst = 0.0
    for v in range(len(keys)):
        for b in benches:
            kb = bench == b; _, pb = np.unique(pid[kb], return_inverse=True)
            worst = max(worst, abs(rq1.somers_prob(S[v, kb], y[kb], pb) - point[v, MI[("somers", b)]]))
            t = rq1.tau_prob(S[v, kb], y[kb], pb); x = point[v, MI[("tau", b)]]
            if t == t or x == x: worst = max(worst, abs(t - x))
        m = rq1.metrics(S[v], y, pid, cr, cell)
        worst = max(worst, abs(m["auc_w"] - point[v, MI[("auc_w", "pooled")]]), abs(m["auc"] - point[v, MI[("auc", "pooled")]]),
                    abs(m["auc_sil_w"] - point[v, MI[("auc_sil_w", "pooled")]]))
    log.append(f"[{tag}] CHECK somers/tau per benchmark vs rq1.somers_prob/tau_prob and auc/auc_w/auc_sil_w vs rq1.metrics, "
               f"{len(keys)} vectors: max |diff| = {worst:.2e}"); assert worst < 1e-9
    rows_of = [np.flatnonzero(pid == i) for i in range(len(ulab))]
    pb = np.array([l.split("|")[0] for l in ulab])
    groups = [np.flatnonzero(pb == b) for b in benches]
    _G.clear(); _G.update(S=S, y=y, cr=cr, cell=cell, bench=bench, groups=groups, rows_of=rows_of,
                          nrow=np.array([len(r) for r in rows_of]), benches=benches, crash_row=crash_row)
    t0 = time.time()
    kids = np.random.SeedSequence([SEED, 3, pi]).spawn(B)
    with mp.get_context("fork").Pool(workers) as pool:
        reps = np.stack(pool.map(_rep, kids, chunksize=max(1, B // (workers * 8))))
    log.append(f"[{tag}] rows={len(R0)} problems={len(ulab)} non-crashing={int((cr == 0).sum())} cells={cell.max() + 1}; "
               f"bootstrap B={B}, {len(keys)} score vectors: {time.time() - t0:.0f}s")
    return dict(tag=tag, keys=keys, point=point, reps=reps, cols=cols, n_rows=len(R0), n_prob=len(ulab),
                n_sil=int((cr == 0).sum()), B=B)


def seed_ix(P, n):
    return [i for i, (m, s) in enumerate(P["keys"]) if m == n]


def value_rows(P):
    out = []
    for n in dict.fromkeys(m for m, _ in P["keys"]):
        ii = seed_ix(P, n)
        for mi, (met, b) in enumerate(P["cols"]):
            pv = P["point"][ii, mi]; d = P["reps"][:, ii, mi].astype(float).mean(1); d = d[~np.isnan(d)]
            out.append(dict(analysis="value", pop=P["tag"], family="", comparison=n, a=n, b="", metric=met, bench=b,
                            a_value=float(np.mean(pv)), b_value=np.nan, diff=float(np.mean(pv)),
                            sd_seeds=float(np.std(pv, ddof=1)) if len(pv) > 1 else np.nan, n_seeds=len(pv),
                            lo=float(np.percentile(d, 2.5)) if len(d) else np.nan, hi=float(np.percentile(d, 97.5)) if len(d) else np.nan,
                            B=P["B"], B_valid=len(d), n_rows=P["n_rows"], n_prob=P["n_prob"], n_sil=P["n_sil"]))
    return out


def contrast(P, fam, a, b, mets, analysis):
    out = []
    ia, ib = seed_ix(P, a), seed_ix(P, b)
    if not ia or not ib: return out
    sa = [P["keys"][i][1] for i in ia]; sb = [P["keys"][i][1] for i in ib]
    if None not in sa and None not in sb: assert sa == sb, (a, b, sa, sb)
    for mi, (met, bn) in enumerate(P["cols"]):
        if mets is not None and met not in mets: continue
        av, bv = P["point"][ia, mi], P["point"][ib, mi]
        per_seed = av - bv if len(av) == len(bv) else (av - bv.mean() if len(av) > 1 else av.mean() - bv)
        d = P["reps"][:, ia, mi].astype(float).mean(1) - P["reps"][:, ib, mi].astype(float).mean(1); d = d[~np.isnan(d)]
        ok = len(d) > 0; se = float(np.std(d, ddof=1)) if len(d) > 1 else np.nan
        sesoi = SESOI.get(met, np.nan); ub = float(np.percentile(d, 95)) if ok else np.nan; l5 = float(np.percentile(d, 5)) if ok else np.nan
        out.append(dict(analysis=analysis, pop=P["tag"], family=fam, comparison=f"{a} - {b}", a=a, b=b, metric=met, bench=bn,
                        a_value=float(av.mean()), b_value=float(bv.mean()), diff=float(av.mean() - bv.mean()),
                        sd_seeds=float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else np.nan, n_seeds=len(per_seed),
                        lo=float(np.percentile(d, 2.5)) if ok else np.nan, hi=float(np.percentile(d, 97.5)) if ok else np.nan,
                        lo5=l5, ub95=ub, se=se, mde=Z * se if se == se else np.nan,
                        p=float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))) if ok else np.nan,
                        sesoi_conv=sesoi, ns_conv=bool(ub < sesoi) if sesoi == sesoi and ok else None,
                        eq_conv=bool(ub < sesoi and l5 > -sesoi) if sesoi == sesoi and ok else None,
                        B=P["B"], B_valid=len(d), ci_estimable=bool(len(d) >= 0.95 * P["B"]),
                        n_rows=P["n_rows"], n_prob=P["n_prob"], n_sil=P["n_sil"]))
    return out


def gap_rows(L, I, pairs, id_label):
    out = []
    MAPM = [("somers", LCB, "somers", "pooled_within"), ("somers_sil", LCB, "somers_sil", "pooled_within"),
            ("tau", LCB, None, None), ("auc_w", "pooled", "auc_w", "pooled"), ("auc_sil_w", "pooled", "auc_sil_w", "pooled"),
            ("auc", "pooled", None, None)]
    for ln, iname, label in pairs:
        il, ii = seed_ix(L, ln), seed_ix(I, iname)
        cl, ci = seed_ix(L, CRASH), seed_ix(I, CRASH)
        if not il or not ii: continue
        for lm, lb, im, ib in MAPM:
            if im is None: continue
            ml, mi_ = L["cols"].index((lm, lb)), I["cols"].index((im, ib))
            rl = L["reps"][:, il, ml].astype(float).mean(1); ri = I["reps"][:, ii, mi_].astype(float).mean(1)
            rcl = L["reps"][:, cl, ml].astype(float).mean(1); rci = I["reps"][:, ci, mi_].astype(float).mean(1)
            vl, vi = L["point"][il, ml].mean(), I["point"][ii, mi_].mean()
            vcl, vci = L["point"][cl, ml].mean(), I["point"][ci, mi_].mean()
            for kind, d, pv, a_v, b_v in [("gap", rl - ri, vl - vi, vl, vi),
                                          ("gap_vs_crash", (rl - rcl) - (ri - rci), (vl - vcl) - (vi - vci), vl - vcl, vi - vci)]:
                d = d[~np.isnan(d)]
                out.append(dict(analysis=kind, pop=f"LCB-vs-{id_label}", family="transfer", comparison=label,
                                a=ln, b=iname, metric=lm, bench=f"LCB vs {id_label} {ib}", a_value=float(a_v), b_value=float(b_v),
                                diff=float(pv), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)),
                                p=float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))), B=L["B"], B_valid=len(d),
                                n_seeds=len(il), n_rows=L["n_rows"], n_prob=L["n_prob"], n_sil=L["n_sil"]))
    return out


def pstr(p, B):
    if p != p: return ""
    return f"< 1e-{int(round(np.log10(B)))}" if p == 0 else f"{p:.3g}"


def holm(df):
    df["p_holm"] = np.nan; df["family_size"] = np.nan
    k = df.analysis.isin(["H0-3", "RQ2-LCB"]) & df.p.notna()
    for _, g in df[k].groupby(["pop", "family", "metric", "bench"]):
        df.loc[g.index, "p_holm"] = rq2.holm(g.p.values); df.loc[g.index, "family_size"] = len(g)
    return df


def regimes(rows, lcb, M, log):
    y = lcb.label_full.values.astype(int); cr = lcb.crashed.values.astype(int)
    _, pid = np.unique(lcb.task_id.values, return_inverse=True); _, cell = np.unique(lcb.model.values, return_inverse=True)
    bench = lcb.benchmark.values; cols = mcols([LCB])
    def met(a, b):
        S = np.vstack([a, b, rq2.gate(a, cr), rq2.gate(b, cr)])
        P = all_metrics(S, y, cr, cell, bench, pid, [LCB], None); return P
    fold = {}
    for name, v in [("ICT-Eval", "orig"), ("No-trace", "notrace")]:
        for s_ in SEEDS:
            p = pd.read_parquet(f"{TB}/{v}/kfold5/lcb_seed{s_}.parquet")
            p.index = [rq1.rid(*x) for x in p[["benchmark", "model", "task_id", "sol_idx"]].values]; p = p.reindex(lcb.index)
            for k in range(5): fold[(name, s_, k)] = p[f"score_fold{k}"].values.astype(float)
    out = []
    def emit(regime, seed, fold_, a, b):
        P = met(a, b)
        for m in ["somers", "tau", "auc_w", "somers_sil", "auc_sil_w", "somers_wp"]:
            mi = cols.index((m, LCB if m in ("somers", "tau", "somers_sil", "somers_wp") else "pooled"))
            for comp, ia, ib in [("ICT-Eval - No-trace", 0, 1), ("gated ICT-Eval - gated No-trace", 2, 3)]:
                if m.endswith("_sil") or m == "auc_sil_w":
                    if comp.startswith("gated"): continue
                out.append(dict(regime=regime, seed=seed, fold=fold_, comparison=comp, metric=m, a_value=P[ia, mi],
                                b_value=P[ib, mi], diff=P[ia, mi] - P[ib, mi]))
    for s_ in SEEDS:
        emit("seed-split (1 model per seed)", s_, "-", M["ICT-Eval"][s_].reindex(lcb.index).values, M["No-trace"][s_].reindex(lcb.index).values)
        emit("k-fold mean (mean of 5 fold models)", s_, "mean", M["ICT-Eval [k-fold mean]"][s_].reindex(lcb.index).values,
             M["No-trace [k-fold mean]"][s_].reindex(lcb.index).values)
        for k in range(5):
            emit("single fold model", s_, k, fold[("ICT-Eval", s_, k)], fold[("No-trace", s_, k)])
    d = pd.DataFrame(out)
    t = d[(d.metric == "somers")].groupby(["regime", "comparison"])["diff"].agg(["mean", "min", "max", "count", lambda x: (x > 0).sum()])
    log.append("[regimes] LCB Somers diff per trained model (mean/min/max/n/n>0):\n" + t.round(3).to_string())
    return d


def crash_causes(rows):
    cc = pd.read_csv(CAUSE); L0 = rows[(rows.benchmark == LCB)]; out = []
    for g in ["ALL"] + sorted(L0.model.unique()):
        X = L0 if g == "ALL" else L0[L0.model == g]; C = cc if g == "ALL" else cc[cc.g == g]
        ncr = int(X.crashed.sum()); nnc = int(X.no_code.astype(int).sum()); nto = int((C.cause == "timeout").sum())
        out.append(dict(generator=g, n_crashed=ncr, n_no_code=nnc, n_rerun=len(C), n_timeout=nto,
                        n_exit_nonzero=int((C.cause == "exit").sum()), n_no_crash_on_rerun=int((C.cause == "none").sum()),
                        timeout_share_of_crashes=nto / ncr, timeout_share_excl_no_code=nto / (ncr - nnc)))
    return pd.DataFrame(out)


def describe(rows):
    out = []
    for b in B3 + [LCB]:
        for pop, R0 in [("all", rows[rows.benchmark == b]), ("test", rows[(rows.benchmark == b) & (rows.split == "test")])]:
            if b == LCB and pop == "test": continue
            for g in ["ALL"] + sorted(R0.model.unique()):
                X = R0 if g == "ALL" else R0[R0.model == g]
                y, c = X.label_full.astype(int), X.crashed.astype(int)
                pm = X.groupby("task_id").label_full.mean()
                out.append(dict(benchmark=b, population="all rows (heldout)" if b == LCB else ("all rows (OOF)" if pop == "all" else "TEST split"),
                                generator=g, n_rows=len(X), n_problems=X.task_id.nunique(), pass_rate=y.mean(),
                                crash_rate=c.mean(), fail_rate=1 - y.mean(),
                                share_of_failures_that_crash=float((c[y == 0]).mean()) if (y == 0).any() else np.nan,
                                n_crashed_but_pass=int(((c == 1) & (y == 1)).sum()), n_no_code=int(X.no_code.astype(int).sum()),
                                silent_failures=int(((c == 0) & (y == 0)).sum()),
                                problems_constant_label=int(((pm == 0) | (pm == 1)).sum()) if g == "ALL" else np.nan,
                                problems_all_fail=int((pm == 0).sum()) if g == "ALL" else np.nan,
                                problems_all_pass=int((pm == 1).sum()) if g == "ALL" else np.nan))
    d = pd.DataFrame(out)
    dif = []
    for b in [LCB]:
        X0 = rows[rows.benchmark == b]
        rich = pd.concat([rq1.rich(b, m, ["benchmark", "model", "task_id", "sol_idx", "coverage_r", "difficulty"])
                          for m in rq1.JUDGES])
        rich = rich[rich.coverage_r == 0.5]
        rich.index = [rq1.rid(*x) for x in rich[["benchmark", "model", "task_id", "sol_idx"]].values]
        X0 = X0.join(rich[["difficulty"]])
        for dv, X in X0.groupby("difficulty"):
            y, c = X.label_full.astype(int), X.crashed.astype(int)
            dif.append(dict(benchmark=b, population="all rows (heldout)", generator=f"difficulty={dv}", n_rows=len(X),
                            n_problems=X.task_id.nunique(), pass_rate=y.mean(), crash_rate=c.mean(), fail_rate=1 - y.mean(),
                            share_of_failures_that_crash=float(c[y == 0].mean()) if (y == 0).any() else np.nan,
                            n_crashed_but_pass=int(((c == 1) & (y == 1)).sum()), n_no_code=int(X.no_code.astype(int).sum()),
                            silent_failures=int(((c == 0) & (y == 0)).sum()), problems_constant_label=np.nan))
    return pd.concat([d, pd.DataFrame(dif)], ignore_index=True)


def cost_table(rows, log):
    C = []
    def add(method, component, benchmark, quantity, value, unit, status, measures, source):
        C.append(dict(method=method, component=component, benchmark=benchmark, quantity=quantity, value=value, unit=unit,
                      status=status, measures=measures, source=source))
    benches = B3 + [LCB]
    calls = {"vanilla": 1, "codejudge": 2, "icescore": 1}
    caps = {"vanilla": [8], "codejudge": [1024, 64], "icescore": [8]}
    RB = 8192
    hw = {"DeepSeek": "vLLM, FP8 weights (dynamic W8A8, ICPC-Q), H100 PCIe 80 GB", "Qwen": "vLLM bf16, H100 PCIe 80 GB",
          "Llama": "vLLM bf16, H100 PCIe 80 GB"}
    for j in JKEYS:
        for fw in FWK:
            for ev, cond in EVS.items():
                n = jname(fw, j, ev); d = json.load(open(f"{rq1.JD}/{fw}_{j}_wo_ref{cond}_v3fresh.json"))
                for b in benches:
                    v = d[b]; ti = [e.get("tok_in") for e in v.values()]
                    if ev != "base":
                        ti = np.array([x for x in ti if x is not None], float)
                        assert len(ti) == len(v), (n, b)
                        add(n, "inference", b, "input tokens per solution (mean)" + (" [CodeJudge: step 1 only]" if fw == "codejudge" else ""),
                            float(ti.mean()), "tokens", "measured",
                            "prompt length after the chat template, judge tokenizer, as returned by the notebook's open-judge ask(); "
                            "CodeJudge's step-2 prompt (analysis text, <= 6,000 chars) is NOT included", f"{fw}_{j}_wo_ref{cond}_v3fresh.json: tok_in")
                        add(n, "inference", b, "input tokens per solution (median)" + (" [CodeJudge: step 1 only]" if fw == "codejudge" else ""),
                            float(np.median(ti)), "tokens", "measured", "as above", f"{fw}_{j}_wo_ref{cond}_v3fresh.json: tok_in")
                    else:
                        add(n, "inference", b, "input tokens per solution", np.nan, "tokens", "not recorded",
                            "base-judge JSONs store no token counts; see the notebook chars/4 estimate row", "-")
                cap = sum(max(c, RB) if j == "DeepSeek" else c for c in caps[fw])
                add(n, "inference", "all", "LLM calls per solution", calls[fw], "calls", "design", "requests issued per solution", "notebook cell 42/44 source")
                add(n, "inference", "all", "output tokens per solution (UPPER BOUND)", cap, "tokens", "upper bound (cap, not measured)",
                    "sum of max_new_tokens over the calls" + (f"; R1 is a reasoning judge: max_new = max(cap, JUDGE_REASONING_BUDGET={RB})" if j == "DeepSeek" else "")
                    + "; generated tokens were not stored per row", "notebook cell 42/44 source")
                add(n, "inference", "all", "latency per solution", np.nan, "s", "not separable",
                    "judges ran as concurrent vLLM prefetch over all benchmarks x frameworks (ICPC-PF), so per-framework wall time is "
                    "not separable (run-notes 20 Nov 13:12)", "run-notes-icpc.md")
                add(n, "inference", "all", "hardware / precision", np.nan, "-", "descriptive", hw[j], "run-notes-icpc.md; launch_run.sh")
                add(n, "inference", "all", "API cost", 0.0, "USD", "design", "open-weight model served locally: zero API cost (GPU time not priced)", "-")
    try:
        nb = json.load(open(NB)); txt = ""
        for c in nb["cells"]:
            for o in c.get("outputs", []):
                txt += "".join(o.get("text", "")) if "text" in o else ""
        if not txt and os.path.exists(f"{rq1.REPO}/notebook/efficiency_output.txt"):
            txt = open(f"{rq1.REPO}/notebook/efficiency_output.txt").read()
        jn = {"Llama": "Llama", "Qwen": "Qwen", "DeepSeek": "DeepSeek"}; fwn = {"Vanilla": "vanilla", "CodeJudge": "codejudge", "ICE-Score": "icescore"}
        pat = re.compile(r"^(Vanilla|CodeJudge|ICE-Score)·(Llama|Qwen|DeepSeek)\s+(\w+)\s+(\d+)\s+([\d.]+)\s+(\d+)\s+(\d+)\s", re.M)
        seen = set()
        for m in pat.finditer(txt):
            fw, j, b, nsol, cpp, tin, tout = m.groups()
            if (fw, j, b) in seen or b not in benches: continue
            seen.add((fw, j, b))
            add(jname(fwn[fw], j, "base"), "inference", b, "input tokens per solution (notebook ESTIMATE, chars/4)", float(tin) / 3.0,
                "tokens", "estimate (heuristic)", "notebook 'EFFICIENCY (reconstructed)': rebuilt base prompts, len(chars)/4 "
                "(model-agnostic: identical for all three judges), per problem / 3 solutions", "run/run_icpc.ipynb cell 50 output")
        log.append(f"[cost] notebook chars/4 base-judge estimates parsed: {len(seen)} (judge x framework x benchmark)")
    except Exception as e:
        log.append(f"[cost] notebook estimate not parsed: {e}")
    for f, name in [("cd7b_raw.jsonl", "CODE-DiTing-7B"), ("cd1p5b_raw.jsonl", "CODE-DiTing-1.5B")]:
        recs = [json.loads(l) for l in open(f"{R}/baselines/{f}")]
        df = pd.DataFrame([dict(b=r["row_id"].split("|")[0], pt=r.get("prompt_tokens"), k=len(r.get("samples") or []),
                                ot=sum((s.get("n_tokens") or 0) for s in (r.get("samples") or [])), kk=r.get("k"),
                                mx=r.get("max_tokens")) for r in recs])
        for b in benches:
            x = df[df.b == b]
            add(name, "inference", b, "input tokens per solution (mean, one prompt)", float(x.pt.mean()), "tokens", "measured", "vLLM prompt tokens", f"baselines/{f}")
            add(name, "inference", b, "generated tokens per solution (mean, sum over k samples)", float(x.ot.mean()), "tokens", "measured",
                f"sum of n_tokens over the k={int(x.kk.mode()[0])} sampled judgements (max_tokens={int(x.mx.mode()[0])})", f"baselines/{f}")
            add(name, "inference", b, "generated tokens per solution (median)", float(x.ot.median()), "tokens", "measured", "as above", f"baselines/{f}")
        er = df.assign(err=[r.get("error") for r in recs], mml=[r.get("max_model_len") for r in recs], rid=[r["row_id"] for r in recs])
        er = er[er.err.astype(str).str.startswith("prompt_too_long")]
        for b in benches:
            x = er[er.b == b]
            add(name, "inference", b, "rows refused: prompt too long (count)", float(len(x)), "rows", "measured",
                "vLLM refused the prompt (prompt_tokens >= max_model_len" + (f" = {int(x.mml.iloc[0])}" if len(x) else "")
                + "): no sample generated, counted as 0 generated tokens in the token means and scored 0.5 (abstention)"
                + (f"; prompt tokens of these rows: {', '.join(str(int(v)) for v in x.pt)}" if len(x) else ""), f"baselines/{f}: error")
        INFO.setdefault("ptl", {})[name] = er
        add(name, "inference", "all", "API cost", 0.0, "USD", "design", "open-weight model served locally: zero API cost", "-")
        add(name, "inference", "all", "latency per solution", np.nan, "s", "not measured", "ran on a shared GPU; wall time not a valid latency", "run-notes-icpc.md")
    for f, name in [("lever", "LEVER"), ("rankef", "RankEF")]:
        d = pd.read_parquet(f"{R}/baselines/{f}.parquet"); meta = json.load(open(f"{R}/baselines/{f}.parquet.meta.json"))
        for b in benches:
            add(name, "inference", b, "encoder input tokens per solution (mean)", float(d[d.benchmark == b].input_tokens.mean()), "tokens",
                "measured", f"{meta['config']['backbone']} input (max_len {meta['config']['max_len']}, truncation '{meta['config']['truncation']}')", f"baselines/{f}.parquet")
        add(name, "training+scoring", "all", "wall-clock, 3 seeds, train + score 6,843 rows", meta["runtime_s"] / 3600, "GPU-h (H100, wall)",
            "measured (shared GPU)", "runtime_s in the meta json; the GPU was shared with other jobs (run-notes), so this is wall time, not exclusive GPU time",
            f"baselines/{f}.parquet.meta.json")
        pk = [v.get("peak_gpu_gib") for v in meta["seeds"].values() if v.get("peak_gpu_gib")]
        if pk: add(name, "training", "all", "peak GPU memory", max(pk), "GiB", "measured", "torch peak allocated", f"baselines/{f}.parquet.meta.json")
        add(name, "inference", "all", "needs execution of exposed tests", np.nan, "-", "descriptive",
            "inputs include observed execution results of the exposed tests (same execution the crash detector needs)", "baselines/README")
        add(name, "inference", "all", "API cost", 0.0, "USD", "design", "local model: zero API cost", "-")
    d = pd.read_parquet(f"{R}/baselines/openia.parquet"); meta = json.load(open(f"{R}/baselines/openia.parquet.meta.json"))
    fm = {g: json.load(open(f"{R}/baselines/openia_feats/{g}.meta.json")) for g in meta["features"]}
    for b in benches:
        add("OPENIA", "inference", b, "generator input tokens per solution (mean)", float(d[d.benchmark == b].input_tokens.mean()), "tokens",
            "measured", "prompt + code tokens fed to the generator for the hidden-state read-out (input_tokens in the parquet; "
            f"prompt_max_tokens {sorted({v['config']['prompt_max_tokens'] for v in fm.values()})})", "baselines/openia.parquet")
    for g, v in fm.items():
        add("OPENIA", "feature extraction", "all", f"generator forward pass for hidden states ({g}: {v['config']['model_id']}, "
            f"{v['config']['dtype']})", np.nan, "s", "not recorded",
            f"one forward pass of the generator per solution ({v['config']['n_rows']} rows); no wall time stored in "
            f"openia_feats/{g}.meta.json; rows over context: {v.get('n_over_context')}", f"baselines/openia_feats/{g}.meta.json")
    add("OPENIA", "probe training+scoring", "all", "wall-clock, 3 seeds, train probes + score 6,843 rows", meta["runtime_s"] / 3600,
        "h (wall)", "measured (device not recorded)",
        f"runtime_s in the meta json (probe MLP {meta['probe'].get('hidden')}, {meta['config']['epochs']} epochs, threads "
        f"{meta['config']['threads']}); excludes the feature extraction above", "baselines/openia.parquet.meta.json")
    add("OPENIA", "inference", "all", "needs execution of exposed tests", np.nan, "-", "descriptive",
        "no: input is the generator's own hidden state on prompt + code (needs white-box access to the generator)", "baselines/openia.parquet.meta.json")
    add("OPENIA", "inference", "all", "API cost", 0.0, "USD", "design", "open-weight generators served locally: zero API cost", "-")
    for name, v in VARS.items():
        ws, tot, pk, ep = [], [], [], []
        for s in SEEDS:
            m = json.load(open(f"{TB}/{v}/metrics_seed{s}.json")); ws.append(m["train_wall_s"]); tot.append(m.get("wall_s_total", np.nan))
            pk.append(m.get("peak_gpu_gb", np.nan)); ep.append(m["epochs_run"])
        add(name, "training (seed-split)", "all", "training wall-clock per seed (mean of 3)", np.mean(ws) / 3600, "GPU-h (H100, wall)",
            "measured (GPU possibly shared)", f"train_wall_s; epochs_run {ep} (early stopping patience 5)", f"trace_budget/results/{v}/metrics_seed*.json")
        add(name, "training (seed-split)", "all", "training wall-clock, 3 seeds total", np.sum(ws) / 3600, "GPU-h (H100, wall)",
            "measured (GPU possibly shared)", "sum of train_wall_s", f"trace_budget/results/{v}/metrics_seed*.json")
        add(name, "training (seed-split)", "all", "peak GPU memory", float(np.nanmax(pk)), "GB", "measured", "torch peak", f"trace_budget/results/{v}/metrics_seed*.json")
        fw_ = []
        for s in SEEDS:
            for k in range(5): fw_.append(json.load(open(f"{TB}/{v}/kfold5/fold{k}_seed{s}.json"))["wall_s"])
        add(name, "training (5-fold x 3 seeds)", "all", "wall-clock total (15 fold models)", np.sum(fw_) / 3600, "GPU-h (H100, wall)",
            "measured (GPU possibly shared)", "sum of fold wall_s", f"trace_budget/results/{v}/kfold5/fold*_seed*.json")
    full = sorted(glob.glob(f"{TIMING}/full_*/"))
    used = None
    for fdir in full[::-1]:
        try:
            env = json.load(open(f"{fdir}/env.json"))
            if env.get("valid") is True and os.path.exists(f"{fdir}/summary.csv"): used = fdir; break
            log.append(f"[cost] {fdir}: env.json valid={env.get('valid')} -> not used")
        except Exception as e:
            log.append(f"[cost] {fdir}: unreadable ({e}) -> not used")
    if used:
        sm = pd.read_csv(f"{used}/summary.csv"); rw = pd.read_parquet(f"{used}/rows.parquet")
        env = json.load(open(f"{used}/env.json")); tm = pd.read_csv(f"{used}/time_match.csv")
        nper = rw.groupby("benchmark").size().to_dict()
        npool = ", ".join(f"{b} {nper[b]}" for b in benches if b in nper)
        LV = {"solution": "s per solution", "problem_x3": "s per problem (3 solutions)"}
        src = used + "summary.csv"
        for _, r in sm.iterrows():
            b = str(r.benchmark); lv = LV[r.level]
            if b == "ALL":
                b = "ALL (unweighted pooled sample)"
                note = (f"unweighted pooled sample of the timing rows (n rows per benchmark: {npool}); NOT a population-weighted "
                        "average over benchmarks; see rq3_timing/README.md")
            else:
                note = "see rq3_timing/README.md; CI = percentile bootstrap 95% CI of the mean (B = 2,000)"
            for stat, col in [("mean", "mean"), ("median", "median"), ("p90", "p90"), ("95% CI of the mean, low", "ci_lo"),
                              ("95% CI of the mean, high", "ci_hi"), ("n", "n")]:
                add("ICT-Eval", "inference end-to-end", b, f"{r.metric} [{lv}] {stat}", float(r[col]),
                    "rows" if stat == "n" and r.level == "solution" else ("problems" if stat == "n" else lv),
                    "measured (rq3_timing, exclusive)", note, src)
        hsrc = open(HARNESS).read()
        to_trace = int(re.search(r"def collect_trace_lcb_lines\([^)]*timeout=(\d+)\)", hsrc).group(1))
        assert re.search(r"^\s*collect_trace_lcb = collect_trace_lcb_lines", hsrc, re.M)
        assert 'H.collect_trace_lcb(row["code"], [(inp_str, exp_str)])' in open(f"{rq1.REPO}/timing/time_icteval.py").read()
        nbsrc = "".join("".join(c["source"]) for c in json.load(open(NB))["cells"])
        to_label = int(re.search(r"def lcb_pass_frac\([^)]*timeout=(\d+)\)", nbsrc).group(1))
        l = rw[rw.benchmark == LCB]; k = l.timeouts_hit > 0
        assert (l.t_trace[k] >= to_trace * l.timeouts_hit[k]).all()
        T = dict(to_trace=to_trace, to_label=to_label, n=len(l), n_to=int(k.sum()), n_to_tests=int(l.timeouts_hit.sum()),
                 n_to_crashed=int(l.crashed[k].sum()), share=float(l.t_trace[k].sum() / l.t_trace.sum()),
                 share_wait=float(to_trace * l.timeouts_hit.sum() / l.t_trace.sum()),
                 mean_wo=float(l.t_trace[~k].mean()), median_wo=float(l.t_trace[~k].median()), p90_wo=float(np.percentile(l.t_trace[~k], 90)),
                 e2e_mean_wo=float(l.t_e2e_bs1[~k].mean()), e2e_median_wo=float(l.t_e2e_bs1[~k].median()),
                 mean=float(l.t_trace.mean()), median=float(l.t_trace.median()), max_to_tests=int(l.timeouts_hit.max()))
        for b in benches:
            x = rw[rw.benchmark == b]
            add("ICT-Eval", "inference end-to-end", b, "rows with >= 1 trace-collector timeout", float((x.timeouts_hit > 0).sum()), "rows",
                "measured (rq3_timing, exclusive)", f"of {len(x)} timed rows (rows.parquet: timeouts_hit > 0)", used + "rows.parquet")
        qs = [("share of total t_trace due to rows with >= 1 timeout", T["share"], "fraction",
               f"sum t_trace over the {T['n_to']} of {T['n']} LCB rows with timeouts_hit > 0 / sum over all rows"),
              (f"share of total t_trace spent waiting for timeouts (timed-out tests x {to_trace} s)", T["share_wait"], "fraction",
               f"{T['n_to_tests']} timed-out test runs x {to_trace} s / sum t_trace"),
              ("t_trace [s per solution] mean, rows without timeout", T["mean_wo"], "s per solution", f"{T['n'] - T['n_to']} rows"),
              ("t_trace [s per solution] median, rows without timeout", T["median_wo"], "s per solution", f"{T['n'] - T['n_to']} rows"),
              ("t_trace [s per solution] p90, rows without timeout", T["p90_wo"], "s per solution", f"{T['n'] - T['n_to']} rows"),
              ("t_e2e_bs1 [s per solution] mean, rows without timeout", T["e2e_mean_wo"], "s per solution", f"{T['n'] - T['n_to']} rows")]
        for q, v, u, m in qs:
            add("ICT-Eval", "inference end-to-end", LCB, q, v, u, "measured (rq3_timing, exclusive)",
                m + f"; trace collector timeout {to_trace} s per test (harness_nb.collect_trace_lcb_lines default) vs "
                f"{to_label} s per test for the labels (notebook lcb_pass_frac default)", used + "rows.parquet")
        mt = {}
        for b in benches:
            x = rw[rw.benchmark == b]; t = tm[tm.benchmark == b].iloc[0]
            c = dict(n=len(x), text=int(x.match_text.sum()), full=int(x.match_full.sum()), norm=int(x.match_norm.sum()),
                     same=int(x.same_tests.sum()),
                     text_miss_norm_ok=int((~x.match_text & x.match_norm).sum()), norm_miss=int((~x.match_norm).sum()),
                     norm_miss_tasks=sorted(x.task_id[~x.match_norm].unique()),
                     text_ok_full_miss=int((x.match_text & ~x.match_full).sum()))
            for kk, col in [("text", "match_text"), ("full", "match_full"), ("norm", "match_norm"), ("same", "same_tests")]:
                assert abs(c[kk] / c["n"] - t[col]) < 1e-12, (b, kk)
            mt[b] = c
        mm = [json.loads(z) for z in open(f"{used}/time_mismatches.jsonl")]
        n_tmp = sum(1 for z in mm if z["benchmark"] == "BigCodeBench" and z["match_norm"] and "bcb_exp_" in (z["new"] + z["cached"]))
        snap = {k: dict(time=v["time"], load=v["loadavg"], other=len(v["other_gpu_procs"])) for k, v in env["snapshots"].items()}
        INFO["timing"] = dict(used=used, T=T, mt=mt, n_tmp=n_tmp, snap=snap, env=env, nper=nper, sm=sm)
        log.append(f"[cost] ICT-Eval end-to-end timing read from {used}; LCB timeouts: {T}")
        log.append(f"[cost] timing trace match: {mt}; BCB mismatches with temp-dir names in the diff: {n_tmp}")
    else:
        for b in benches:
            add("ICT-Eval", "inference end-to-end", b, "trace collection + tokenisation + forward per solution", np.nan, "s",
                "PLACEHOLDER: rq3_timing/results/full_* not available",
                "to be filled from the standalone exclusive re-timing (rq3_timing/time_icteval.py --require-idle); the notebook's "
                "'end-to-end' row is encode+fuse only (ICPC-TC2) and is deliberately NOT used", "-")
        log.append("[cost] rq3_timing/results/full_* MISSING (or not valid) -> ICT-Eval end-to-end cost = PLACEHOLDER")
    add("ICT-Eval", "inference", "all", "API cost", 0.0, "USD", "design", "local model: zero API cost (not zero cost: GPU + execution)", "-")
    add(CRASH, "inference", "all", "execution of exposed tests", np.nan, "s", "not separately timed",
        "one untraced run of the exposed tests per solution (also a prerequisite of ICT-Eval, LEVER, RankEF); no model, no GPU; zero API cost", "-")
    return pd.DataFrame(C)


def fmt(r, star=True):
    ci = f"[{r.lo:+.3f}, {r.hi:+.3f}]" if r.lo == r.lo else "[n.e.]"
    s = "*" if star and "p_holm" in r and r.p_holm == r.p_holm and r.p_holm < .05 else ""
    return f"{r['diff']:+.3f} {ci}{s}"


def write_summary(out):
    L = pd.read_csv(f"{out}/rq3_long.csv"); Cst = pd.read_csv(f"{out}/cost.csv"); D = pd.read_csv(f"{out}/lcb_descriptives.csv")
    RG = pd.read_csv(f"{out}/lcb_regimes.csv"); CC = pd.read_csv(f"{out}/lcb_crash_causes.csv")
    md = ["# RQ3 summary (generated from rq3_long.csv, lcb_descriptives.csv, lcb_crash_causes.csv, lcb_regimes.csv, cost.csv "
          "by rq3.py; no hand-typed numbers)", "",
          "Independent audit (analysis/audit_rq3): PASS WITH FIXES, fixes applied. Cell = diff [95% CI]; * = Holm p < .05 "
          "(within population x family x metric); p = 0 in the bootstrap is reported as < 1e-4 (= 1/B). "
          "LCB = 611 problems / 1,833 solutions. Learned methods = mean over seeds 42/43/44.", ""]
    md += ["## LCB descriptives", ""]
    Dl = D[D.benchmark == LCB]
    md += ["| generator | rows | pass rate | crash rate | failures that crash | silent failures | crashed but pass | no code |", "|---|---|---|---|---|---|---|---|"]
    for _, r in Dl.iterrows():
        md.append(f"| {r.generator} | {r.n_rows} | {r.pass_rate:.3f} | {r.crash_rate:.3f} | {r.share_of_failures_that_crash:.3f} | "
                  f"{r.silent_failures} | {r.n_crashed_but_pass} | {r.n_no_code} |")
    a0 = Dl[Dl.generator == "ALL"].iloc[0]
    dv = L[(L.analysis == "value") & (L["pop"] == "LCB") & (L.comparison == DIFF) & (L.metric == "somers")].iloc[0]
    md += ["", f"Problems with a constant label: {int(a0.problems_all_fail)} all-fail, {int(a0.problems_all_pass)} all-pass "
           f"(of {a0.n_problems}). **Difficulty caveat:** a score that uses only the LCB difficulty tag (easy 1 / medium 0.5 / "
           f"hard 0) reaches problem-level Somers' D = {dv['diff']:.3f} [{dv.lo:.3f}, {dv.hi:.3f}], so problem-level metrics "
           "on LCB largely reward ranking problems by difficulty. The within-problem Somers' D (somers_wp; pairs of solutions "
           "of the SAME problem) is reported as a supplementary metric that difficulty cannot inflate.", ""]
    md += ["LCB crash causes (independent re-run, audit_rq3/crash_cause.csv; untraced, exposed tests, 8 s):", "",
           "| generator | crashed | no code | timeouts | non-zero exit | timeout share of crashes | excl. no-code |", "|---|---|---|---|---|---|---|"]
    for _, r in CC.iterrows():
        md.append(f"| {r.generator} | {r.n_crashed} | {r.n_no_code} | {r.n_timeout} | {r.n_exit_nonzero} | "
                  f"{r.timeout_share_of_crashes:.0%} | {r.timeout_share_excl_no_code:.0%} |")
    md += ["", "In-distribution (same columns) for context:", "", "| benchmark | population | pass rate | crash rate | failures that crash |", "|---|---|---|---|---|"]
    for _, r in D[(D.benchmark != LCB) & (D.generator == "ALL")].iterrows():
        md.append(f"| {r.benchmark} | {r.population} | {r.pass_rate:.3f} | {r.crash_rate:.3f} | {r.share_of_failures_that_crash:.3f} |")
    nfam = int(L[(L.analysis == "H0-3") & (L.family == "H0-3") & (L.metric == "somers")].family_size.iloc[0])
    md += ["", f"## H0^3: every method vs the crash detector on LCB (family H0-3; Holm over {nfam} non-trivial methods per metric, "
           "including OPENIA)", ""]
    mets = [("somers", LCB), ("tau", LCB), ("auc_w", "pooled"), ("somers_sil", LCB), ("auc_sil_w", "pooled"), ("somers_wp", LCB)]
    H = L[(L.analysis == "H0-3")]
    def table(ref, fams, ms):
        rr = L[(L.analysis == "value") & (L["pop"] == "LCB") & (L.comparison == ref)]
        t = ["| method | " + " | ".join(m for m, _ in ms) + " |", "|---|" + "---|" * len(ms)]
        t.append(f"| [ref] {ref} (value) | " + " | ".join(f"{rr[(rr.metric == m) & (rr.bench == b)]['diff'].iloc[0]:.3f}" for m, b in ms) + " |")
        for fam in fams:
            F = H[(H.family == fam) & (H.b == ref)]
            for c in dict.fromkeys(F.comparison):
                cells = []
                for m, b in ms:
                    x = F[(F.comparison == c) & (F.metric == m) & (F.bench == b)]
                    cells.append(f"{x.a_value.iloc[0]:.3f}: {fmt(x.iloc[0])}" if len(x) else "")
                t.append(f"| {c.replace(' - ' + ref, '')} [{fam}] | " + " | ".join(cells) + " |")
        return t
    md += table(CRASH, ["H0-3", "H0-3 gated", "H0-3 robustness (k-fold mean)", "reference"], mets)
    md += ["", "Cell = method value: (method - crash) [95% CI]. *_sil: crash detector is constant on non-crashing rows "
           "(Somers 0, AUROC 0.5), so the difference is the method's own silent-failure skill above chance. somers_wp = "
           "within-problem Somers' D (supplementary; Holm within its own metric family).", ""]
    md += [f"### Sensitivity: crash detector without timeouts (a timeout is not counted as a crash; LCB only)", "",
           "Timeouts make up most LCB crashes (table above), so the crash label partly means 'too slow'. Same bootstrap, "
           "own Holm family.", ""]
    md += table(CRASH_NT, ["H0-3 sensitivity: crash w/o timeouts"], [("somers", LCB), ("tau", LCB), ("auc_w", "pooled"), ("somers_wp", LCB)])
    md += ["", "## RQ2 contrasts on LCB: seed-split and k-fold regimes side by side", "",
           "**Reading: no evidence that traces help on LCB.** The sign of ICT-Eval - No-trace depends on the training regime "
           "(seed-split vs the 5-fold models' mean) and varies across single trained models, so the seed-split value "
           "is not a finding.", "",
           "| comparison | metric | regime | a | b | diff [95% CI] | Holm p | 1-sided 95% UB | MDE | SESOI | EQ |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    R2 = L[L.analysis == "RQ2-LCB"]
    for base in ["ICT-Eval - No-trace", "gated ICT-Eval - gated No-trace", "All-tests - No-trace", "ICT-Eval - gated No-trace", "gated ICT-Eval - Crash detector"]:
        kf = " - ".join(x if x == CRASH else f"{x} [k-fold mean]" for x in base.split(" - "))
        for m in ["somers", "auc_w", "somers_sil", "auc_sil_w", "somers_wp"]:
            for reg, c in [("seed-split", base), ("k-fold mean", kf)]:
                x = R2[(R2.comparison == c) & (R2.metric == m)]
                if x.empty: continue
                r = x.iloc[0]
                md.append(f"| {base} | {m} | {reg} | {r.a_value:.3f} | {r.b_value:.3f} | {fmt(r)} | {r.p_holm_str} | {r.ub95:+.3f} | "
                          f"{r.mde:.3f} | {r.sesoi_conv if r.sesoi_conv == r.sesoi_conv else '-'} | {r.eq_conv} |")
    md += ["", "Per trained model (point estimates, lcb_regimes.csv; Somers' D on LCB):", "",
           "| comparison | regime | seed | fold | a | b | diff |", "|---|---|---|---|---|---|---|"]
    for _, r in RG[(RG.metric == "somers")].iterrows():
        md.append(f"| {r.comparison} | {r.regime} | {r.seed} | {r.fold} | {r.a_value:.3f} | {r.b_value:.3f} | {r['diff']:+.3f} |")
    sm = RG[RG.metric == "somers"].groupby(["comparison", "regime"])["diff"].agg(["count", "min", "max", lambda x: int((x > 0).sum())])
    md += ["", "| comparison | regime | n models | min | max | n > 0 |", "|---|---|---|---|---|---|"]
    for (c, rg), r in sm.iterrows():
        md.append(f"| {c} | {rg} | {int(r['count'])} | {r['min']:+.3f} | {r['max']:+.3f} | {int(r.iloc[3])} |")
    md += ["", "## Transfer gap (LCB value - in-distribution value; ID somers = stratified pooled-within Somers' D)", ""]
    for idp in ["TEST", "OOF"]:
        G = L[(L["pop"] == f"LCB-vs-{idp}")]
        if G.empty: continue
        bj = set(L.loc[L.best_judge_by_OOF.astype(bool), "a"]) & set(G.comparison)
        keep = ["ICT-Eval", "No-trace", "All-tests", "LEVER", "RankEF", "OPENIA", "CODE-DiTing-7B", "CODE-DiTing-1.5B", *sorted(bj),
                "gated ICT-Eval", "gated No-trace", CRASH, EXPOSED]
        md += [f"### vs {idp}" + (" (same seed-split models on both sides)" if idp == "TEST" else " (learned: LCB [k-fold mean] of the same 5 fold models vs their OOF scores)"), "",
               f"Shown: learned methods, CODE-DiTing, the best judge by OOF pooled-within Somers' D ({', '.join(sorted(bj))}; "
               "chosen without LCB), gated variants, crash detector, exposed-test reference. All 27 judges: rq3_long.csv.", "",
               "| method | metric | LCB | ID | gap [95% CI] | (m - crash) LCB | (m - crash) ID | change [95% CI] |",
               "|---|---|---|---|---|---|---|---|"]
        for c in [k for k in keep if k in set(G.comparison)]:
            for m in ["somers", "auc_w", "somers_sil", "auc_sil_w"]:
                a = G[(G.comparison == c) & (G.metric == m) & (G.analysis == "gap")]
                v = G[(G.comparison == c) & (G.metric == m) & (G.analysis == "gap_vs_crash")]
                if a.empty: continue
                a, v = a.iloc[0], v.iloc[0]
                md.append(f"| {c} | {m} | {a.a_value:.3f} | {a.b_value:.3f} | {fmt(a, False)} | {v.a_value:+.3f} | {v.b_value:+.3f} | {fmt(v, False)} |")
        md.append("")
    md += ["## Cost (descriptive; see README for what each number measures)", ""]
    TI = INFO.get("timing")
    if TI:
        T = TI["T"]; sm = TI["sm"]
        md += ["### ICT-Eval end-to-end inference (rq3_timing, " + os.path.basename(TI["used"].rstrip("/")) + ")", "",
               "Seconds. 'per solution' = one generated solution; 'per problem (3 solutions)' = sum over the 3 generators' "
               "solutions of a problem. CI = percentile bootstrap 95% CI of the mean. Pooled 'ALL' rows of summary.csv are "
               "an unweighted pooled sample (" + ", ".join(f"{b} {TI['nper'][b]}" for b in B3 + [LCB] if b in TI["nper"])
               + " rows) and are only in cost.csv, labelled as such.", "",
               "| benchmark | unit | component | n | mean | median | p90 | 95% CI of the mean |", "|---|---|---|---|---|---|---|---|"]
        LV = {"solution": "s per solution", "problem_x3": "s per problem (3 solutions)"}
        for _, r in sm[(sm.benchmark != "ALL") & sm.metric.isin(["t_trace", "t_model_bs1", "t_model_batched", "t_e2e_bs1", "t_e2e_batched"])].iterrows():
            md.append(f"| {r.benchmark} | {LV[r.level]} | {r.metric} | {int(r.n)} | {r['mean']:.3f} | {r['median']:.3f} | {r.p90:.3f} | "
                      f"[{r.ci_lo:.3f}, {r.ci_hi:.3f}] |")
        md += ["", f"LiveCodeBench trace time is dominated by timeouts: {T['n_to']} of {T['n']} timed LCB rows hit the trace "
               f"collector's per-test timeout ({T['to_trace']} s per test; the labels use {T['to_label']} s per test) on "
               f"{T['n_to_tests']} test runs in total (max {T['max_to_tests']} per row); these rows account for "
               f"{T['share']:.1%} of the summed LCB trace time ({T['share_wait']:.1%} is time spent waiting for the timeouts "
               f"themselves). Without them, LCB t_trace per solution: mean {T['mean_wo']:.3f} s, median {T['median_wo']:.3f} s, "
               f"p90 {T['p90_wo']:.3f} s (all rows: mean {T['mean']:.3f} s, median {T['median']:.3f} s). "
               f"{T['n_to_crashed']} of the {T['n_to']} timed-out rows are crashed rows in the data.", ""]
    PT = INFO.get("ptl", {})
    for nm, er in PT.items():
        if len(er):
            md += [f"{nm}: {len(er)} row(s) refused by vLLM as prompt too long ("
                   + "; ".join(f"{rid} {int(pt)} prompt tokens" for rid, pt in zip(er.rid, er.pt))
                   + f"; max_model_len {int(er.mml.iloc[0])}); counted as 0 generated tokens in the token means and scored 0.5.", ""]
    sel = Cst[(Cst.benchmark.isin([LCB, "all"])) & ~((Cst.method == "ICT-Eval") & (Cst.component == "inference end-to-end"))]
    md += ["### Other cost quantities (LiveCodeBench and benchmark-independent rows)", ""]
    md += ["| method | component | benchmark | quantity | value | unit | status |", "|---|---|---|---|---|---|---|"]
    for _, r in sel.iterrows():
        if r.quantity in ("hardware / precision",): continue
        if r.method.startswith(("Vanilla", "CodeJudge", "ICE-Score")) and not r.method.endswith("[trace]") and r.quantity != "input tokens per solution (notebook ESTIMATE, chars/4)":
            continue
        val = "" if r.value != r.value else (f"{r.value:.3f}" if abs(r.value) < 100 else f"{r.value:.0f}")
        md.append(f"| {r.method} | {r.component} | {r.benchmark} | {r.quantity} | {val} | {r.unit} | {r.status} |")
    open(f"{out}/summary.md", "w").write("\n".join(md) + "\n")


README = """# RQ3: transfer to the held-out benchmark and cost (generated by analysis/rq3.py)

**Status: independent audit (analysis/audit_rq3/) PASS WITH FIXES, no computational errors; fixes (a)-(g) applied
23 Nov without changing any previously reported number (verified: every row of the pre-fix rq3_long.csv is
reproduced exactly; only rows/columns were added). Final audit (analysis/audit_rq3_final/) fixes applied 23 Nov:
OPENIA added to H0-3 (and to the TEST population / transfer gap, like LEVER/RankEF); ICT-Eval timing reported with
mean, median, p90 and 95% CI plus LCB timeout decomposition; timing-run and CODE-DiTing disclosures (below).
<<DIFFCHECK>> Not frozen.**

## Design (nothing tuned on LiveCodeBench)
* LiveCodeBench (LCB, stdin/stdout subset of release_v6, 611 problems x 3 generators = 1,833 solutions, coverage 0.5)
  was sealed: no training, model selection, early stopping, threshold or design choice used it. It is unsealed here
  for RQ3 only. All methods, the crash gate, metrics, seed rule, bootstrap and SESOI are those frozen in RQ1/RQ2/power.
  Caveat (disclose): the training scripts and the notebook PRINTED LCB metrics while training (trace_budget logs,
  LEVER/RankEF meta 'eval_tau', notebook PATCH M at its end), but none of these numbers was used for any choice
  (checked: selection uses val tau only; thresholds use val/inner-val rows).
* **LCB labels are produced by this pipeline's own runner, NOT by an official LiveCodeBench evaluator**: each
  solution is run untraced (sys.executable) on ALL tests of the problem (no 100-test cap), 8 s per test, and a test
  passes iff the stripped stdout equals the stripped expected output exactly (notebook cell 19,
  `out == exp.strip()`; run-notes 19 Nov). label_full = all tests pass. No float tolerance or special checkers.
* Training data of every learned method = train split of HE+/MBPP+/BCB (4,005 rows, 1,335 tasks); checked in
  rq3_log.txt from the metrics/fold/meta files (n_train=4005, n_val=498; fold files: train+val+scored tasks = 1,670;
  LEVER/RankEF 'train tasks=1335 rows=4005'). LCB rows are split 'heldout' in every prediction file.
* Primary learned regime on LCB = the seed-split models (trained once on the full train split; seeds 42/43/44,
  averaged inside each bootstrap replicate). Robustness = the 5-fold models' fold-mean score on LCB ("[k-fold mean]").
* Methods: ICT-Eval, No-trace, All-tests, LEVER, RankEF, OPENIA, CODE-DiTing-7B/1.5B, 27 judges (3 scaffolds x 3 backbones x
  {base, inputs, trace}); crash detector = 1 - crashed; gated variants = rq2.gate (crash bit first, then the score).
  The exposed-test pass rate uses expected outputs and is shown as a reference only. CodeScore-NL never scored LCB.
  OPENIA (baselines/openia.parquet): per-generator MLP probe on the generator's last-layer last-token hidden state of
  prompt + code, trained on the train split only (per seed the 3 generators' train/val rows sum to 4,005/498,
  checked in rq3_log.txt), seeds 42/43/44 averaged inside each bootstrap replicate exactly like LEVER/RankEF.

## Metrics
* somers (PRIMARY) = Somers' D(x|y) of per-problem mean score vs per-problem pass fraction (rq1.somers_prob);
  tau = Kendall tau_b on the same means (secondary); auc = solution AUROC; auc_w = n-weighted mean AUROC within the
  3 generator cells (LCB) / 9 benchmark x generator cells (ID); *_sil = same on non-crashing rows (crash detector:
  somers_sil 0, auc_sil_w 0.5, tau_sil set to 0 = chance, as rq1).
* In-distribution counterparts (transfer gap): TEST (507 rows/169 problems; same seed-split models as on LCB) and OOF
  (5,010 rows/1,670 problems; out-of-fold scores, compared with the LCB [k-fold mean] score of the SAME fold models).
  The ID problem-level value is the stratified pooled-within Somers' D (power.py: pairs only within a benchmark),
  the closest analogue of a single-benchmark value; per-benchmark ID values are in rq3_long.csv (analysis 'value').
* "Best judge" for the gap table = highest OOF pooled-within Somers' D among the 27 judges (chosen on HE+/MBPP+/BCB,
  never on LCB; logged). All judges' gaps are in rq3_long.csv anyway.

## Inference
* p = 0 (no replicate on the other side of 0) is written "< 1e-4" (= 1/B) in `p_str` / `p_holm_str`; the numeric
  `p` / `p_holm` columns keep 0.
* Paired problem bootstrap, B = 10,000, SeedSequence([20261121, 3, pop]) (pop 0 = LCB, 1 = TEST, 2 = OOF), problems
  resampled within benchmark. Percentile 95% CI; two-sided p = min(1, 2 min(P(d<=0), P(d>=0))); Holm within
  (population, family, metric, bench).
* Families on LCB: `H0-3` = <<NH03>> non-trivial ungated methods vs crash (<<NH03_PREV>> before OPENIA was added; adding
  OPENIA changes the Holm-adjusted p of the other members of this family and of the sensitivity family, nothing else); `H0-3 gated` = gated ICT-Eval, gated No-trace,
  9 gated base judges vs crash (all-rows metrics only; on non-crashing rows a gated score equals its ungated score);
  `H0-3 robustness (k-fold mean)` = the 3 learned variants' fold-mean scores vs crash; `H0-3 sensitivity: crash w/o timeouts` = the <<NH03>>
  methods vs the crash detector without timeouts (and that detector vs crash); `reference` = exposed-test pass
  rate (uses expected outputs; Holm-adjusted on its own, not a tested hypothesis); `RQ2-LCB` = ICT-Eval - No-trace,
  All-tests - No-trace, gated ICT-Eval - gated No-trace, ICT-Eval - gated No-trace, gated ICT-Eval - crash.
* Power quantities (as power.py): ub95 = one-sided 95% upper bound; lo5 = 5th percentile; se = bootstrap SD;
  mde = 2.487 se; SESOI-conv = 0.04 (Somers) / 0.02 (AUROC), defined post hoc in the power analysis and applied
  unchanged; ns_conv = ub95 < SESOI; eq_conv = TOST (ub95 < SESOI and lo5 > -SESOI). No SESOI for tau.
* Transfer gap = LCB - ID, CI from independent bootstraps of the two populations (replicate b minus replicate b;
  different problems, unpaired). gap_vs_crash = (method - crash on LCB) - (method - crash in ID): did the method's
  margin over the crash detector change? H0-3 is the confirmatory test; gaps are descriptive.

## Cost (cost.csv; descriptive)
* `status` says what each number is (all values used in cost.csv, with their row counts, are listed under
  "Cost status values" below). Hardware: one NVIDIA H100 PCIe 80 GB.
* Judges: measured input tokens exist only for the +inputs / +trace variants (judge tokenizer, chat template
  applied; CodeJudge step 1 only). Base judges stored no token counts; the notebook's "reconstructed" table uses
  len(chars)/4 (identical for all judges) and is shown as an estimate. Generated tokens were never stored per row:
  only the cap (sum of max_new_tokens; for the R1 reasoning judge max(cap, 8192) per call) is given, as an upper bound.
  Evidence for 8192 (audit fix c): notebook cell 16 (build/ICTEval_ICPC_v3fresh.ipynb and every executed
  run/run_icpc*.ipynb) sets `JUDGE_REASONING_BUDGET = int(os.environ.get('ICTEVAL_JUDGE_REASONING_BUDGET', '8192'))`;
  launch_run.sh (and its backup) runs papermill without parameters and never exports that variable; cell 42 uses
  `max(max_new, globals().get('JUDGE_REASONING_BUDGET', 4096))`, whose 4096 fallback is therefore never reached; vLLM
  clamps max_tokens to max_model_len (40,960, logs/run*.log) minus the prompt length, which is far above 8192. The
  run-notes line "reasoning hit JUDGE_REASONING_BUDGET=4096" (20 Nov 20:58) is wrong. R1 caps: Vanilla / ICE-Score
  8,192 tokens, CodeJudge 2 x 8,192 = 16,384 tokens per solution.
  Per-framework judge latency is not separable (concurrent vLLM prefetch); none is reported.
* CODE-DiTing: measured prompt tokens and generated tokens summed over k = 7 samples (vLLM counts). Rows that vLLM
  refused as prompt too long have no samples: they are counted as 0 generated tokens and scored 0.5 (see below).
* OPENIA: measured generator input tokens; probe training + scoring wall time from the meta json (device not recorded);
  the generator forward passes that produced the hidden-state features were not timed ("not recorded").
* LEVER / RankEF: measured encoder input tokens; total wall time of training + scoring all rows over 3 seeds on a
  shared GPU (not exclusive GPU time).
* ICT-Eval / No-trace / All-tests: training wall-clock from trace_budget metrics (GPU possibly shared; early
  stopping). ICT-Eval end-to-end inference = standalone re-timing (rq3_timing/results/full_*, exclusive, valid==true)
  when present (mean, median, p90, 95% CI of the mean and n per benchmark and component; unit 's per solution' or
  's per problem (3 solutions)'; pooled 'ALL' rows labelled as an unweighted pooled sample); otherwise a PLACEHOLDER row. The notebook's ICT-Eval 'end-to-end' row is encode+fuse only (ICPC-TC2)
  and is deliberately not used.
* Wording: open-weight / local methods have "zero API cost", never "zero cost". No closed or paid model prices are used.

## Caveats
* LCB programs are stdin/stdout scripts, the training benchmarks are function-level (HE+/MBPP+ assertions, BCB
  unittest). ICT-Eval's LCB trace input is a different summary (run_tb.summarize_lcb_test: STDIN length, <module>
  events, STDOUT) and is heavily truncated (median exposed tests started/fully visible: 1/0, trace_budget notes).
  The "transfer" is therefore also a program-format and trace-format shift, not only a task-distribution shift.
* LCB crash = non-zero exit OR timeout (8 s) on an exposed test, plus no_code. An independent re-run of every crashed
  LCB row (analysis/audit_rq3/crash_cause.py -> crash_cause.csv; summarised in lcb_crash_causes.csv) finds that most
  LCB crashes are timeouts: overall 54% of crashes (284/527); DeepSeek(R1) 53% (71% excluding its 17 no-code rows),
  Llama 48%, Qwen 62% (3 rows did not crash on re-run). All timed-out rows are label 0. So "crash" on LCB largely means
  "too slow". Sensitivity: a crash detector that ignores timeouts ("Crash detector w/o timeouts [sensitivity]")
  drops from Somers' D 0.429 to 0.239; every method is also compared with it (family "H0-3 sensitivity: crash w/o
  timeouts", own Holm family; LCB only).
* Difficulty confound: on LCB, a score built from the difficulty tag alone (easy 1 / medium 0.5 / hard 0) reaches
  problem-level Somers' D 0.662, and 215 of 611 problems are all-fail (68 all-pass). Problem-level metrics on LCB
  therefore largely reward ranking problems by difficulty. Supplementary metric: within-problem Somers' D
  (`somers_wp`): over pairs of solutions to the SAME problem with different labels, (concordant - discordant) / pairs
  (predictor ties count in the denominator; definition of audit_rq3/diag.py, reproduced exactly); for ID populations
  per benchmark and pooled-within. A difficulty-only score has somers_wp = 0 by construction.
* Robustness of RQ2 on LCB: the seed-split and k-fold regimes disagree in sign for ICT-Eval - No-trace, and single
  trained models (3 seed-split, 15 fold models) vary in sign (lcb_regimes.csv). Wording: "no evidence that traces
  help on LCB". The seed-split +0.056 is NOT a finding.
* Generators' LCB pass rates are low (see descriptives), so many problems have a constant label (all fail).
* LCB and the training benchmarks may be in the generators'/judges' pre-training data (LCB release_v6 dates were not
  filtered against model cut-offs); this affects judges more than models trained from scratch on our data.
* Bootstrap resamples problems only; model training is not re-fitted (3 seeds).
* The R1 judge runs with FP8 weights (ICPC-Q); judges' abstentions are scored 0.5 (counts in rq3_log.txt).

## Files
* `rq3_long.csv`: analysis in {value, H0-3, RQ2-LCB, gap, gap_vs_crash}; one row per pop x family x comparison x
  metric x bench (a/b values, diff, CI, lo5, ub95, se, mde, p, p_holm, SESOI flags, B_valid, n).
* `lcb_descriptives.csv`: pass / crash rates per benchmark x generator (LCB also by difficulty), all-fail/all-pass problems.
* `lcb_crash_causes.csv`: per-generator timeout / non-zero-exit / no-code counts of LCB crashes (from audit_rq3/crash_cause.csv).
* `lcb_regimes.csv`: per trained model (seed-split, k-fold mean, each of 15 fold models) point estimates of
  ICT-Eval - No-trace and gated ICT-Eval - gated No-trace on LCB.
* `cost.csv`: cost quantities with status, what they measure and their source.
* `summary.md`: tables generated from the CSVs. `rq3_log.txt`: sanity checks, data provenance, abstentions, timings.
"""


BEFORE = f"{rq1.REPO}/out/rq3_before_fixes/rq3_long.csv"
KEY = ["analysis", "pop", "family", "comparison", "metric", "bench"]


def diff_check(out, log):
    if not os.path.exists(BEFORE): return "Pre-fix comparison not run (no copy of the pre-fix output)."
    old = pd.read_csv(BEFORE, keep_default_na=False, dtype=str); new = pd.read_csv(f"{out}/rq3_long.csv", keep_default_na=False, dtype=str)
    assert not old.duplicated(KEY).any() and not new.duplicated(KEY).any()
    m = old.merge(new, on=KEY, how="left", suffixes=("_o", "_n"), indicator=True)
    miss = int((m._merge != "both").sum())
    holmc = ["p_holm", "p_holm_str", "family_size"]
    other = [c for c in old.columns if c not in KEY + holmc]
    assert set(old.columns) <= set(new.columns)
    bad = {c: int((m[c + "_o"] != m[c + "_n"]).sum()) for c in other}; nbad = sum(bad.values())
    ch = m[(m.p_holm_o != m.p_holm_n) | (m.family_size_o != m.family_size_n)]
    fams = ch.groupby(["analysis", "family"]).size().to_dict()
    s = (f"Pre-fix check (analysis/audit_rq3_final/rq3_out_before_fixes/rq3_long.csv, {len(old)} rows): {len(old) - miss} rows "
         f"present in the new output, {miss} missing; {nbad} differing values outside the Holm columns; Holm p / family "
         f"size changed in {len(ch)} rows, all in families " + ", ".join(f"{a}/{f} ({n})" for (a, f), n in fams.items())
         + f"; {len(new) - len(old)} rows added (OPENIA).")
    log.append("[diffcheck] " + s + f" per-column mismatches: {bad}")
    INFO["diffcheck"] = dict(miss=miss, nbad=nbad, fams=fams)
    return s


STATUS_MEANING = {
    "measured": "computed from stored per-row data or run metadata",
    "measured (rq3_timing, exclusive)": "measured in the standalone ICT-Eval timing run (rq3_timing) whose env.json says valid == true: "
                                        "no other GPU compute process at any of its snapshots and 1-min load average <= 1.0 at start "
                                        "(load history disclosed below)",
    "measured (GPU possibly shared)": "wall-clock from the training metrics; other jobs may have used the GPU at the same time",
    "measured (shared GPU)": "wall-clock while the GPU was shared with other jobs (not exclusive GPU time)",
    "measured (device not recorded)": "wall-clock from run metadata that does not record the device or exclusivity",
    "design": "fixed by the method's design (e.g. number of calls, zero API cost of local models)",
    "estimate (heuristic)": "heuristic estimate, not a measurement (notebook chars/4 token estimate)",
    "upper bound (cap, not measured)": "configured cap (max_new_tokens); actual generated tokens were not stored",
    "not recorded": "the run did not store this quantity",
    "not separable": "only available jointly with other methods (concurrent judge prefetch)",
    "not measured": "not measured: wall time on a shared GPU is not a valid latency",
    "not separately timed": "part of another pipeline step, never timed on its own",
    "descriptive": "qualitative description, no number",
}


def build_readme(out, cost, diffres):
    nh = int(pd.read_csv(f"{out}/rq3_long.csv").query("analysis == 'H0-3' and family == 'H0-3' and metric == 'somers'").family_size.iloc[0])
    txt = README.replace("<<NH03>>", str(nh)).replace("<<NH03_PREV>>", str(nh - 1)).replace("<<DIFFCHECK>>", diffres)
    md = ["", "## Cost status values (cost.csv `status`)", ""]
    vc = cost.status.value_counts()
    for st, n in vc.items():
        mean = STATUS_MEANING.get(st, "placeholder: the measurement was not available" if st.startswith("PLACEHOLDER") else None)
        assert mean is not None, f"status without a documented meaning: {st}"
        md.append(f"* `{st}` ({n} rows): {mean}.")
    TI = INFO.get("timing")
    if TI:
        T, mt, sn = TI["T"], TI["mt"], TI["snap"]
        md += ["", "## ICT-Eval timing run: disclosures (" + TI["used"] + ")", "",
               "* Load average (1/5/15 min, `uptime`) at the three env.json snapshots: " + "; ".join(
                   f"{k} {v['time']} UTC: {v['load'][0]:.2f} / {v['load'][1]:.2f} / {v['load'][2]:.2f}" for k, v in sn.items())
               + ". The 5- and 15-min values at start show that the machine had been busy in the minutes before the run started; "
               "the run's own idleness rule only checks the 1-min value at start.",
               f"* GPU exclusivity was checked at {len(sn)} snapshots only ({', '.join(sn)}): other GPU compute processes "
               + ", ".join(f"{k} {v['other']}" for k, v in sn.items()) + "; it was not monitored continuously.",
               "* Re-collected traces vs the cached traces the models were evaluated on (time_match.csv; exact model-text "
               "match / rows): " + "; ".join(f"{b} {c['text']}/{c['n']}" for b, c in mt.items())
               + f". Same exposed tests: " + "; ".join(f"{b} {c['same']}/{c['n']}" for b, c in mt.items()) + ".",
               f"* BigCodeBench: {mt['BigCodeBench']['n'] - mt['BigCodeBench']['text']} rows differ; "
               f"{mt['BigCodeBench']['text_miss_norm_ok']} are identical after normalising run-specific temp-dir names "
               f"(random `bcb_exp_*` / tmp directory names; {TI['n_tmp']} of them show a `bcb_exp_` name in the stored diff), "
               f"{mt['BigCodeBench']['norm_miss']} differ beyond that ({', '.join(mt['BigCodeBench']['norm_miss_tasks'])}): "
               "tests that draw random data, so values in the trace differ between runs (audit_rq3_final); "
               f"{mt['BigCodeBench']['text_ok_full_miss']} further row(s) match in the model text but differ in the full "
               "per-test list beyond the 1,536-character cut.",
               f"* LiveCodeBench: {mt[LCB]['text_ok_full_miss']} rows have an identical model text (first 1,536 characters, "
               "what the model sees) but differ in the full per-test trace list, i.e. only beyond the cut. "
               "HumanEval+ / MBPP: " + "; ".join(f"{b} full-list match {mt[b]['full']}/{mt[b]['n']}" for b in ["HumanEvalPlus", "MBPP"]) + ".",
               "* None of these differences affects the timing: every row executed the same exposed tests with the same "
               "collector; only values inside the trace text differ.",
               f"* Timeouts: the LCB trace collector (harness_nb.collect_trace_lcb_lines, used by the timing run) stops a test "
               f"after {T['to_trace']} s; the LCB labels / crash bit use {T['to_label']} s per test (notebook lcb_pass_frac). "
               f"{T['n_to']} of {T['n']} timed LCB rows hit the {T['to_trace']} s timeout ({T['n_to_tests']} test runs); they "
               f"account for {T['share']:.1%} of the summed LCB trace time. LCB t_trace per solution: mean {T['mean']:.3f} s, "
               f"median {T['median']:.3f} s; without the timed-out rows mean {T['mean_wo']:.3f} s, median {T['median_wo']:.3f} s. "
               "Report the median and p90 next to the mean (cost.csv, summary.md)."]
    PT = INFO.get("ptl", {})
    if PT:
        md += ["", "## CODE-DiTing rows refused as prompt too long", ""]
        for nm, er in PT.items():
            md.append(f"* {nm}: {len(er)} row(s)" + (": " + "; ".join(f"{r} ({int(p)} prompt tokens, benchmark {b})" for r, p, b in zip(er.rid, er.pt, er.b))
                      + f"; vLLM max_model_len {int(er.mml.iloc[0])}" if len(er) else "")
                      + ". No sample was generated: counted as 0 generated tokens in cost.csv and scored 0.5 (abstention) in every metric.")
    return txt + "\n".join(md) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=10000); ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", default=OUT); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    B = 200 if a.smoke else a.B; workers = min(a.workers, 5)
    out = os.path.join(a.out, "smoke") if a.smoke else a.out; os.makedirs(out, exist_ok=True)
    log = [f"rq3.py {'SMOKE' if a.smoke else 'FULL'} B={B} workers={workers} started {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}"]
    rows = rq1.load_rows()
    sl = rows.loc[rows.benchmark == LCB, "split"].value_counts().to_dict()
    log.append(f"[sanity] splits.json carries the notebook's (unused) LCB split {sl}; every learned model treats LCB as "
               f"'heldout' (asserted per prediction file) -> LCB rows relabelled 'heldout' here")
    rows.loc[rows.benchmark == LCB, "split"] = "heldout"
    lcb = rows[rows.benchmark == LCB]
    assert len(lcb) == 1833 and lcb.task_id.nunique() == 611 and (lcb.split == "heldout").all()
    assert (lcb.groupby("model").size() == 611).all() and (lcb.groupby("task_id").size() == 3).all()
    log.append(f"[sanity] LCB rows={len(lcb)} problems={lcb.task_id.nunique()} per generator {lcb.groupby('model').size().to_dict()}; "
               f"all split 'heldout' (splits.json LCB block unused)")
    M = load_all(rows, log); add_gated(M, rows)
    lcb_names = (["ICT-Eval", "No-trace", "All-tests", "LEVER", "RankEF", "OPENIA", "CODE-DiTing-7B", "CODE-DiTing-1.5B"]
                 + [jname(fw, j, ev) for j in JKEYS for fw in FWK for ev in EVS]
                 + ["gated ICT-Eval", "gated No-trace"] + ["gated " + jname(fw, j, "base") for j in JKEYS for fw in FWK]
                 + [f"{n} [k-fold mean]" for n in VARS] + ["gated ICT-Eval [k-fold mean]", "gated No-trace [k-fold mean]"]
                 + [CRASH, EXPOSED, CRASH_NT, DIFF])
    test_names = [n for n in lcb_names if "[k-fold mean]" not in n and n not in (CRASH_NT, DIFF)]
    oof_names = ([f"{n} [OOF]" for n in VARS] + ["gated ICT-Eval [OOF]", "gated No-trace [OOF]", "CODE-DiTing-7B", "CODE-DiTing-1.5B"]
                 + [jname(fw, j, ev) for j in JKEYS for fw in FWK for ev in EVS] + ["gated " + jname(fw, j, "base") for j in JKEYS for fw in FWK]
                 + [CRASH, EXPOSED])
    pops = [("LCB", lcb, lcb_names), ("TEST", rows[rows.benchmark.isin(B3) & (rows.split == "test")], test_names),
            ("OOF", rows[rows.benchmark.isin(B3)], oof_names)]
    P = {}
    for pi, (tag, R0, names) in enumerate(pops):
        P[tag] = run_pop(tag, pi, R0, {n: M[n] for n in names}, B, workers, log)
    cr = lcb.crashed.values.astype(int)
    for n in lcb_names:
        if n.startswith("gated "):
            for s, g in M[n].items():
                gv = g.reindex(lcb.index).values; assert (gv[cr == 0] > gv[cr == 1].max()).all(), (n, s)
    log.append("[LCB] GATE CHECK OK: every gated score ranks all non-crashing rows above all crashed rows")
    def pv(tag, n, met, b, s="mean"):
        Q = P[tag]; ii = seed_ix(Q, n) if s == "mean" else [Q["keys"].index((n, s))]
        return float(Q["point"][ii, Q["cols"].index((met, b))].mean())
    chk = [("LCB", CRASH, "tau", LCB, None, 0.4366, 6e-4, "trace_budget train_orig.log 'crash tau=0.4366'")]
    for s, v in zip(SEEDS, [0.2637, 0.1251, 0.1208]):
        chk.append(("LCB", "ICT-Eval", "tau", LCB, s, v, 6e-4, "trace_budget train_orig.log LiveCodeBench tau"))
    chk.append(("LCB", CRASH, "auc", "pooled", None, 0.7176, 6e-4, "trace_budget train_orig.log crash auc"))
    for s, v in zip(SEEDS, [0.6752, 0.6104, 0.6063]):
        chk.append(("LCB", "ICT-Eval", "auc", "pooled", s, v, 6e-4, "trace_budget train_orig.log LCB auc"))
    r1 = pd.read_csv(f"{rq1.REPO}/results/rq1_vs_crash_detector/rq1_long.csv")
    for meth, mine in [("ICT-Eval", "ICT-Eval"), ("LEVER", "LEVER"), ("CODE-DiTing-7B", "CODE-DiTing-7B"),
                       ("Vanilla (R1-Distill-32B)", jname("vanilla", "DeepSeek", "base")), ("ICT-Eval (all tests)", "All-tests")]:
        for met, b in [("somers", "HumanEvalPlus"), ("somers", "MBPP"), ("somers", "BigCodeBench"), ("auc_w", "pooled"), ("tau", "BigCodeBench")]:
            x = r1[(r1["pop"] == "TEST") & (r1.method == meth) & (r1.ref == "crash") & (r1.metric == met) & (r1.bench == b)]
            if len(x): chk.append(("TEST", mine, met, b, "mean", float(x.value.iloc[0]), 1e-9, "rq1_FROZEN_v3 TEST"))
            if meth == "ICT-Eval" and len(x): chk.append(("TEST", CRASH, met, b, None, float(x.ref_value.iloc[0]), 1e-9, "rq1_FROZEN_v3 TEST crash"))
    r2 = pd.read_csv(f"{rq1.REPO}/results/rq1_trace_contribution/rq2_seeds.csv")
    for n2, mine in [("ICT-Eval", "ICT-Eval [OOF]"), ("No-trace", "No-trace [OOF]"), ("gated ICT-Eval", "gated ICT-Eval [OOF]")]:
        for s in SEEDS:
            for met, b in [("somers", "BigCodeBench"), ("auc_w", "pooled")]:
                x = r2[(r2["pop"] == "OOF") & (r2.kind == "method") & (r2.name == n2) & (r2.seed == s) & (r2.metric == met) & (r2.bench == b)]
                if len(x): chk.append(("OOF", mine, met, b, s, float(x.value.iloc[0]), 1e-9, "rq2_FROZEN rq2_seeds OOF"))
    pw = pd.read_csv(f"{rq1.REPO}/results/rq1_power_equivalence/power_long.csv")
    x = pw[(pw.comparison.str.contains("gated ICT-Eval - gated No-trace", regex=False)) & (pw.metric == "somers") & (pw.bench == "pooled_within")] if "comparison" in pw else pw.iloc[:0]
    nfail = 0
    for tag, n, met, b, s, ref, tol, src in chk:
        v = pv(tag, n, met, b, "mean" if s == "mean" else s); ok = abs(v - ref) <= tol; nfail += not ok
        log.append(f"[sanity] {tag} {n} seed={s} {met} {b}: {v:.6f} vs {ref:.6f} ({src}) {'OK' if ok else 'FAIL'}")
    if len(x):
        r = x.iloc[0]; d = pv("OOF", "gated ICT-Eval [OOF]", "somers", "pooled_within") - pv("OOF", "gated No-trace [OOF]", "somers", "pooled_within")
        log.append(f"[sanity] OOF gated ICT-Eval - gated No-trace pooled-within somers: {d:+.6f} vs power_FROZEN {r['diff']:+.6f} "
                   f"{'OK' if abs(d - r['diff']) < 1e-9 else 'FAIL'}"); nfail += abs(d - r["diff"]) >= 1e-9
    nbt = {"Vanilla·DeepSeek": (jname("vanilla", "DeepSeek", "base"), 0.733), "CodeJudge·DeepSeek": (jname("codejudge", "DeepSeek", "base"), 0.648),
           "ICE-Score·Qwen": (jname("icescore", "Qwen", "base"), 0.513), "CodeJudge+trace·Qwen": (jname("codejudge", "Qwen", "trace"), 0.550)}
    for k, (n, v) in nbt.items():
        log.append(f"[cross-check, notebook PATCH M LCB tau] {k}: ours {pv('LCB', n, 'tau', LCB):.3f} vs notebook {v:.3f}")
    log.append(f"[cross-check] notebook final ICT-Eval checkpoint (a different single model) LCB tau 0.188 (lcb_diagnosis.json); "
               f"ours seed-split mean {pv('LCB', 'ICT-Eval', 'tau', LCB):.3f}, k-fold mean {pv('LCB', 'ICT-Eval [k-fold mean]', 'tau', LCB):.3f}")
    for nm, f in [("LEVER", "lever"), ("RankEF", "rankef"), ("OPENIA", "openia")]:
        meta = json.load(open(f"{R}/baselines/{f}.parquet.meta.json"))
        for s in SEEDS:
            log.append(f"[cross-check] {nm} seed {s} LCB tau: ours {pv('LCB', nm, 'tau', LCB, s):.4f} vs meta eval_tau "
                       f"{meta['seeds'][str(s)]['eval_tau']['LiveCodeBench/heldout']:.4f}")
    aw = pd.read_csv(f"{rq1.REPO}/checks/lcb_within_problem.csv").set_index("method")
    amap = {"[diag] difficulty only (metadata)": DIFF}
    for m, r in aw.iterrows():
        n = amap.get(m, m)
        for met, col in [("somers_wp", "within_problem_D"), ("somers", "somers")]:
            if n == DIFF and met == "somers_wp": continue
            v = pv("LCB", n, met, LCB); ok = abs(v - r[col]) < 1e-9; nfail += not ok
            log.append(f"[sanity] LCB {n} {met}: {v:.6f} vs audit_rq3/lcb_within_problem.csv {r[col]:.6f} {'OK' if ok else 'FAIL'}")
    v = pv("LCB", CRASH_NT, "somers", LCB); ok = abs(v - 0.239) < 5e-4; nfail += not ok
    log.append(f"[sanity] LCB {CRASH_NT} somers: {v:.4f} vs audit_rq3/timeout_effect.txt 0.239 {'OK' if ok else 'FAIL'}")
    log.append(f"[sanity] {nfail} FAILED checks"); assert nfail == 0
    Q = P["OOF"]; jn = [jname(fw, j, ev) for j in JKEYS for fw in FWK for ev in EVS]
    jv = {n: pv("OOF", n, "somers", "pooled_within") for n in jn}
    best = max(jn, key=lambda n: (jv[n], pv("OOF", n, "auc_w", "pooled")))
    log.append(f"[gap] best judge by OOF pooled-within Somers' D (HE+/MBPP+/BCB only): {best} ({jv[best]:.4f}); "
               f"runner-up {sorted(jn, key=lambda n: -jv[n])[1]}")
    rowsout = []
    for tag in P: rowsout += value_rows(P[tag])
    L = P["LCB"]
    ungated = ["ICT-Eval", "No-trace", "All-tests", "LEVER", "RankEF", "OPENIA", "CODE-DiTing-7B", "CODE-DiTing-1.5B"] + jn
    for n in ungated: rowsout += contrast(L, "H0-3", n, CRASH, None, "H0-3")
    for n in ["gated ICT-Eval", "gated No-trace"] + ["gated " + jname(fw, j, "base") for j in JKEYS for fw in FWK]:
        rowsout += contrast(L, "H0-3 gated", n, CRASH, ["somers", "tau", "auc", "auc_w"], "H0-3")
    for n in VARS: rowsout += contrast(L, "H0-3 robustness (k-fold mean)", f"{n} [k-fold mean]", CRASH, None, "H0-3")
    rowsout += contrast(L, "reference", EXPOSED, CRASH, None, "H0-3")
    for n in ungated:
        rowsout += contrast(L, "H0-3 sensitivity: crash w/o timeouts", n, CRASH_NT, ["somers", "tau", "auc", "auc_w", "somers_wp"], "H0-3")
    rowsout += contrast(L, "H0-3 sensitivity: crash w/o timeouts", CRASH_NT, CRASH, ["somers", "tau", "auc", "auc_w", "somers_wp"], "H0-3")
    for a_, b_ in [("ICT-Eval", "No-trace"), ("All-tests", "No-trace"), ("gated ICT-Eval", "gated No-trace"),
                   ("ICT-Eval", "gated No-trace"), ("gated ICT-Eval", CRASH)]:
        rowsout += contrast(L, "RQ2-LCB", a_, b_, None, "RQ2-LCB")
        kf = lambda n: n if n == CRASH else f"{n} [k-fold mean]"
        rowsout += contrast(L, "RQ2-LCB robustness (k-fold mean)", kf(a_), kf(b_), None, "RQ2-LCB")
    for tag, sfx in [("TEST", ""), ("OOF", " [OOF]")]:
        for a_, b_ in [("ICT-Eval", "No-trace"), ("gated ICT-Eval", "gated No-trace"), ("ICT-Eval", CRASH)]:
            rowsout += contrast(P[tag], "ID context", a_ + sfx, b_ + (sfx if b_ != CRASH else ""), None, "ID-context")
    gp_test = [(n, n, n) for n in ["ICT-Eval", "No-trace", "All-tests", "LEVER", "RankEF", "OPENIA", "CODE-DiTing-7B", "CODE-DiTing-1.5B",
                                    "gated ICT-Eval", "gated No-trace", CRASH, EXPOSED] + jn]
    gp_oof = ([(f"{n} [k-fold mean]", f"{n} [OOF]", n) for n in VARS] + [("gated ICT-Eval [k-fold mean]", "gated ICT-Eval [OOF]", "gated ICT-Eval"),
              ("gated No-trace [k-fold mean]", "gated No-trace [OOF]", "gated No-trace")]
              + [(n, n, n) for n in ["CODE-DiTing-7B", "CODE-DiTing-1.5B", CRASH, EXPOSED] + jn])
    rowsout += gap_rows(L, P["TEST"], gp_test, "TEST") + gap_rows(L, P["OOF"], gp_oof, "OOF")
    df = holm(pd.DataFrame(rowsout))
    df["p_str"] = [pstr(p, B) for p, B in zip(df.p, df.B)]; df["p_holm_str"] = [pstr(p, B) for p, B in zip(df.p_holm, df.B)]
    df["best_judge_by_OOF"] = (df.a == best) | (df.comparison == best)
    df.to_csv(f"{out}/rq3_long.csv", index=False)
    regimes(rows, lcb, M, log).to_csv(f"{out}/lcb_regimes.csv", index=False)
    crash_causes(rows).to_csv(f"{out}/lcb_crash_causes.csv", index=False)
    describe(rows).to_csv(f"{out}/lcb_descriptives.csv", index=False)
    cost = cost_table(rows, log); cost.to_csv(f"{out}/cost.csv", index=False)
    diffres = diff_check(out, log) if not a.smoke else "Pre-fix comparison not run (smoke run)."
    open(f"{out}/README.md", "w").write(build_readme(out, cost, diffres))
    write_summary(out)
    bad = df[df.analysis.isin(["H0-3", "RQ2-LCB"]) & (df.B_valid < 0.95 * df.B)]
    log.append(f"[LCB] contrasts with < 95% valid replicates: {len(bad)}" + (": " + "; ".join(f"{c}/{m}" for c, m in bad[["comparison", "metric"]].values[:10]) if len(bad) else ""))
    log.append(f"finished {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}; rq3_long rows={len(df)}")
    open(f"{out}/rq3_log.txt", "w").write("\n".join(log) + "\n"); print("\n".join(log))


if __name__ == "__main__":
    main()
