import argparse, glob, json, os, re, sys, time
import multiprocessing as mp
import numpy as np, pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rq1

OUT = f"{rq1.REPO}/out/rq2"
TB = rq1.TB; B3 = rq1.BENCH; BS = {"HumanEvalPlus": "HE+", "MBPP": "MBPP", "BigCodeBench": "BCB"}
SEED = 20261121
JKEYS = ["DeepSeek", "Qwen", "Llama"]; FWK = ["vanilla", "codejudge", "icescore"]
EVS = {"base": "", "inputs": "_inputs", "trace": "_trace"}
VARS = {"ICT-Eval": "orig", "No-trace": "notrace", "All-tests": "alltests"}
CRASH = "Crash detector"
MCOLS = ([("somers", b) for b in B3] + [("somers_sil", b) for b in B3] + [("tau", b) for b in B3] +
         [("tau_sil", b) for b in B3] + [("auc_w", "pooled"), ("auc_sil_w", "pooled")])
MI = {m: i for i, m in enumerate(MCOLS)}


def jname(fw, j, ev): return f"{rq1.FW[fw]} ({rq1.JUDGES[j]}) [{ev}]"


def gate(s, cr):
    s = np.asarray(s, float); K = 10.0 * (np.nanmax(s) - np.nanmin(s) + 1.0); return (1.0 - cr) * K + s


def load_judge(rows, fw, j, cond):
    f = f"{rq1.JD}/{fw}_{j}_wo_ref{cond}_v3fresh.json"
    d = json.load(open(f)); sc = {}; ab = set()
    for b, v in d.items():
        if b not in B3: continue
        for k, e in v.items():
            m, t, s = k.split("::")
            if fw == "icescore":
                x = e.get("score_norm"); x = None if (x is None or x < 0) else float(x)
            else:
                x = e.get("verdict"); x = None if x in (-1, None) else float(x)
            r = rq1.rid(b, m, t, s)
            if x is None or (isinstance(x, float) and np.isnan(x)): x = 0.5; ab.add(r)
            sc[r] = float(x)
    s = pd.Series(sc)
    miss = rows.index.difference(s.index)
    assert len(miss) == 0, (f, len(miss))
    return s.reindex(rows.index).values.astype(float), len(ab & set(rows.index))


def read_pred(f, rows, test_only):
    assert "lcb" not in os.path.basename(f)
    p = pd.read_parquet(f)
    p = p[p.benchmark.isin(B3)]
    if test_only: p = p[p.split == "test"]
    p.index = [rq1.rid(*x) for x in p[["benchmark", "model", "task_id", "sol_idx"]].values]
    assert p.index.is_unique
    p = p.reindex(rows.index)
    assert p.score.notna().all(), f"{f}: missing rows"
    assert (p.label_full.values == rows.label_full.values).all(), f"{f}: label mismatch"
    assert (p.crashed.values.astype(int) == rows.crashed.values.astype(int)).all(), f"{f}: crashed mismatch"
    return p


def fast_auc_within(S, y, cellidx):
    num = np.zeros(S.shape[0]); den = 0.0
    for ix in cellidx:
        yy = y[ix]; n1 = yy.sum(); n0 = len(yy) - n1
        if n1 == 0 or n0 == 0: continue
        rk = rankdata(S[:, ix], axis=1)
        a = (rk[:, yy == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
        num += a * len(ix); den += len(ix)
    return num / den if den else np.full(S.shape[0], np.nan)


def all_metrics(S, y, cr, cell, bench, pid, crash_row):
    V = S.shape[0]; out = np.full((V, len(MCOLS)), np.nan)
    sil = cr == 0
    for bi, b in enumerate(B3):
        kb = bench == b; ks = kb & sil
        for v in range(V):
            out[v, MI[("somers", b)]] = rq1.somers_prob(S[v, kb], y[kb], pid[kb])
            out[v, MI[("somers_sil", b)]] = rq1.somers_prob(S[v, ks], y[ks], pid[ks])
            out[v, MI[("tau", b)]] = rq1.tau_prob(S[v, kb], y[kb], pid[kb])
            out[v, MI[("tau_sil", b)]] = rq1.tau_prob(S[v, ks], y[ks], pid[ks])
        if crash_row is not None: out[crash_row, MI[("tau_sil", b)]] = 0.0
    ncell = cell.max() + 1
    all_ix = np.arange(len(y)); sil_ix = np.flatnonzero(sil)
    out[:, MI[("auc_w", "pooled")]] = fast_auc_within(S, y, [all_ix[cell == c] for c in range(ncell)])
    out[:, MI[("auc_sil_w", "pooled")]] = fast_auc_within(S, y, [sil_ix[cell[sil_ix] == c] for c in range(ncell)])
    return out


_G = {}


def _rep(ss):
    g = _G; rng = np.random.default_rng(ss)
    pick = np.concatenate([rng.choice(u, len(u), replace=True) for u in g["groups"]])
    ix = np.concatenate([g["rows_of"][p] for p in pick])
    npid = np.repeat(np.arange(len(pick)), g["nrow"][pick])
    return all_metrics(g["S"][:, ix], g["y"][ix], g["cr"][ix], g["cell"][ix], g["bench"][ix], npid, g["crash_row"])


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p, kind="stable"); m = len(p); adj = np.empty(m); run = 0.0
    for i, idx in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[idx])); adj[idx] = run
    return adj


def comparisons():
    C = []
    F1 = [("ICT-Eval", "No-trace"), ("All-tests", "No-trace")]
    C += [("F1", a, b, None) for a, b in F1]
    F2 = [("gated ICT-Eval", "gated No-trace"), ("gated ICT-Eval", CRASH), ("gated No-trace", CRASH),
          ("ICT-Eval", "gated No-trace")]
    C += [("F2", a, b, None) for a, b in F2]
    for j in JKEYS:
        for fw in FWK:
            C += [("F3", jname(fw, j, "trace"), jname(fw, j, "base"), None),
                  ("F3", jname(fw, j, "inputs"), jname(fw, j, "base"), None),
                  ("F3", jname(fw, j, "trace"), "gated " + jname(fw, j, "base"), None)]
    for a in ["ICT-Eval", "No-trace"]:
        for j in JKEYS:
            for fw in FWK:
                for ev in EVS:
                    C.append(("F4", a, jname(fw, j, ev), ["somers_sil", "tau_sil", "auc_sil_w"]))
    return C


def analyse(pop, pi, rows, methods, B, workers, log):
    y = rows.label_full.values.astype(int); cr = rows.crashed.values.astype(int); bench = rows.benchmark.values
    lab = (rows.benchmark + "|" + rows.task_id).values
    ulab, pid = np.unique(lab, return_inverse=True)
    cells = sorted(set(rows.benchmark + "|" + rows.model)); assert len(cells) == 9
    cell = np.array([cells.index(c) for c in (rows.benchmark + "|" + rows.model).values])
    keys = [(n, s) for n, d in methods.items() for s in d]
    S = np.vstack([methods[n][s] for n, s in keys]); assert not np.isnan(S).any()
    crash_row = keys.index((CRASH, None))
    point = all_metrics(S, y, cr, cell, bench, pid, crash_row)
    for v in range(len(keys)):
        m = rq1.metrics(S[v], y, pid, cr, cell)
        assert abs(m["auc_w"] - point[v, MI[("auc_w", "pooled")]]) < 1e-12, keys[v]
        assert abs(m["auc_sil_w"] - point[v, MI[("auc_sil_w", "pooled")]]) < 1e-12, keys[v]
    rows_of = [np.flatnonzero(pid == i) for i in range(len(ulab))]
    pb = np.array([l.split("|")[0] for l in ulab])
    groups = [np.flatnonzero(pb == b) for b in B3]
    _G.clear(); _G.update(S=S, y=y, cr=cr, cell=cell, bench=bench, groups=groups, rows_of=rows_of,
                          nrow=np.array([len(r) for r in rows_of]), crash_row=crash_row)
    t0 = time.time()
    kids = np.random.SeedSequence([SEED, pi]).spawn(B)
    with mp.get_context("fork").Pool(workers) as pool:
        reps = np.stack(pool.map(_rep, kids, chunksize=max(1, B // (workers * 8))))
    log.append(f"[{pop}] bootstrap B={B}, V={len(keys)} score vectors: {time.time() - t0:.0f}s")
    kidx = {k: i for i, k in enumerate(keys)}

    def seeds_of(n): return [s for (m, s) in keys if m == n]

    out, seedrows = [], []
    for (n, s), i in kidx.items():
        for mi, (met, b) in enumerate(MCOLS):
            seedrows.append(dict(pop=pop, kind="method", name=n, seed=s, metric=met, bench=b, value=point[i, mi]))
    for fam, a, b_, mets in comparisons():
        sa, sb = seeds_of(a), seeds_of(b_)
        if not sa or not sb: log.append(f"[{pop}] SKIP {fam} {a} - {b_}: method missing"); continue
        if sa != [None] and sb != [None]:
            common = sorted(set(sa) & set(sb)); ia = [kidx[(a, s)] for s in common]; ib = [kidx[(b_, s)] for s in common]
        else:
            common = sa if sa != [None] else sb
            ia = [kidx[(a, s)] for s in sa]; ib = [kidx[(b_, s)] for s in sb]
        for mi, (met, bn) in enumerate(MCOLS):
            if mets is not None and met not in mets: continue
            av, bv = point[ia, mi], point[ib, mi]
            if len(ia) == len(ib): per_seed = av - bv
            else: per_seed = av - bv.mean() if len(ia) > 1 else av.mean() - bv
            d = reps[:, ia, mi].mean(1) - reps[:, ib, mi].mean(1); d = d[~np.isnan(d)]
            diff = float(av.mean() - bv.mean())
            out.append(dict(pop=pop, family=fam, comparison=f"{a} - {b_}", a=a, b=b_, metric=met, bench=bn,
                            seeds=",".join(str(x) for x in common if x is not None) or "-", n_seeds=len(per_seed),
                            a_value=float(av.mean()), b_value=float(bv.mean()), diff=diff,
                            sd_seeds=float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else np.nan,
                            lo=float(np.percentile(d, 2.5)) if len(d) else np.nan,
                            hi=float(np.percentile(d, 97.5)) if len(d) else np.nan,
                            p=float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))) if len(d) else np.nan,
                            B=B, B_valid=len(d), ci_estimable=bool(len(d) >= 0.95 * B),
                            n_rows=len(y), n_prob=len(ulab), n_sil=int((cr == 0).sum())))
            if common != [None]:
                for s, x in zip(common, per_seed):
                    seedrows.append(dict(pop=pop, kind="comparison", name=f"{a} - {b_}", family=fam, seed=s,
                                         metric=met, bench=bn, value=float(x)))
    df = pd.DataFrame(out)
    df["p_holm"] = np.nan
    for _, g in df[df.p.notna()].groupby(["pop", "family", "metric", "bench"]):
        df.loc[g.index, "p_holm"] = holm(g.p.values)
    df["family_size"] = df.groupby(["pop", "family", "metric", "bench"]).p.transform("count")
    return df, pd.DataFrame(seedrows), point, keys


def build_methods(rows, pop, log):
    cr = rows.crashed.values.astype(float); M = {}
    for name, v in VARS.items():
        d = {}
        if pop == "OOF":
            for f in sorted(glob.glob(f"{TB}/{v}/kfold5/oof_seed*.parquet")):
                s = int(re.search(r"oof_seed(\d+)\.parquet$", f).group(1))
                p = read_pred(f, rows, False); d[s] = p.score.values.astype(float); d[("fold", s)] = p.fold.values
        else:
            for s in rq1.SEEDS:
                f = f"{TB}/{v}/preds_seed{s}.parquet"
                if os.path.exists(f): d[s] = read_pred(f, rows, True).score.values.astype(float)
        folds = {k: d.pop(k) for k in list(d) if isinstance(k, tuple)}
        if folds: M.setdefault("__folds__", {}).update({(name, k[1]): f for k, f in folds.items()})
        if d: M[name] = d; log.append(f"[{pop}] {name}: seeds {sorted(d)}")
        else: log.append(f"[{pop}] {name}: MISSING")
    fl = M.pop("__folds__", {})
    lv = [n for n in VARS if n in M]
    common = sorted(set.intersection(*[set(M[n]) for n in lv])) if lv else []
    assert common, f"{pop}: no seed common to all learned variants"
    for n in lv:
        dropped = sorted(set(M[n]) - set(common))
        if dropped: log.append(f"[{pop}] {n}: seeds {dropped} dropped (not available for all variants)")
        M[n] = {s: M[n][s] for s in common}
    fl = {k: f for k, f in fl.items() if k[1] in common}
    log.append(f"[{pop}] SEED SET used for all learned variants (all families): {common}")
    ref = fl.get(("ICT-Eval", 42))
    for k, f in fl.items():
        assert (f == ref).all(), f"fold assignment differs: {k}"
    if fl: log.append(f"[{pop}] fold assignments identical across {sorted(fl)}")
    for n in ["ICT-Eval", "No-trace"]:
        if n in M: M["gated " + n] = {s: gate(x, cr) for s, x in M[n].items()}
    M[CRASH] = {None: 1.0 - cr}
    for j in JKEYS:
        for fw in FWK:
            for ev, cond in EVS.items():
                s, nab = load_judge(rows, fw, j, cond)
                M[jname(fw, j, ev)] = {None: s}
                if pop == "OOF": log.append(f"[{pop}] {jname(fw, j, ev)}: abstentions={nab}")
            M["gated " + jname(fw, j, "base")] = {None: gate(M[jname(fw, j, "base")][None], cr)}
    return M


def gate_audit(rows, M, pop, log):
    cr = rows.crashed.values.astype(int)
    for n, d in M.items():
        if not n.startswith("gated "): continue
        for s, g in d.items():
            top_crash = g[cr == 1].max(); n_below = int((g[cr == 0] <= top_crash).sum())
            assert n_below == 0, f"{pop} {n} seed {s}: {n_below} non-crashing rows score <= max crashed gated score"
    log.append(f"[{pop}] GATE CHECK OK: no crashed row outranks or ties a non-crashing row (all gated scores, all seeds)")


def sanity(df, point, keys, rows, pop, log):
    def pv(n, met, b, s=None):
        i = keys.index((n, s)); return point[i, MCOLS.index((met, b))]
    chk = []
    if pop == "OOF":
        assert len(rows) == 5010 and rows.task_id.groupby(rows.benchmark).nunique().sum() == 1670
        chk += [(("ICT-Eval", "auc_w", "pooled", 42), 0.693), (("ICT-Eval", "tau", "HumanEvalPlus", 42), 0.121),
                (("ICT-Eval", "tau", "MBPP", 42), 0.270), (("ICT-Eval", "tau", "BigCodeBench", 42), 0.292)]
        chk += [((CRASH, "tau", "HumanEvalPlus", None), 0.339), ((CRASH, "tau", "MBPP", None), 0.462),
                ((CRASH, "tau", "BigCodeBench", None), 0.419), ((CRASH, "auc_w", "pooled", None), 0.668),
                ((jname("vanilla", "DeepSeek", "base"), "auc_w", "pooled", None), 0.662)]
        chk += [((CRASH, "somers", b, None), v) for b, v in zip(B3, [0.195, 0.342, 0.379])]
        chk += [(("ICT-Eval", "somers", b, 42), v) for b, v in zip(B3, [0.153, 0.327, 0.346])]
    else:
        assert len(rows) == 507 and rows.task_id.groupby(rows.benchmark).nunique().sum() == 169
    for (n, met, b, s), ref in chk:
        v = pv(n, met, b, s); ok = abs(v - ref) <= 0.002
        log.append(f"[{pop}] SANITY {n} {met} {b} seed={s}: {v:.4f} (expected {ref:.3f}) {'OK' if ok else 'FAIL'}")
        assert ok, (n, met, b, v, ref)
    log.append(f"[{pop}] SANITY rows={len(rows)} problems={rows.task_id.groupby(rows.benchmark).nunique().sum()} OK")


def fmt_p(p, B): return "" if p != p else rq1.fmt_p(p, B)


def write_summary(out):
    L = pd.read_csv(f"{out}/rq2_long.csv"); S = pd.read_csv(f"{out}/rq2_seeds.csv")
    md = ["# RQ2 summary (generated from rq2_long.csv / rq2_seeds.csv by rq2.py; no hand-typed numbers)", "",
          "Cell = diff [95% CI]; * Holm p < .05 (within population x family x metric x benchmark); "
          "n.e. = CI not estimable (< 95% valid replicates). a / b = point values of both sides. "
          "somers (primary) / tau are per benchmark; auc_w/auc_sil_w pooled over the 9 benchmark x generator cells.", ""]
    def g(c, m, b, pop="OOF"):
        r = L[(L["pop"] == pop) & (L.comparison == c) & (L.metric == m) & (L.bench == b)].iloc[0]
        return f"{r['diff']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]" + ("*" if r.p_holm < .05 else "")
    G = "gated ICT-Eval - gated No-trace"
    md += ["## Results in one paragraph (OOF, primary)", "",
           f"Traces help the learned model on their own (ICT-Eval - No-trace, Somers' D HE+ {g('ICT-Eval - No-trace','somers','HumanEvalPlus')}, "
           f"MBPP {g('ICT-Eval - No-trace','somers','MBPP')}, BCB {g('ICT-Eval - No-trace','somers','BigCodeBench')}; "
           f"auc_w {g('ICT-Eval - No-trace','auc_w','pooled')}), but there is **no detectable gain from traces beyond the crash bit**: "
           f"{G}, Somers' D HE+ {g(G,'somers','HumanEvalPlus')}, MBPP {g(G,'somers','MBPP')}, BCB {g(G,'somers','BigCodeBench')}; "
           f"auc_w {g(G,'auc_w','pooled')}. Equivalence is supported only on BigCodeBench (see analysis/power_out for bounds and "
           "MDE); HumanEval+ is inconclusive (164 problems) and MBPP+ under-powered. Do not write that traces add 'nothing'.", ""]
    for pop in ["OOF", "TEST"]:
        P = L[L["pop"] == pop]
        if P.empty: continue
        md += [f"## {pop}" + (" (primary)" if pop == "OOF" else " (supplementary; DESCRIPTIVE ONLY: seed-split, mean over seeds, ± sd; HE+ has 17 problems, its stars are not evidence)"), ""]
        sd_ = P[P.family.isin(["F1", "F2"])].drop_duplicates("comparison")
        md.append(f"Rows = {P.n_rows.iloc[0]}, problems = {P.n_prob.iloc[0]}, non-crashing rows = {P.n_sil.iloc[0]}, "
                  f"B = {P.B.iloc[0]}. Seeds per F1/F2 comparison: " + "; ".join(f"{c}: {s}" for c, s in zip(sd_.comparison, sd_.seeds)))
        md.append("")
        for fam in ["F1", "F2", "F3", "F4"]:
            F = P[P.family == fam]
            if F.empty: continue
            md += [f"### {fam}", ""]
            F = F.assign(col=F.metric + " " + F.bench.map(lambda b: BS.get(b, b)))
            cols = [c for c in [f"{m} {BS.get(b, b)}" for m, b in MCOLS] if c in set(F.col)]

            def cell(r):
                sd = f" ±{r.sd_seeds:.3f}" if pop == "TEST" and r.sd_seeds == r.sd_seeds else ""
                ci = "n.e." if not r.ci_estimable else f"[{r.lo:+.3f},{r.hi:+.3f}]"
                return f"{r['diff']:+.3f}{sd} {ci}{'*' if r.p_holm < .05 else ''} ({r.a_value:.3f}/{r.b_value:.3f})"
            F = F.assign(txt=[cell(r) for _, r in F.iterrows()])
            w = F.pivot(index="comparison", columns="col", values="txt")[cols]
            w = w.loc[list(dict.fromkeys(F.comparison))]
            md += ["| comparison | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
            md += [f"| {i} | " + " | ".join(str(x) for x in r.values) + " |" for i, r in w.iterrows()]
            md += [""]
            ns = (F.p_holm < .05).sum()
            md += [f"{fam}: {ns} of {len(F)} tests Holm-significant; min Holm p = "
                   f"{fmt_p(F.p_holm.min(), int(F.B.iloc[0]))}.", ""]
    md += ["## Per-seed point estimates (comparisons with seeded methods, F1/F2)", ""]
    T = S[(S.kind == "comparison") & S.family.isin(["F1", "F2"])]
    if not T.empty:
        T = T.assign(col=T.metric + " " + T.bench.map(lambda b: BS.get(b, b)))
        w = T.pivot_table(index=["pop", "name", "seed"], columns="col", values="value")
        w = w[[c for c in [f"{m} {BS.get(b, b)}" for m, b in MCOLS] if c in w.columns]].round(3)
        md += ["| pop | comparison | seed | " + " | ".join(w.columns) + " |", "|" + "---|" * (len(w.columns) + 3)]
        md += [f"| {i[0]} | {i[1]} | {int(i[2])} | " + " | ".join(f"{x:+.3f}" for x in r.values) + " |" for i, r in w.iterrows()]
    open(f"{out}/summary.md", "w").write("\n".join(md) + "\n")


README = """# RQ2: do execution traces add anything?  (generated by analysis/rq2.py)

## Design
* Primary population **OOF**: all 5,010 rows (1,670 problems) of HumanEval+, MBPP, BigCodeBench. Learned models
  (ICT-Eval = code+traces, No-trace = same model without traces, All-tests = traces of all tests) are scored out of
  fold (5-fold by task; fold assignment asserted identical across variants). Seed set: within a population ONE seed set
  is used for every learned variant in every family, namely the seeds for which ALL of orig / notrace / alltests
  have files (logged as "SEED SET"); each method is averaged over that set inside every bootstrap replicate, so a
  method's value is identical in every row where it appears. Per-seed point estimates are in `rq2_seeds.csv`.
* Supplementary population **TEST**: 507 test-split rows (169 problems), learned models from the seed-split runs
  (seeds 42/43/44): point = mean over seeds, `sd_seeds` = sd of the per-seed differences.
* LiveCodeBench is sealed (other RQ): not loaded beyond rq1.load_rows(), which drops it immediately; judge-JSON LCB
  blocks are skipped; `lcb_seed*.parquet` files are never opened.
* Judges: 27 configs = 3 scaffolds x 3 backbones x {base, inputs, trace}; extraction as rq1.judge_scores
  (abstentions -> 0.5; counts in the log).
* Crash detector = 1 - crashed. Crash gate (strict lexicographic, also for per-problem means): gate(s) = (1-crashed)*K + s, K = 10*(range(s)+1).
* Metrics: **somers (primary problem-level metric)** = Somers' D(x|y) of per-problem mean score vs pass fraction
  (rq1.somers_prob: same per-problem means, rounded to 1e-9, as tau_prob; D = (C - D_disc)/(N - T_y), computed as
  tau_b * sqrt((N - T_x)/(N - T_y)); constant predictor -> 0), per benchmark; somers_sil = same on non-crashing rows.
  Why primary: the denominator counts only problem pairs untied in the label, so it is identical for every
  predictor and ties in the predictor are not rewarded. tau_b's tie correction divides by sqrt(N - T_x) and so
  favours coarse predictors: the crash detector leaves 42-79% of problem pairs tied, and a strict refinement of the
  crash ordering (e.g. the lexicographic gate) can get a LOWER tau_b although it orders every crash-tied pair the
  same or better. DISCLOSURE: Somers' D was made primary on 22 Nov 2026, after the tau_b results were known, when the
  tie bias was found through the crash-gating check; both metrics are reported everywhere.
  tau (secondary) = Kendall tau-b of per-problem mean score vs pass fraction (rq1.tau_prob), per benchmark; tau_sil =
  same on non-crashing rows; auc_w = n-weighted mean AUROC within the 9 benchmark x generator cells
  (rq1.auc_within); auc_sil_w = same on non-crashing rows.
* Inference: paired problem bootstrap (problems resampled within benchmark; all methods on the same resample),
  B = 10,000, SeedSequence([20261121, pop_index]).spawn(B) (one independent child per replicate). Percentile 95% CI;
  two-sided p = min(1, 2 min(P(d<=0), P(d>=0))); p = 0 is reported as < 1/B. `B_valid` = replicates with a
  defined difference; CI flagged not estimable if B_valid < 95% of B.
* Holm correction within population x family x metric x benchmark (`family_size` column).
* B_valid: all OOF CIs use 10,000 valid replicates; on TEST 187 CIs rest on 95-99.9% valid replicates (min 9,552),
  i.e. they are conditional on the predictor not being constant in the resample.

## Families
* **F1** trace contribution in the learned model: ICT-Eval - No-trace; All-tests - No-trace.
* **F2** crash-gated: gated ICT-Eval - gated No-trace; gated ICT-Eval - crash detector; gated No-trace - crash
  detector; ICT-Eval - gated No-trace (does ICT-Eval beat code-only + crash bit?).
* **F3** judges (9 backbone x scaffold): trace - base; inputs - base; trace - gated base (27 tests per cell).
* **F4** silent failures (somers_sil, tau_sil, auc_sil_w only): ICT-Eval - each of 27 judge configs and No-trace - each of 27
  judge configs, one Holm family of 54 tests per metric x benchmark (conservative; split by left-hand side if
  preferred: the raw p are in the CSV).

## Caveats
* On non-crashing rows the gate is a monotone transform (s + const), so every gated score has the same
  auc_sil_w / somers_sil / tau_sil as its ungated version; F2/F3 differences on the *_sil metrics therefore reduce to the
  ungated comparison (e.g. gated ICT-Eval - gated No-trace == ICT-Eval - No-trace on *_sil; trace - gated base ==
  trace - base on *_sil). The gate only changes the all-rows metrics (somers, tau, auc_w).
* Gate definition (decided 22 Nov, before audit): strict lexicographic (crash bit first, then s), i.e. "the crash
  detector with ties broken by the predictor". This is the strongest crash + predictor combination. An earlier draft used s*(1-crashed)+1e-6*s, which let crashed rows outrank non-crashing rows scored 0
  (binary judge verdicts) and understated gated judges by up to ~0.04 auc_w; superseded.
* Crash detector on non-crashing rows is constant: its auc_sil_w is 0.5, its somers_sil is 0 by definition, and its
  tau_sil is undefined, set to 0 (chance) as in rq1.
* somers / tau on non-crashing rows pooled across benchmarks would largely rank benchmark base rates; they are
  therefore reported per benchmark only, and AUROC is pooled only within benchmark x generator cells.
* tau_sil uses per-problem means over the problem's non-crashing solutions only (1-3 per problem; problems with no
  non-crashing solution drop out), so tau_sil is computed on fewer, noisier problems than tau.
* Bootstrap resamples problems; the OOF predictions themselves (fold training) are not re-fitted, so CIs do not
  include training variance beyond the seeds available.
* The F1 No-trace and ICT-Eval models share folds, features other than traces, and hyper-parameters (as configured
  in trace_budget); the comparison is between two trained models, not an ablation inside one fitted model.

## Files
* `rq2_long.csv`: one row per pop x family x comparison x metric x bench (diff, CI, p, Holm p, B_valid, a/b values).
* `rq2_seeds.csv`: per-seed point values of every method and per-seed differences of seeded comparisons.
* `summary.md`: tables generated from the two CSVs.
* `rq2_log.txt`: inputs, abstentions, sanity checks, gate audit, timings.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--B", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    B = a.B or (200 if a.smoke else 10000); workers = min(a.workers, 8)
    out = a.out if not a.smoke else os.path.join(a.out, "smoke")
    os.makedirs(out, exist_ok=True)
    log = [f"rq2.py {'SMOKE' if a.smoke else 'FULL'} B={B} workers={workers} started {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}"]
    rows = rq1.load_rows(); rows = rows[rows.benchmark.isin(B3)].copy()
    assert set(rows.benchmark) == set(B3) and len(rows) == 5010
    res, seeds = [], []
    for pi, (pop, R0) in enumerate([("OOF", rows), ("TEST", rows[rows.split == "test"])]):
        M = build_methods(R0, pop, log)
        gate_audit(R0, M, pop, log)
        df, sd, point, keys = analyse(pop, pi, R0, M, B, workers, log)
        sanity(df, point, keys, R0, pop, log)
        bad = df[~df.ci_estimable]
        if len(bad): log.append(f"[{pop}] CI not estimable: {len(bad)} tests: " + "; ".join(f"{c}/{m}/{b}" for c, m, b in bad[["comparison", "metric", "bench"]].values[:10]))
        res.append(df); seeds.append(sd)
    df = pd.concat(res, ignore_index=True)
    df["p_str"] = [fmt_p(p, B) for p in df.p]; df["p_holm_str"] = [fmt_p(p, B) for p in df.p_holm]
    df.to_csv(f"{out}/rq2_long.csv", index=False)
    pd.concat(seeds, ignore_index=True).to_csv(f"{out}/rq2_seeds.csv", index=False)
    open(f"{out}/README.md", "w").write(README)
    write_summary(out)
    log.append(f"finished {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}; {len(df)} tests")
    open(f"{out}/rq2_log.txt", "w").write("\n".join(log) + "\n"); print("\n".join(log))


if __name__ == "__main__":
    main()
