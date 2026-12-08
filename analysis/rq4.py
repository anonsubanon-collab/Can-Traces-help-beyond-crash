import itertools, json, os, sys
import multiprocessing as mp
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rq1

OUT = f"{rq1.REPO}/out/rq4"
B3 = rq1.BENCH
JUDGES = ["DeepSeek", "Qwen", "Llama"]
FWS = ["vanilla", "codejudge", "icescore"]
EVS = {"base": "", "inputs": "_inputs", "trace": "_trace"}
FACTORS = {"backbone": JUDGES, "scaffold": FWS, "evidence": list(EVS)}
B_BOOT, SEED = 2000, 20261121
CONFIGS = list(itertools.product(JUDGES, FWS, EVS))


def load(rows, fw, j, cond):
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
    assert set(rows.index) <= set(s.index), (f, len(set(rows.index) - set(s.index)))
    s = s.reindex(rows.index)
    return s.values.astype(float), f, len(ab & set(rows.index))


def fast_auc_within(S, y, cellidx):
    num = np.zeros(S.shape[0]); den = 0.0
    for ix in cellidx:
        yy = y[ix]; n1 = yy.sum(); n0 = len(yy) - n1
        if n1 == 0 or n0 == 0: continue
        rk = rankdata(S[:, ix], axis=1)
        a = (rk[:, yy == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
        num += a * len(ix); den += len(ix)
    return num / den if den else np.full(S.shape[0], np.nan)


_G = {}


def _rep(ss):
    g = _G; rng = np.random.default_rng(ss)
    pick = np.concatenate([rng.choice(u, len(u), replace=True) for u in g["groups"]])
    ix = np.concatenate([g["rows_of"][p] for p in pick])
    S, y, ce, cr = g["S"][:, ix], g["y"][ix], g["cell"][ix], g["cr"][ix]
    out = {}
    for tag, k in [("auc_w", np.ones(len(ix), bool)), ("auc_sil_w", cr == 0)]:
        kk = np.flatnonzero(k)
        cellidx = [kk[ce[kk] == c] for c in range(9)]
        out[tag] = fast_auc_within(S, y, cellidx)
    return out


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m)
    run = 0.0
    for i, idx in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[idx])); adj[idx] = run
    return adj


def rank_biserial(d):
    d = d[d != 0]
    if len(d) == 0: return np.nan
    r = rankdata(np.abs(d)); wp = r[d > 0].sum(); wm = r[d < 0].sum()
    return (wp - wm) / (wp + wm)


def anova_ss(df, yname, factors):
    d = df.dropna(subset=[yname]); yv = d[yname].values

    def rss(fs):
        X = [np.ones(len(d))]
        for f in fs:
            lv = sorted(d[f].unique())
            X += [(d[f] == l).values.astype(float) for l in lv[1:]]
        X = np.column_stack(X); beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
        return float(((yv - X @ beta) ** 2).sum()), X.shape[1]

    rss_full, p_full = rss(factors); sst = float(((yv - yv.mean()) ** 2).sum())
    out = []
    for f in factors:
        r, p = rss([g for g in factors if g != f]); ss = r - rss_full
        out.append(dict(metric=yname, term=f, df=p_full - p, ss_type2=ss, share_of_total_ss=ss / sst,
                        partial_eta2=ss / (ss + rss_full)))
    out.append(dict(metric=yname, term="residual", df=len(d) - p_full, ss_type2=rss_full,
                    share_of_total_ss=rss_full / sst, partial_eta2=np.nan))
    out.append(dict(metric=yname, term="total", df=len(d) - 1, ss_type2=sst, share_of_total_ss=1.0, partial_eta2=np.nan))
    for o in out: o["n_obs"] = len(d)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = rq1.load_rows(); rows = rows[rows.benchmark.isin(B3)].copy()
    assert len(rows) == 5010, len(rows)
    assert set(rows.benchmark) == set(B3)
    y = rows.label_full.values.astype(int); cr = rows.crashed.values.astype(int)
    bench = rows.benchmark.values
    pid = pd.factorize(rows.benchmark + "|" + rows.task_id)[0]
    cell_lab = (rows.benchmark + "|" + rows.model).values
    cells = sorted(set(cell_lab)); assert len(cells) == 9
    cell = np.array([cells.index(c) for c in cell_lab])

    S = np.zeros((27, len(rows))); recs = []; cellrecs = []
    for i, (j, fw, ev) in enumerate(CONFIGS):
        s, f, nab = load(rows, fw, j, EVS[ev]); assert not np.isnan(s).any()
        S[i] = s
        k = cr == 0
        rec = dict(backbone=j, scaffold=fw, evidence=ev, config=f"{rq1.FW[fw]} ({j}) [{ev}]", file=os.path.basename(f),
                   n_rows=len(s), abstentions=nab,
                   auc_w=rq1.auc_within(s, y, cell), auc_sil_w=rq1.auc_within(s[k], y[k], cell[k]))
        for b in B3:
            kb = bench == b; rec[f"tau_{b}"] = rq1.tau_prob(s[kb], y[kb], pid[kb])
        for c in range(9):
            kc = cell == c; kcs = kc & k
            cellrecs.append(dict(backbone=j, scaffold=fw, evidence=ev, cell=cells[c], auc=rq1.auc(s[kc], y[kc]),
                                 auc_sil=rq1.auc(s[kcs], y[kcs]), n=int(kc.sum()), n_sil=int(kcs.sum())))
            rec[f"auc_{cells[c]}"] = cellrecs[-1]["auc"]; rec[f"auc_sil_{cells[c]}"] = cellrecs[-1]["auc_sil"]
        recs.append(rec)
    cfg = pd.DataFrame(recs); cdf = pd.DataFrame(cellrecs)
    cfg["tau_mean3"] = cfg[[f"tau_{b}" for b in B3]].mean(1)

    fa = fast_auc_within(S, y, [np.flatnonzero(cell == c) for c in range(9)])
    assert np.allclose(fa, cfg.auc_w.values, atol=1e-10), np.abs(fa - cfg.auc_w.values).max()
    known = {("vanilla", "DeepSeek"): 0.662, ("vanilla", "Llama"): 0.525, ("codejudge", "Qwen"): 0.580}
    for (fw, j), v in known.items():
        got = cfg[(cfg.scaffold == fw) & (cfg.backbone == j) & (cfg.evidence == "base")].auc_w.iloc[0]
        assert abs(got - v) <= 0.002, (fw, j, got, v)
        print(f"sanity OK: {fw}/{j}/base auc_w={got:.4f} (expected {v})")
    cfg.to_csv(f"{OUT}/configs.csv", index=False); cdf.to_csv(f"{OUT}/cells_long.csv", index=False)

    tl = cfg.melt(id_vars=["backbone", "scaffold", "evidence"], value_vars=[f"tau_{b}" for b in B3],
                  var_name="bench", value_name="tau")

    wrows = []
    for metric, data, unit, val in [("cell_auc", cdf, "cell", "auc"), ("cell_auc_sil", cdf, "cell", "auc_sil"),
                                    ("bench_tau", tl, "bench", "tau")]:
        for F, levels in FACTORS.items():
            others = [g for g in FACTORS if g != F]
            for a, b in itertools.combinations(levels, 2):
                A = data[data[F] == a].set_index(others + [unit])[val]
                Bv = data[data[F] == b].set_index(others + [unit])[val]
                A, Bv = A.align(Bv, join="inner"); d = (A - Bv).values; d = d[~np.isnan(d)]
                stat, p = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
                wrows.append(dict(metric=metric, factor=F, level_a=a, level_b=b, n_pairs=len(d),
                                  n_nonzero=int((d != 0).sum()), median_diff=float(np.median(d)), mean_diff=float(d.mean()),
                                  frac_a_better=float((d > 0).mean()), W=float(stat), p=float(p), rank_biserial=rank_biserial(d)))
    wdf = pd.DataFrame(wrows); wdf["p_holm"] = np.nan
    for m, g in wdf.groupby("metric"): wdf.loc[g.index, "p_holm"] = holm(g.p.values)
    wdf.to_csv(f"{OUT}/wilcoxon.csv", index=False)

    crows = []
    for metric in ["auc_w", "auc_sil_w", "tau_mean3"]:
        for F, levels in FACTORS.items():
            others = [g for g in FACTORS if g != F]
            for a, b in itertools.combinations(levels, 2):
                A = cfg[cfg[F] == a].set_index(others)[metric]; Bv = cfg[cfg[F] == b].set_index(others)[metric]
                A, Bv = A.align(Bv, join="inner"); d = (A - Bv).values
                stat, p = wilcoxon(d, zero_method="wilcox", alternative="two-sided", method="exact")
                crows.append(dict(metric=metric, factor=F, level_a=a, level_b=b, n_pairs=len(d), n_nonzero=int((d != 0).sum()),
                                  n_a_better=int((d > 0).sum()), mean_diff=float(d.mean()), median_diff=float(np.median(d)),
                                  min_diff=float(d.min()), max_diff=float(d.max()), W=float(stat), p=float(p),
                                  rank_biserial=rank_biserial(d)))
    cpd = pd.DataFrame(crows); cpd["p_holm"] = np.nan
    for m, g in cpd.groupby("metric"): cpd.loc[g.index, "p_holm"] = holm(g.p.values)
    cpd.to_csv(f"{OUT}/configpair_wilcoxon.csv", index=False)
    irows = []
    for yname in ["auc", "auc_sil"]:
        d0 = cdf.dropna(subset=[yname]).copy(); fac = list(FACTORS) + ["cell"]
        X0 = pd.get_dummies(d0[fac].astype(str), drop_first=True).astype(float).values
        X0 = np.column_stack([np.ones(len(d0)), X0]); yy = d0[yname].values
        rss0 = np.sum((yy - X0 @ np.linalg.lstsq(X0, yy, rcond=None)[0]) ** 2); tss = np.sum((yy - yy.mean()) ** 2)
        for f1, f2 in itertools.combinations(fac, 2):
            inter = pd.get_dummies((d0[f1].astype(str) + "x" + d0[f2].astype(str)), drop_first=True).astype(float).values
            X1 = np.column_stack([X0, inter])
            rss1 = np.sum((yy - X1 @ np.linalg.lstsq(X1, yy, rcond=None)[0]) ** 2)
            irows.append(dict(metric=yname, term=f"{f1}x{f2}", share_of_total_ss=float((rss0 - rss1) / tss)))
    pd.DataFrame(irows).to_csv(f"{OUT}/interactions.csv", index=False)
    bxs = cfg.groupby(["backbone", "scaffold"]).auc_w.mean().unstack()
    bxs.to_csv(f"{OUT}/backbone_x_scaffold_auc_w.csv")

    vr = anova_ss(cdf, "auc", list(FACTORS) + ["cell"]) + anova_ss(cdf, "auc_sil", list(FACTORS) + ["cell"])
    vr += anova_ss(tl, "tau", list(FACTORS) + ["bench"])
    pd.DataFrame(vr).to_csv(f"{OUT}/variance.csv", index=False)

    ulab = np.unique(pid); rows_of = [np.flatnonzero(pid == p) for p in ulab]
    pb = np.array([bench[r[0]] for r in rows_of])
    groups = [np.flatnonzero(pb == b) for b in B3]
    _G.update(S=S, y=y, cell=cell, cr=cr, groups=groups, rows_of=rows_of)
    kids = np.random.SeedSequence(SEED).spawn(B_BOOT)
    with mp.get_context("fork").Pool(8) as pool:
        reps = pool.map(_rep, kids, chunksize=25)
    brows = []
    idx = {c: i for i, c in enumerate(CONFIGS)}
    for metric in ["auc_w", "auc_sil_w"]:
        R = np.array([r[metric] for r in reps])
        pt = cfg[metric].values
        for F, levels in FACTORS.items():
            fi = list(FACTORS).index(F)
            for a, b in itertools.combinations(levels, 2):
                ia, ib = [], []
                for c in CONFIGS:
                    if c[fi] != a: continue
                    c2 = list(c); c2[fi] = b; ia.append(idx[c]); ib.append(idx[tuple(c2)])
                dpt = float(np.mean(pt[ia] - pt[ib])); dd = (R[:, ia] - R[:, ib]).mean(1); dd = dd[~np.isnan(dd)]
                brows.append(dict(metric=metric, factor=F, level_a=a, level_b=b, n_matched_configs=len(ia),
                                  mean_diff=dpt, lo95=float(np.percentile(dd, 2.5)), hi95=float(np.percentile(dd, 97.5)),
                                  p_boot=float(min(1, 2 * min((dd <= 0).mean(), (dd >= 0).mean()))), B_valid=len(dd),
                                  B=B_BOOT, seed=SEED))
    bdf = pd.DataFrame(brows); bdf.to_csv(f"{OUT}/bootstrap.csv", index=False)
    write_summary()


def write_summary():
    cfg = pd.read_csv(f"{OUT}/configs.csv"); w = pd.read_csv(f"{OUT}/wilcoxon.csv")
    v = pd.read_csv(f"{OUT}/variance.csv"); b = pd.read_csv(f"{OUT}/bootstrap.csv")
    L = ["# RQ4 summary (generated by analysis/rq4.py from the CSVs in this directory)", "",
         f"Population: {int(cfg.n_rows.iloc[0])} rows (HumanEvalPlus, MBPP, BigCodeBench); 27 judge configs.", "",
         "## Configs (pooled within-cell AUROC, sorted)", "",
         "| config | auc_w | auc_sil_w | tau HE+ | tau MBPP | tau BCB | abstentions |", "|---|---|---|---|---|---|---|"]
    for _, r in cfg.sort_values("auc_w", ascending=False).iterrows():
        L.append(f"| {r.config} | {r.auc_w:.3f} | {r.auc_sil_w:.3f} | {r.tau_HumanEvalPlus:.3f} | {r.tau_MBPP:.3f} | "
                 f"{r.tau_BigCodeBench:.3f} | {int(r.abstentions)} |")
    c = pd.read_csv(f"{OUT}/configpair_wilcoxon.csv")
    for m in ["auc_w", "auc_sil_w", "tau_mean3"]:
        L += ["", f"## PRIMARY: config-pair Wilcoxon on {m} (9 matched config pairs, exact, two-sided); Holm over 9", "",
              "| factor | a vs b | a better | mean diff | range | p | p_holm |", "|---|---|---|---|---|---|---|"]
        for _, r in c[c.metric == m].iterrows():
            L.append(f"| {r.factor} | {r.level_a} vs {r.level_b} | {int(r.n_a_better)}/{int(r.n_pairs)} | {r.mean_diff:+.3f} | "
                     f"[{r.min_diff:+.3f}, {r.max_diff:+.3f}] | {r.p:.3g} | {r.p_holm:.3g} |")
    it = pd.read_csv(f"{OUT}/interactions.csv"); bxs = pd.read_csv(f"{OUT}/backbone_x_scaffold_auc_w.csv", index_col=0)
    L += ["", "## Two-way interactions (share of total SS added to the additive model)", "", "| metric | term | share |", "|---|---|---|"]
    L += [f"| {r.metric} | {r.term} | {r.share_of_total_ss:.3f} |" for _, r in it.iterrows()]
    L += ["", "## Backbone x scaffold: pooled within-cell AUROC, mean over evidence levels", "",
          "| backbone | " + " | ".join(bxs.columns) + " |", "|---" * (len(bxs.columns) + 1) + "|"]
    L += [f"| {i} | " + " | ".join(f"{v:.3f}" for v in r.values) + " |" for i, r in bxs.iterrows()]
    for m, title in [("cell_auc", "DESCRIPTIVE: cell AUROC, 81 non-independent pairs"), ("cell_auc_sil", "DESCRIPTIVE: non-crashing cell AUROC"),
                     ("bench_tau", "DESCRIPTIVE: per-benchmark tau, 27 pairs")]:
        L += ["", f"## Wilcoxon signed-rank ({title}); Holm over 9 tests", "",
              "| factor | a vs b | n | median diff | mean diff | r_rb | p | p_holm |", "|---|---|---|---|---|---|---|---|"]
        for _, r in w[w.metric == m].iterrows():
            L.append(f"| {r.factor} | {r.level_a} vs {r.level_b} | {int(r.n_pairs)} | {r.median_diff:+.3f} | {r.mean_diff:+.3f} | "
                     f"{r.rank_biserial:+.2f} | {r.p:.2g} | {r.p_holm:.2g} |")
    for m in ["auc", "auc_sil", "tau"]:
        L += ["", f"## Variance decomposition of {m} (additive model; type-II SS)", "",
              "| term | df | share of total SS | partial eta^2 |", "|---|---|---|---|"]
        for _, r in v[v.metric == m].iterrows():
            if r.term == "total": continue
            pe = "" if pd.isna(r.partial_eta2) else f"{r.partial_eta2:.3f}"
            L.append(f"| {r.term} | {int(r['df'])} | {r.share_of_total_ss:.3f} | {pe} |")
    L += ["", "## Paired problem bootstrap (mean over 9 matched configs of pooled within-cell AUROC diff)", "",
          "| metric | factor | a vs b | mean diff | 95% CI | p_boot |", "|---|---|---|---|---|---|"]
    for _, r in b.iterrows():
        L.append(f"| {r.metric} | {r.factor} | {r.level_a} vs {r.level_b} | {r.mean_diff:+.3f} | [{r.lo95:+.3f}, {r.hi95:+.3f}] | "
                 f"{('< 1/' + str(int(r.B_valid))) if r.p_boot == 0 else format(r.p_boot, '.3g')} |")
    open(f"{OUT}/summary.md", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--summary": write_summary()
    else: main()
