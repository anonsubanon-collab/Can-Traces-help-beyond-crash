import argparse, glob, json, os, re, sys, time
import multiprocessing as mp
import numpy as np, pandas as pd
from scipy.stats import kendalltau

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rq1, rq2

OUT = f"{rq1.REPO}/out/power"
B3 = rq1.BENCH; BS = {"HumanEvalPlus": "HE+", "MBPP": "MBPP+", "BigCodeBench": "BCB", "pooled_within": "pooled-within",
                      "pooled": "pooled (9 cells)"}
SEED = 20261121
Z = 1.645 + 0.842
VARS = {"ICT-Eval": "orig", "No-trace": "notrace", "All-tests": "alltests"}
CRASH, PRIOR = "Crash detector", "Prior (bench x gen pass rate)"
SESOI_AUC_CONV = 0.02
SESOI_SOMERS_CONV = 0.04
MCOLS = [("somers", b) for b in B3 + ["pooled_within"]] + [("auc_w", b) for b in B3 + ["pooled"]]
MI = {m: i for i, m in enumerate(MCOLS)}
COMPS = [("H0-1", "ICT-Eval", CRASH),
         ("RQ2", "ICT-Eval", "No-trace"),
         ("RQ2", "gated ICT-Eval", "gated No-trace"),
         ("RQ2", "All-tests", "No-trace"),
         ("RQ2", "gated All-tests", "gated No-trace"),
         ("context", "gated ICT-Eval", CRASH),
         ("SESOI-ref", CRASH, PRIOR)]


def load_rows():
    out = []
    for b in B3:
        for m in rq1.JUDGES:
            assert b != "LiveCodeBench"
            d = rq1.rich(b, m)
            out.append(d[d.coverage_r == 0.5][["benchmark", "model", "task_id", "sol_idx", "label_full", "crashed"]])
    d = pd.concat(out, ignore_index=True)
    d["row_id"] = [rq1.rid(*x) for x in d[["benchmark", "model", "task_id", "sol_idx"]].values]
    assert d.row_id.is_unique and len(d) == 5010, len(d)
    sp = json.load(open(f"{rq1.R}/baselines/splits.json"))
    d["split"] = [sp.get(b, {}).get(t, "heldout") for b, t in d[["benchmark", "task_id"]].values]
    return d.set_index("row_id")


def build_methods(rows, log):
    cr = rows.crashed.values.astype(float); M = {}; folds = {}
    for name, v in VARS.items():
        d = {}
        for f in sorted(glob.glob(f"{rq1.TB}/{v}/kfold5/oof_seed*.parquet")):
            s = int(re.search(r"oof_seed(\d+)\.parquet$", f).group(1))
            p = rq2.read_pred(f, rows, False); d[s] = p.score.values.astype(float); folds[(name, s)] = p.fold.values
        M[name] = d; log.append(f"{name}: OOF seeds available {sorted(d)}")
    ref = folds[("ICT-Eval", 42)]
    for k, f in folds.items(): assert (f == ref).all(), f"fold assignment differs {k}"
    log.append(f"fold assignments identical across {sorted(folds)}")
    common = sorted(set.intersection(*[set(M[n]) for n in VARS]))
    log.append(f"PRIMARY SEED SET (available for all three variants, rq2 rule): {common}")
    for n in VARS: M["gated " + n] = {s: rq2.gate(x, cr) for s, x in M[n].items()}
    M[CRASH] = {None: 1.0 - cr}
    pr = rq1.priors(rows.assign(exposed_pass_frac=0.0)).reindex(rows.index).values.astype(float)
    assert not np.isnan(pr).any(); M[PRIOR] = {None: pr}
    for n, d in M.items():
        if not n.startswith("gated "): continue
        for s, g in d.items():
            assert (g[cr == 0] > g[cr == 1].max()).all(), (n, s)
    log.append("GATE CHECK OK: every gated score ranks all non-crashing rows above all crashed rows (all seeds)")
    return M, common


def _tied(v):
    _, c = np.unique(v, return_counts=True); return float(np.sum(c * (c - 1) / 2.0))


def prob_means(s, y, pid):
    c = np.bincount(pid); k = c > 0
    ms = np.round((np.bincount(pid, s) / np.maximum(c, 1))[k], 9); my = np.round((np.bincount(pid, y) / np.maximum(c, 1))[k], 9)
    return ms, my


def somers_parts(s, y, pid):
    ms, my = prob_means(s, y, pid)
    n = len(ms); N = n * (n - 1) / 2.0; ty = _tied(my)
    if np.unique(my).size < 2: return 0.0, 0.0
    if np.unique(ms).size < 2: return 0.0, N - ty
    tx = _tied(ms)
    return float(kendalltau(ms, my).correlation * np.sqrt((N - tx) * (N - ty))), N - ty


def brute_parts(s, y, pid):
    ms, my = prob_means(s, y, pid)
    i, j = np.triu_indices(len(ms), 1)
    sx, sy = np.sign(ms[i] - ms[j]), np.sign(my[i] - my[j])
    return float(np.sum(sx * sy)), float(np.sum(sy != 0))


def all_metrics(S, y, bench, pid, cells_b, cells_all):
    V = S.shape[0]; out = np.full((V, len(MCOLS)), np.nan); num = np.zeros((V, 3)); den = np.zeros((V, 3))
    for bi, b in enumerate(B3):
        kb = bench == b; _, pb = np.unique(pid[kb], return_inverse=True)
        for v in range(V):
            num[v, bi], den[v, bi] = somers_parts(S[v, kb], y[kb], pb)
        out[:, MI[("somers", b)]] = np.where(den[:, bi] > 0, num[:, bi] / np.where(den[:, bi] > 0, den[:, bi], 1), np.nan)
        out[:, MI[("auc_w", b)]] = rq2.fast_auc_within(S, y, cells_b[bi])
    out[:, MI[("somers", "pooled_within")]] = num.sum(1) / den.sum(1)
    out[:, MI[("auc_w", "pooled")]] = rq2.fast_auc_within(S, y, cells_all)
    return out, num, den


def cell_index(cell, bench, ix=None):
    n = len(cell); idx = np.arange(n)
    cb = [[idx[(cell == c)] for c in np.unique(cell[bench == b])] for b in B3]
    ca = [idx[cell == c] for c in np.unique(cell)]
    return cb, ca


_G = {}


def _rep(ss):
    g = _G; rng = np.random.default_rng(ss)
    pick = np.concatenate([rng.choice(u, len(u), replace=True) for u in g["groups"]])
    ix = np.concatenate([g["rows_of"][p] for p in pick])
    npid = np.repeat(np.arange(len(pick)), g["nrow"][pick])
    cell, bench = g["cell"][ix], g["bench"][ix]
    cb, ca = cell_index(cell, bench)
    return all_metrics(g["S"][:, ix], g["y"][ix], bench, npid, cb, ca)[0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=5); ap.add_argument("--out", default=OUT); a = ap.parse_args()
    workers = min(a.workers, 5)
    os.makedirs(a.out, exist_ok=True)
    log = [f"power.py B={a.B} workers={workers} started {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}"]
    rows = load_rows()
    M, common = build_methods(rows, log)
    y = rows.label_full.values.astype(int); bench = rows.benchmark.values
    ulab, pid = np.unique((rows.benchmark + "|" + rows.task_id).values, return_inverse=True)
    cells = sorted(set(rows.benchmark + "|" + rows.model)); assert len(cells) == 9
    cell = np.array([cells.index(c) for c in (rows.benchmark + "|" + rows.model).values])
    keys = [(n, s) for n, d in M.items() for s in d]
    S = np.vstack([M[n][s] for n, s in keys]); assert not np.isnan(S).any()
    cb, ca = cell_index(cell, bench)
    point, num, den = all_metrics(S, y, bench, pid, cb, ca)
    kidx = {k: i for i, k in enumerate(keys)}

    nb = {b: int(len(np.unique(pid[bench == b]))) for b in B3}
    log.append(f"rows={len(rows)} problems={nb} (total {sum(nb.values())})")
    assert nb == {"HumanEvalPlus": 164, "MBPP": 374, "BigCodeBench": 1132}
    worst = 0.0
    for v, k in enumerate(keys):
        for bi, b in enumerate(B3):
            kb = bench == b; _, pb = np.unique(pid[kb], return_inverse=True)
            r = rq1.somers_prob(S[v, kb], y[kb], pb); worst = max(worst, abs(r - point[v, MI[("somers", b)]]))
        m = rq1.auc_within(S[v], y, cell); worst = max(worst, abs(m - point[v, MI[("auc_w", "pooled")]]))
        for bi, b in enumerate(B3):
            kb = bench == b; m = rq1.auc_within(S[v, kb], y[kb], cell[kb])
            worst = max(worst, abs(m - point[v, MI[("auc_w", b)]]))
    log.append(f"CHECK per-benchmark somers vs rq1.somers_prob and auc_w vs rq1.auc_within, {len(keys)} vectors: "
               f"max |diff| = {worst:.2e}"); assert worst < 1e-10
    worst = 0.0
    for v, k in enumerate(keys):
        bn = bd = 0.0
        for bi, b in enumerate(B3):
            kb = bench == b; _, pb = np.unique(pid[kb], return_inverse=True)
            c_d, nt = brute_parts(S[v, kb], y[kb], pb); bn += c_d; bd += nt
            worst = max(worst, abs(c_d - num[v, bi]), abs(nt - den[v, bi]))
        worst = max(worst, abs(bn / bd - point[v, MI[("somers", "pooled_within")]]))
    log.append(f"BRUTE-FORCE pair counts (C-D, N-T_y per benchmark; pooled-within D) on real data, {len(keys)} vectors: "
               f"max |diff| = {worst:.2e}"); assert worst < 1e-6
    rng = np.random.default_rng(1); groups = [np.flatnonzero(np.array([l.split("|")[0] for l in ulab]) == b) for b in B3]
    rows_of = [np.flatnonzero(pid == i) for i in range(len(ulab))]; nrow = np.array([len(r) for r in rows_of])
    pick = np.concatenate([rng.choice(u, len(u), replace=True) for u in groups])
    ix = np.concatenate([rows_of[p] for p in pick]); npid = np.repeat(np.arange(len(pick)), nrow[pick])
    cb2, ca2 = cell_index(cell[ix], bench[ix])
    pt2, n2, d2 = all_metrics(S[:, ix], y[ix], bench[ix], npid, cb2, ca2); worst = 0.0
    for v in range(len(keys)):
        bn = bd = 0.0
        for bi, b in enumerate(B3):
            kb = bench[ix] == b; _, pb = np.unique(npid[kb], return_inverse=True)
            c_d, nt = brute_parts(S[v, ix][kb], y[ix][kb], pb); bn += c_d; bd += nt
        worst = max(worst, abs(bn / bd - pt2[v, MI[("somers", "pooled_within")]]))
    log.append(f"BRUTE-FORCE pooled-within D on a bootstrap resample (with duplicated problems): max |diff| = {worst:.2e}")
    assert worst < 1e-9
    ref = [((CRASH, None), "somers", b, v) for b, v in zip(B3, [0.195090, 0.341655, 0.378724])]
    ref += [(("ICT-Eval", 42), "somers", b, v) for b, v in zip(B3, [0.153207, 0.326962, 0.345855])]
    ref += [(("No-trace", 42), "somers", b, v) for b, v in zip(B3, [0.020099, 0.168828, 0.227652])]
    ref += [(("gated ICT-Eval", 42), "somers", b, v) for b, v in zip(B3, [0.247322, 0.444678, 0.457369])]
    ref += [(("gated No-trace", 42), "somers", b, v) for b, v in zip(B3, [0.238175, 0.415797, 0.457198])]
    ref += [(("ICT-Eval", 42), "auc_w", "pooled", 0.693185), ((CRASH, None), "auc_w", "pooled", 0.667932),
            ((PRIOR, None), "auc_w", "pooled", 0.5), (("All-tests", 42), "auc_w", "pooled", 0.708445)]
    ref += [((PRIOR, None), "somers", b, 0.0) for b in B3]
    for k, met, b, v in ref:
        x = point[kidx[k], MI[(met, b)]]; ok = abs(x - v) < 5e-6
        log.append(f"SANITY vs rq1_FROZEN_v3 / rq2_out: {k[0]} seed={k[1]} {met} {b}: {x:.6f} (frozen {v:.6f}) "
                   f"{'OK' if ok else 'FAIL'}"); assert ok
    for b in B3 + ["pooled_within"]:
        log.append(f"point somers {b}: crash {point[kidx[(CRASH, None)], MI[('somers', b)]]:.4f}, prior "
                   f"{point[kidx[(PRIOR, None)], MI[('somers', b)]]:.4f}")

    _G.clear(); _G.update(S=S, y=y, bench=bench, cell=cell, groups=groups, rows_of=rows_of, nrow=nrow)
    t0 = time.time(); kids = np.random.SeedSequence([SEED, 0]).spawn(a.B)
    with mp.get_context("fork").Pool(workers) as pool:
        reps = np.stack(pool.map(_rep, kids, chunksize=max(1, a.B // (workers * 8))))
    log.append(f"bootstrap B={a.B}, V={len(keys)} vectors, {time.time() - t0:.0f}s")

    npairs = {b: den[kidx[(CRASH, None)], bi] for bi, b in enumerate(B3)}; npairs["pooled_within"] = sum(npairs.values())
    npairs["pooled"] = npairs["pooled_within"]
    nprob = dict(nb); nprob["pooled_within"] = nprob["pooled"] = sum(nb.values())
    nrows_b = {b: int((bench == b).sum()) for b in B3}; nrows_b["pooled_within"] = nrows_b["pooled"] = len(y)
    sesoi_a = {m: point[kidx[(CRASH, None)], i] - point[kidx[(PRIOR, None)], i] for i, m in enumerate(MCOLS)}

    def seeds_of(n): return [s for (m, s) in keys if m == n]
    out = []
    for fam, A, Bn in COMPS:
        sa, sb = seeds_of(A), seeds_of(Bn)
        sets = []
        if sa != [None] or sb != [None]:
            avail = sorted(set(x for x in sa if x is not None) & set(x for x in sb if x is not None)) \
                if (sa != [None] and sb != [None]) else sorted(x for x in sa + sb if x is not None)
            prim = [s for s in avail if s in common]
            sets.append(("primary", prim))
            if avail != prim: sets.append(("sensitivity_all_available", avail))
        else: sets.append(("primary", []))
        for label, ss in sets:
            ia = [kidx[(A, s)] for s in (ss if sa != [None] else [None])]
            ib = [kidx[(Bn, s)] for s in (ss if sb != [None] else [None])]
            for mi, (met, bn) in enumerate(MCOLS):
                d = reps[:, ia, mi].mean(1) - reps[:, ib, mi].mean(1); d = d[~np.isnan(d)]
                av, bv = point[ia, mi].mean(), point[ib, mi].mean(); diff = float(av - bv)
                per_seed = point[ia, mi] - point[ib, mi] if len(ia) == len(ib) else (point[ia, mi] - bv if len(ib) == 1 else av - point[ib, mi])
                se = float(np.std(d, ddof=1)); ub = float(np.percentile(d, 95)); lb = float(np.percentile(d, 5))
                sc = SESOI_SOMERS_CONV if met == "somers" else SESOI_AUC_CONV
                sA = float(sesoi_a[(met, bn)])
                r = dict(family=fam, comparison=f"{A} - {Bn}", a=A, b=Bn, seed_set=label,
                         seeds=",".join(map(str, ss)) or "-", n_seeds=max(len(ia), len(ib)), metric=met, bench=bn,
                         a_value=float(av), b_value=float(bv), diff=diff,
                         sd_seeds=float(np.std(per_seed, ddof=1)) if per_seed is not None and len(per_seed) > 1 else np.nan,
                         boot_mean=float(d.mean()), se=se, lo95=float(np.percentile(d, 2.5)), hi95=float(np.percentile(d, 97.5)),
                         lb95_1s=lb, ub95_1s=ub, mde=Z * se,
                         p_two=float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))), p_gain_1s=float((d <= 0).mean()),
                         B=a.B, B_valid=len(d),
                         sesoi_crash_gain=sA, sesoi_conv=sc,
                         nonsup_crash_gain=bool(ub < sA), equiv_crash_gain=bool(ub < sA and lb > -sA),
                         nonsup_conv=bool(ub < sc), equiv_conv=bool(ub < sc and lb > -sc),
                         mde_below_crash_gain=bool(Z * se < sA), mde_below_conv=bool(Z * se < sc),
                         n_prob=nprob[bn], n_rows=nrows_b[bn], n_untied_pairs=int(npairs[bn]))
                out.append(r)
    df = pd.DataFrame(out)
    df.to_csv(f"{a.out}/power_long.csv", index=False)
    log.append(f"finished {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}; {len(df)} rows")
    open(f"{a.out}/power_log.txt", "w").write("\n".join(log) + "\n"); print("\n".join(log))
    write_summary(a.out); open(f"{a.out}/README.md", "w").write(README)


def write_summary(out):
    L = pd.read_csv(f"{out}/power_long.csv")
    f3 = lambda x: f"{x:+.3f}"
    md = ["# Power / equivalence summary (generated from power_long.csv by power.py; no hand-typed numbers)", "",
          "OOF population, paired problem bootstrap within benchmark, B = %d. diff = a - b (positive = a better). "
          "UB = one-sided 95%% upper bound (largest gain not excluded at alpha = .05). MDE = 2.487 x bootstrap SE "
          "(alpha = .05 one-sided, power .80). SESOI-crash = what the crash bit adds over the prior on the same "
          "metric/benchmark; SESOI-conv = %.2f AUROC (%.2f on the Somers' D scale, = 2 x 0.02). "
          "NS = non-superiority (UB < SESOI); EQ = equivalence (UB < SESOI and 5th pct > -SESOI)." %
          (L.B.iloc[0], SESOI_AUC_CONV, SESOI_SOMERS_CONV), ""]
    n = L[(L.metric == "somers")].drop_duplicates("bench")
    md += ["## Sample size", "", "| benchmark | problems | solutions | label-untied problem pairs |", "|---|---|---|---|"]
    md += [f"| {BS[r.bench]} | {r.n_prob} | {r.n_rows} | {r.n_untied_pairs:,} |" for _, r in n.iterrows()]
    md += [""]
    for met, title in [("somers", "Somers' D (primary)"), ("auc_w", "within-cell AUROC (secondary)")]:
        md += [f"## {title}", ""]
        for lab in ["primary", "sensitivity_all_available"]:
            T = L[(L.metric == met) & (L.seed_set == lab)]
            if T.empty: continue
            md += [f"### seed set: {lab}", "",
                   "| comparison | bench | seeds | a / b | diff | 95% CI | UB (1-sided 95%) | SE | MDE | SESOI-crash | NS/EQ crash | NS/EQ conv |",
                   "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            yn = lambda x: "yes" if x else "no"
            md += [f"| {r.comparison} | {BS[r.bench]} | {r.seeds} | {r.a_value:.3f} / {r.b_value:.3f} | {f3(r['diff'])} | "
                   f"[{f3(r.lo95)}, {f3(r.hi95)}] | {f3(r.ub95_1s)} | {r.se:.3f} | {r.mde:.3f} | {r.sesoi_crash_gain:.3f} | "
                   f"{yn(r.nonsup_crash_gain)}/{yn(r.equiv_crash_gain)} | {yn(r.nonsup_conv)}/{yn(r.equiv_conv)} |"
                   for _, r in T.iterrows()]
            md += [""]
    md += ["## Plain-language statements (primary seed set)", ""]
    P = L[L.seed_set == "primary"]
    for comp in dict.fromkeys(P.comparison):
        T = P[P.comparison == comp]; r0 = T.iloc[0]
        md += [f"**{comp}** ({r0.family}; seeds {r0.seeds})", ""]
        for _, r in T.iterrows():
            unit = "Somers' D" if r.metric == "somers" else "AUROC"
            met_ns = [nm for nm, ok in [("SESOI-crash (%.3f)" % r.sesoi_crash_gain, r.nonsup_crash_gain),
                                        ("SESOI-conv (%.2f)" % r.sesoi_conv, r.nonsup_conv)] if ok]
            not_ns = [nm for nm, ok in [("SESOI-crash (%.3f)" % r.sesoi_crash_gain, r.nonsup_crash_gain),
                                        ("SESOI-conv (%.2f)" % r.sesoi_conv, r.nonsup_conv)] if not ok]
            pw = "well powered for the conventional SESOI" if r.mde <= r.sesoi_conv else "NOT well powered for the conventional SESOI (MDE > SESOI)"
            md.append(f"- {BS[r.bench]}, {unit}: observed {f3(r['diff'])} [{f3(r.lo95)}, {f3(r.hi95)}]; the data rule out "
                      f"a gain larger than {f3(r.ub95_1s)}; the MDE is {r.mde:.3f} ({pw}). Gain excluded beyond the conventional "
                      f"SESOI ({r.sesoi_conv:.2f}): {'yes' if r.nonsup_conv else 'no'}" + (" (equivalence)" if r.equiv_conv else "") + ".")
        md += [""]
    open(f"{out}/summary.md", "w").write("\n".join(md) + "\n")


README = """# Power / equivalence analysis (generated by analysis/power.py)

Why: the ICPC RENE call states that a negative result due primarily to lack of statistical power is not acceptable;
the negative result must reflect a lack of effect. This analysis therefore reports, for every negative contrast,
the largest gain the data still allow (one-sided 95% upper bound), the minimum detectable effect, and whether that
upper bound lies below a smallest effect size of interest (SESOI).

## Population and inputs
* OOF population: 5,010 solutions / 1,670 problems (HE+ 164, MBPP+ 374, BCB 1,132); 3 solutions per problem (one
  per generator). ICT-Eval (orig), No-trace, All-tests scored out of fold (5-fold by task; folds asserted identical).
* Seeds: primary set = OOF seeds available for ALL three variants (rq2 rule; logged in power_log.txt); inside each
  bootstrap replicate the metric is averaged over the seed set before differencing (as rq2.py). Where more seeds
  exist for both sides of a contrast (ICT-Eval/No-trace seed 44), a `sensitivity_all_available` row is added.
* Crash detector = 1 - crashed. Gate = rq2.gate (strict lexicographic: crash bit first, then the score).
* Prior = benchmark x generator pass rate from train-split rows (rq1.priors). Since each problem has exactly one
  solution per generator, its per-problem mean is constant within a benchmark, so its Somers' D is 0 per benchmark
  and pooled-within, and its within-cell AUROC is 0.5.
* LiveCodeBench is never loaded (rows read from the three benchmarks' parquets only; no lcb_* file opened).

## Metrics
* **somers** per benchmark = rq1.somers_prob: Somers' D(x|y) on per-problem means (rounded to 1e-9).
* **somers pooled_within** (stratified, new): sum over benchmarks of (C - D) divided by the summed number of
  label-untied problem pairs, pairs formed only within a benchmark. It combines all 1,670 problems (hence more power
  than any single benchmark) without letting benchmark base rates enter (the naive pooled Somers' D in RQ1 is
  dominated by between-benchmark pass-rate differences and is not used). Equivalently, a pair-count-weighted
  average of the per-benchmark D's (weights = untied pairs, so BCB dominates). Implementation: per benchmark
  C - D = tau_b * sqrt((N - T_x)(N - T_y)), denominator N - T_y; verified against explicit pair counting on the
  real data for every score vector and on a bootstrap resample with duplicated problems (power_log.txt).
* **auc_w** (secondary) = rq1.auc_within: n-weighted mean AUROC within benchmark x generator cells (3 cells per
  benchmark; 9 for pooled).

## Inference
* Paired problem bootstrap, problems resampled within benchmark, B = 10,000, SeedSequence([20261121, 0]).spawn(B).
* diff = point estimate (a - b, seed-averaged); 95% CI = 2.5/97.5 percentiles; UB = 95th percentile (one-sided 95%
  upper bound: the largest plausible gain); SE = bootstrap SD; MDE = (1.645 + 0.842) * SE, the true difference
  detectable with 80% power by a one-sided alpha = .05 test under a normal approximation.
* Non-superiority (NS): UB < SESOI. Equivalence (EQ, TOST at alpha = .05 each side): UB < SESOI and 5th
  percentile > -SESOI. All SESOI definitions are reported for every comparison; none is selected per comparison.

## SESOI
* **SESOI-crash** (data-derived): the gain the crash bit itself delivers over the prior on the same metric and
  benchmark, i.e. D(crash) - D(prior) (= D(crash), since D(prior) = 0) and auc_w(crash) - auc_w(prior) (= auc_w(crash)
  - 0.5). Rationale: a trace signal is "meaningful" if it adds at least as much as the cheapest execution signal
  already adds. This is a LENIENT threshold (0.2-0.4 on the Somers' D scale) and is a point estimate, not a fixed
  constant; its own sampling uncertainty is shown by the `Crash detector - Prior` rows.
* **SESOI-conv**: a conventional 0.02 AUROC; on the Somers' D scale the same value is used as 0.04 (D = 2*AUC - 1 for
  a binary label; at the problem level with a fractional label this is an approximation). This is a STRICT
  threshold.

* **Audit decision (23 Nov):** SESOI-crash is too lenient to carry any equivalence or non-superiority claim (it would
  call ICT-Eval - No-trace, +0.14*, "equivalent"). It is kept in the CSV for transparency only; every claim uses
  SESOI-conv.

## Recommended paper wording (from the independent audit, analysis/audit_power/AUDITOR_SUMMARY.md)
"In a stratified within-benchmark Somers' D over all 1,670 problems, gated ICT-Eval - gated No-trace = +0.005 (95% CI
[-0.010, 0.020]; one-sided 95% upper bound 0.018; MDE 0.019). The 90% CI lies inside a post hoc SESOI of +-0.04
(~0.02 AUROC), so a trace gain beyond the crash signal larger than 0.02 is ruled out. This holds pooled-within and on
BigCodeBench; HumanEval+ and MBPP+ alone are underpowered. Against the raw crash detector, ICT-Eval's Somers' D gain is
at most 0.012 (one-sided 95% upper bound), but on within-cell AUROC it is modestly higher (+0.033 [0.014, 0.051])."
(Numbers as of the 3-seed run; regenerate from power_long.csv if anything is re-run.)

## Caveats (must be disclosed in the paper)
* H0^1 (ICT-Eval - crash) is NOT well powered for the conventional SESOI on Somers' D (pooled-within MDE ~0.048 > 0.04),
  and on pooled auc_w ICT-Eval is modestly higher than the crash detector; no equivalence there.
* The pooled auc_w TOST for gated ICT-Eval - gated No-trace fails (90% CI upper end slightly above 0.02); equivalence
  holds on Somers' D pooled-within and on BCB (both metrics).
* BigCodeBench contributes ~89% of the label-untied within-benchmark problem pairs, so pooled-within Somers' D is
  dominated by BCB.
* 0.04 on the Somers' D scale approximates 0.02 AUROC (exact only for a binary label; problem-level labels are fractional).
* Both SESOIs were defined post hoc, after the RQ1/RQ2 point estimates were known. SESOI-crash was chosen to be
  data-derived rather than picked; the conventional value is reported alongside it.
* Somers' D was made the primary problem-level metric on 22 Nov 2026, after tau_b results were known (tie bias of
  tau_b against a heavily tied crash detector); tau_b is reported as secondary in RQ1/RQ2.
* The stratified pooled-within Somers' D is added in response to the venue's power criterion; it was not part of
  the original analysis plan.
* MDE uses a normal approximation with the bootstrap SE; the percentile bounds do not assume normality.
* Bootstrap resamples problems only; OOF model training is not re-fitted, so training variance enters only through
  the seed average (2-3 seeds). Seed SDs are given in `sd_seeds`.
* Equivalence/non-superiority claims concern the OOF population of these three benchmarks and these generators.

## Files
* `power_long.csv`: one row per comparison x seed set x metric x benchmark (diff, CI, UB, SE, MDE, SESOIs, flags,
  n_prob, n_rows, n_untied_pairs).
* `summary.md`: tables and plain-language statements generated from the CSV.
* `power_log.txt`: seeds, gate audit, checks vs rq1/rq2 functions and frozen values, brute-force pair counts.
"""


if __name__ == "__main__":
    main()
