import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = "./"
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 7, "legend.fontsize": 6.5, "pdf.fonttype": 42, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "font.family": "sans-serif"})
C_ICT, C_EXEC, C_JUDGE, C_NEG, C_GREY = "#1f5fa8", "#d9730d", "#2a9d6f", "#b23a48", "#6b6b6b"


def forest(ax, rows, xlim, show_labels=True):
    y = 0
    ys, labs = [], []
    for r in rows:
        if r is None:
            y += 0.6
            continue
        lab, col, est, lo, hi, fill = r
        ax.plot([lo, hi], [y, y], color=col, lw=1.1, solid_capstyle="butt")
        ax.plot(est, y, "o", ms=3.6, mfc=col if fill else "white", mec=col, mew=0.9)
        ys.append(y); labs.append(lab)
        y += 1
    ax.axvline(0, color="black", lw=0.7)
    ax.set_ylim(y - 0.4, -0.7)
    ax.set_yticks(ys)
    if show_labels:
        ax.set_yticklabels(labs)
    else:
        ax.tick_params(labelleft=False)
    ax.set_xlim(*xlim)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#dddddd", lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)


crash = {"HE+": 0.195, "MBPP+": 0.342, "BCB": 0.379}
rq1 = [
    ("ICT-Eval", C_ICT, {"HE+": (.153, -.200, .114, 0), "MBPP+": (.327, -.110, .079, 0), "BCB": (.346, -.082, .016, 0)}),
    ("ICT-Eval (all tests)", C_ICT, {"HE+": (.122, -.225, .075, 0), "MBPP+": (.361, -.065, .101, 0), "BCB": (.381, -.046, .049, 0)}),
    None,
    ("LEVER (reads exec. results)", C_EXEC, {"HE+": (.308, -.048, .265, 0), "MBPP+": (.468, .054, .199, 1), "BCB": (.432, .015, .093, 1)}),
    ("LEVER no-exec (control)", C_EXEC, {"HE+": (.205, -.174, .188, 0), "MBPP+": (.307, -.139, .069, 0), "BCB": (.273, -.163, -.047, 0)}),
    ("RankEF", C_EXEC, {"HE+": (.067, -.305, .043, 0), "MBPP+": (.199, -.259, -.031, 0), "BCB": (.239, -.197, -.082, 1)}),
    ("OPENIA (probe)", C_EXEC, {"HE+": (.421, .067, .376, 0), "MBPP+": (.452, .007, .214, 0), "BCB": (.360, -.074, .037, 0)}),
    None,
    ("CODE-DiTing-7B", C_JUDGE, {"HE+": (.649, .304, .588, 1), "MBPP+": (.601, .160, .356, 1), "BCB": (.318, -.118, -.002, 0)}),
    ("Vanilla judge, R1-32B", C_JUDGE, {"HE+": (.715, .377, .646, 1), "MBPP+": (.553, .117, .306, 1), "BCB": (.293, -.141, -.031, 1)}),
    ("CodeJudge, R1-32B", C_JUDGE, {"HE+": (.575, .225, .522, 1), "MBPP+": (.578, .140, .330, 1), "BCB": (.264, -.170, -.059, 1)}),
    ("ICE-Score, R1-32B", C_JUDGE, {"HE+": (.429, .071, .389, 0), "MBPP+": (.481, .042, .236, 1), "BCB": (.256, -.181, -.067, 1)}),
]
fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.75), sharey=True)
for ax, b in zip(axs, ["HE+", "MBPP+", "BCB"]):
    rows = []
    for r in rq1:
        if r is None:
            rows.append(None); continue
        n, c, d = r
        v, lo, hi, s = d[b]
        rows.append((n, c, v - crash[b], lo, hi, bool(s)))
    forest(ax, rows, (-0.42, 0.75), show_labels=(b == "HE+"))
    ax.set_title({"HE+": "HumanEval+ (164)", "MBPP+": "MBPP+ (374)", "BCB": "BigCodeBench (1,132)"}[b])
    ax.set_xlabel(r"$\Delta$ Somers' $D$ vs. crash detector")
    ax.axvspan(-0.04, 0.04, color="#e8e8e8", zorder=0)
leg = [Line2D([], [], marker="o", color=C_ICT, ls="", ms=4, label="ICT-Eval"),
       Line2D([], [], marker="o", color=C_EXEC, ls="", ms=4, label="Retrained baselines"),
       Line2D([], [], marker="o", color=C_JUDGE, ls="", ms=4, label="Zero-shot judges"),
       Line2D([], [], marker="o", color="black", mfc="black", ls="", ms=4, label="Holm-significant"),
       Line2D([], [], marker="o", color="black", mfc="white", ls="", ms=4, label="not significant")]
fig.legend(handles=leg, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.55, -0.02), handletextpad=0.2,
           columnspacing=1.2)
fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=0.6)
fig.savefig(OUT + "rq1_forest.pdf"); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.9), sharey=True)
bench = ["HE+", "MBPP+", "BCB"]
D = {"Crash detector": [.195, .342, .379], "ICT-Eval": [.153, .327, .346]}
T = {"Crash detector": [.339, .462, .419], "ICT-Eval": [.121, .270, .292]}
tie = [79.4, 62.7, 41.8]
for ax, data, ttl in zip(axs, [D, T], [r"Somers' $D$ (primary)", r"Kendall $\tau_b$ (secondary)"]):
    w = 0.38
    for i, (k, col) in enumerate([("Crash detector", C_GREY), ("ICT-Eval", C_ICT)]):
        xs = [j + (i - 0.5) * w for j in range(3)]
        ax.bar(xs, data[k], w, color=col, label=k)
    ax.set_xticks(range(3)); ax.set_xticklabels(bench)
    ax.set_title(ttl)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#dddddd", lw=0.5); ax.set_axisbelow(True)
axs[0].set_ylabel("problem-level correlation")
axs[1].annotate("", xy=(0, 0), xytext=(0, 0))
for j, t in enumerate(tie):
    axs[1].text(j, 0.51, f"{t:.0f}%\ntied", ha="center", va="bottom", fontsize=5.8, color=C_GREY)
axs[1].set_ylim(0, 0.66)
axs[0].legend(frameon=False, loc="upper left", fontsize=6)
fig.tight_layout(w_pad=0.5)
fig.savefig(OUT + "rq1_metric.pdf"); plt.close(fig)

rq2 = [
    ("(a) ICT-Eval − No-trace\n(no crash bit)", [(.119, -.050, .287), (.152, .077, .227), (.140, .101, .179), (.141, .105, .177)]),
    ("(b) gated ICT-Eval − gated No-trace\n(both get the crash bit)", [(-.002, -.129, .125), (.023, -.023, .069), (.003, -.013, .020), (.005, -.010, .020)]),
    ("(c) ICT-Eval − gated No-trace", [(-.104, -.257, .046), (-.091, -.161, -.025), (-.096, -.131, -.062), None]),
]
cols = ["HumanEval+", "MBPP+", "BigCodeBench", "pooled within bench."]
colc = ["#8c6bb1", "#d9730d", "#1f5fa8", "#222222"]
fig, ax = plt.subplots(figsize=(3.45, 2.9))
ax.axvspan(-0.04, 0.04, color="#e8e8e8", zorder=0)
ax.axvline(0, color="black", lw=0.7)
y = 0; ytk = []; ylab = []
for lab, vals in rq2:
    for k, v in enumerate(vals):
        if v is None:
            continue
        est, lo, hi = v
        yy = y + (k - 1.5) * 0.2
        filled = not (lo <= 0 <= hi)
        ax.plot([lo, hi], [yy, yy], color=colc[k], lw=1.1)
        ax.plot(est, yy, "o", ms=3.4, mfc=colc[k] if filled else "white", mec=colc[k], mew=0.9)
    ytk.append(y); ylab.append(lab)
    y += 1.3
ax.set_yticks(ytk); ax.set_yticklabels(ylab, fontsize=6.3); ax.tick_params(axis="y", length=0)
ax.set_ylim(y - 0.55, -0.6)
ax.set_xlim(-0.28, 0.32)
ax.set_xlabel(r"$\Delta$ Somers' $D$ (95% CI)")
ax.grid(axis="x", color="#dddddd", lw=0.5); ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
leg = [Line2D([], [], marker="o", color=c, ls="", ms=4, label=l.replace("\n", " ")) for c, l in zip(colc, cols)]
leg.append(matplotlib.patches.Patch(color="#e8e8e8", label=r"margin $\pm0.04$"))
ax.legend(handles=leg, frameon=False, loc="upper center", bbox_to_anchor=(0.3, -0.2), ncol=2, fontsize=6,
          columnspacing=0.6, handletextpad=0.2)
fig.tight_layout()
fig.savefig(OUT + "rq2_forest.pdf"); plt.close(fig)

rq3 = [
    ("Crash detector, no timeouts", C_GREY, (-.190, -.237, -.145), None),
    None,
    ("ICT-Eval", C_ICT, (-.225, -.302, -.152), (-.034, -.108, .036)),
    ("ICT-Eval (all tests)", C_ICT, (-.148, -.197, -.099), (.042, -.011, .096)),
    ("No-trace", C_ICT, (-.281, -.365, -.196), (-.090, -.177, -.005)),
    ("LEVER", C_EXEC, (-.038, -.090, .015), (.152, .101, .202)),
    ("RankEF", C_EXEC, (-.219, -.293, -.143), (-.029, -.105, .047)),
    None,
    ("OPENIA (probe)", C_JUDGE, (.279, .223, .337), (.469, .413, .524)),
    ("CODE-DiTing-7B", C_JUDGE, (.333, .268, .398), (.523, .453, .591)),
    ("Vanilla judge, R1-32B (base)", C_JUDGE, (.320, .259, .381), (.511, .445, .573)),
]
fig, axs = plt.subplots(1, 2, figsize=(3.45, 3.0), sharey=True)
for ax, idx, ttl in zip(axs, [2, 3], ["(a) vs. crash\ndetector", "(b) vs. crash det.\nwithout timeouts"]):
    rows = []
    for r in rq3:
        if r is None:
            rows.append(None); continue
        n, c, a, b = r
        t = a if idx == 2 else b
        if t is None:
            rows.append(None) if False else rows.append((n, c, float("nan"), float("nan"), float("nan"), False))
            continue
        est, lo, hi = t
        rows.append((n, c, est, lo, hi, not (lo <= 0 <= hi)))
    forest(ax, rows, (-0.42, 0.65), show_labels=(idx == 2))
    ax.set_title(ttl, fontsize=6.5, linespacing=1.1)
    ax.set_xticks([-0.25, 0, 0.25, 0.5])
    ax.set_xticklabels(["\u22120.25", "0", "0.25", "0.5"])
    ax.set_xlabel(r"$\Delta$ Somers' $D$", labelpad=1)
leg = [Line2D([], [], marker="o", color=C_ICT, ls="", ms=3.6, label="ICT-Eval and variants"),
       Line2D([], [], marker="o", color=C_EXEC, ls="", ms=3.6, label="Retrained execution baselines"),
       Line2D([], [], marker="o", color=C_JUDGE, ls="", ms=3.6, label="Model's own view of the code"),
       Line2D([], [], marker="o", color=C_GREY, mfc="white", ls="", ms=3.6, label="Hollow: CI includes 0")]
fig.legend(handles=leg, loc="lower center", ncol=2, frameon=False, fontsize=6, handletextpad=0.2, columnspacing=1.0)
fig.tight_layout(rect=(0, 0.11, 1, 1), w_pad=0.4)
fig.savefig(OUT + "rq3_forest.pdf"); plt.close(fig)

pairs = [
    ("Backbone", "R1-32B − Qwen-7B", .075, "9/9", .035),
    ("Backbone", "R1-32B − Llama-8B", .096, "9/9", .035),
    ("Backbone", "Qwen-7B − Llama-8B", .021, "8/9", .156),
    ("Evidence", "+trace − none", .093, "9/9", .035),
    ("Evidence", "+trace − +inputs", .082, "9/9", .035),
    ("Evidence", "+inputs − none", .010, "8/9", .137),
    ("Scaffold", "Vanilla − CodeJudge", -.016, "3/9", .387),
    ("Scaffold", "Vanilla − ICE-Score", -.025, "4/9", .387),
    ("Scaffold", "CodeJudge − ICE-Score", -.009, "2/9", .387),
]
fcol = {"Backbone": "#6a3d9a", "Evidence": C_EXEC, "Scaffold": C_GREY}
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.3), gridspec_kw={"width_ratios": [1.45, 1]})
y = 0; ys = []
for i, (f, lab, d, w, p) in enumerate(pairs):
    if i in (3, 6):
        y += 0.6
    sig = p < 0.05
    ax.barh(y, d, height=0.62, color=fcol[f] if sig else "white", edgecolor=fcol[f], lw=0.9)
    ax.text(d + (0.003 if d >= 0 else -0.003), y, f"{w}", va="center", ha="left" if d >= 0 else "right", fontsize=6)
    ys.append((y, lab)); y += 1
ax.set_yticks([a for a, _ in ys]); ax.set_yticklabels([b for _, b in ys]); ax.invert_yaxis()
ax.axvline(0, color="black", lw=0.7)
ax.set_xlim(-0.05, 0.125)
ax.set_xlabel("mean AUROC difference; label = matched pairs won")
ax.set_xticks([-0.04,0,0.04,0.08,0.12])
ax.tick_params(axis="y", length=0)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.grid(axis="x", color="#dddddd", lw=0.5); ax.set_axisbelow(True)
ax.set_title("(a) Which factor changes accuracy?  filled = Holm $p<.05$")
for (y0, f) in [(0, "Backbone"), (3.6, "Evidence"), (7.2, "Scaffold")]:
    pass
share = [("Benchmark × generator cell", 27.4, C_GREY), ("Backbone", 26.2, "#6a3d9a"), ("Evidence", 9.4, C_EXEC),
         ("Backbone × scaffold", 3.7, "#bbbbbb"), ("Scaffold", 1.6, "#bbbbbb")]
for i, (l, v, c) in enumerate(share):
    ax2.barh(i, v, color=c, height=0.62)
    ax2.text(v + 0.6, i, f"{v:.1f}%", va="center", fontsize=6.3)
ax2.set_yticks(range(len(share))); ax2.set_yticklabels([s[0] for s in share]); ax2.invert_yaxis()
ax2.set_xlim(0, 36); ax2.tick_params(axis="y", length=0)
ax2.set_xlabel("share of variance (sum of squares)")
for s in ("top", "right", "left"):
    ax2.spines[s].set_visible(False)
ax2.set_title("(b) How much each factor explains")
fig.tight_layout(w_pad=1.0)
fig.savefig(OUT + "rq4_factors.pdf"); plt.close(fig)
print("ok")
