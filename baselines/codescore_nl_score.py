import os, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, pandas as pd, torch, torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import roc_curve
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis")); import rq1
R = os.environ.get("ICTEVAL_ROOT", os.path.expanduser("~/ICTEVAL")); BENCH = rq1.BENCH; CS_ID, MAXLEN = "microsoft/unixcoder-base", 1024
dev = "cuda" if torch.cuda.is_available() and "--cpu" not in sys.argv else "cpu"
rows = rq1.load_rows(); rows = rows[rows.benchmark.isin(BENCH)].copy()
txt = pd.concat([pd.read_parquet(f"{R}/rich_{b}_{m}_v3fresh.parquet", columns=["benchmark", "model", "task_id", "sol_idx",
                 "coverage_r", "docstring", "code"]) for b in BENCH for m in rq1.JUDGES])
txt = txt[txt.coverage_r == 0.5]; txt.index = [rq1.rid(*x) for x in txt[["benchmark", "model", "task_id", "sol_idx"]].values]
rows = rows.join(txt[["docstring", "code"]])
D = rows[rows.split.isin(["val", "test"])].copy()
assert (D.split == "val").sum() == 498 and (D.split == "test").sum() == 507, D.split.value_counts()
class CodeScoreNL(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(CS_ID)
        L = self.enc.config.num_hidden_layers + 1; H = self.enc.config.hidden_size
        self.layer_w = nn.Parameter(torch.zeros(L)); self.gamma = nn.Parameter(torch.ones(1))
        self.ffn = nn.Sequential(nn.Linear(H, 3072), nn.Tanh(), nn.Linear(3072, 1024), nn.Tanh(), nn.Linear(1024, 2))

    def forward(self, ids, mask):
        hs = torch.stack(self.enc(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states, 0)[:, :, 0, :]
        e = self.gamma * (torch.softmax(self.layer_w, 0)[:, None, None] * hs).sum(0)
        o = self.ffn(e); return torch.sigmoid(o[:, 0]), o[:, 1]


def youden(s, y):
    fpr, tpr, thr = roc_curve(y, s); j = tpr - fpr; best = np.flatnonzero(j == j.max())
    return float(np.min(thr[best]))
tok = AutoTokenizer.from_pretrained(CS_ID)
out = D[["benchmark", "model", "task_id", "sol_idx", "split", "label_full", "crashed"]].copy()
meta = {}
for seed in rq1.SEEDS:
    ck = torch.load(f"{R}/CS_NL_s{seed}_v3fresh.pt", map_location="cpu", weights_only=False)
    m = CodeScoreNL(); m.load_state_dict(ck["state_dict"]); m.to(dev).eval(); sc = []
    with torch.no_grad():
        for s0 in range(0, len(D), 16):
            sub = D.iloc[s0:s0 + 16]
            enc = tok([str(c) for c in sub.code], [str(n or "") for n in sub.docstring], truncation="longest_first",
                      max_length=MAXLEN, padding=True, return_tensors="pt")
            ids, mask = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
            if dev == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16): s, _ = m(ids, mask)
            else: s, _ = m(ids, mask)
            sc.append(s.float().cpu().numpy())
    out[f"score_seed{seed}"] = np.concatenate(sc)
    v = out.split == "val"; t = youden(out.loc[v, f"score_seed{seed}"].values, out.loc[v, "label_full"].values.astype(int))
    out[f"pred_seed{seed}"] = (out[f"score_seed{seed}"] >= t).astype(int); meta[seed] = dict(thr=t, ckpt_val_tau=float(ck["tau"]))
    print("seed", seed, "thr", round(t, 4), "ckpt val_tau", ck["tau"], flush=True); del m; torch.cuda.empty_cache()
out = out.rename_axis("row_id").reset_index()
out.to_parquet(f"{R}/baselines/codescore_nl.parquet", index=False)
import json; json.dump(dict(device=dev, precision="bf16 autocast" if dev == "cuda" else "fp32", seeds=meta, n=len(out)),
                       open(f"{R}/baselines/codescore_nl.parquet.meta.json", "w"), indent=1)
print("wrote", len(out), "rows")
