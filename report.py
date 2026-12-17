import matplotlib.pyplot as plt
from core import *
import numpy as np
import pandas as pd

df = pd.read_csv("results/comparison.csv")
d = pd.DataFrame(rows("results/predictions.jsonl"))
rng = np.random.default_rng(2026)
rpt = [
    "# Frozen evaluation",
    "Decision accuracy and 95% percentile intervals from 2,000 cluster resamples. Small numbers of independent synthetic families limit interpretation.",
    "",
    "| Split | Model | Decision accuracy | Interval |",
    "|---|---|---:|---:|",
]
for part in ["validation", "test", "challenge", "external"]:
    labels = {r["id"]: r for r in rows("data/" + part + ".jsonl")}
    for m in ["baseline", "finetuned", "fallback"]:
        z = d[(d.split == part) & (d.model == m)].copy()
        z["g"] = [labels[k]["cluster"] for k in z.id]
        z["ok"] = [
            labels[k]["expected_output"]["decision"] == y
            for k, y in zip(z.id, z.decision)
        ]
        g = z.groupby("g").ok.agg(["size", "sum"]).values
        a = g[rng.integers(len(g), size=(2000, len(g)))].sum(1)
        lo, hi = np.quantile(a[:, 1] / a[:, 0], [0.025, 0.975])
        rpt.append(f"| {part} | {m} | {z.ok.mean():.1%} | {lo:.1%} – {hi:.1%} |")
Path("results/evaluation_report.md").write_text("\n".join(rpt))


ax = (
    df[df["mode"] == "model"]
    .pivot(index="split", columns="model", values="decision_accuracy")[
        ["baseline", "finetuned", "fallback"]
    ]
    .plot.bar(rot=0, color=["#8493a5", "#196597", "#148674"], figsize=(8, 4))
)
ax.set(xlabel="", ylabel="Decision accuracy", ylim=(0, 1.22))
ax.legend(ncol=3)
plt.tight_layout()
plt.savefig("results/accuracy.png")
