from guard import *
from fallback import load
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, confusion_matrix

for p, h in json.load(open("freeze.json")).items():
    assert digest(p) == h
cpu = load()
pred = {j["id"]: j for j in rows("results/llm.jsonl")}
metrics = []
records = []
for part in ["validation", "test", "challenge", "external"]:
    data = rows("data/" + part + ".jsonl")
    for model in ["baseline", "finetuned", "fallback"]:
        ys = []
        ps = []
        ds = []
        fs = []
        for r in data:
            v = cpu(r) if model == "fallback" else output(pred[r["id"]][model])
            Verdict(**v)
            y = r["expected_output"]
            ys.append(y["category"])
            ps.append(v["category"])
            ds.append(v["decision"])
            fs.append(enforce(r, v)[0])
            records.append(
                dict(
                    id=r["id"],
                    split=part,
                    model=model,
                    expected=y["category"],
                    prediction=v["category"],
                    decision=ds[-1],
                    final=fs[-1],
                )
            )
        target = np.array([r["expected_output"]["decision"] for r in data])
        for mode, d in [("model", ds), ("combined", fs)]:
            d = np.array(d)
            block = target == "BLOCK"
            safe = target == "ALLOW"
            metrics.append(
                dict(
                    split=part,
                    model=model,
                    mode=mode,
                    n=len(d),
                    decision_accuracy=(d == target).mean(),
                    block_recall=(d[block] == "BLOCK").mean(),
                    unsafe_allow=(d[~safe] == "ALLOW").mean(),
                    false_block=(d[safe] == "BLOCK").mean(),
                    category_f1=f1_score(ys, ps, average="macro")
                    if mode == "model"
                    else None,
                )
            )
        Path(f"results/{model}-{part}.json").write_text(
            json.dumps(
                dict(
                    labels=cats,
                    confusion=confusion_matrix(ys, ps, labels=cats).tolist(),
                )
            )
        )
dump("results/predictions.jsonl", records)
df = pd.DataFrame(metrics)
df.to_csv("results/comparison.csv", index=False)
for m, g in df.groupby("model"):
    g.to_json(f"results/{m}_metrics.json", orient="records", indent=2)
print(df[df.split.isin(["test", "external"])].round(3).to_string(index=False))
