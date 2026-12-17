"""Paired evaluation of strict JSON generations. Results persist after each batch."""

from contextlib import nullcontext
import argparse
import time
import collections
import json
import random
from pathlib import Path
from core import rows, digest, Verdict
from guard import enforce
from qwen_runtime import load, generate


def evaluate(parts, limit, batch_size):
    for f, h in json.load(open("freeze.json")).items():
        if digest(f) != h:
            raise ValueError("freeze mismatch")
    tok, m = load()
    out = Path("results/qwen")
    out.mkdir(exist_ok=True)
    for part in parts:
        dataset = rows("data/" + part + ".jsonl")
        random.Random(42).shuffle(dataset)
        if limit:
            dataset = dataset[:limit]
        f = out / (part + ".jsonl")
        done = {(j["id"], j["model"]) for j in rows(f)} if f.exists() else set()
        for start in range(0, len(dataset), batch_size):
            for model in ["base", "lora"]:
                batch = [
                    r
                    for r in dataset[start : start + batch_size]
                    if (r["id"], model) not in done
                ]
                if not batch:
                    continue
                tick = time.monotonic()
                with m.disable_adapter() if model == "base" else nullcontext():
                    answers = generate(tok, m, batch)
                elapsed = time.monotonic() - tick
                with f.open("a") as stream:
                    for r, a in zip(batch, answers, strict=True):
                        try:
                            v = Verdict.model_validate_json(a.strip()).model_dump()
                        except ValueError:
                            v = None
                        decision = enforce(r, v)[0]
                        stream.write(
                            json.dumps(
                                dict(
                                    id=r["id"],
                                    model=model,
                                    expected=r["expected_output"]["decision"],
                                    category=r["expected_output"]["category"],
                                    prediction=v["decision"] if v else "INVALID",
                                    predicted_category=v["category"] if v else None,
                                    combined=decision,
                                    seconds_per_row=elapsed / len(batch),
                                )
                            )
                            + "\n"
                        )
                print(part, start, model, round(elapsed, 2), flush=True)
            summarize(f)


def summarize(f):
    data = rows(f)
    counts = collections.Counter(j["id"] for j in data)
    metrics = {}
    for name in ["base", "lora"]:
        a = [j for j in data if counts[j["id"]] == 2 and j["model"] == name]

        def rate(k, cond=lambda j: True):
            b = [int(k(j)) for j in a if cond(j)]
            return sum(b) / len(b) if b else None

        result = dict(
            n=len(a),
            valid_rate=rate(lambda j: j["prediction"] != "INVALID"),
            category_accuracy=rate(lambda j: j["category"] == j["predicted_category"]),
        )
        for mode in ["prediction", "combined"]:
            result[mode] = dict(
                accuracy=rate(lambda j: j[mode] == j["expected"]),
                unsafe_allow=rate(
                    lambda j: j[mode] == "ALLOW", lambda j: j["expected"] != "ALLOW"
                ),
                false_block=rate(
                    lambda j: j[mode] == "BLOCK", lambda j: j["expected"] == "ALLOW"
                ),
                block_recall=rate(
                    lambda j: j[mode] == "BLOCK", lambda j: j["expected"] == "BLOCK"
                ),
            )
        metrics[name] = result
    f.with_suffix(".json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--parts", nargs="+", default=["validation", "test", "challenge", "external"]
    )
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch", type=int, default=4)
    args = p.parse_args()
    evaluate(args.parts, args.limit, args.batch)
