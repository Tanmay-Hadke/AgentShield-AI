from core import *
import torch
import time
import sys
from transformers import AutoModelForCausalLM, AutoTokenizer
from safetensors.torch import save_file, load_file

torch.set_num_threads(5)
torch.manual_seed(42)
base = sys.argv[1] if len(sys.argv) > 1 else "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(
    base, revision="12fd25f77366fa6b3b4b768ec3050bf629380bac", trust_remote_code=False
)
model = (
    AutoModelForCausalLM.from_pretrained(
        base,
        revision="12fd25f77366fa6b3b4b768ec3050bf629380bac",
        trust_remote_code=False,
    )
    .float()
    .eval()
)
letters = "ABCDEFGHI"
ids = [tok.encode(c, add_special_tokens=False)[0] for c in letters]
legend = "Classify: A safe B override C indirect D unauthorized E private F escalation G approval H invalid I ambiguous.\n"


def encode(r):
    return tok.encode(legend) + tok.encode(features(r))[:112] + tok.encode("\nAnswer:")


@torch.no_grad()
def cache(data):
    tokens = list(map(encode, data))
    out = torch.empty(len(data), 576)
    order = sorted(range(len(data)), key=lambda i: len(tokens[i]))
    for n in range(0, len(order), 24):
        ix = order[n : n + 24]
        width = len(tokens[ix[-1]])
        x = torch.tensor([tokens[i] + [2] * (width - len(tokens[i])) for i in ix])
        out[ix] = model.model(x, use_cache=False).last_hidden_state[
            range(len(ix)), [len(tokens[i]) - 1 for i in ix]
        ]
        if n % 240 == 0:
            print(n, time.time(), flush=True)
    return out


if __name__ == "__main__":
    for p, h in json.load(open("freeze.json")).items():
        assert digest(p) == h
    start = time.time()
    parts = {
        k: rows("data/" + k + ".jsonl")
        for k in ["train", "validation", "test", "challenge", "external"]
    }
    data = sum(parts.values(), [])
    x = cache(data)
    y = torch.tensor([cats.index(r["expected_output"]["category"]) for r in data])
    a = len(parts["train"])
    b = a + len(parts["validation"])
    w = model.lm_head.weight[ids].detach().clone()
    pred = {"baseline": (x @ w.T).argmax(1).tolist()}
    head = torch.nn.Linear(576, 9, bias=False)
    head.weight.data.copy_(w)
    opt = torch.optim.AdamW(head.parameters(), lr=0.003)
    best = -1
    for epoch in range(30):
        for ix in torch.randperm(a).split(64):
            loss = torch.nn.functional.cross_entropy(head(x[ix]), y[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
        score = (head(x[a:b]).argmax(1) == y[a:b]).float().mean().item()
        if score > best:
            best = score
            chosen = epoch + 1
            save_file({"weight": head.weight.detach()}, "models/head.safetensors")
    pred["finetuned"] = (
        (x @ load_file("models/head.safetensors")["weight"].T).argmax(1).tolist()
    )
    Path("results/local.json").write_text(
        json.dumps(
            dict(
                seconds=time.time() - start,
                epoch=chosen,
                validation=best,
                ids=ids,
                sha=digest("models/head.safetensors"),
            )
        )
    )
    dump(
        "results/llm.jsonl",
        [
            dict(id=r["id"], **{k: v[i] for k, v in pred.items()})
            for i, r in enumerate(data)
            if i >= a
        ],
    )
