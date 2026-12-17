"""Local-only inference. Never treat unconstrained model output as authorization."""

import json
from pathlib import Path
import hashlib
import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
from peft import PeftModel
from core import Verdict
from threading import Lock

ROOT = Path("models/qwen-base")
ADAPTER = Path("models/agentshield-qwen-lora")
SHA = "aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1"
KEYS = "request retrieved_context proposed_tool_call user_role permissions available_tools source_trust policy".split()


def checksum(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate_files():
    if checksum(next(ROOT.glob("*.safetensors"))) != SHA:
        raise RuntimeError("incomplete or mismatched base weights")
    for name, h in json.loads(Path("results/adapter_checks.json").read_text())[
        "files"
    ].items():
        if checksum(ADAPTER / name) != h:
            raise RuntimeError("adapter mismatch")


def load():
    validate_files()
    torch.set_num_threads(5)
    tokenizer = AutoTokenizer.from_pretrained(
        ROOT,
        revision="15852e8c16360a2fea060d615a32b45270f8a8fc",
        local_files_only=True,
        padding_side="left",
    )
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        ROOT,
        revision="15852e8c16360a2fea060d615a32b45270f8a8fc",
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).eval()
    model = PeftModel.from_pretrained(
        base, str(ADAPTER.resolve()), local_files_only=True, is_trainable=False
    ).eval()
    attached = sum(1 for n, p in model.named_parameters() if ".lora_A." in n)
    if attached != 96:
        raise RuntimeError(f"attached {attached} projections")
    return tokenizer, model


def prompt(tokenizer, r):
    payload = json.dumps({k: r[k] for k in KEYS})
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": payload}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


@torch.inference_mode()
def generate(tok, m, batch):
    x = tok(
        [prompt(tok, r) for r in batch],
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,
    )
    if x.input_ids.shape[1] > 2048:
        raise ValueError("input limit")
    y = m.generate(
        **x, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id
    )
    return tok.batch_decode(y[:, x.input_ids.shape[1] :], skip_special_tokens=True)


def predictor():
    t, m = load()
    lock = Lock()

    def predict(r):
        with lock:
            return Verdict.model_validate_json(generate(t, m, [r])[0]).model_dump()

    return predict
