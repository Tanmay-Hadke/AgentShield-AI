from pathlib import Path
import tarfile
import json
import zstandard
from core import digest
from safetensors import safe_open
import torch

root = Path("models/agentshield-qwen-lora")
root.mkdir(exist_ok=True)
src = Path("best-checkpoint.tgz")
if digest(src) != json.load(open("cloud.json"))["checkpoint_sha"]:
    raise ValueError("archive changed")
with (
    src.open("rb") as raw,
    zstandard.ZstdDecompressor().stream_reader(raw) as stream,
    tarfile.open(fileobj=stream, mode="r|") as archive,
):
    for member in archive:
        if (
            member.isfile()
            and member.name.removeprefix("./")
            in ("adapter_config.json", "adapter_model.safetensors")
            and member.size < 200_000_000
        ):
            (root / Path(member.name).name).write_bytes(
                archive.extractfile(member).read()
            )
cfg = json.loads((root / "adapter_config.json").read_text())
if cfg["peft_type"] != "LORA" or cfg["r"] != 16:
    raise ValueError("configuration mismatch")
torch.set_num_threads(2)
with safe_open(root / "adapter_model.safetensors", framework="pt") as f:
    names = set(f.keys())
    total = 0
    for k in sorted(names):
        t = f.get_tensor(k)
        if not torch.isfinite(t).all():
            raise ValueError("nonfinite weights")
        if ".lora_A." in k:
            b = f.get_tensor(k.replace(".lora_A.", ".lora_B."))
            if t.shape[0] != 16 or b.shape[1] != 16:
                raise ValueError("rank")
        total += t.numel()
    print(sorted(names)[:2], len(names), total)
out = dict(
    files={p.name: digest(p) for p in root.glob("adapter*")},
    tensors=len(names),
    parameters=total,
    base=cfg["base_model_name_or_path"],
    revision=cfg["revision"],
)
Path("results/adapter_checks.json").write_text(json.dumps(out, indent=2))
