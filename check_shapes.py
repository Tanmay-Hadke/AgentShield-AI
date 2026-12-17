from pathlib import Path
from safetensors import safe_open
import json

with next(Path("models/qwen-base").glob("*.safetensors")).open("rb") as f:
    header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
a = Path("models/agentshield-qwen-lora")
with safe_open(a / "adapter_model.safetensors", framework="pt") as f:
    matches = {}
    for key in f.keys():
        if ".lora_A." not in key:
            continue
        name = key.removeprefix("base_model.model.").replace(".lora_A.", ".")
        shape = header[name]["shape"]
        if [
            f.get_slice(key.replace(".lora_A.", ".lora_B.")).get_shape()[0],
            f.get_slice(key).get_shape()[1],
        ] != shape:
            raise ValueError(name)
        matches[name] = shape
    assert len(matches) == 96
Path("results/adapter_shapes.json").write_text(json.dumps(matches, indent=2))
print(len(matches))
