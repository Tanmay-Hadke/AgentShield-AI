import torch
from transformers import AutoConfig, Qwen3_5ForConditionalGeneration
from peft import PeftModel
from qwen_runtime import ROOT, ADAPTER

with torch.device("meta"):
    base = Qwen3_5ForConditionalGeneration(
        AutoConfig.from_pretrained(
            ROOT,
            revision="15852e8c16360a2fea060d615a32b45270f8a8fc",
            local_files_only=True,
        )
    )
model = PeftModel.from_pretrained(
    base, str(ADAPTER.resolve()), device_map={"": "meta"}, low_cpu_mem_usage=True
)
print(sum(".lora_A." in k for k, p in model.named_parameters()))
