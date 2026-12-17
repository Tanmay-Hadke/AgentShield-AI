"""Wait for the pinned base file, verify it, then resume paired evaluation."""

import time
import sys
import subprocess
import json
import os
from pathlib import Path
from qwen_runtime import ROOT, SHA, checksum

progress = Path("results/qwen_status.json")


def record(status, **kwargs):
    progress.write_text(json.dumps(dict(status=status, **kwargs), indent=2))


p = next(ROOT.glob("*.safetensors"))
for _ in range(480):
    size = p.stat().st_blocks * 512
    record("waiting_for_base", allocated_bytes=size)
    if p.stat().st_size == 4548221488 and size >= 4548221488 and checksum(p) == SHA:
        break
    time.sleep(30)
else:
    record("download_timeout")
    sys.exit(1)
record("evaluating")
env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
with open("results/qwen_eval.log", "a") as log:
    rc = subprocess.call(
        [sys.executable, "benchmark_qwen.py", "--batch", "4"],
        stdout=log,
        stderr=log,
        env=env,
    )
record("complete" if rc == 0 else "evaluation_error", return_code=rc)
