# Reproduction

Use a separate fresh checkout for research. The demo and local training both write models/cpu.npz. Install the dependencies in an isolated environment and check upstream licenses before download.

```sh
python -m pip install -r requirements.txt -r training.txt -r testing.txt
python acquire.py
python build.py
git diff --exit-code freeze.json
python fallback.py
python tune.py
python register.py
python registry.py cpu
python evaluate.py
python report.py
python -m pytest -q
```

Stop if hashes change. Investigate revision drift before interpreting results. The original run used Python 3.13 on Apple ARM. Do not upload validation, test, challenge or external data. Only data/upload.jsonl is prepared for Adaptive Data. A private Kaggle session using AgentShield.ipynb requires the generated data and project scripts together.

## Cloud artifacts

Cloud files are intentionally absent. The historical workflow used Adaptive Data, Visualize and AutoScientist. None of the 2,118 enhanced completions met the strict verdict schema. The recovered training set kept original verdicts and four AI-selected request rewrites. The export audit and recovery scripts reference the specific private export and require its original checksum. They are not general automatic approval tools.

The Qwen experiment requires a separately obtained compatible adapter. Place its adapter_config.json and adapter_model.safetensors in models/agentshield-qwen-lora. Copy docs/evidence/adapter_checks.json to results/adapter_checks.json after creating results/. Run python -m pip install -r qwen-requirements.txt, then python fetch_base.py, python check_shapes.py and python benchmark_qwen.py. Budget sufficient disk and compute. A CPU run may take days. Results are written under results/qwen. Do not mistake incomplete files for a completed benchmark.
