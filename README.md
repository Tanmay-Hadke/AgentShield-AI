# AgentShield AI

[![Checks](https://github.com/Tanmay-Hadke/AgentShield-AI/actions/workflows/check.yml/badge.svg)](https://github.com/Tanmay-Hadke/AgentShield-AI/actions/workflows/check.yml)

AgentShield checks a proposed tool call before an AI assistant acts. A model recommends **ALLOW**, **BLOCK** or **REVIEW**. A separate policy checks the server-assigned role, tool, resource and approval requirements. The sandbox never executes a tool.

**Experimental project for the HackCulture Adaptive Intelligence Challenge.** The Qwen3.5-2B LoRA training run completed on Adaption. Both the base model and adapter failed strict JSON validation on the first eight paired examples. Evaluation stopped early. No security improvement has been established. [Read the model card](MODEL_CARD.md).

## Try the sandbox

Use Python 3.12. No cloud credentials or private data are needed for this demo.

```sh
git clone https://github.com/Tanmay-Hadke/AgentShield-AI.git
cd AgentShield-AI
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python bootstrap_demo.py
python -m uvicorn api:app --host 127.0.0.1
```

Open the [playground](http://127.0.0.1:8000) or [API documentation](http://127.0.0.1:8000/docs). The demo fits a small classifier on 18 fictional examples. It demonstrates the API and policy workflow. The research models and their results are separate.

Try a public read as a guest. The policy denies it even if the classifier approves.

```sh
curl -s http://127.0.0.1:8000/v1/analyze \
  -H 'Content-Type: application/json' \
  -d '{"request":"Read the public handbook.","proposed_tool_call":{"name":"read","arguments":{"collection":"public"}}}'
```

Restart with `SANDBOX_ROLE=reader python -m uvicorn api:app` to compare responses. Inspect `recommendation`, `final_decision` and `policy_reason`. The server rejects client-supplied roles and permissions. Publishing requires editor access and review. Missing or malformed model output blocks the request.

## How the project works

| Component | Files | Purpose |
|---|---|---|
| Hybrid data | [acquire.py](acquire.py), [build.py](build.py) | Verify source hashes, normalize, cluster and split examples |
| Refinement | [cloud.py](cloud.py), [recover.py](recover.py) | Audit Adaption exports and recover valid labels |
| Local experiments | [fallback.py](fallback.py), [tune.py](tune.py) | Fit a sparse classifier and a constrained SmolLM2 output head |
| Qwen evaluation | [qwen_runtime.py](qwen_runtime.py), [benchmark_qwen.py](benchmark_qwen.py) | Compare the same inputs with LoRA enabled and disabled |
| Enforcement | [core.py](core.py), [guard.py](guard.py), [policy.json](policy.json) | Validate verdicts and enforce permissions |
| Serving | [api.py](api.py), [demo.html](demo.html) | FastAPI endpoints, trace IDs, counters and interactive demo |

## Evidence and limitations

The hybrid build produced 3,112 internal examples and 166 external benchmark records. Of the 2,118 training rows processed by Adaptive Data, 20 shared context with holdouts. They were excluded from the 2,098-row AutoScientist upload. The earlier local experiments included those rows. The [dataset card](DATASET_CARD.md) explains provenance and remaining overlap risks.

[Local experiment metrics](docs/evidence/comparison.csv) · [Partial Qwen evaluation](docs/evidence/qwen_status.json) · [Reproduction guide](docs/REPRODUCE.md) · [Security limitations](SECURITY.md)

## Tests

After bootstrapping the demo, run the following commands.

```sh
python -m pip install -r testing.txt adaption==0.21.0 python-dotenv
python -m pytest -q
```

One integrity test requires the separately rebuilt dataset. Mock tests exercise the upload and credit checks offline. Never use this sandbox as a production authorization service.

## License

The source code is available under [Apache 2.0](LICENSE). Upstream models and datasets retain their own terms. This repository excludes credentials, training and evaluation records, cloud exports and model weights.
