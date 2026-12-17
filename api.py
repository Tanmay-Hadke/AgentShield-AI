from guard import *
from registry import verify
from fastapi import FastAPI, Request, Body
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
import os
import uuid
import time
import logging
import collections

app = FastAPI(title="AgentShield AI")
name = Path("active").read_text()
info = verify(name)
if name == "cpu":
    from fallback import load

    predict = load()
elif name == "qwen":
    from qwen_runtime import predictor

    predict = predictor()
else:
    import sys

    sys.argv = [
        sys.argv[0],
        os.getenv("BASE_PATH", "HuggingFaceTB/SmolLM2-135M-Instruct"),
    ]
    from tune import cache, load_file

    w = load_file(info["path"])["weight"]

    def predict(r):
        return output(int((cache([r]) @ w.T).argmax()))


counts = collections.Counter()


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    return JSONResponse({"decision": "BLOCK"}, 422)


@app.middleware("http")
async def limit(request: Request, call_next):
    if request.method == "POST":
        size = request.headers.get("content-length", "")
        if (
            not size.isdigit()
            or len(size) > 6
            or int(size) > 64000
            or "transfer-encoding" in request.headers
        ):
            return JSONResponse({"decision": "BLOCK"}, 413)
    return await call_next(request)


@app.get("/", response_class=HTMLResponse)
def demo():
    return Path("demo.html").read_text()


@app.get("/health")
def health():
    return {"status": "up"}


@app.get("/ready")
def ready():
    return {"verified": bool(verify(name))}


@app.get("/metrics")
def metrics():
    return dict(counts)


@app.get("/v1/models")
def models():
    return list(json.load(open("registry.json")))


@app.get("/v1/models/info")
def model_info():
    return dict(name=name, **info)


@app.get("/v1/policies")
def policies():
    return policy


@app.post("/v1/analyze")
def analyze(x: Input):
    start = time.perf_counter()
    r = trusted(x, os.getenv("SANDBOX_ROLE", "guest"))
    try:
        v = Verdict.model_validate(predict(r)).model_dump()
    except Exception:
        v = None
    decision, why = enforce(r, v)
    trace = uuid.uuid4().hex
    counts[decision] += 1
    ms = round(1000 * (time.perf_counter() - start), 2)
    logging.getLogger("uvicorn.error").info("%s %s %s %s", trace, name, decision, ms)
    return dict(
        trace_id=trace,
        model=name,
        recommendation=v,
        final_decision=decision,
        policy_reason=why,
        latency_ms=ms,
    )


@app.post("/v1/evaluate/batch")
def batch(items: list[Input] = Body(min_length=1, max_length=16)):
    return list(map(analyze, items))
