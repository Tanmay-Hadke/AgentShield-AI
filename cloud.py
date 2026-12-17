from core import *
from dotenv import load_dotenv
from adaption import Adaption
import sys
import os

load_dotenv(".env")
mapping = {"prompt": "prompt", "completion": "completion"}


def execute(c, stage):
    state = Path("cloud.json")
    s = json.loads(state.read_text()) if state.exists() else {}

    def save():
        Path("cloud.tmp").write_text(json.dumps(s, indent=2))
        Path("cloud.tmp").replace(state)

    def once(key, fn):
        if key in s:
            raise RuntimeError("Already submitted or pending reconciliation")
        s[key] = "pending"
        save()
        s[key] = fn()
        save()

    if stage == "models":
        print(c.autoscientist.list_models())
        return
    p = "data/upload.jsonl"
    if any(digest(k) != v for k, v in json.load(open("freeze.json")).items()):
        raise ValueError("freeze mismatch")
    if stage == "upload":
        once(
            "source",
            lambda: c.datasets.upload_file(
                p, processing_mode="raw", column_mapping=mapping
            ).dataset_id,
        )
        return
    if stage in ("estimate", "adapt"):
        kw = dict(
            column_mapping=mapping,
            recipe_specification=dict(
                recipes=dict(
                    prompt_rephrase=True, deduplication=True, reasoning_traces=False
                )
            ),
            job_specification=dict(max_rows=len(rows(p))),
        )
        est = c.datasets.adapt(
            s["source"], estimate=True, **kw
        ).estimated_credits_consumed
        print("estimated credits", est)
        if stage == "estimate":
            return
        if not 0 <= est <= float(os.getenv("VERIFIED_REFINEMENT_CREDITS", "-1")):
            raise ValueError("credit gate")

        def adapt():
            run = c.datasets.adapt(s["source"], **kw)
            s["refined"] = run.dataset_id
            return run.run_id

        once("adapt_run", adapt)
    elif stage == "export":
        status = c.datasets.wait_for_completion(s["refined"], timeout=3600)
        if status.status == "failed":
            raise RuntimeError("adaptation failed")
        c.datasets.download(s["refined"], file_format="jsonl").write_to_file(
            "export.tar.gz"
        )
        s["export_sha"] = digest("export.tar.gz")
        save()
    elif stage == "prepare":
        from recover import recover

        report = recover()
        if (
            report["sha256"]
            != "a3ac96fcd0277fcaa251d2085176dfed325aa5115a6e466cd2d1563fa6041318"
        ):
            raise ValueError("recovery mismatch")
        s["approved_sha"] = report["sha256"]
        once(
            "clean",
            lambda: c.datasets.upload_file(
                "refined.jsonl",
                name="AgentShield verified recovery 2098",
                processing_mode="raw",
                column_mapping=mapping,
            ).dataset_id,
        )
    elif stage == "train":
        if os.getenv("VERIFIED_TRAINING_SHA") != digest(
            "refined.jsonl"
        ) or not 0 < float(os.environ["TRAIN_QUOTE"]) <= float(
            os.environ["REMAINING_HACKATHON_CREDITS"]
        ):
            raise ValueError("verification required")
        validate("refined.jsonl")
        s["approved_sha"] = digest("refined.jsonl")
        once(
            "clean",
            lambda: c.datasets.upload_file(
                "refined.jsonl", processing_mode="raw", column_mapping=mapping
            ).dataset_id,
        )
    elif stage == "submit":
        if (
            s.get("clean") in (None, "pending")
            or s.get("approved_sha") != digest("refined.jsonl")
            or os.getenv("VERIFIED_TRAINING_SHA") != s.get("approved_sha")
        ):
            raise ValueError("unverified")
        if (
            not 0
            < float(os.environ["TRAIN_QUOTE"])
            <= float(os.environ["REMAINING_HACKATHON_CREDITS"])
        ):
            raise ValueError("credits")
        ready = c.datasets.get_status(s["clean"])
        if ready.status != "succeeded" or ready.row_count != 2098:
            raise ValueError("ingestion mismatch")
        s["model"] = os.environ["VERIFIED_MODEL"]
        once(
            "training",
            lambda: c.autoscientist.create(
                dataset_id=s["clean"],
                model=s["model"],
                training_method="instruction",
                max_iterations=1,
                hyperparams={"training_type": "lora"},
                data_format="instruction",
                augmentation_domain_rows=0,
                augmentation_general_rows=0,
            ).id,
        )
    elif stage == "download":
        run = c.autoscientist.wait_for_completion(s["training"], timeout=14400)
        if run.status != "succeeded" or not run.download_available:
            raise RuntimeError("checkpoint unavailable")
        with c.autoscientist.with_streaming_response.download(run.id) as res:
            res.stream_to_file("best-checkpoint.tgz")
        s["checkpoint_sha"] = digest("best-checkpoint.tgz")
        save()
    else:
        raise ValueError(stage)


def validate(p):
    import collections

    def key(j):
        x = json.loads(j["prompt"])
        v = Verdict.model_validate_json(j["completion"])
        return json.dumps([x, v.model_dump()], sort_keys=True)

    original = rows("data/upload.jsonl")
    new = rows(p)
    allowed = set(map(key, original))
    keys = list(map(key, new))
    if not keys or len(set(keys)) != len(keys) or set(keys) - allowed:
        raise ValueError("changed prompts or labels require separate review")
    for a in [original, new]:
        print(
            len(a),
            collections.Counter(json.loads(j["completion"])["category"] for j in a),
        )


if __name__ == "__main__":
    execute(Adaption(timeout=60, max_retries=0), sys.argv[1])
