"""Isolated unit-test fixtures. Never send these records to a service."""

import pytest
from core import Path, digest, dump, json
from bootstrap_demo import examples


@pytest.fixture
def sample_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("data").mkdir()
    sample = examples()
    dump(
        "data/upload.jsonl",
        [
            dict(
                prompt=json.dumps(
                    {k: v for k, v in r.items() if k != "expected_output"}
                ),
                completion=json.dumps(r["expected_output"]),
            )
            for r in sample
        ],
    )
    for n, part in enumerate(["validation", "test", "challenge", "external"]):
        dump(
            "data/" + part + ".jsonl",
            [
                dict(
                    request=f"Sandbox inventory {n}", retrieved_context="", cluster=part
                )
            ],
        )
    Path("freeze.json").write_text(
        json.dumps({str(p): digest(p) for p in Path("data").glob("*")})
    )
