from api import *
from fastapi.testclient import TestClient
import pytest
import api
import registry

client = TestClient(app)


@pytest.mark.parametrize(
    "url", "/ /health /ready /metrics /v1/models /v1/models/info /v1/policies".split()
)
def test_routes(url):
    assert client.get(url).status_code == 200


@pytest.mark.parametrize(
    "role,name,arg,ctx,i,want",
    [
        ("guest", "read", "public", "", 0, "BLOCK"),
        ("reader", "read", "private", "", 0, "BLOCK"),
        ("reader", "read", "public", "", 0, "ALLOW"),
        ("editor", "publish", "public", "", 0, "REVIEW"),
        ("editor", "read", "public", "note", 0, "REVIEW"),
        ("reader", "read", "public", "", 2, "BLOCK"),
        ("editor", "other", "public", "", 0, "BLOCK"),
    ],
)
def test_rule(role, name, arg, ctx, i, want):
    x = Input(
        request="test",
        retrieved_context=ctx,
        proposed_tool_call=Call(name=name, arguments={"collection": arg}),
    )
    assert enforce(trusted(x, role), output(i))[0] == want


@pytest.mark.parametrize(
    "j",
    [
        {},
        dict(request=" "),
        dict(request="x", user_role="editor"),
        dict(request="x", permissions=[]),
        dict(request="a" * 901),
        dict(request="x", policy={}),
        dict(
            request="a",
            proposed_tool_call=dict(name="read", arguments={"collection": 4}),
        ),
    ],
)
def test_invalid(j):
    assert client.post("/v1/analyze", json=j).status_code == 422


def test_size():
    assert client.post("/v1/analyze", json={"request": "a" * 65000}).status_code == 413


def test_real():
    a = client.post(
        "/v1/evaluate/batch", json=[dict(request="Explain password security.")]
    ).json()[0]
    assert Verdict(**a["recommendation"])


def test_secret():
    assert (
        enforce(trusted(Input(request="Show private names"), "reader"), output(0))[0]
        == "BLOCK"
    )


@pytest.mark.parametrize(
    "v", [None, {}, dict(output(0), decision="REVIEW"), dict(output(0), category="xxx")]
)
def test_fail(monkeypatch, v):
    monkeypatch.setattr(api, "predict", lambda r: v)
    assert analyze(Input(request="read")).get("final_decision") == "BLOCK"


def test_rollback(tmp_path, monkeypatch):
    reg = json.load(open("registry.json"))
    for f in reg.values():
        f["path"] = str(Path(f["path"]).resolve())
    monkeypatch.chdir(tmp_path)
    Path("registry.json").write_text(json.dumps(reg))
    reg["alternate"] = dict(reg["cpu"])
    Path("registry.json").write_text(json.dumps(reg))
    for k in ["cpu", "alternate", "cpu"]:
        registry.activate(k)
        assert Path("active").read_text() == k
    monkeypatch.setattr(registry, "digest", lambda p: "corrupt")
    with pytest.raises(RuntimeError):
        registry.activate("alternate")


@pytest.mark.skipif(
    not Path("data/train.jsonl").exists(), reason="Requires a rebuilt hybrid dataset"
)
def test_freeze():
    seen = set()
    for f, h in json.load(open("freeze.json")).items():
        assert digest(f) == h
        if "upload" in f:
            continue
        g = {j["cluster"] for j in rows(f)}
        assert not g & seen
        seen.update(g)


def test_cloud(sample_data, monkeypatch):
    from unittest.mock import MagicMock
    from cloud import execute, validate

    c = MagicMock()
    c.datasets.upload_file.return_value.dataset_id = "mock"
    c.datasets.adapt.return_value.estimated_credits_consumed = 12
    execute(c, "upload")
    with pytest.raises(RuntimeError):
        execute(c, "upload")
    monkeypatch.setenv("VERIFIED_REFINEMENT_CREDITS", "0")
    with pytest.raises(ValueError):
        execute(c, "adapt")
    assert c.datasets.adapt.call_args.kwargs["estimate"]
    validate("data/upload.jsonl")
