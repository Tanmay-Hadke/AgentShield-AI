import json
from audit_export import audit, rows, dump


def test_quarantine(tmp_path, sample_data):
    a = rows("data/upload.jsonl")
    j = a[0]
    p = json.loads(j["prompt"])
    p["permissions"] = ["fictional"]
    target = next(r["completion"] for r in a if r["completion"] != j["completion"])
    dump(
        tmp_path / "sample",
        [dict(j, completion=target), a[1], a[1], {}, dict(j, prompt=json.dumps(p))],
    )
    stats = audit(tmp_path / "sample", tmp_path)
    assert stats["quarantine"] == dict(
        changed_target=1, duplicate=1, invalid=1, changed_input_or_policy=1
    )
    assert stats["accepted"]["count"] == 1
