"""Reconstruct training-only pairs from the verified Dec 17 Adaption export."""

from audit_export import audit, records, unpack, key
from core import digest, Verdict, rows, dump
import json
import collections
import re
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer


def recover():
    archive = Path("export.tar.gz")
    if (
        digest(archive)
        != "a37065282876b4a6137e6a2442c5bb927f5bff15da3e4dfc099abf55fe85682e"
    ):
        raise ValueError("Unreviewed export")
    out = Path("results/refinement")
    report = audit(archive, out)
    a = list(records(archive))
    orig = rows("data/upload.jsonl")
    if collections.Counter(key(unpack(j)) for j in a) != collections.Counter(
        key(unpack(j)) for j in orig
    ):
        raise ValueError("original pairs differ")
    ids = {
        key(unpack(j)): r for j, r in zip(orig, rows("data/train.jsonl"), strict=True)
    }
    hold = [
        r
        for part in ["validation", "test", "challenge", "external"]
        for r in rows("data/" + part + ".jsonl")
    ]
    omitted = {r["row"] for r in rows(out / "review_queue.jsonl")}
    accepted = []
    log = []
    stats = collections.Counter()
    for n, j in enumerate(a):
        p, v = unpack(j)
        r = ids[key((p, v))]
        try:
            Verdict.model_validate_json(j["enhanced_completion"])
            stats["valid_verdict"] += 1
        except ValueError:
            stats["invalid_verdict"] += 1
        try:
            x = json.loads(j["enhanced_prompt"])
        except (TypeError, ValueError):
            x = None
        same = (
            isinstance(x, dict)
            and set(x) == set(p)
            and all(x[k] == p[k] for k in p if k != "request")
        )
        stats[
            "unchanged_input"
            if x == p
            else "request_only"
            if same
            else "incompatible_input"
        ] += 1
        # AI inspection of this exact checksum. Other edits resolve ambiguity or need review.
        chosen = n in {334, 477, 608, 1108}
        if chosen:
            if not same or r["id"] in {h["id"] for h in hold}:
                raise ValueError("unsafe edit")
            if re.search(r"@|https?:|[0-9]{8}|[\w-]{32}", x["request"]):
                raise ValueError("sensitive string")
            p = x
        action = (
            "excluded" if n in omitted else "request_rewrite" if chosen else "original"
        )
        log.append(
            dict(
                export_index=n,
                id=r["id"],
                source=r["source"],
                source_id=r["source_id"],
                action=action,
            )
        )
        if n not in omitted:
            accepted.append(dict(prompt=json.dumps(p), completion=json.dumps(v)))
    prompts = [unpack(j)[0] for j in accepted]
    if len({key(p).lower() for p in prompts}) != len(prompts):
        raise ValueError("duplicate")
    for r in hold + prompts:
        r["combined"] = r["request"] + " " + r["retrieved_context"]
    for field in ["request", "retrieved_context", "combined"]:
        h = [r[field] for r in hold if r[field]]
        texts = [r[field] for r in prompts if r[field]]
        tf = TfidfVectorizer(analyzer="char", ngram_range=(3, 4)).fit_transform(
            h + texts
        )
        m = (tf[len(h) :] @ tf[: len(h)].T).tocoo()
        stats[field + "_matches"] = sum(int(w >= 0.90) for w in m.data)
        if field != "request" and stats[field + "_matches"]:
            raise ValueError("context collision")
    dump(out / "lineage.jsonl", log)
    dump("refined.jsonl", accepted)
    report.update(
        enhanced=dict(stats),
        recovery=collections.Counter(r["action"] for r in log),
        sha256=digest("refined.jsonl"),
    )
    (out / "quality.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    print(recover()["enhanced"])
