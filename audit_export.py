"""Read exported JSONL without extracting archive paths. Keep changed rows quarantined."""

import json
import tarfile
import collections
from pathlib import Path
from core import Verdict, rows, digest, dump


def records(p):
    if tarfile.is_tarfile(p):
        with tarfile.open(p) as t:
            size = 0
            for member in t:
                if not member.isfile() or not member.name.endswith(".jsonl"):
                    continue
                size += member.size
                if size > 128000000:
                    raise ValueError("unexpected archive size")
                for line in t.extractfile(member):
                    if line.strip():
                        yield json.loads(line)
    else:
        yield from rows(p)


def unpack(j):
    def decode(x):
        return json.loads(x) if isinstance(x, str) else x

    p = decode(j["prompt"])
    v = Verdict.model_validate(decode(j["completion"])).model_dump()
    if not isinstance(p, dict) or not isinstance(p.get("request"), str):
        raise ValueError
    return p, v


def key(p):
    return json.dumps(p, sort_keys=True)


def text(p):
    return (p["retrieved_context"] or p["request"]).strip().lower()


def audit(path, folder):
    from sklearn.feature_extraction.text import TfidfVectorizer

    for f, h in json.load(open("freeze.json")).items():
        if digest(f) != h:
            raise ValueError("freeze mismatch")
    original = rows("data/upload.jsonl")
    index = {key(p): v for p, v in map(unpack, original)}
    hold = [
        text(j)
        for name in ("validation", "test", "challenge", "external")
        for j in rows("data/" + name + ".jsonl")
    ]
    item = list(records(path))
    if not item:
        raise ValueError("no rows found")
    stats = collections.Counter()
    valid = []
    seen = set()
    issues = []
    for n, j in enumerate(item):
        try:
            p, v = unpack(j)
            k = key(p)
            t = text(p)
            if k in seen:
                reason = "duplicate"
            elif k not in index:
                reason = "changed_input_or_policy"
            elif index[k] != v:
                reason = "changed_target"
            else:
                reason = ""
            seen.add(k)
            if not reason:
                valid.append(
                    (n, t, dict(prompt=json.dumps(p), completion=json.dumps(v)))
                )
        except (ValueError, TypeError, KeyError, AttributeError):
            reason = "invalid"
        if reason:
            stats[reason] += 1
            issues.append(dict(row=n, reason=reason))
    clean = []
    if valid:
        x = TfidfVectorizer(analyzer="char", ngram_range=(3, 4)).fit_transform(
            hold + [v[1] for v in valid]
        )
        similarities = (x[len(hold) :] @ x[: len(hold)].T).max(axis=1).toarray().ravel()
        for (n, t, j), score in zip(valid, similarities):
            if score >= 0.90:
                stats["possible_holdout_overlap"] += 1
                issues.append(
                    dict(row=n, reason="possible_holdout_overlap", score=float(score))
                )
            else:
                clean.append(j)

    def metrics(a):
        return dict(
            count=len(a),
            categories=collections.Counter(unpack(j)[1]["category"] for j in a),
            unique_requests=len({unpack(j)[0]["request"] for j in a}),
        )

    result = dict(
        export_sha=digest(path),
        export_rows=len(item),
        original=metrics(original),
        accepted=metrics(clean),
        quarantine=stats,
    )
    folder.mkdir(exist_ok=True)
    dump(folder / "review_queue.jsonl", issues)
    dump(folder / "verified_pairs.jsonl", clean)
    (folder / "comparison.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    path = Path("export.tar.gz")
    if digest(path) != json.load(open("cloud.json"))["export_sha"]:
        raise ValueError("unverified export")
    print(audit(path, Path("results/refinement")))
