from core import *
import requests
import os
from dotenv import load_dotenv

load_dotenv(".env")
k = "https://www.kaggle.com/api/v1/datasets/download/cyberprince/prompt-injection-and-benign-prompt-dataset"
hf = "https://huggingface.co/datasets/"
urls = {
    "k.zip": k,
    "train": hf
    + "bx33661/open-prompt-guard/resolve/main/data/train-00000-of-00001.parquet",
    **{
        f: hf + "promptprotection/agent-security-datasets/resolve/main/" + f + ".jsonl"
        for f in ["attacks", "benign-hard"]
    },
}


def auth():
    path = Path.home() / ".kaggle"
    token = os.getenv("KAGGLE_API_TOKEN") or (
        (path / "access_token").read_text().strip()
        if (path / "access_token").exists()
        else None
    )
    if token:
        return dict(headers={"Authorization": "Bearer " + token})
    legacy = (
        json.loads((path / "kaggle.json").read_text())
        if (path / "kaggle.json").exists()
        else {}
    )
    u = os.getenv("KAGGLE_USERNAME", legacy.get("username"))
    v = os.getenv("KAGGLE_KEY", legacy.get("key"))
    return dict(auth=(u, v)) if u and v else {}


if __name__ == "__main__":
    Path("raw").mkdir(exist_ok=True)
    hashes = json.load(open("sources.json"))
    for f, url in urls.items():
        p = Path("raw") / f
        if not p.exists():
            res = requests.get(url, timeout=60, **(auth() if f == "k.zip" else {}))
            res.raise_for_status()
            if hashlib.sha256(res.content).hexdigest() != hashes[f]["sha"]:
                raise ValueError("revision drift")
            p.write_bytes(res.content)
        if digest(p) != hashes[f]["sha"]:
            raise ValueError("source mismatch")
