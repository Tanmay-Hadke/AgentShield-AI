from pathlib import Path
import requests
import concurrent.futures
import json
import hashlib
import time
import os

root = Path("models/qwen-base")
root.mkdir(exist_ok=True, parents=True)
d = json.load(open("docs/qwen_snapshot.json"))
url = "https://huggingface.co/Qwen/Qwen3.5-2B/resolve/" + d["sha"] + "/"
name = "model.safetensors-00001-of-00001.safetensors"
size = 4548221488
p = root / name
chunk = 16 * 1024**2
fd = os.open(p, os.O_CREAT | os.O_RDWR, 0o644)


def get(i):
    for attempt in range(4):
        try:
            if isinstance(i, str):
                r = requests.get(url + i, timeout=60)
                r.raise_for_status()
                (root / i).write_bytes(r.content)
                return
            end = min(size, i + chunk) - 1
            with requests.get(
                url + name,
                headers={"Range": f"bytes={i}-{end}"},
                stream=True,
                timeout=80,
            ) as r:
                if r.status_code != 206 or not r.headers.get(
                    "Content-Range", ""
                ).startswith(f"bytes {i}-{end}/"):
                    raise ValueError(r.status_code)
                data = r.content
                if len(data) != end - i + 1:
                    raise ValueError("size")
                os.pwrite(fd, data, i)
                print(i, flush=True)
                return
        except Exception as e:
            print(
                type(e).__name__,
                getattr(e, "args", [])[:1] if isinstance(e, ValueError) else "",
                flush=True,
            )
            time.sleep(2)
    raise RuntimeError(i)


with concurrent.futures.ThreadPoolExecutor(12) as ex:
    list(
        ex.map(
            get,
            [
                j["rfilename"]
                for j in d["siblings"]
                if j["rfilename"].endswith((".jinja", ".json", ".txt", "LICENSE"))
            ]
            + list(range(0, size, chunk)),
        )
    )
os.close(fd)
with p.open("rb") as f:
    h = hashlib.file_digest(f, "sha256").hexdigest()
if h != "aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1":
    raise ValueError("sha")
print(h)
