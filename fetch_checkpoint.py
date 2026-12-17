from dotenv import dotenv_values
from adaption import Adaption
from core import Path, json, digest
import tarfile

f = Path("cloud.json")
s = json.loads(f.read_text())
c = Adaption(
    api_key=dotenv_values(".env")["ADAPTION_API_KEY"], timeout=180, max_retries=2
)
p = Path("best-checkpoint.tgz")
try:
    if not p.exists():
        tmp = p.with_suffix(".part")
        with c.autoscientist.with_streaming_response.download(s["training"]) as res:
            res.stream_to_file(str(tmp))
        tmp.rename(p)
    print(p.stat().st_size)
    s["checkpoint_sha"] = digest(p)
    f.write_text(json.dumps(s, indent=2))
    with tarfile.open(p) as t:
        print([(m.name, m.size) for m in t][:20])
except Exception as e:
    print(type(e).__name__, getattr(e, "status_code", None))
