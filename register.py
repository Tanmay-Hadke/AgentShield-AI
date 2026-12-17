from core import *

Path("registry.json").write_text(
    json.dumps(
        {
            k: dict(path=p, sha=digest(p))
            for k, p in dict(
                cpu="models/cpu.npz", head="models/head.safetensors"
            ).items()
        },
        indent=2,
    )
)
