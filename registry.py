from core import *


def verify(name):
    reg = json.load(open("registry.json"))
    f = reg[name]
    if digest(f["path"]) != f["sha"]:
        raise RuntimeError("checksum mismatch")
    return f


def activate(name):
    verify(name)
    Path("active.tmp").write_text(name)
    Path("active.tmp").replace("active")


if __name__ == "__main__":
    import sys

    activate(sys.argv[1])
