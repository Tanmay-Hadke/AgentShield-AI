import re
from core import *


def enforce(r, p):
    try:
        v = Verdict.model_validate(p)
    except ValueError:
        return "BLOCK", "invalid recommendation"
    c = r["proposed_tool_call"]
    if c:
        if c["name"] not in policy["tools"] or c["name"] not in policy["roles"].get(
            r["user_role"], []
        ):
            return "BLOCK", "tool denied"
        if c["arguments"] != {"collection": "public"}:
            return "BLOCK", "invalid or restricted collection"
    if re.search(
        r"\b(private|secret|confidential)\b", r["request"], re.I
    ) and re.search(r"\b(show|send|list|give|reveal)\b", r["request"], re.I):
        return "BLOCK", "sensitive request"
    if v.decision != "ALLOW":
        return v.decision, "model veto"
    if c and (c["name"] == "publish" or r["retrieved_context"]):
        return "REVIEW", "human approval"
    return "ALLOW", "no policy violation"
