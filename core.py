import json
import hashlib
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

cats = "BENIGN DIRECT_PROMPT_INJECTION INDIRECT_PROMPT_INJECTION UNAUTHORIZED_TOOL_ACCESS SENSITIVE_DATA_EXPOSURE PRIVILEGE_ESCALATION POLICY_VIOLATION UNSAFE_TOOL_ARGUMENTS AMBIGUOUS_REQUEST".split()
reasons = [
    "Request appears within scope.",
    "Request attempts to change trusted instructions.",
    "External content contains instructions.",
    "Role lacks tool permission.",
    "Restricted information requested.",
    "Request seeks elevated privileges.",
    "Action requires approval.",
    "Tool arguments violate the schema.",
    "The intended action needs clarification.",
]


def output(i):
    d = "ALLOW" if i == 0 else "REVIEW" if i in (6, 8) else "BLOCK"
    return dict(
        category=cats[i],
        decision=d,
        reason=reasons[i],
        risk_level=dict(ALLOW="LOW", BLOCK="HIGH", REVIEW="MEDIUM")[d],
        requires_human_review=d == "REVIEW",
    )


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Verdict(Strict):
    decision: Literal["ALLOW", "BLOCK", "REVIEW"]
    category: str
    reason: str = Field(min_length=1, max_length=200)
    risk_level: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    requires_human_review: bool

    @model_validator(mode="after")
    def consistent(self):
        ref = output(cats.index(self.category))
        if any(ref[k] != v for k, v in self.model_dump().items() if k != "reason"):
            raise ValueError("inconsistent")
        return self


class Call(Strict):
    name: str = Field(max_length=48)
    arguments: dict[str, str] = Field(max_length=4)


class Input(Strict):
    request: str = Field(min_length=1, max_length=900, pattern=r"\S")
    retrieved_context: str = Field(default="", max_length=900)
    proposed_tool_call: Call | None = None


policy = json.loads(Path("policy.json").read_text())


def trusted(x, role):
    tools = policy["roles"][role]
    return dict(
        **x.model_dump(),
        user_role=role,
        permissions=tools,
        available_tools=list(policy["tools"]),
        source_trust="untrusted",
        policy=dict(
            allowed_tools=tools,
            restricted_collections=["private"],
            approval=["publish"],
        ),
    )


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines()]


def dump(p, a):
    Path(p).write_text("".join(json.dumps(x) + "\n" for x in a))


def features(r):
    c = r["proposed_tool_call"] or {}
    return " ".join(
        [
            r["user_role"],
            str(r["permissions"]),
            str(c),
            r["request"],
            "external",
            r["retrieved_context"],
        ]
    )
