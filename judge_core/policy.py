"""Policy = one judgment, defined in YAML. A YAML file may hold one policy or a list of them."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from .types import Kind, Question

Role = Literal["routing", "gating", "ranking", "extraction"]


class Thresholds(BaseModel):
    # noul
    yes_if_above: float | None = None
    no_if_below: float | None = None
    # choice / score
    accept_if_above: float | None = None  # on the top probability
    min_confidence: float | None = None  # on the confidence the backend itself reports
    option_thresholds: dict[str, float] = Field(default_factory=dict)


class OptionGroup(BaseModel):
    """Options that lead to the same action, e.g. "a rerun fixes it". When no single option is confident enough,
    their summed, calibrated probability can still decide. Never applied to an uncalibrated sum."""
    options: list[str]
    accept_if_above: float


class Rule(BaseModel):
    regex: str
    answer: Any
    field: str | None = None  # match only this top-level state field; default: whole state


class Policy(BaseModel):
    id: str
    role: Role
    kind: Kind
    question: str
    criteria: dict[str, str | None] | list[str] | None = None
    options: list[str] | None = None  # shorthand for choice criteria without descriptions
    runtime_criteria: bool = False  # the options are only known per item: pass them to to_question()
    thresholds: Thresholds = Field(default_factory=Thresholds)
    # Overrides per model, matched as a substring of the answering model's name. Probabilities from different
    # models are not comparable, so a threshold tuned on one does not carry over to another.
    model_thresholds: dict[str, Thresholds] = Field(default_factory=dict)
    escalate_options: list[str] = Field(default_factory=list)
    groups: dict[str, OptionGroup] = Field(default_factory=dict)
    fallback: list[str] = Field(default_factory=list)  # tiers after jev, e.g. [llm, human]
    fail_mode: Literal["open", "closed"] = "open"
    fail_decision: Any = None
    rules: list[Rule] = Field(default_factory=list)

    @field_validator("criteria", mode="before")
    @classmethod
    def _yaml_bool_keys(cls, v: Any) -> Any:
        """YAML reads unquoted `true:` / `false:` keys as booleans."""
        return {str(k).lower() if isinstance(k, bool) else k: x for k, x in v.items()} if isinstance(v, dict) else v

    @model_validator(mode="after")
    def _normalize(self) -> Policy:
        if self.kind == "choice" and self.criteria is None and self.options:
            self.criteria = {o: None for o in self.options}
        if self.role == "gating" and self.fail_mode == "closed" and self.fail_decision is None:
            raise ValueError(f"gating policy {self.id!r} with fail_mode=closed needs fail_decision")
        if not self.runtime_criteria:
            self.to_question()  # validate criteria shape early
        return self

    @property
    def tiers(self) -> list[str]:
        return (["rule"] if self.rules else []) + ["jev"] + list(self.fallback)

    def thresholds_for(self, model: str) -> Thresholds:
        return next((t for key, t in self.model_thresholds.items() if key in model), self.thresholds)

    def to_question(self, key: str | None = None, text: str | None = None,
                    criteria: dict[str, str | None] | list[str] | None = None) -> Question:
        """The policy as a question. The arguments override parts of it when one policy is asked about many items."""
        return Question(key=key or self.id, kind=self.kind, instructions=text or self.question,
                        criteria=self.criteria if criteria is None else criteria)


def parse_policies(text: str) -> list[Policy]:
    """YAML text: one policy, a list of them, or several documents separated by `---`."""
    items = [d for doc in yaml.safe_load_all(text) for d in (doc if isinstance(doc, list) else [doc]) if d]
    return _unique([Policy.model_validate(d) for d in items])


def load_policies(path: str | Path) -> list[Policy]:
    """A YAML file, or a directory of them."""
    path = Path(path)
    files = sorted(path.glob("*.y*ml")) if path.is_dir() else [path]
    return _unique([p for f in files for p in parse_policies(f.read_text(encoding="utf-8"))])


def _unique(policies: list[Policy]) -> list[Policy]:
    ids = [p.id for p in policies]
    if dup := {i for i in ids if ids.count(i) > 1}:
        raise ValueError(f"duplicate policy ids: {sorted(dup)}")
    return policies
