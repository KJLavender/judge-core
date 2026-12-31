"""Scripted judge for tests and offline demos."""

from __future__ import annotations

from typing import Any, Callable

from ..types import Answer, JudgeError, JudgeRequest, JudgeResult, Question, State

# noul -> P(true); choice -> (option, confidence); score -> (level, confidence); None -> leave unanswered
Responder = Callable[[State, Question], Any]


class FakeJudge:
    """Asks `responder(state, question)` for every answer. `fail=True` simulates an outage. Records requests."""

    def __init__(self, responder: Responder, name: str = "fake", fail: bool = False):
        self.responder, self.name, self.fail = responder, name, fail
        self.requests: list[JudgeRequest] = []

    def judge(self, req: JudgeRequest) -> JudgeResult:
        self.requests.append(req)
        if self.fail:
            raise JudgeError(f"{self.name} is down")
        answers = {}
        for q in req.questions:
            r = self.responder(req.state, q)
            if r is not None:
                answers[q.key] = Answer.noul(r) if q.kind == "noul" else spread(q, *r)
        return JudgeResult(judge=self.name, answers=answers, model=self.name)


def spread(q: Question, value: str | float, confidence: float) -> Answer:
    """An answer from a backend that names one option (or a level such as 1.6) and how sure it is.
    The rest of the probability is shared equally by the other options."""
    level = float(value) if q.kind == "score" else None
    top = str(round(level)) if level is not None else str(value)
    if top not in q.options:
        raise ValueError(f"{value!r} is not an option of {q.key!r}")
    rest = (1 - confidence) / (len(q.options) - 1) if len(q.options) > 1 else 0.0
    return Answer(kind=q.kind, value=int(top) if q.kind == "score" else top, confidence=confidence, level=level,
                  probabilities={o: confidence if o == top else rest for o in q.options})
