"""Human review queue as the last tier. Already-labeled inputs are answered with confidence 1.0;
everything else is enqueued and left unanswered."""

from __future__ import annotations

import time

from ..store import Store
from ..types import Answer, JudgeRequest, JudgeResult, Question
from .rule import make_answer


class HumanQueue:
    name = "human"

    def __init__(self, store: Store):
        self.store = store

    def reviewed(self, q: Question, slot: tuple[str, str]) -> Answer | None:
        """A person's earlier answer filed under `slot` (policy id, hash), if there is one."""
        found, label = self.store.lookup_label(*slot)
        if not found:
            return None
        try:
            return make_answer(q, label)
        except ValueError:  # the options changed since; the old answer means nothing now
            self.store.reopen(*slot, q.model_dump())
            return None

    def judge(self, req: JudgeRequest, contexts: dict[str, dict] | None = None,
              slots: dict[str, tuple[str, str]] | None = None) -> JudgeResult:
        """`contexts` holds extra information per question key, stored for the reviewer. `slots` says where a
        question is filed; by default under its own key and the hash of the whole state."""
        t0 = time.perf_counter()
        h = req.input_hash()
        answers, queued = {}, {}
        for q in req.questions:
            slot = (slots or {}).get(q.key, (q.key, h))
            answer = self.reviewed(q, slot)
            if answer:
                answers[q.key] = answer
            else:
                queued[q.key] = self.store.enqueue(*slot, req.state, q.model_dump(), (contexts or {}).get(q.key, {}))
        return JudgeResult(judge=self.name, answers=answers,
                           latency_ms=(time.perf_counter() - t0) * 1000, raw={"queued": queued})
