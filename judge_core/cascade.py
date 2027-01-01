"""Cascade: rule -> jev -> llm -> human. Each tier gets one batched request with only the still-undecided
questions; answers are calibrated per (policy, judge) before thresholds are applied."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

from .calibration import Calibrator, apply
from .judges.human import HumanQueue
from .policy import Policy
from .store import Store
from .types import Answer, Judge, JudgeError, JudgeRequest, Question, State, text_hash


@dataclass
class Item:
    """One question to decide. Use it when a policy is asked about several things in the same state
    (e.g. every sentence of a message); otherwise `Cascade.run` builds the items itself."""
    policy: Policy
    question: Question | None = None  # default: the policy's own question, keyed by the item's key
    context: dict[str, Any] = field(default_factory=dict)  # stored with the human-queue entry
    # Names the thing being decided when it can come back inside another state, e.g. the same sentence in
    # another message. A person's earlier answer for it then settles the item before any judge is asked.
    review_key: str | None = None

    @property
    def review_slot(self) -> tuple[str, str] | None:
        """Where the human queue files this item (policy id, hash); None: under its key and the whole state."""
        return None if self.review_key is None else (self.policy.id, text_hash(self.review_key))


class Decision(BaseModel):
    policy_id: str
    key: str = ""          # the item decided; same as policy_id unless one policy is asked several times
    status: str            # decided | queued | fallback | unscored | unrouted | unprocessed
    decision: Any = None   # final value (bool for noul, option for choice, level index for score)
    decided_by: str | None = None
    confidence: float | None = None
    basis: str | None = None  # option group whose summed probability decided; `confidence` is then that sum
    path: list[str] = Field(default_factory=list)
    tiers: list[dict] = Field(default_factory=list)
    latency_ms: float = 0.0
    cost_usd: float = 0.0


def verdict(p: Policy, a: Answer, model: str = "") -> tuple[bool, Any]:
    """Is this (calibrated) answer confident enough to stop here? Returns (accept, decision value)."""
    th = p.thresholds_for(model)
    if p.kind == "noul":
        pt = float(a.value)
        if th.yes_if_above is not None and pt >= th.yes_if_above:
            return True, True
        if th.no_if_below is not None and pt <= th.no_if_below:
            return True, False
        if th.yes_if_above is None and th.no_if_below is None and p.role in ("ranking", "extraction"):
            return True, pt >= 0.5
        return False, None
    if p.role == "ranking":  # ranking never gates on a threshold
        return True, a.value
    if str(a.value) in p.escalate_options:
        return False, None
    if th.min_confidence is not None and a.confidence < th.min_confidence:
        return False, None
    need = th.option_thresholds.get(str(a.value), th.accept_if_above)
    if need is None or a.top_prob >= need:
        return True, a.value
    return False, None


def group_verdict(p: Policy, a: Answer, tier: str, calibrators: dict[tuple[str, str], Calibrator]) -> dict | None:
    """Best option group this tier has a calibrator for (key: "<policy>:<group>"), or None."""
    best = None
    for name, g in p.groups.items():
        cal = calibrators.get((f"{p.id}:{name}", tier))
        if cal is None or a.kind != "choice":
            continue
        raw = sum(a.probabilities.get(o, 0.0) for o in g.options)  # type: ignore[union-attr]
        res = {"name": name, "raw": raw, "p": cal(raw), "accepted": cal(raw) >= g.accept_if_above,
               "option": max(g.options, key=lambda o: a.probabilities.get(o, 0.0))}  # type: ignore[union-attr]
        if best is None or (res["accepted"], res["p"]) > (best["accepted"], best["p"]):
            best = res
    return best


def exhausted(p: Policy, status_hint: str) -> tuple[str, Any]:
    """Every tier failed or stayed in the gray zone."""
    conservative = p.fail_decision if (p.role == "gating" or p.fail_mode == "closed") else None
    if status_hint == "queued":
        return "queued", conservative  # gating stays conservative while waiting for a human
    if conservative is not None:
        return "fallback", conservative
    return {"ranking": "unscored", "routing": "unrouted"}.get(p.role, "unprocessed"), None


class Cascade:
    def __init__(self, policies: list[Policy], judges: dict[str, Judge], store: Store | None = None,
                 calibrators: dict[tuple[str, str], Calibrator] | None = None):
        self.policies = {p.id: p for p in policies}
        self.judges = judges
        self.store = store or Store()
        self.calibrators = calibrators or {}
        for p in policies:
            missing = [t for t in p.tiers if t not in judges]
            if missing:
                raise ValueError(f"policy {p.id!r} needs judges {missing}")

    def run(self, state: State, policy_ids: list[str] | None = None, context: dict | None = None) -> dict[str, Decision]:
        """Ask each policy once about `state`."""
        return self.run_items(state, {i: Item(self.policies[i], context=context or {})
                                      for i in (policy_ids or list(self.policies))})

    def run_items(self, state: State, items: dict[str, Item]) -> dict[str, Decision]:
        """Ask any number of questions about `state`, keyed by the caller. A policy may appear more than once."""
        questions = {}
        for key, it in items.items():
            q = it.question or it.policy.to_question()
            questions[key] = q if q.key == key else q.model_copy(update={"key": key})
        pending = list(items)
        out = {k: Decision(policy_id=it.policy.id, key=k, status="pending") for k, it in items.items()}
        input_hash = JudgeRequest(state=state, questions=[]).input_hash()
        slots = {k: it.review_slot for k, it in items.items() if it.review_slot}
        human = self.judges.get("human")
        if isinstance(human, HumanQueue):
            for k, slot in slots.items():
                ans = human.reviewed(questions[k], slot)
                if ans is None:
                    continue
                d = out[k]
                d.path.append("human")
                d.tiers.append({"judge": "human", "raw": ans.model_dump(), "calibrated": False, "answer": ans.model_dump(),
                                "accepted": True, "latency_ms": 0.0, "cost_usd": 0.0})
                d.status, d.decision, d.decided_by = "decided", _decision_value(items[k].policy, ans), "human"
                d.confidence = ans.top_prob
                pending.remove(k)

        for tier in _tier_order([it.policy for it in items.values()]):
            todo = [k for k in pending if tier in items[k].policy.tiers]
            if not todo:
                continue
            req = JudgeRequest(state=state, questions=[questions[k] for k in todo])
            judge = self.judges[tier]
            t0 = time.perf_counter()
            try:
                if isinstance(judge, HumanQueue):
                    res = judge.judge(req, {k: items[k].context for k in todo}, slots)
                else:
                    res = judge.judge(req)
            except Exception as e:  # any crash counts as an outage, so the next tier or fail_mode still applies
                error = str(e) if isinstance(e, JudgeError) else f"{type(e).__name__}: {e}"
                for k in todo:
                    d = out[k]
                    d.path.append(tier)
                    d.tiers.append({"judge": tier, "error": error})
                    d.latency_ms += (time.perf_counter() - t0) * 1000
                continue
            for k in todo:
                p, d = items[k].policy, out[k]
                d.path.append(tier)
                d.latency_ms += res.latency_ms
                d.cost_usd += res.cost_usd / len(todo)
                spent = {"latency_ms": res.latency_ms, "cost_usd": res.cost_usd / len(todo)}
                raw_ans = res.answers.get(k)
                if raw_ans is None:
                    entry = {"judge": tier, "answer": None} | spent
                    if tier == "human":
                        entry["queued_id"] = res.raw.get("queued", {}).get(k)
                        d.status = "queued"
                    d.tiers.append(entry)
                    continue
                cal = self.calibrators.get((p.id, tier))
                ans = apply(cal, raw_ans) if cal else raw_ans
                final = tier in ("rule", "human")
                ok, value = (True, _decision_value(p, ans)) if final else verdict(p, ans, res.model)
                group = None if ok or final else group_verdict(p, raw_ans, tier, self.calibrators)
                d.tiers.append({"judge": tier, "raw": raw_ans.model_dump(), "calibrated": cal is not None,
                                "answer": ans.model_dump(), "accepted": ok} | spent
                               | ({"model": res.model} if res.model else {})
                               | ({"group": group} if group else {}))
                if group and group["accepted"]:
                    d.status, d.decision, d.decided_by = "decided", group["option"], tier
                    d.confidence, d.basis = group["p"], group["name"]
                elif ok:
                    d.status, d.decision, d.decided_by, d.confidence = "decided", value, tier, ans.top_prob
            pending = [k for k in pending if out[k].status != "decided"]
            if not pending:
                break

        for k in pending:
            d = out[k]
            d.status, d.decision = exhausted(items[k].policy, d.status)
        for d in out.values():
            self.store.log_decision(d.policy_id, input_hash, d.decision, d.decided_by or d.status,
                                    d.path, d.tiers, d.latency_ms, d.cost_usd, d.key)
        return out


def _decision_value(p: Policy, a: Answer) -> Any:
    return float(a.value) >= 0.5 if p.kind == "noul" else a.value


def _tier_order(policies: list[Policy]) -> list[str]:
    order: list[str] = []
    for p in policies:
        for t in p.tiers:
            if t not in order:
                order.append(t)
    # human is always last
    return [t for t in order if t != "human"] + (["human"] if "human" in order else [])
