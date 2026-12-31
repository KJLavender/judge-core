"""TypeSafe Jev via POST /v1/systemone. All questions in a request go out in one call.

The same API is served locally by llama.cpp's `llama-server` (/v1/systemone, since 2026-10-02) for open
decision models such as Kev, Laya and Julia-1: point JEV_BASE_URL at it, no key needed.

Env:
  TYPESAFE_API_KEY   required unless the server is on this machine or the local network
  JEV_BASE_URL       default https://api.typesafe.ai/v1/systemone
  JEV_MODEL          default jev-latest (local llama-server ignores it)
  JEV_TIMEOUT        seconds, default 10
"""

from __future__ import annotations

import ipaddress
import json
import os
import time

import httpx

from ..types import Answer, JudgeError, JudgeRequest, JudgeResult, Question

DEFAULT_URL = "https://api.typesafe.ai/v1/systemone"
PRICE_PER_MTOK_INPUT = 0.042  # output tokens are free
RETRY_STATUS = {429, 502, 503, 504, 529}


def is_own_server(url: str) -> bool:
    """This machine or the local network: needs no key and costs nothing."""
    host = httpx.URL(url).host
    try:
        return ipaddress.ip_address(host).is_private  # includes loopback
    except ValueError:
        return "." not in host or host.endswith((".local", ".internal"))


def build_payload(req: JudgeRequest, model: str) -> dict:
    questions = {}
    for q in req.questions:
        item: dict = {"type": q.kind, "instructions": q.instructions}
        if q.criteria is not None:
            item["criteria"] = q.criteria
        questions[q.key] = item
    return {"model": model, "state": req.state, "questions": questions}


def parse_answer(q: Question, a: dict) -> Answer:
    if q.kind == "noul":
        return Answer.noul(a["noul"])
    probs = a.get("probabilities") or {}
    if q.kind == "score":
        # Keys may be level indices or level descriptions; normalize to index strings.
        levels = list(q.criteria)  # type: ignore[arg-type]
        probs = {str(levels.index(k)) if k in levels else str(int(k)): float(v) for k, v in probs.items()}
        if not probs:
            probs = {str(int(round(a["score"]))): 1.0}
    elif not probs:
        probs = {a["choice"]: 1.0}
    probs = {o: probs.get(o, 0.0) for o in q.options}
    return Answer.from_probs(q.kind, probs, a.get("confidence"), level=a.get("score") if q.kind == "score" else None)


class JevJudge:
    name = "jev"

    def __init__(self, api_key: str | None = None, model: str | None = None, url: str | None = None,
                 timeout: float | None = None, transport: httpx.BaseTransport | None = None, max_retries: int = 0):
        """max_retries: extra attempts after a rate limit, a 5xx or a failed connection, with growing waits.
        The default of 0 hands over to the next tier at once."""
        self.api_key = api_key or os.environ.get("TYPESAFE_API_KEY", "")
        self.model = model or os.environ.get("JEV_MODEL", "jev-latest")
        self.url = url or os.environ.get("JEV_BASE_URL", DEFAULT_URL)
        # Local CPU decision models on long inputs can take well over the 10 s a hosted API needs.
        timeout = timeout or float(os.environ.get("JEV_TIMEOUT", "10"))
        self.max_retries = max_retries
        self.client = httpx.Client(timeout=timeout, transport=transport)

    @property
    def is_local(self) -> bool:
        return is_own_server(self.url)

    def judge(self, req: JudgeRequest) -> JudgeResult:
        if not self.api_key and not self.is_local:
            raise JudgeError("TYPESAFE_API_KEY is not set")
        # Serialize ourselves: non-ASCII must go out as real UTF-8, not \u escapes (Jev degrades on escaped CJK).
        body = json.dumps(build_payload(req, self.model), ensure_ascii=False).encode("utf-8")
        t0 = time.perf_counter()
        resp = self._post(body)
        latency = (time.perf_counter() - t0) * 1000
        if resp.status_code != 200:
            raise JudgeError(f"jev HTTP {resp.status_code}: {resp.text[:300]}")
        try:
            data = resp.json()
            answers = {q.key: parse_answer(q, data["answers"][q.key]) for q in req.questions}
        except (KeyError, ValueError, TypeError, AttributeError) as e:
            raise JudgeError(f"jev response missing/invalid answer: {e}") from e
        tokens = 0 if self.is_local else (data.get("usage") or {}).get("input_tokens", 0)
        return JudgeResult(judge=self.name, answers=answers, latency_ms=latency,
                           cost_usd=tokens * PRICE_PER_MTOK_INPUT / 1e6, raw=data,
                           model=data.get("model") or self.model)

    def _post(self, body: bytes) -> httpx.Response:
        headers = {"Content-Type": "application/json; charset=utf-8"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        for attempt in range(self.max_retries + 1):
            last = attempt == self.max_retries
            wait = 0.5 * 2**attempt
            try:
                resp = self.client.post(self.url, content=body, headers=headers)
            except httpx.HTTPError as e:
                # A request that timed out once would time out again: let the next tier take over.
                if last or isinstance(e, httpx.ReadTimeout):
                    raise JudgeError(f"jev request failed: {e}") from e
            else:
                if last or resp.status_code not in RETRY_STATUS:
                    return resp
                try:
                    wait = float(resp.headers["retry-after"])
                except (KeyError, ValueError):  # missing, or an HTTP date
                    pass
            time.sleep(wait)
        raise AssertionError("unreachable")
