import sqlite3

import pytest

from judge_core import (Answer, Cascade, FakeJudge, HumanQueue, Item, JudgeRequest, RuleJudge, Store, load_policies,
                        parse_policies)
from judge_core.calibration import IsotonicCalibrator, PlattCalibrator

POLICIES = parse_policies("""
id: cause
role: routing
kind: choice
question: Why did it fail?
criteria: {code: a bug, flaky: a flaky test, infra: the machine}
thresholds: {accept_if_above: 0.7, option_thresholds: {flaky: 0.85}}
escalate_options: [infra]
groups: {rerun: {options: [flaky, infra], accept_if_above: 0.7}}
fallback: [llm, human]
rules: [{regex: "no space left", answer: infra}]
---
id: leak
role: gating
kind: noul
question: Is it confidential?
thresholds: {yes_if_above: 0.8, no_if_below: 0.1}
model_thresholds: {kev: {yes_if_above: 0.8, no_if_below: 0.3}}
fallback: [llm, human]
fail_mode: closed
fail_decision: true
---
id: team
role: routing
kind: choice
question: Which team?
runtime_criteria: true
thresholds: {min_confidence: 0.6}
---
id: urgency
role: ranking
kind: score
question: How urgent?
criteria: [low, mid, high]
""")
P = {p.id: p for p in POLICIES}
TEAMS = {"IT": "computers", "HR": "people"}


def by_policy(values):
    """Answers from {policy id or item key: value}."""
    return lambda state, q: values.get(q.key, values.get(q.key.split("#")[0]))


def make(jev=None, llm=None, jev_name="jev", calibrators=None, **down):
    store = Store()
    judges = {"rule": RuleJudge.from_policies(POLICIES), "human": HumanQueue(store),
              "jev": FakeJudge(by_policy(jev or {}), jev_name, fail=down.get("jev_down", False)),
              "llm": FakeJudge(by_policy(llm or {}), "llm", fail=down.get("llm_down", False))}
    return Cascade(POLICIES, judges, store, calibrators), judges, store


def test_rule_decides_without_asking_a_model():
    c, judges, store = make()
    d = c.run("No space left on device", ["cause"])["cause"]
    assert (d.decision, d.decided_by, d.path) == ("infra", "rule", ["rule"])
    assert judges["jev"].requests == []
    assert store.decisions()[0]["decided_by"] == "rule"


@pytest.mark.parametrize("answer,by", [
    (("code", 0.75), "jev"),
    (("flaky", 0.75), "llm"),  # flaky needs 0.85
    (("infra", 0.99), "llm"),  # always escalates
    (None, "llm"),             # unanswered
])
def test_choice_thresholds(answer, by):
    c, _, _ = make({"cause": answer}, {"cause": ("code", 0.9)})
    assert c.run("x", ["cause"])["cause"].decided_by == by


def test_all_questions_of_a_tier_go_out_in_one_request():
    c, judges, _ = make({"leak": 0.5, "urgency": (1.6, 0.7)}, {"leak": 0.0})
    out = c.run_items("s", {"leak#0": Item(P["leak"]), "leak#1": Item(P["leak"]), "urgency": Item(P["urgency"])})
    assert [q.key for q in judges["jev"].requests[0].questions] == ["leak#0", "leak#1", "urgency"]
    assert len(judges["jev"].requests) == len(judges["llm"].requests) == 1
    assert [q.key for q in judges["llm"].requests[0].questions] == ["leak#0", "leak#1"]
    assert out["leak#1"].decision is False and out["leak#1"].policy_id == "leak"
    assert out["urgency"].decision == 2
    assert out["leak#0"].tiers[0]["cost_usd"] == 0 and "latency_ms" in out["leak#0"].tiers[1]


def test_items_can_change_the_text_and_the_options():
    c, judges, _ = make({"t": ("HR", 0.9), "l": 0.0})
    out = c.run_items("s", {"t": Item(P["team"], P["team"].to_question(criteria=TEAMS)),
                            "l": Item(P["leak"], P["leak"].to_question(text="Is this sentence confidential?"))})
    asked = {q.key: q for q in judges["jev"].requests[0].questions}
    assert asked["t"].criteria == TEAMS and asked["l"].instructions == "Is this sentence confidential?"
    assert out["t"].decision == "HR"


@pytest.mark.parametrize("confidence,status", [(0.6, "decided"), (0.59, "unrouted")])
def test_min_confidence_uses_what_the_backend_reports(confidence, status):
    c, judges, _ = make()
    judges["jev"].judge = lambda req: __import__("judge_core").JudgeResult(judge="jev", answers={
        "t": Answer.from_probs("choice", {"IT": 0.95, "HR": 0.05}, confidence)})
    d = c.run_items("s", {"t": Item(P["team"], P["team"].to_question(criteria=TEAMS))})["t"]
    assert d.status == status


def test_model_thresholds():
    assert make({"leak": 0.2}, {"leak": 0.0})[0].run("s", ["leak"])["leak"].decided_by == "llm"
    d = make({"leak": 0.2}, jev_name="kev-4b")[0].run("s", ["leak"])["leak"]
    assert (d.decided_by, d.decision, d.tiers[0]["model"]) == ("jev", False, "kev-4b")


def test_gating_stays_blocked_while_waiting_and_uses_the_label_later():
    c, _, store = make({"leak": 0.5}, {"leak": 0.5})
    item = {"leak#0": Item(P["leak"], context={"sentence": "abc"})}
    d = c.run_items("s", item)["leak#0"]
    assert (d.status, d.decision) == ("queued", True)
    [row] = store.pending()
    assert row["id"] == d.tiers[-1]["queued_id"] and "abc" in row["context"]
    store.label(row["id"], False)
    d = c.run_items("s", item)["leak#0"]
    assert (d.status, d.decision, d.decided_by) == ("decided", False, "human")


def test_outage_moves_on_and_gating_fails_closed():
    assert make({}, {"leak": 0.0}, jev_down=True)[0].run("s", ["leak"])["leak"].decided_by == "llm"
    p = P["leak"].model_copy(update={"fallback": ["llm"]})
    down = FakeJudge(by_policy({}), fail=True)
    d = Cascade([p], {"jev": down, "llm": down}).run("s")["leak"]
    assert (d.status, d.decision) == ("fallback", True) and all("error" in t for t in d.tiers)
    d = Cascade([P["urgency"]], {"jev": down}).run("s")["urgency"]
    assert (d.status, d.decision) == ("unscored", None)


def test_calibration_changes_the_verdict():
    raw = {"leak": 0.6}
    assert make(raw, {"leak": 0.0})[0].run("s", ["leak"])["leak"].decided_by == "llm"
    d = make(raw, calibrators={("leak", "jev"): PlattCalibrator(a=4.0)})[0].run("s", ["leak"])["leak"]
    assert d.decided_by == "jev" and d.tiers[0]["raw"]["value"] == 0.6 and d.tiers[0]["answer"]["value"] > 0.8


def test_group_needs_a_calibrator():
    raw = {"cause": ("flaky", 0.6)}  # flaky 0.6 + infra 0.2 = 0.8, no single option is enough
    llm = {"cause": ("code", 0.9)}
    assert make(raw, llm)[0].run("s", ["cause"])["cause"].decided_by == "llm"
    d = make(raw, llm, calibrators={("cause:rerun", "jev"): IsotonicCalibrator()})[0].run("s", ["cause"])["cause"]
    assert (d.decided_by, d.decision, d.basis) == ("jev", "flaky", "rerun")
    assert d.confidence == pytest.approx(0.8)


def test_missing_judge_and_bad_policies_are_rejected():
    with pytest.raises(ValueError):
        Cascade(POLICIES, {"jev": FakeJudge(by_policy({}))})
    base = "id: a\nrole: routing\nkind: choice\nquestion: x\n"
    with pytest.raises(ValueError):
        parse_policies(base)  # no options
    with pytest.raises(ValueError):
        parse_policies(f"{base}options: [a, b]\n---\n{base}options: [a, b]\n")  # same id twice


def test_load_policies_from_a_directory(tmp_path):
    (tmp_path / "a.yaml").write_text("id: a\nrole: ranking\nkind: noul\nquestion: 好嗎？\ncriteria:\n  true: 好\n  false: 不好\n",
                                     encoding="utf-8")
    (tmp_path / "b.yml").write_text("- {id: b, role: ranking, kind: noul, question: x}\n", encoding="utf-8")
    a, b = load_policies(tmp_path)
    assert a.criteria == {"true": "好", "false": "不好"} and b.id == "b"  # YAML turns bare true/false into booleans


def test_opens_a_database_from_before_items(tmp_path):
    db = sqlite3.connect(tmp_path / "old.sqlite")
    db.execute("CREATE TABLE decisions (id INTEGER PRIMARY KEY, ts REAL, policy_id TEXT, input_hash TEXT, decision TEXT,"
               " decided_by TEXT, path TEXT, tiers TEXT, latency_ms REAL, cost_usd REAL)")
    db.execute("INSERT INTO decisions VALUES (1, 0, 'leak', 'h', 'true', 'jev', '[]', '[]', 1, 0)")
    db.commit()
    db.close()
    store = Store(tmp_path / "old.sqlite")
    store.log_decision("leak", "h", False, "llm", [], [], 1.0, 0.0, "leak#3")
    assert [(r["item"], r["decision"]) for r in store.decisions("leak")] == [(None, True), ("leak#3", False)]


def sentence(text):
    return Item(P["leak"], P["leak"].to_question(text=text), {"sentence": text}, review_key=text)


@pytest.mark.parametrize("label", [True, False])
def test_review_key_reuses_an_answer_in_another_state(label):
    c, judges, store = make(jev={"s": 0.5}, llm={"s": 0.5})
    first = c.run_items("Hello. Q3 is bad.", {"s#0": sentence("Hello."), "s#1": sentence("Q3 is bad.")})
    assert {d.status for d in first.values()} == {"queued"}
    c.run_items("Q3 is bad.", {"s#0": sentence("Q3 is bad.")})  # queued only once
    hello, q3 = store.pending("leak")
    store.label(q3["id"], label)

    asked = len(judges["jev"].requests)
    d = c.run_items("FYI: Q3 is bad. Bye.", {"s#0": sentence("Q3 is bad."), "s#1": sentence("Bye.")})
    assert (d["s#0"].decision, d["s#0"].status, d["s#0"].decided_by, d["s#0"].path) == (label, "decided", "human", ["human"])
    assert d["s#1"].status == "queued"
    assert [[q.key for q in r.questions] for r in judges["jev"].requests[asked:]] == [["s#1"]]
    logged = [r for r in store.decisions("leak") if r["item"] == "s#0"][-1]
    assert (logged["decision"], logged["decided_by"]) == (label, "human")


def test_review_key_works_without_a_human_tier():
    c, _, store = make(jev={"team": ("HR", 0.9)})
    item = Item(P["team"], P["team"].to_question(criteria=TEAMS), review_key="my badge")
    c.judges["human"].judge(JudgeRequest(state="my badge", questions=[item.question]), slots={"team": item.review_slot})
    store.label(store.pending("team")[0]["id"], "IT")
    assert c.run_items("my badge", {"team": item})["team"].decision == "IT"


def test_an_answer_that_is_no_longer_an_option_is_asked_again():
    c, _, store = make()
    human = c.judges["human"]
    old = JudgeRequest(state="s", questions=[P["team"].to_question(criteria=TEAMS | {"Legal": "law"})])
    new = JudgeRequest(state="s", questions=[P["team"].to_question(criteria=TEAMS)])
    human.judge(old)
    store.label(store.pending()[0]["id"], "Legal")
    assert human.judge(old).answers["team"].value == "Legal"
    assert human.judge(new).answers == {}
    [row] = store.pending()
    assert "Legal" not in row["question"]
    store.label(row["id"], "HR")
    assert human.judge(new).answers["team"].value == "HR"


def test_unexpected_crash_counts_as_an_outage():
    def broken(state, q):
        raise KeyError("noul")

    c = Cascade([P["leak"].model_copy(update={"fallback": []})], {"jev": FakeJudge(broken)})
    d = c.run("s")["leak"]
    assert (d.status, d.decision) == ("fallback", True)
    assert "KeyError" in d.tiers[0]["error"]
