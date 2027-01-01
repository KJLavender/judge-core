# judge-core

**English** | [繁體中文](README.zh-TW.md)

judge-core is a small Python library for programs that have to make many small decisions: why did this build fail, does this message leak a secret, which team gets this ticket. It asks the cheapest judge first and moves on to a more expensive one only when the answer is not certain enough.

```
rules --no match--> decision model --unsure--> LLM --unsure--> a person
```

- Rules are regular expressions or Python functions. They are free and instant.
- The decision model is a small model that returns a probability for each option, for example [Jev](https://api.typesafe.ai), or an open one such as Kev-4B served by llama.cpp.
- The LLM runs through the local Claude Code command (`claude -p`), so it uses your Claude subscription and needs no API key.
- The person sees a review queue. Once they label a case, the same case is answered from that label.

Every decision is stored in SQLite with the answer of each step, its probability, time and cost, so you can look up later why something was decided.

## Who uses it

- [ops-judge](https://github.com/KJLavender/ops-judge): decides whether a failed CI run needs a code fix or just a rerun
- [office-judge](https://github.com/KJLavender/office-judge): leak checks, ticket routing and action items for office text
- [drive-failure](https://github.com/KJLavender/drive-failure): decides whether to replace a hard drive, watch it or leave it

The code started inside ops-judge. office-judge had its own copy with a different interface. This package replaces both.

## Install

It is not on PyPI. Install a tagged version from GitHub (Python 3.11 or newer):

```bash
pip install "judge-core @ https://github.com/KJLavender/judge-core/archive/refs/tags/v0.1.1.tar.gz"
```

## Use it

A question is written as a policy in YAML:

```yaml
id: ticket_team
role: routing
kind: choice            # noul = yes/no, choice = pick one, score = ordered levels
question: Which team should handle this ticket?
criteria: {IT: computers and accounts, HR: leave and payroll}
rules: [{regex: "VPN|password", answer: IT}]
thresholds: {accept_if_above: 0.8}
fallback: [llm, human]  # where to go after the decision model
```

```python
from judge_core import Cascade, HumanQueue, JevJudge, LLMJudge, RuleJudge, Store, load_policies

policies = load_policies("ticket.yaml")      # a file or a folder
store = Store("decisions.sqlite")
cascade = Cascade(policies, {
    "rule": RuleJudge.from_policies(policies),
    "jev": JevJudge(),
    "llm": LLMJudge(),
    "human": HumanQueue(store),
}, store)

d = cascade.run("My VPN stopped working")["ticket_team"]
print(d.decision, d.decided_by, d.path)      # IT rule ['rule']
```

If a judge fails (no network, no key, a bad reply), the next one is asked. If nobody is sure, `role` decides what happens. A `gating` policy, one that can block something, gives its `fail_decision`. The others give no answer.

To try it without any model, use `FakeJudge(lambda state, question: ("IT", 0.9))` in place of `JevJudge()` and `LLMJudge()`.

### Several questions about the same text

`run` asks every policy once. To ask one policy about many things, for example every sentence of a message, use `run_items`. All open questions go out in one request per step:

```python
from judge_core import Item

items = {f"s{i}": Item(policy, policy.to_question(text=f"{policy.question}\n\n{sentence}"))
         for i, sentence in enumerate(sentences)}
decisions = cascade.run_items(message, items)
```

A person's answer normally counts only for the exact same message. To reuse it when the same sentence turns up in another message, give the item a `review_key`, here `Item(policy, question, review_key=sentence)`. The earlier answer is then used before any judge is asked, and the sentence is never queued twice.

### Thresholds

- `accept_if_above` looks at the probability of the chosen option. `option_thresholds` sets a different bar for single options.
- `min_confidence` looks at the confidence the model itself reports, which can differ from the probability.
- `yes_if_above` and `no_if_below` are for yes/no questions. Anything between them goes to the next judge.
- `model_thresholds` holds separate thresholds per model. A threshold tuned on one model does not fit another.

### Calibration and evaluation

A model that says 0.9 is not always right nine times out of ten. `judge_core.calibration` fits a correction (isotonic or Platt) from labelled cases, and `Cascade` applies it before the thresholds.

`judge_core.evaluate` runs a judge over labelled data and reports accuracy, latency, cost, calibration error, threshold sweeps, and how often the second judge corrects the first. Its plots need `matplotlib`.

## Settings

| Variable | Default | |
| --- | --- | --- |
| `TYPESAFE_API_KEY` | | needed unless the decision model runs on this machine or your local network |
| `JEV_BASE_URL` | `https://api.typesafe.ai/v1/systemone` | point it at a local llama.cpp server to use an open model |
| `JEV_MODEL` | `jev-latest` | |
| `JEV_TIMEOUT` | `10` | seconds |
| `JUDGE_LLM_MODEL` | `claude-sonnet-5-5` | |
| `JUDGE_LLM_EFFORT` | `medium` | |

The older names `OPSJUDGE_LLM_MODEL` and `OPSJUDGE_LLM_EFFORT` still work.

## Tests

```bash
pip install -e ".[dev]"
python -m pytest -q      # 53 tests, no network needed
```

## License

[MIT](LICENSE)
