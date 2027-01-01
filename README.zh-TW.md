# judge-core

[English](README.md) | **繁體中文**

judge-core 是一個小型 Python 函式庫，給需要做很多小判斷的程式用：這次 build 為什麼失敗、這則訊息有沒有洩密、這張工單該給哪一組。它先問最便宜的判斷器，答案不夠確定時，才往後問比較貴的。

```
規則 --沒中--> 決策模型 --不確定--> LLM --不確定--> 人
```

- 規則是正規表示式或 Python 函式，不用錢，馬上有結果。
- 決策模型是會替每個選項算出機率的小模型，例如 [Jev](https://api.typesafe.ai)，或用 llama.cpp 跑的開源模型（像 Kev-4B）。
- LLM 透過本機的 Claude Code 指令（`claude -p`）執行，用的是你的 Claude 訂閱，不需要 API key。
- 人看到的是一個待審佇列。標記過的案例再出現時，直接用那個標記回答。

每個決定都存進 SQLite，包含每一步的答案、機率、時間和費用，之後可以查當初為什麼這樣判。

## 誰在用

- [ops-judge](https://github.com/KJLavender/ops-judge)：判斷 CI 失敗是要改程式，還是重跑就好
- [office-judge](https://github.com/KJLavender/office-judge)：辦公室文字的洩密檢查、工單分派和待辦事項
- [drive-failure](https://github.com/KJLavender/drive-failure)：判斷硬碟要更換、觀察還是不用管

這份程式最早在 ops-judge 裡，office-judge 另外有一份介面不同的版本。這個套件取代了那兩份。

## 安裝

沒有放上 PyPI。從 GitHub 安裝指定版本（需要 Python 3.11 以上）：

```bash
pip install "judge-core @ https://github.com/KJLavender/judge-core/archive/refs/tags/v0.1.1.tar.gz"
```

## 使用方式

一個問題寫成一份 YAML policy：

```yaml
id: ticket_team
role: routing
kind: choice            # noul = 是非題，choice = 選一個，score = 有順序的等級
question: 這張工單該由哪一組處理？
criteria: {IT: 電腦和帳號, HR: 請假和薪資}
rules: [{regex: "VPN|密碼", answer: IT}]
thresholds: {accept_if_above: 0.8}
fallback: [llm, human]  # 決策模型之後要問誰
```

```python
from judge_core import Cascade, HumanQueue, JevJudge, LLMJudge, RuleJudge, Store, load_policies

policies = load_policies("ticket.yaml")      # 一個檔案或一個資料夾
store = Store("decisions.sqlite")
cascade = Cascade(policies, {
    "rule": RuleJudge.from_policies(policies),
    "jev": JevJudge(),
    "llm": LLMJudge(),
    "human": HumanQueue(store),
}, store)

d = cascade.run("我的 VPN 連不上")["ticket_team"]
print(d.decision, d.decided_by, d.path)      # IT rule ['rule']
```

某個判斷器失敗時（沒網路、沒 key、回覆壞掉），就問下一個。如果都不確定，結果由 `role` 決定：`gating` 的 policy（可以擋下東西的那種）會給出 `fail_decision`，其他的則不給答案。

想在沒有任何模型的情況下試用，把 `JevJudge()` 和 `LLMJudge()` 換成 `FakeJudge(lambda state, question: ("IT", 0.9))` 就可以。

### 對同一段文字問很多題

`run` 會把每個 policy 各問一次。如果要拿同一個 policy 問很多東西，例如訊息裡的每一句，就用 `run_items`。每一步會把還沒決定的題目合成一個請求送出：

```python
from judge_core import Item

items = {f"s{i}": Item(policy, policy.to_question(text=f"{policy.question}\n\n{sentence}"))
         for i, sentence in enumerate(sentences)}
decisions = cascade.run_items(message, items)
```

人工的答案平常只對一模一樣的訊息有效。如果希望同一句話出現在別的訊息時也沿用，就替 item 加上 `review_key`，這裡是 `Item(policy, question, review_key=sentence)`。這樣會先用之前的答案，不再問任何判斷器，同一句話也不會重複排進佇列。

### 門檻

- `accept_if_above` 看的是所選選項的機率。`option_thresholds` 可以替個別選項設不同的門檻。
- `min_confidence` 看的是模型自己回報的信心，這個值可能和機率不同。
- `yes_if_above` 和 `no_if_below` 用在是非題，落在中間的就交給下一個判斷器。
- `model_thresholds` 替每個模型分別設門檻。在某個模型上調好的門檻，不能直接拿去給另一個模型用。

### 校準和評估

模型說 0.9，不代表十次真的會對九次。`judge_core.calibration` 可以用標記過的案例算出修正方式（isotonic 或 Platt），`Cascade` 會先修正再比對門檻。

`judge_core.evaluate` 用標記過的資料測試判斷器，算出正確率、延遲、費用、校準誤差、不同門檻的結果，以及第二個判斷器有多常糾正第一個。畫圖需要 `matplotlib`。

## 設定

| 變數 | 預設值 | |
| --- | --- | --- |
| `TYPESAFE_API_KEY` | | 決策模型不在本機或區網時需要 |
| `JEV_BASE_URL` | `https://api.typesafe.ai/v1/systemone` | 指到本機的 llama.cpp server 就能用開源模型 |
| `JEV_MODEL` | `jev-latest` | |
| `JEV_TIMEOUT` | `10` | 秒 |
| `JUDGE_LLM_MODEL` | `claude-sonnet-5-5` | |
| `JUDGE_LLM_EFFORT` | `medium` | |

舊名稱 `OPSJUDGE_LLM_MODEL` 和 `OPSJUDGE_LLM_EFFORT` 仍然可以用。

## 測試

```bash
pip install -e ".[dev]"
python -m pytest -q      # 53 個測試，不需要網路
```

## 授權

[MIT](LICENSE)
