# minidisclose — how much personal data does an agent really need?

When an AI agent acts on someone's behalf (checking eligibility for a grant, a discount, a rental, a loan), it usually asks for **exact** personal data: your age, your income, your health status. Often a much less revealing answer would be enough: *"is income below €1,600?"* instead of *"income = €1,523"*.

This repository is a small, reproducible **benchmark for data minimisation in agents**:

- a **personal-data vault** exposing each attribute through three tools of increasing precision: an **attestation** (yes/no answer to a predicate), a coarse **range**, or the **exact value**, with costs weighted by attribute sensitivity (income and disability count more than age);
- a bank of realistic **requests** written as rules (housing aid, regional grants, rent affordability, priority boarding…);
- an **oracle lower bound**: the cheapest set of attestations that proves the true answer for each user, so every agent's **avoidable disclosure** can be measured;
- an **observer model** that tracks what can be inferred once all answers are combined, to measure **cumulative inference risk** across several requests;
- a **predictive task** (loan approval with a fixed risk model) where the agent uses a **value-of-information** test to decide whether the exact income is worth asking for;
- baseline agents, plus an experimental adapter to plug in an **LLM agent** through tool calling.

> All data is synthetic (5,000 generated users). No real personal data is used.

## Agents

| Agent | Strategy |
|---|---|
| `naive_exact` | asks for the exact value of every attribute the rule mentions (what many web forms do) |
| `range_then_exact` | asks for a coarse range first, escalates to the exact value when the range is not enough |
| `minimal_attest` | yes/no attestations only, reuses what is already known, short-circuits as soon as the rule is decided, orders questions by expected cost to decide using population priors |
| `minimal_guarded` | `minimal_attest` + a cumulative-inference guard: asks the user for explicit consent before an answer that would narrow a value to fewer than 10% of the population |

## Results (`python run_all.py`)

**Single requests (3,000 requests)** — all agents decide correctly; they differ only in what they reveal.

| Agent | Mean cost | Oracle bound | Avoidable | Requests with an exact value | Disability status revealed exactly | Cost vs naive |
|---|---|---|---|---|---|---|
| naive_exact | 14.58 | 2.27 | 12.31 | 100% | 17.4% | 1.00 |
| range_then_exact | 11.35 | 2.27 | 9.08 | 59.6% | 17.4% | 0.78 |
| minimal_attest | 2.50 | 2.27 | 0.23 | 0% | 0% | 0.17 |

The minimal agent reveals **83% less** than the naive one and comes within 0.23 of the oracle bound (the gap is the price of not knowing the answer in advance, e.g. checking the wrong branch of an *or* first). A "range first" strategy helps less than expected, and on some requests it costs **more** than asking for the exact value directly, because escalation discloses both.

**Accumulated disclosures** (6 rent-affordability checks for the same user). Each yes/no answer looks harmless, but together they can pin a value down:

| Agent | Median share of the population still consistent with what was revealed | Users narrowed below 10% of the population | Consent prompts / user | Narrowed users who got a prompt |
|---|---|---|---|---|
| naive_exact | 0.0% | 100% | – | – |
| range_then_exact | 0.1% | 87% | – | – |
| minimal_attest | 24.7% | 11.3% | – | – |
| minimal_guarded | 24.7% | 11.3% | 0.46 | **100%** |

Minimisation per request is not enough: 11% of users still end up identifiable to within a narrow income band. The guard catches every one of those cases and turns them into an explicit consent decision, at the cost of about one prompt every two sessions.

**Predictive task.** With τ = 0 (ask for exact income whenever it *could* change the decision), the agent matches the full-information decision for every user while asking only 28% of them for their exact income. Raising τ trades a little accuracy for much less disclosure: at τ = 0.2, 98.9% agreement with 16% exact disclosures.

![Disclosure cost](results/disclosure_cost.png)
![Value-of-information trade-off](results/voi_tradeoff.png)

## Limitations and next steps

- Rules are known to the agent. The interesting next step is an **LLM agent** that has to work out which data is sufficient from a natural-language request: `llm_adapter.py` exposes the three tools through OpenAI-style tool calling (it works with a local model served by Ollama) but is **not evaluated yet**.
- The observer model handles intervals and candidate sets, not correlations between attributes (e.g. inferring income from region and household).
- Costs are hand-set weights; a real study would calibrate them with users or legal guidance (GDPR special categories).

## Run it

```bash
pip install -r requirements.txt
pytest -q            # 7 tests
python run_all.py    # about 5 seconds
```

Code: `minidisclose/vault.py` (tools, costs, observer knowledge), `tasks.py` (rules, oracle bound), `agents.py`, `predictive.py`, `llm_adapter.py`; `run_all.py` writes `results/`.

## Author

Imene Guizani — github.com/imene020
