"""Predictive task: approving a micro-loan with a fixed risk model.

The agent first gets a coarse income range. If the decision is the same at
both ends of the range, the range is *sufficient* and no exact income is
disclosed. Otherwise it estimates the probability that the exact income would
change the decision (a value-of-information test) and asks for the exact
value only if that probability exceeds tau."""
import numpy as np


def risk(income, age, household):
    z = 1.2 - 1.1 * income / 1000 + 0.35 * (household - 1) + 0.01 * (age - 40)
    return 1 / (1 + np.exp(-z))


def approve(income, age, household, threshold=0.25):
    return risk(income, age, household) < threshold


def run(pop, vault_cls, taus=(0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.01)):
    rows = []
    incomes = pop["income"].values
    for tau in taus:
        agree, exact = 0, 0
        for _, u in pop.iterrows():
            v = vault_cls(u)
            lo, hi = v.range("income")
            a, hh = u["age"], u["household"]
            d_lo, d_hi = approve(lo, a, hh), approve(hi - 1, a, hh)
            if d_lo == d_hi:
                dec = d_lo
            else:
                inside = incomes[(incomes >= lo) & (incomes < hi)]
                default = approve((lo + hi) / 2, a, hh)
                p_flip = float(np.mean([approve(x, a, hh) != default for x in inside])) if len(inside) else 0.5
                if p_flip > tau:
                    dec = approve(v.exact("income"), a, hh); exact += 1
                else:
                    dec = default
            agree += dec == approve(u["income"], a, hh)
        rows.append({"tau": tau, "decision_agreement": agree / len(pop), "exact_income_rate": exact / len(pop)})
    return rows
