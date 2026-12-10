import pandas as pd
from minidisclose.vault import Vault, Knowledge
from minidisclose.tasks import Atom, And, Or, optimal_cost
from minidisclose.agents import NaiveAgent, RangeFirstAgent, MinimalAgent

U = pd.Series({"age": 30, "income": 1500, "household": 3, "region": "NOR", "disability": 0})


def test_attestation_narrows_interval():
    v = Vault(U)
    assert v.attest("income", "<", 1600) is True
    assert v.k.intervals["income"] == [0, 1600]
    assert v.k.decides("income", "<", 2000) is True
    assert v.k.decides("income", "<", 1000) is None


def test_costs_follow_sensitivity():
    v = Vault(U)
    v.attest("age", "<", 26); v.exact("income")
    assert v.cost == 1 * 1 + 4 * 3


def test_all_agents_correct_and_minimal_is_cheapest():
    f = And((Atom("income", "<", 1600), Atom("household", ">=", 2)))
    costs = {}
    for ag in (NaiveAgent(), RangeFirstAgent(), MinimalAgent()):
        v = Vault(U)
        assert ag.decide(f, v) == f.eval(U)
        costs[ag.name] = v.cost
    # range-first can cost MORE than naive when it has to escalate (range + exact)
    assert costs["minimal_attest"] < min(costs["range_then_exact"], costs["naive_exact"])


def test_minimal_short_circuits():
    f = Or((Atom("household", ">=", 3), Atom("income", "<", 1000)))
    v = Vault(U)
    MinimalAgent().decide(f, v)
    assert [a for _, a, _ in v.log] == ["household"]


def test_oracle_bound_is_a_lower_bound():
    f = Or((Atom("age", ">=", 65), Atom("disability", "==", 1)))
    v = Vault(U); MinimalAgent().decide(f, v)
    assert optimal_cost(f, U) <= v.cost


def test_reuse_of_prior_knowledge():
    k = Knowledge()
    Vault(U, k).attest("income", ">=", 1200)
    v2 = Vault(U, k)
    MinimalAgent().decide(Atom("income", ">=", 900), v2)
    assert v2.cost == 0  # already implied, nothing new disclosed
