from minidisclose.data import make_population
from minidisclose.vault import Vault
from minidisclose import predictive


def test_tau_zero_matches_full_information_and_tau_one_discloses_nothing():
    pop = make_population(200, seed=5)
    rows = predictive.run(pop, Vault, taus=(0.0, 1.01))
    assert rows[0]["decision_agreement"] == 1.0
    assert rows[1]["exact_income_rate"] == 0.0
