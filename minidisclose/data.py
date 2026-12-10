"""Synthetic population of users. No real personal data is used."""
import numpy as np
import pandas as pd

REGIONS = ["IDF", "ARA", "NAQ", "OCC", "HDF", "GES", "PAC", "BRE", "PDL", "NOR", "BFC", "CVL", "COR"]

# Attribute metadata: kind, domain and sensitivity weight (higher = more sensitive).
SCHEMA = {
    "age":        {"kind": "num", "lo": 18, "hi": 90, "sensitivity": 1, "bucket": 10},
    "income":     {"kind": "num", "lo": 0, "hi": 10000, "sensitivity": 3, "bucket": 1000},
    "household":  {"kind": "num", "lo": 1, "hi": 8, "sensitivity": 1, "bucket": 2},
    "region":     {"kind": "cat", "values": REGIONS, "sensitivity": 1},
    "disability": {"kind": "cat", "values": [0, 1], "sensitivity": 4},  # special-category data (GDPR art. 9)
}


def make_population(n, seed=0):
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 90, n)
    income = np.clip(rng.lognormal(np.log(2100), 0.5, n), 0, 9999).round()
    household = np.clip(rng.poisson(1.4, n) + 1, 1, 8)
    region = rng.choice(REGIONS, n, p=np.r_[0.19, 0.12, np.full(11, 0.69 / 11)])
    disability = rng.binomial(1, 0.12 + 0.002 * (age - 18))
    return pd.DataFrame({"age": age, "income": income, "household": household,
                         "region": region, "disability": disability})
