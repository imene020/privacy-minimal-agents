# Results

Synthetic population: 5000 users. Costs = tool base cost (attest 1, range 2, exact 4) × attribute sensitivity.

## Single requests

| Agent | Accuracy | Mean cost | Oracle bound | Avoidable | Exact-value rate | Disability exact | Cost vs naive |
|---|---|---|---|---|---|---|---|
| naive_exact | 1.000 | 14.58 | 2.27 | 12.31 | 1.000 | 0.174 | 1.00 |
| range_then_exact | 1.000 | 11.35 | 2.27 | 9.08 | 0.596 | 0.174 | 0.78 |
| minimal_attest | 1.000 | 2.50 | 2.27 | 0.23 | 0.000 | 0.000 | 0.17 |

## Accumulated disclosures (6 rent-affordability checks per user)

| Agent | Median share of population still consistent with what was revealed | Users narrowed below 10% | Session cost | Consent prompts / user | Narrowed users who got a prompt |
|---|---|---|---|---|---|
| minimal_attest | 0.247 | 0.113 | 7.8 | 0.00 |  |
| minimal_guarded | 0.247 | 0.113 | 7.8 | 0.46 | 1.00 |
| naive_exact | 0.000 | 1.000 | 72.0 | 0.00 |  |
| range_then_exact | 0.001 | 0.873 | 17.4 | 0.00 |  |

## Predictive task (loan approval)

| τ | Agreement | Exact income rate |
|---|---|---|
| 0 | 1.000 | 0.278 |
| 0.05 | 0.999 | 0.259 |
| 0.1 | 0.998 | 0.226 |
| 0.2 | 0.989 | 0.164 |
| 0.3 | 0.979 | 0.118 |
| 0.5 | 0.945 | 0.023 |
| 1.01 | 0.932 | 0.000 |
