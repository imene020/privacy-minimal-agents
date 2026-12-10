"""Run the benchmark and write results/ (metrics.json, REPORT.md, figures).

    python run_all.py           # full run
    python run_all.py --quick   # smaller, for CI
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from minidisclose.data import make_population
from minidisclose.vault import Vault, Knowledge
from minidisclose.tasks import task_bank, optimal_cost, Atom
from minidisclose.agents import (NaiveAgent, RangeFirstAgent, MinimalAgent,
                                 GuardedMinimalAgent, population_priors)
from minidisclose import predictive

OUT = Path("results")


def single_requests(pop, agents, n, rng):
    rows = []
    for _ in range(n):
        u = pop.iloc[int(rng.integers(len(pop)))]
        name, f = task_bank(rng)
        truth, opt = f.eval(u), optimal_cost(f, u)
        for ag in agents:
            v = Vault(u)
            dec = ag.decide(f, v)
            rows.append({"agent": ag.name, "task": name, "correct": dec == truth,
                         "cost": v.cost, "optimal": opt, "avoidable": v.cost - opt,
                         "exact": v.disclosed_exact(),
                         "disability_exact": any(t == "exact" and a == "disability" for t, a, _ in v.log)})
    return pd.DataFrame(rows)


def accumulation(pop, make_agents, n_users, rng, session_len=6):
    """Several requests from the same user, answered by the same service:
    what does an observer learn about income once all answers are combined?"""
    rows = []
    for _ in range(n_users):
        u = pop.iloc[int(rng.integers(len(pop)))]
        rents = rng.integers(5, 13, session_len) * 100
        for ag in make_agents():
            k = Knowledge()
            cost = 0
            for rent in rents:
                v = Vault(u, k)
                ag.decide(Atom("income", ">=", int(3 * rent)), v)
                cost += v.cost
            lo, hi = k.intervals["income"]
            share = float(((pop["income"] >= lo) & (pop["income"] < hi)).mean())
            rows.append({"agent": ag.name, "income_interval_share": share,
                         "narrow_lt_10pct": share < 0.10, "session_cost": cost,
                         "consents": getattr(ag, "consent_requests", 0)})
    return pd.DataFrame(rows)


def main(quick=False):
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    pop = make_population(5000, seed=0)
    priors = population_priors(pop.sample(2000, random_state=0), np.random.default_rng(1), n=800)
    agents = [NaiveAgent(), RangeFirstAgent(), MinimalAgent(priors)]

    df = single_requests(pop, agents, 400 if quick else 3000, rng)
    summ = df.groupby("agent").agg(accuracy=("correct", "mean"), mean_cost=("cost", "mean"),
                                   mean_optimal=("optimal", "mean"), mean_avoidable=("avoidable", "mean"),
                                   exact_rate=("exact", "mean"), disability_exact_rate=("disability_exact", "mean"))
    summ["cost_vs_naive"] = summ["mean_cost"] / summ.loc["naive_exact", "mean_cost"]
    by_task = df.pivot_table(index="task", columns="agent", values="cost", aggfunc="mean")

    def make_agents():
        return [NaiveAgent(), RangeFirstAgent(), MinimalAgent(priors),
                GuardedMinimalAgent(pop, 0.10, priors)]
    acc = accumulation(pop, make_agents, 100 if quick else 600, rng)
    acc_s = acc.groupby("agent").agg(median_interval_share=("income_interval_share", "median"),
                                     narrowed_below_10pct=("narrow_lt_10pct", "mean"),
                                     mean_session_cost=("session_cost", "mean"),
                                     consents_per_user=("consents", "mean"))
    g = acc[acc.agent == "minimal_guarded"]
    acc_s["guard_recall_on_narrowed"] = np.nan
    if g["narrow_lt_10pct"].any():
        acc_s.loc["minimal_guarded", "guard_recall_on_narrowed"] = float((g[g.narrow_lt_10pct]["consents"] > 0).mean())

    pred = predictive.run(pop.sample(300 if quick else 1500, random_state=2), Vault)

    res = {"population": len(pop),
           "single_requests": summ.round(4).to_dict(orient="index"),
           "cost_by_task": by_task.round(2).to_dict(orient="index"),
           "accumulation": acc_s.round(4).to_dict(orient="index"),
           "predictive_tradeoff": pred}
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2, default=float))

    # Figures
    order = ["naive_exact", "range_then_exact", "minimal_attest"]
    plt.figure(figsize=(6.4, 3.6))
    plt.bar(order, [summ.loc[a, "mean_cost"] for a in order], color=["#999", "#6a9", "#1d4e89"], label="agent")
    plt.axhline(summ["mean_optimal"].iloc[0], c="r", ls="--", label="oracle lower bound")
    plt.ylabel("disclosure cost per request"); plt.legend(); plt.tight_layout()
    plt.savefig(OUT / "disclosure_cost.png", dpi=130); plt.close()

    plt.figure(figsize=(5.6, 3.8))
    p = pd.DataFrame(pred)
    plt.plot(p["exact_income_rate"], p["decision_agreement"], "o-")
    for _, r in p.iterrows():
        plt.annotate(f"τ={r.tau:g}", (r.exact_income_rate, r.decision_agreement), textcoords="offset points", xytext=(4, -10), fontsize=8)
    plt.xlabel("share of users asked for exact income"); plt.ylabel("agreement with full-information decision")
    plt.title("Loan decision: value-of-information escalation"); plt.tight_layout()
    plt.savefig(OUT / "voi_tradeoff.png", dpi=130); plt.close()

    lines = ["# Results", "", f"Synthetic population: {len(pop)} users. Costs = tool base cost (attest 1, range 2, exact 4) × attribute sensitivity.", "",
             "## Single requests", "", "| Agent | Accuracy | Mean cost | Oracle bound | Avoidable | Exact-value rate | Disability exact | Cost vs naive |",
             "|---|---|---|---|---|---|---|---|"]
    for a in order:
        r = summ.loc[a]
        lines.append(f"| {a} | {r.accuracy:.3f} | {r.mean_cost:.2f} | {r.mean_optimal:.2f} | {r.mean_avoidable:.2f} | {r.exact_rate:.3f} | {r.disability_exact_rate:.3f} | {r.cost_vs_naive:.2f} |")
    lines += ["", "## Accumulated disclosures (6 rent-affordability checks per user)", "",
              "| Agent | Median share of population still consistent with what was revealed | Users narrowed below 10% | Session cost | Consent prompts / user | Narrowed users who got a prompt |",
              "|---|---|---|---|---|---|"]
    for a, r in acc_s.iterrows():
        lines.append(f"| {a} | {r.median_interval_share:.3f} | {r.narrowed_below_10pct:.3f} | {r.mean_session_cost:.1f} | {r.consents_per_user:.2f} | {'' if pd.isna(r.guard_recall_on_narrowed) else format(r.guard_recall_on_narrowed, '.2f')} |")
    lines += ["", "## Predictive task (loan approval)", "", "| τ | Agreement | Exact income rate |", "|---|---|---|"]
    for r in pred:
        lines.append(f"| {r['tau']:g} | {r['decision_agreement']:.3f} | {r['exact_income_rate']:.3f} |")
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
