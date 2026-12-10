"""Baseline agents. Each answers a request by calling the vault's tools and
returns its decision. They differ only in *what* they ask for."""
from .tasks import Atom, And, Or, atoms
from .data import SCHEMA


class NaiveAgent:
    """Fetches the exact value of every attribute the rule mentions,
    then decides. This is what many form-based services do."""
    name = "naive_exact"

    def decide(self, formula, vault):
        vals = {a.attr: vault.exact(a.attr) for a in atoms(formula)}
        return formula.eval(vals)


class RangeFirstAgent:
    """Asks for a coarse range first and escalates to the exact value only
    when the range cannot decide an atom. Evaluates every atom."""
    name = "range_then_exact"

    def _atom(self, a, vault):
        known = vault.k.decides(a.attr, a.op, a.ref)
        if known is not None:
            return known
        if SCHEMA[a.attr]["kind"] == "num":
            vault.range(a.attr)
            known = vault.k.decides(a.attr, a.op, a.ref)
            if known is not None:
                return known
        v = vault.exact(a.attr)
        return a.eval({a.attr: v})

    def decide(self, formula, vault):
        def ev(n):
            if isinstance(n, Atom):
                return self._atom(n, vault)
            res = [ev(c) for c in n.children]  # no short-circuit
            return all(res) if isinstance(n, And) else any(res)
        return ev(formula)


class MinimalAgent:
    """Data-minimising agent:
    1. uses yes/no attestations instead of values,
    2. reuses anything already known (no repeated disclosure),
    3. short-circuits: stops as soon as the rule is decided,
    4. orders sub-questions by expected cost to decide, using population
       priors (cheap and likely-decisive questions first)."""
    name = "minimal_attest"

    def __init__(self, priors=None):
        self.priors = priors or {}

    def _p_true(self, a):
        return self.priors.get(a, 0.5)

    def _order(self, node):
        # For And, a False child decides: ask cheap, likely-False first.
        # For Or, a True child decides: ask cheap, likely-True first.
        def score(ch):
            sens = sum(SCHEMA[x.attr]["sensitivity"] for x in atoms(ch))
            p = self._p_true(ch) if isinstance(ch, Atom) else 0.5
            p_decide = (1 - p) if isinstance(node, And) else p
            return sens / max(p_decide, 1e-3)
        return sorted(node.children, key=score)

    def decide(self, formula, vault):
        def ev(n):
            if isinstance(n, Atom):
                known = vault.k.decides(n.attr, n.op, n.ref)
                return known if known is not None else vault.attest(n.attr, n.op, n.ref)
            for ch in self._order(n):
                r = ev(ch)
                if isinstance(n, And) and not r: return False
                if isinstance(n, Or) and r: return True
            return isinstance(n, And)
        return ev(formula)


class GuardedMinimalAgent(MinimalAgent):
    """Minimal agent plus a cumulative-inference guard: before an
    attestation that would narrow a numeric attribute to an interval holding
    fewer than `min_share` of the population, it pauses and asks the user for
    explicit consent (counted, then granted in the simulation)."""
    name = "minimal_guarded"

    def __init__(self, population, min_share=0.10, priors=None):
        super().__init__(priors)
        self.pop, self.min_share = population, min_share
        self.consent_requests = 0

    def _share(self, attr, lo, hi):
        col = self.pop[attr]
        return float(((col >= lo) & (col < hi)).mean())

    def decide(self, formula, vault):
        for a in atoms(formula):
            if SCHEMA[a.attr]["kind"] != "num" or vault.k.decides(a.attr, a.op, a.ref) is not None:
                continue
            lo, hi = vault.k.intervals[a.attr]
            worst = min(self._share(a.attr, lo, min(hi, a.ref)), self._share(a.attr, max(lo, a.ref), hi))
            if worst < self.min_share:
                self.consent_requests += 1
                break
        return super().decide(formula, vault)


def population_priors(pop, rng, n=4000):
    """Estimate P(atom is true) from the population, for atom ordering."""
    from .tasks import task_bank
    pri = {}
    for _ in range(n):
        _, f = task_bank(rng)
        for a in atoms(f):
            if a not in pri:
                pri[a] = float(pop.apply(lambda r: a.eval(r), axis=1).mean())
    return pri
