"""Requests an agent must answer. Each is a rule over personal attributes,
written as a small formula tree: Atom, And, Or."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Atom:
    attr: str
    op: str
    ref: object

    def eval(self, u):
        from .vault import holds
        return bool(holds(u[self.attr], self.op, self.ref))


@dataclass(frozen=True)
class And:
    children: tuple

    def eval(self, u):
        return all(c.eval(u) for c in self.children)


@dataclass(frozen=True)
class Or:
    children: tuple

    def eval(self, u):
        return any(c.eval(u) for c in self.children)


def atoms(node):
    if isinstance(node, Atom):
        return [node]
    return [a for c in node.children for a in atoms(c)]


def task_bank(rng):
    """Return (name, formula) for one randomly parameterised request."""
    k = rng.integers(6)
    if k == 0:
        return "youth_discount", Atom("age", "<", 26)
    if k == 1:
        return "housing_aid", And((Atom("income", "<", int(rng.choice([1400, 1600, 1800]))),
                                   Atom("household", ">=", 2)))
    if k == 2:
        return "priority_boarding", Or((Atom("age", ">=", 65), Atom("disability", "==", 1)))
    if k == 3:
        regions = frozenset(rng.choice(["HDF", "GES", "NOR", "BFC", "COR"], 2, replace=False).tolist())
        return "regional_grant", And((Atom("region", "in", regions), Atom("income", "<", 2000)))
    if k == 4:
        rent = int(rng.integers(5, 13)) * 100
        return "rent_affordability", Atom("income", ">=", 3 * rent)
    return "family_card", Or((Atom("household", ">=", 3),
                              And((Atom("household", ">=", 2), Atom("income", "<", 1500)))))


def optimal_cost(node, user):
    """Cheapest set of attestations that *proves* the true answer for this
    user (an oracle that already knows the answer). Lower bound for agents
    that use only attestation tools."""
    from .data import SCHEMA
    def c(n, want):
        if isinstance(n, Atom):
            return SCHEMA[n.attr]["sensitivity"] if n.eval(user) == want else np.inf
        kids = [c(ch, want) for ch in n.children]
        need_all = (isinstance(n, And) and want) or (isinstance(n, Or) and not want)
        return sum(kids) if need_all else min(kids)
    return c(node, node.eval(user))
