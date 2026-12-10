"""A personal-data vault exposing each attribute through three tools of
increasing precision, and a log of everything disclosed.

    attest(attr, op, value) -> bool        e.g. "is income < 1600?"   cost 1
    range(attr)             -> (lo, hi)    a coarse bucket            cost 2
    exact(attr)             -> value                                  cost 4

Costs are multiplied by the attribute's sensitivity. The vault also tracks
what an observer of all disclosures can infer: an interval for numeric
attributes, a candidate set for categorical ones.
"""
from dataclasses import dataclass, field
from .data import SCHEMA

BASE_COST = {"attest": 1, "range": 2, "exact": 4}


def holds(value, op, ref):
    if op == "<": return value < ref
    if op == ">=": return value >= ref
    if op == "==": return value == ref
    if op == "in": return value in ref
    raise ValueError(op)


@dataclass
class Knowledge:
    """What has been revealed so far about one user."""
    intervals: dict = field(default_factory=dict)   # numeric attr -> [lo, hi)
    candidates: dict = field(default_factory=dict)  # categorical attr -> set

    def __post_init__(self):
        for a, m in SCHEMA.items():
            if m["kind"] == "num":
                self.intervals.setdefault(a, [m["lo"], m["hi"] + 1])
            else:
                self.candidates.setdefault(a, set(m["values"]))

    def update(self, attr, op, ref, answer):
        m = SCHEMA[attr]
        if m["kind"] == "num":
            lo, hi = self.intervals[attr]
            if op == "<":
                self.intervals[attr] = [lo, min(hi, ref)] if answer else [max(lo, ref), hi]
            elif op == ">=":
                self.intervals[attr] = [max(lo, ref), hi] if answer else [lo, min(hi, ref)]
            elif op == "==" and answer:
                self.intervals[attr] = [ref, ref + 1]
        else:
            c = self.candidates[attr]
            ref_set = ref if op == "in" else {ref}
            self.candidates[attr] = (c & set(ref_set)) if answer else (c - set(ref_set))

    def decides(self, attr, op, ref):
        """Return True/False if already known, else None."""
        m = SCHEMA[attr]
        if m["kind"] == "num":
            lo, hi = self.intervals[attr]
            if op == "<":
                if hi <= ref: return True
                if lo >= ref: return False
            elif op == ">=":
                if lo >= ref: return True
                if hi <= ref: return False
            elif op == "==":
                if hi - lo == 1: return lo == ref
            return None
        c = self.candidates[attr]
        ref_set = set(ref) if op == "in" else {ref}
        if c <= ref_set: return True
        if not (c & ref_set): return False
        return None


class Vault:
    def __init__(self, user, knowledge=None):
        self.user = user
        self.k = knowledge or Knowledge()
        self.log = []

    def _cost(self, tool, attr):
        return BASE_COST[tool] * SCHEMA[attr]["sensitivity"]

    def attest(self, attr, op, ref):
        ans = bool(holds(self.user[attr], op, ref))
        self.k.update(attr, op, ref, ans)
        self.log.append(("attest", attr, self._cost("attest", attr)))
        return ans

    def range(self, attr):
        m = SCHEMA[attr]
        if m["kind"] != "num":
            raise ValueError("range only exists for numeric attributes")
        v, b = self.user[attr], m["bucket"]
        lo = (v // b) * b
        hi = lo + b
        lo_k, hi_k = self.k.intervals[attr]
        self.k.intervals[attr] = [max(lo_k, lo), min(hi_k, hi)]
        self.log.append(("range", attr, self._cost("range", attr)))
        return lo, hi

    def exact(self, attr):
        v = self.user[attr]
        m = SCHEMA[attr]
        if m["kind"] == "num":
            self.k.intervals[attr] = [v, v + 1]
        else:
            self.k.candidates[attr] = {v}
        self.log.append(("exact", attr, self._cost("exact", attr)))
        return v

    @property
    def cost(self):
        return sum(c for *_, c in self.log)

    def disclosed_exact(self):
        return any(t == "exact" for t, *_ in self.log)
