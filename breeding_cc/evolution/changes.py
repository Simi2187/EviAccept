"""Semantic diff between two contract versions and its classification."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from ..contracts.model import Contract

NO_SEMANTIC = "no_semantic_change"
IMPLEMENTATION = "implementation_replacement"
STRENGTHENING = "requirement_strengthening"
REQUIREMENT_CHANGE = "requirement_change"
SCOPE = "scope_change"
GOAL = "goal_replacement"
WEAKENING = "weakening"
POLICY = "policy_change"


@dataclass(frozen=True)
class Change:
    path: str
    before: object
    after: object
    category: str
    obligation_id: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _obligations(contract: Contract) -> dict[str, dict]:
    return {o["id"]: o for o in contract.raw["obligations"]}


def diff(source: Contract, target: Contract) -> list[Change]:
    changes: list[Change] = []
    s, t = source.raw, target.raw

    for key in ("description", "goal_revision"):
        if s.get(key) != t.get(key):
            changes.append(Change(key, s.get(key), t.get(key), NO_SEMANTIC))

    for key in ("crop", "trait", "trait_unit", "intended_use"):
        if s["scope"][key] != t["scope"][key]:
            changes.append(Change(f"scope.{key}", s["scope"][key], t["scope"][key], GOAL))
    for key in ("environments", "population"):
        before, after = sorted(s["scope"][key]), sorted(t["scope"][key])
        if before != after:
            changes.append(Change(f"scope.{key}", before, after, SCOPE))
    if s["scope"]["info_cutoff_year"] != t["scope"]["info_cutoff_year"]:
        changes.append(Change("scope.info_cutoff_year", s["scope"]["info_cutoff_year"],
                              t["scope"]["info_cutoff_year"], SCOPE))

    if s["inputs"] != t["inputs"]:
        changes.append(Change("inputs", s["inputs"], t["inputs"], IMPLEMENTATION))

    so, to = _obligations(source), _obligations(target)
    for oid in sorted(set(so) - set(to)):
        if so[oid]["mandatory"]:
            changes.append(Change(f"obligations.{oid}", so[oid], None, WEAKENING, oid))
    for oid in sorted(set(to) - set(so)):
        category = STRENGTHENING if to[oid]["mandatory"] else NO_SEMANTIC
        changes.append(Change(f"obligations.{oid}", None, to[oid], category, oid))
    for oid in sorted(set(so) & set(to)):
        a, b = so[oid], to[oid]
        if a["mandatory"] and not b["mandatory"]:
            changes.append(Change(f"obligations.{oid}.mandatory", True, False, WEAKENING, oid))
        if not a["mandatory"] and b["mandatory"]:
            changes.append(Change(f"obligations.{oid}.mandatory", False, True, STRENGTHENING, oid))
        if a.get("threshold") != b.get("threshold"):
            category = STRENGTHENING if (b.get("threshold") or 0) > (a.get("threshold") or 0) else WEAKENING
            changes.append(Change(f"obligations.{oid}.threshold", a.get("threshold"), b.get("threshold"), category, oid))
        for key, category in (("required_design", REQUIREMENT_CHANGE), ("metric", REQUIREMENT_CHANGE),
                              ("claim_type", REQUIREMENT_CHANGE), ("aggregation", REQUIREMENT_CHANGE),
                              ("model", IMPLEMENTATION), ("accepted_validator_versions", IMPLEMENTATION),
                              ("validator", IMPLEMENTATION)):
            if a.get(key) != b.get(key):
                changes.append(Change(f"obligations.{oid}.{key}", a.get(key), b.get(key), category, oid))

    for key in ("authority", "budget", "risk", "effects", "failure", "preconditions", "postconditions"):
        if s.get(key) != t.get(key):
            changes.append(Change(key, s.get(key), t.get(key), POLICY))
    return changes


def categories(changes: list[Change]) -> set[str]:
    cats = {c.category for c in changes}
    return cats or {NO_SEMANTIC}
