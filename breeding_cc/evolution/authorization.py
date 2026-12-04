"""Legality of a proposed contract migration C -> C'."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from ..contracts.model import Contract
from .changes import GOAL, WEAKENING, Change, categories

PRE_EVALUATION = "pre_evaluation"
EVALUATION_RESULT = "evaluation_result"


@dataclass(frozen=True)
class ChangeRequest:
    change_id: str
    authorized_by: str
    authorized_categories: tuple[str, ...]
    trigger_kind: str          # PRE_EVALUATION or EVALUATION_RESULT
    trigger_description: str
    rationale: str
    goal_owner_approval: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class AuthorizationResult:
    approved: bool
    checks: list[Check] = field(default_factory=list)

    def reasons(self) -> list[str]:
        return [f"{c.name}: {c.detail}" for c in self.checks if not c.passed]


def check(source: Contract, target: Contract, changes: list[Change], request: ChangeRequest) -> AuthorizationResult:
    checks: list[Check] = []
    detected = categories(changes)

    unauthorized = sorted(detected - set(request.authorized_categories) - {"no_semantic_change"})
    checks.append(Check("categories_authorized", not unauthorized,
                        f"unauthorized categories {unauthorized}" if unauthorized else "all authorized"))

    if GOAL in detected:
        ok = request.goal_owner_approval or source.raw["authority"]["allow_goal_change"]
        checks.append(Check("goal_replacement_authority", ok,
                            "goal owner approval present" if ok else "goal change needs goal-owner approval"))

    allowed = {w["obligation_id"]: w for w in source.raw["authority"].get("allowed_weakening", [])}
    goal_approved = GOAL in detected and (request.goal_owner_approval or source.raw["authority"]["allow_goal_change"])
    for c in changes:
        if c.category != WEAKENING:
            continue
        if request.trigger_kind == EVALUATION_RESULT:
            checks.append(Check(f"weakening_{c.obligation_id}", False,
                                "triggered by an evaluation result: lowering a requirement after seeing "
                                "held-out results is never a legal migration"))
            continue
        if goal_approved and c.after is None and c.path == f"obligations.{c.obligation_id}":
            # An approved goal replacement retires the obligations of the replaced goal; obligations it
            # keeps stay subject to the weakening rules below.
            checks.append(Check(f"weakening_{c.obligation_id}", True,
                                "obligation of the replaced goal retired under an approved goal replacement"))
            continue
        decl = allowed.get(c.obligation_id)
        if decl is None:
            checks.append(Check(f"weakening_{c.obligation_id}", False, "not pre-declared in source authority"))
            continue
        floor_ok = c.after is not None and c.path.endswith(".threshold") and c.after >= decl["min_threshold"]
        checks.append(Check(f"weakening_{c.obligation_id}", floor_ok,
                            f"pre-declared floor {decl['min_threshold']}, proposed {c.after}"))

    if GOAL not in detected:
        target_obs = {o["id"]: o for o in target.raw["obligations"]}
        approved_weak = {c.obligation_id for c in changes if c.category == WEAKENING} \
            if all(ch.passed for ch in checks if ch.name.startswith("weakening_")) else set()
        for ob in source.raw["obligations"]:
            if not ob["mandatory"] or ob["id"] in approved_weak:
                continue
            new = target_obs.get(ob["id"])
            kept = (new is not None and new["mandatory"] and new.get("metric") == ob.get("metric")
                    and new.get("required_design") == ob.get("required_design")
                    and (new.get("threshold") or 0) >= (ob.get("threshold") or 0))
            if not kept:
                checks.append(Check(f"preserved_{ob['id']}", False,
                                    "mandatory obligation of the preserved goal is missing or weaker"))

    return AuthorizationResult(approved=all(c.passed for c in checks), checks=checks)
