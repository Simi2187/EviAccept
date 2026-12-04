"""Applicable(e, o, s): can evidence e support obligation o under snapshot s?"""
from __future__ import annotations

import pathlib
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from ..contracts.model import Contract, Obligation
from ..harness.evidence_store import integrity_ok
from ..harness.snapshot import file_sha256


class Truth(str, Enum):
    TRUE = "true"
    FALSE = "false"
    UNKNOWN = "unknown"


# Which generalisation claim each evaluation design licenses (a partial order, not a ranking).
# Evidence from design d supports an obligation requiring design r only if r in DESIGN_LICENSES[d].
DESIGN_LICENSES: dict[str, set[str]] = {
    "random_split": {"random_split"},
    "loeo_known_materials": {"loeo_known_materials"},
    "loeo_new_families": {"loeo_new_families"},
    "lolo_new_families": {"lolo_new_families"},
    # trained on earlier seasons only: licenses prediction of a later season, nothing else
    "year_forward": {"year_forward"},
}

# Reason codes for non-TRUE outcomes.
INTEGRITY, VALIDATOR, EVIDENCE_TYPE = "integrity", "validator", "evidence_type"
BINDING, INPUT_CHANGED, INPUT_UNAVAILABLE = "binding", "input_changed", "input_unavailable"
CUTOFF, CUTOFF_UNSTATED, IDENTITY = "info_cutoff", "info_cutoff_unstated", "identity"
DESIGN, DESIGN_UNREGISTERED, MODEL = "design", "design_unregistered", "model"
SCOPE_POPULATION, SCOPE_ENVIRONMENTS, PER_ELEMENT_MISSING = "scope_population", "scope_environments", "per_element_missing"


@dataclass
class Assessment:
    obligation_id: str
    evidence_id: str | None
    applicable: Truth
    reasons: list[str] = field(default_factory=list)
    codes: list[str] = field(default_factory=list)
    derivation: str = "direct"  # "direct" or "rederived_from_per_element_values"


def assess(evidence: dict, obligation: Obligation, contract: Contract, snapshot: dict,
           root: pathlib.Path, accepted_snapshots: set[str] | None = None) -> Assessment:
    accepted = {snapshot["snapshot_id"]} | set(accepted_snapshots or ())
    reasons: list[str] = []
    codes: list[str] = []
    unknown = False
    eid = evidence.get("evidence_id")

    def fail(code: str, msg: str) -> Assessment:
        return Assessment(obligation.id, eid, Truth.FALSE, reasons + [msg], codes + [code])

    def note_unknown(code: str, msg: str) -> None:
        nonlocal unknown
        unknown = True
        reasons.append(msg)
        codes.append(code)

    # 1 integrity and provenance
    if not integrity_ok(evidence):
        return fail(INTEGRITY, "integrity: content does not match evidence_id")
    producer = evidence["producer"]
    if producer.get("validator") != obligation.validator:
        return fail(VALIDATOR, f"validator {producer.get('validator')} does not prove {obligation.id}")
    if obligation.accepted_validator_versions and producer.get("version") not in obligation.accepted_validator_versions:
        return fail(VALIDATOR, f"validator version {producer.get('version')} not accepted")
    if evidence["evidence_type"] != obligation.evidence_type:
        return fail(EVIDENCE_TYPE, f"evidence type {evidence['evidence_type']} != {obligation.evidence_type}")

    # 2 version binding: current snapshot, or a source of an approved migration chain
    bound = evidence["bound_to"].get("snapshot_id")
    if bound not in accepted:
        return fail(BINDING, f"bound to snapshot {str(bound)[:10]}, not current {snapshot['snapshot_id'][:10]} "
                             f"and not covered by an approved migration")

    # 3 dependencies unchanged
    for rel, digest in evidence["inputs"].items():
        path = root / rel
        if not path.exists():
            note_unknown(INPUT_UNAVAILABLE, f"input {rel} not available to re-check")
        elif file_sha256(path) != digest:
            return fail(INPUT_CHANGED, f"input {rel} changed since evidence was produced")

    scope, target = evidence["scope"], contract.scope

    # 4 information cut-off
    used = scope.get("info_until_year")
    if used is None:
        note_unknown(CUTOFF_UNSTATED, "evidence does not state its information cut-off")
    elif used > target["info_cutoff_year"]:
        return fail(CUTOFF, f"uses information up to {used}, cut-off is {target['info_cutoff_year']}")

    # 5 identity of crop, trait and unit
    for key in ("crop", "trait", "trait_unit"):
        if key not in scope:
            note_unknown(IDENTITY, f"evidence scope lacks {key}")
        elif scope[key] != target[key]:
            return fail(IDENTITY, f"{key} {scope[key]} != {target[key]}")

    # 6 evaluation design and model
    if obligation.required_design:
        design = scope.get("design")
        if design is None or design not in DESIGN_LICENSES:
            note_unknown(DESIGN_UNREGISTERED, f"design {design!r} not registered")
        elif obligation.required_design not in DESIGN_LICENSES[design]:
            return fail(DESIGN, f"design {design} does not license {obligation.required_design}")
    if obligation.model and scope.get("model") != obligation.model:
        return fail(MODEL, f"model {scope.get('model')} != {obligation.model}")

    # 7 scope coverage by claim type
    ev_pop, ob_pop = set(scope.get("population", [])), set(target["population"])
    ev_env, ob_env = set(scope.get("environments", [])), set(target["environments"])
    per_element = evidence["result"].get("per_environment")
    derivation = "direct"
    ct = obligation.claim_type
    if ct == "universal":
        # holds for every element of the evidence scope, hence for every subset of it
        if not ob_pop <= ev_pop:
            return fail(SCOPE_POPULATION, "universal claim: target population not contained in evidence")
        if not ob_env <= ev_env:
            return fail(SCOPE_ENVIRONMENTS, "universal claim: target environments not contained in evidence")
        # Only a satisfied universal claim transfers to a proper subset: violations are recorded as a count,
        # so a failed claim on the larger scope says nothing about the subset (all violations may lie outside
        # it). Revalidate instead (no benchmark evidence ever had violations, see the paper).
        if (ob_pop < ev_pop or ob_env < ev_env) and evidence["result"].get("violations") != 0:
            return fail(SCOPE_POPULATION if ob_pop < ev_pop else SCOPE_ENVIRONMENTS,
                        "universal claim with violations does not transfer to a proper subset")
    elif ct in ("elementwise", "aggregate"):
        # Environment-level values are themselves statistics over the materials of the population,
        # so a different population never transfers.
        if ob_pop != ev_pop:
            return fail(SCOPE_POPULATION, f"{ct} claim: statistics over a different population")
        if not ob_env <= ev_env:
            return fail(SCOPE_ENVIRONMENTS, f"{ct} claim: no evidence for {sorted(ob_env - ev_env)}")
        if ct == "elementwise" and not per_element:
            note_unknown(PER_ELEMENT_MISSING, "elementwise claim needs per-environment values")
        if ct == "aggregate" and ob_env != ev_env:
            # A different set transfers only by exact re-derivation from stored per-element values
            # of a decomposable aggregation; a pooled statistic never does.
            if obligation.aggregation != "mean_over_elements":
                return fail(SCOPE_ENVIRONMENTS, "aggregate claim: pooled statistic over a different set")
            if not per_element:
                return fail(PER_ELEMENT_MISSING, "aggregate over a subset needs per-environment values")
            derivation = "rederived_from_per_element_values"
    elif ct == "existential":
        if not (ev_pop <= ob_pop and ev_env <= ob_env):
            return fail(SCOPE_ENVIRONMENTS, "existential claim: witness lies outside the target scope")

    if unknown:
        return Assessment(obligation.id, eid, Truth.UNKNOWN, reasons, codes, derivation)
    return Assessment(obligation.id, eid, Truth.TRUE, reasons or ["all checks passed"], codes, derivation)


def judge_obligation(evidence: dict, obligation: Obligation, contract: Contract) -> tuple[bool, dict]:
    """Does applicable evidence meet the obligation? Recomputed from raw values, never from a flag."""
    result = evidence["result"]
    if obligation.claim_type == "universal":
        ok = result.get("violations") == 0
        return ok, {"violations": result.get("violations")}
    per_env = result["per_environment"]
    envs = contract.scope["environments"]
    values = [per_env[e][obligation.metric] for e in envs]
    if any(v is None or (isinstance(v, float) and np.isnan(v)) for v in values):
        return False, {"reason": "metric undefined in some environment"}
    if obligation.claim_type == "aggregate":
        value = float(np.mean(values))
        return value >= obligation.threshold, {"value": round(value, 4), "threshold": obligation.threshold,
                                               "over_environments": len(envs)}
    if obligation.claim_type == "elementwise":
        failing = {e: round(v, 4) for e, v in zip(envs, values) if v < obligation.threshold}
        return not failing, {"failing_environments": failing, "threshold": obligation.threshold,
                             "min": round(float(np.min(values)), 4)}
    raise ValueError(f"cannot judge claim type {obligation.claim_type}")
