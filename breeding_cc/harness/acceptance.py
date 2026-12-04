"""Completion acceptance."""
from __future__ import annotations

import pathlib
from dataclasses import asdict

from ..contracts.model import Contract
from ..verification.applicability import Truth, assess, judge_obligation


def assess_all(contract: Contract, snapshot: dict, evidence: list[dict], root: pathlib.Path,
               accepted_snapshots: set[str] | None = None) -> dict[str, list]:
    """Assessment of every evidence record against every obligation of the contract."""
    return {ob.id: [assess(e, ob, contract, snapshot, root, accepted_snapshots) for e in evidence]
            for ob in contract.obligations}


def decide(contract: Contract, snapshot: dict, evidence: list[dict], root: pathlib.Path,
           accepted_snapshots: set[str] | None = None) -> dict:
    if snapshot["contract_sha256"] != contract.sha256 or snapshot["contract_version"] != contract.version:
        return {"decision": "reject", "reason": "snapshot does not belong to this contract version",
                "obligations": []}

    by_id = {e["evidence_id"]: e for e in evidence}
    all_assessments = assess_all(contract, snapshot, evidence, root, accepted_snapshots)
    primary = _primary_artifact(contract, snapshot, all_assessments, by_id)
    outcomes = []
    for ob in contract.obligations:
        assessments = all_assessments[ob.id]
        applicable = [a for a in assessments if a.applicable == Truth.TRUE]
        consistent = [a for a in applicable if _artifacts(by_id[a.evidence_id]) <= {primary}]
        if applicable and not consistent:
            outcomes.append({
                "obligation_id": ob.id, "mandatory": ob.mandatory, "status": "missing",
                "evidence_id": None, "reused_from_earlier_snapshot": False, "derivation": None,
                "detail": {"reason": f"applicable evidence reads a different prediction artefact than {primary}"},
                "assessments": [{**asdict(a), "applicable": a.applicable.value} for a in assessments
                                if by_id[a.evidence_id]["evidence_type"] == ob.evidence_type],
            })
            continue
        applicable = consistent
        if applicable:
            # prefer evidence bound to the current snapshot, then direct over re-derived use
            applicable.sort(key=lambda a: (by_id[a.evidence_id]["bound_to"]["snapshot_id"] != snapshot["snapshot_id"],
                                           a.derivation != "direct"))
            chosen = applicable[0]
            met, detail = judge_obligation(by_id[chosen.evidence_id], ob, contract)
            status = "met" if met else "not_met"
        elif any(a.applicable == Truth.UNKNOWN for a in assessments):
            chosen, status, detail = None, "unknown", {}
        else:
            chosen, status, detail = None, "missing", {}
        reused = bool(chosen) and by_id[chosen.evidence_id]["bound_to"]["snapshot_id"] != snapshot["snapshot_id"]
        outcomes.append({
            "obligation_id": ob.id, "mandatory": ob.mandatory, "status": status,
            "evidence_id": chosen.evidence_id if chosen else None,
            "reused_from_earlier_snapshot": reused,
            "derivation": chosen.derivation if chosen else None,
            "detail": detail,
            # assessments of evidence of the obligation's type, so a reviewer sees why each was (not) used
            "assessments": [{**asdict(a), "applicable": a.applicable.value} for a in assessments
                            if by_id[a.evidence_id]["evidence_type"] == ob.evidence_type],
        })

    mandatory = [o for o in outcomes if o["mandatory"]]
    policy = contract.failure
    if all(o["status"] == "met" for o in mandatory):
        decision, reason = "accept", "all mandatory obligations met with applicable evidence"
    elif any(o["status"] == "not_met" for o in mandatory):
        decision = policy["on_obligation_not_met"]
        reason = "obligation not met: " + ", ".join(o["obligation_id"] for o in mandatory if o["status"] == "not_met")
    elif any(o["status"] == "unknown" for o in mandatory):
        decision = policy["on_unknown"]
        reason = "applicability unknown: " + ", ".join(o["obligation_id"] for o in mandatory if o["status"] == "unknown")
    else:
        decision = policy["on_missing_evidence"]
        reason = "no applicable evidence: " + ", ".join(o["obligation_id"] for o in mandatory if o["status"] == "missing")
    return {"decision": decision, "reason": reason, "snapshot_id": snapshot["snapshot_id"],
            "contract": f"{contract.contract_id} v{contract.version}", "prediction_artifact": primary,
            "obligations": outcomes}


def _artifacts(record: dict) -> set[str]:
    """Prediction artefacts an evidence record was computed from (P4: one per completion)."""
    return {k for k in record["inputs"] if k.endswith("predictions.csv")}


def _primary_artifact(contract: Contract, snapshot: dict, assessments: dict, by_id: dict) -> str | None:
    """The prediction artefact that lets the most obligations be supported by applicable evidence;
    ties go to the artefact of evidence produced under the current snapshot."""
    candidates: list[str] = []
    for ob in contract.obligations:
        for a in assessments[ob.id]:
            if a.applicable == Truth.TRUE:
                record = by_id[a.evidence_id]
                current = record["bound_to"]["snapshot_id"] == snapshot["snapshot_id"]
                for art in sorted(_artifacts(record)):
                    if art not in candidates:
                        candidates.insert(0 if current else len(candidates), art)
    if not candidates:
        return None

    def coverage(art: str) -> int:
        return sum(any(a.applicable == Truth.TRUE and _artifacts(by_id[a.evidence_id]) <= {art}
                       for a in assessments[ob.id]) for ob in contract.obligations)
    return max(candidates, key=lambda art: (coverage(art), -candidates.index(art)))
