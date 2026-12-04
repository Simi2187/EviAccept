"""Migration records and revalidation planning."""
from __future__ import annotations

import json
import pathlib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import pandas as pd

from ..contracts.model import Contract, canonical_sha256
from ..harness.acceptance import assess_all
from ..harness.snapshot import make_snapshot
from ..verification import applicability as ap
from .authorization import ChangeRequest, check
from .changes import categories, diff

REUSE, RE_EVALUATE, RE_EXECUTE, UNRECOVERABLE = "reuse", "re_evaluate", "re_execute", "unrecoverable"


def propose(source: Contract, target: Contract, request: ChangeRequest, root: pathlib.Path) -> dict:
    changes = diff(source, target)
    auth = check(source, target, changes, request)
    s_snap, t_snap = make_snapshot(source, root), make_snapshot(target, root)
    body = {
        "source": {"contract_id": source.contract_id, "version": source.version, "snapshot_id": s_snap["snapshot_id"]},
        "target": {"contract_id": target.contract_id, "version": target.version, "snapshot_id": t_snap["snapshot_id"]},
        "changes": [c.to_dict() for c in changes],
        "categories": sorted(categories(changes)),
        "request": request.to_dict(),
        "checks": [asdict(c) for c in auth.checks],
        "decision": "approved" if auth.approved else "rejected",
        "reasons": auth.reasons(),
        "created": datetime.now(timezone.utc).isoformat(),
    }
    return {**body, "migration_id": canonical_sha256(body)}


class MigrationStore:
    def __init__(self, directory: pathlib.Path):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)

    def add(self, record: dict) -> None:
        (self.directory / f"{record['migration_id']}.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

    def all(self) -> list[dict]:
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(self.directory.glob("*.json"))]


def accepted_sources(target_snapshot_id: str, migrations: list[dict]) -> set[str]:
    """Snapshots from which an approved migration chain leads to the target snapshot."""
    approved = [m for m in migrations if m["decision"] == "approved"]
    reached, frontier = set(), {target_snapshot_id}
    while frontier:
        nxt = {m["source"]["snapshot_id"] for m in approved if m["target"]["snapshot_id"] in frontier}
        nxt -= reached | {target_snapshot_id}
        reached |= nxt
        frontier = nxt
    return reached


@dataclass
class Coverage:
    """What existing artefacts and development data can still provide without new model runs."""
    predicted: set[tuple[str, str]]        # (design, model) pairs present in the prediction file
    predicted_envs: set[str]
    predicted_families: set[str]
    available_envs: set[str]               # environments readable on the development path
    unavailable: dict[str, str]            # env -> reason it can never be obtained in development
    env_years: dict[str, int] | None = None  # season of each environment (for the cut-off rule)
    # (design, model) pairs the contract needs but no capability on the platform can produce
    missing_capabilities: set[tuple[str, str]] = field(default_factory=set)

    @classmethod
    def from_run(cls, run_dir: pathlib.Path, split: dict, id_mapping: pd.DataFrame,
                 unavailable: dict[str, str], env_years: dict[str, int] | None = None,
                 tasks: set[tuple[str, str]] | None = None,
                 missing_capabilities: set[tuple[str, str]] | None = None) -> "Coverage":
        """tasks: the (design, model) pairs usable for the target contract (e.g. none if the run
        predicts another trait); default: every pair in the prediction file."""
        preds = pd.read_csv(run_dir / "predictions.csv", usecols=["design", "model", "env_id", "material_id"],
                            dtype={"material_id": str})
        fam = id_mapping.assign(material_id=id_mapping["material_id"].astype(str)).set_index("material_id")["group"]
        present = set(map(tuple, preds[["design", "model"]].drop_duplicates().to_numpy()))
        return cls(predicted=present if tasks is None else present & set(tasks),
                   predicted_envs=set(preds["env_id"]),
                   predicted_families=set(fam.reindex(preds["material_id"].unique()).dropna()),
                   available_envs=set(split["development"]["environments"]),
                   unavailable=unavailable, env_years=env_years,
                   missing_capabilities=set(missing_capabilities or ()))


def plan_revalidation(target: Contract, snapshot: dict, evidence: list[dict], root: pathlib.Path,
                      sources: set[str], coverage: Coverage) -> list[dict]:
    plan = []
    assessments = assess_all(target, snapshot, evidence, root, sources)
    by_id = {e["evidence_id"]: e for e in evidence}
    for ob in target.obligations:
        found = assessments[ob.id]
        true = [a for a in found if a.applicable == ap.Truth.TRUE]
        if true:
            a = sorted(true, key=lambda a: a.derivation != "direct")[0]
            plan.append({"obligation_id": ob.id, "action": REUSE, "evidence_id": a.evidence_id,
                         "derivation": a.derivation, "reason": "applicable under the new contract"})
            continue
        # look only at evidence that could have proved this obligation (same validator and type)
        relevant = [a for a in found if by_id[a.evidence_id]["producer"]["validator"] == ob.validator
                    and by_id[a.evidence_id]["evidence_type"] == ob.evidence_type]
        codes = {c for a in relevant for c in a.codes}
        target_envs = set(target.scope["environments"])
        lost = sorted(target_envs & set(coverage.unavailable))
        outside = sorted(target_envs - coverage.available_envs)
        if lost or outside:
            reason = "; ".join([f"{e}: {coverage.unavailable[e]}" for e in lost] +
                               [f"{e}: not on the development path (sealed or audit)" for e in outside if e not in lost])
            plan.append({"obligation_id": ob.id, "action": UNRECOVERABLE, "evidence_id": None, "reason": reason})
            continue
        if ob.claim_over == "environments" and coverage.env_years:
            # Evaluating in an environment reads its labels, i.e. information from its season.
            late = sorted(e for e in target_envs if coverage.env_years.get(e, 0) > target.scope["info_cutoff_year"])
            if late:
                plan.append({"obligation_id": ob.id, "action": UNRECOVERABLE, "evidence_id": None,
                             "reason": f"target environments {late} lie after the information cut-off "
                                       f"{target.scope['info_cutoff_year']}; no evaluation can respect it"})
                continue
        if ob.required_design and ob.model and (ob.required_design, ob.model) in coverage.missing_capabilities:
            # A legal change can still ask for something the platform cannot do: pause, do not fail or guess.
            plan.append({"obligation_id": ob.id, "action": UNRECOVERABLE, "evidence_id": None,
                         "reason": f"no capability on the platform produces '{ob.model}' under design "
                                   f"'{ob.required_design}'; a suitable capability must be provided first"})
            continue
        needs_model_run = (
            ob.required_design is not None and (ob.required_design, ob.model) not in coverage.predicted
        ) or not target_envs <= coverage.predicted_envs or not set(target.scope["population"]) <= coverage.predicted_families \
            or ap.INPUT_CHANGED in codes
        action = RE_EXECUTE if needs_model_run else RE_EVALUATE
        plan.append({"obligation_id": ob.id, "action": action, "evidence_id": None,
                     "reason": "old evidence not applicable: " + (", ".join(sorted(codes)) or "none recorded")})
    return plan
