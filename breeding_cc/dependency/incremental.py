"""Joint incremental revalidation."""
from __future__ import annotations

import json
import os
import pathlib
import time

from ..capabilities.workflow_t1 import run_t1
from ..contracts.model import Contract
from ..evolution.migration import (RE_EVALUATE, RE_EXECUTE, Coverage, MigrationStore, accepted_sources,
                                   plan_revalidation, propose)
from ..harness import evidence_builder
from ..harness.acceptance import decide
from ..harness.evidence_store import EvidenceStore
from ..harness.snapshot import make_snapshot
from . import graph as dg


def _validator_tasks(validator: str, design: str | None, model: str | None) -> set[tuple[str, str]]:
    if validator not in ("heldout_env_eval", "selection_eval"):
        return set()
    tasks = {(design, model)}
    if evidence_builder.baseline_for(design) == "family_mean":
        tasks.add((design, "family_mean"))  # baseline read by the same validator
    return tasks


def commit_activation(state_dir: pathlib.Path, record: dict) -> pathlib.Path:
    """Atomically make `record` the active state of its contract; previous states are kept."""
    state_dir.mkdir(parents=True, exist_ok=True)
    active = state_dir / f"active_{record['contract_id']}.json"
    history = state_dir / "history"
    history.mkdir(exist_ok=True)
    if active.exists():
        prev = json.loads(active.read_text(encoding="utf-8"))
        (history / f"{prev['snapshot_id']}.json").write_text(json.dumps(prev, indent=2), encoding="utf-8")
    tmp = active.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, active)  # atomic on the same volume
    return active


def revalidate(source: Contract, target: Contract, request, base_run: pathlib.Path, root: pathlib.Path,
               evidence_store: EvidenceStore, migrations: MigrationStore, unavailable: dict[str, str],
               run_root: pathlib.Path, state_dir: pathlib.Path | None = None,
               confirm_fn=None, confirmer: str = "requester") -> dict:
    """confirm_fn(items) -> (bool, note): intent confirmation after legality, before any work.
    None skips the step (used only where the candidate is the hand-written intended contract)."""
    started = time.time()
    cost = {"validator_runs": 0, "executed_tasks": 0, "model_folds": 0, "model_seconds": 0.0}

    # 1-2 legality
    mig = propose(source, target, request, root)
    migrations.add(mig)
    if mig["decision"] == "rejected":
        return {"decision": "migration_rejected", "migration": mig, "reasons": mig["reasons"],
                "cost": cost, "seconds": round(time.time() - started, 2)}
    confirmation = None
    if confirm_fn is not None:
        from ..evolution.intent import confirm
        confirmation = confirm(mig, source, target, confirm_fn, confirmer)
        if not confirmation.confirmed:
            return {"decision": "awaiting_intent_confirmation", "migration": mig,
                    "confirmation": confirmation.to_dict(), "cost": cost,
                    "seconds": round(time.time() - started, 2)}
    snap = make_snapshot(target, root)
    sources = accepted_sources(snap["snapshot_id"], migrations.all())

    # 3-4 change set and closure
    evidence = evidence_store.all()
    changed = dg.changed_nodes(mig["changes"], source, target, root, base_run)
    g_old = dg.build(source, evidence_builder.required_tasks(source), base_run, evidence, root)
    g_new = dg.build(target, evidence_builder.required_tasks(target), base_run, evidence, root)
    closure = dg.affected(g_old, g_new, changed)

    # 7a execute affected or missing tasks
    needed = set(evidence_builder.required_tasks(target))
    available = evidence_builder.run_tasks(base_run, target)  # empty if the run predicts another trait
    # a task is stale only if it is reachable from a changed input artefact (previously any task in
    # the closure of the whole change set was taken as soon as some artefact had changed, which over-approximates);
    # trait or crop changes make tasks missing for the target and are covered by `missing`
    artefact_closure = dg.affected(g_old, g_new, {n for n in changed if n.startswith("artefact:")})
    stale = {t for t in needed if dg.task_node(*t) in artefact_closure}
    missing = needed - available
    to_execute = stale | missing
    _, no_capability = evidence_builder.split_runnable(needed)
    to_execute -= no_capability  # planned as unrecoverable below, never attempted
    run_dir = base_run
    if to_execute:
        invocations = [(o.validator, o.required_design, o.model) for o in target.obligations]
        batch = set().union(*(_validator_tasks(*i) for i in invocations if _validator_tasks(*i) & to_execute))
        batch, _ = evidence_builder.split_runnable(batch)
        run_dir, run_cost = run_t1(root, evidence_builder.split_path(target, root), run_root, sorted(batch),
                                   crop=evidence_builder.crop_of(target), only_envs=target.scope["environments"],
                                   trait=target.scope["trait"])
        cost["executed_tasks"] += run_cost["executed_tasks"]
        cost["model_folds"] += run_cost["folds"]
        cost["model_seconds"] += run_cost["seconds"]

    # 5-6 applicability and plan against the artefacts that will support the decision
    split = json.loads(evidence_builder.split_path(target, root).read_text(encoding="utf-8"))
    import pandas as pd
    id_map = evidence_builder.read_ids(target, root)
    env_matrix = pd.read_csv(evidence_builder.manifests(target, root) / "environment_trait_matrix.csv")

    def make_plan(run_dir):
        coverage = Coverage.from_run(run_dir, split, id_map, unavailable,
                                     env_years=dict(zip(env_matrix["env_id"], env_matrix["year"])),
                                     tasks=evidence_builder.run_tasks(run_dir, target),
                                     missing_capabilities=no_capability)
        plan = plan_revalidation(target, snap, evidence, root, sources, coverage)
        if run_dir != base_run:
            # P4: evidence about the old artefact cannot be combined with the new one. The new artefact was
            # computed on the current inputs, so a re-execute action remains only where it lacks predictions.
            for p in plan:
                ob = next(o for o in target.obligations if o.id == p["obligation_id"])
                if p["action"] == RE_EXECUTE and covers(coverage, ob):
                    p["action"] = RE_EVALUATE
                if p["action"] not in ("unrecoverable", RE_EXECUTE) and \
                        ob.validator in ("sample_qc", "leakage_check", "heldout_env_eval", "selection_eval"):
                    p.update(action=RE_EVALUATE, evidence_id=None,
                             reason=p["reason"] + "; prediction artefact re-executed")
        return plan

    def covers(coverage, ob) -> bool:
        return (ob.required_design is None or (ob.required_design, ob.model) in coverage.predicted) and \
            set(target.scope["environments"]) <= coverage.predicted_envs and \
            set(target.scope["population"]) <= coverage.predicted_families

    plan = make_plan(run_dir)
    # Coverage gap (amendment 3): required predictions are still missing or rest on changed inputs although the
    # planned tasks ran. One supplementary round re-runs every runnable required task on the current inputs and
    # re-plans on the new artefact; obligations still uncovered are a planning failure: no validator runs for
    # them (no evaluation on stale predictions) and their evidence stays missing, so C' cannot be accepted.
    coverage_gap = sorted(p["obligation_id"] for p in plan if p["action"] == RE_EXECUTE)
    if coverage_gap:
        runnable, _ = evidence_builder.split_runnable(needed)
        run_dir, run_cost = run_t1(root, evidence_builder.split_path(target, root), run_root / "supplementary",
                                   runnable, force=True, crop=evidence_builder.crop_of(target),
                                   only_envs=target.scope["environments"], trait=target.scope["trait"])
        cost["executed_tasks"] += run_cost["executed_tasks"]
        cost["model_folds"] += run_cost["folds"]
        cost["model_seconds"] += run_cost["seconds"]
        plan = make_plan(run_dir)
        for p in plan:
            if p["action"] == RE_EXECUTE:
                p.update(action="planning_failure",
                         reason=p["reason"] + "; still uncovered after a supplementary task round")
    # (base_run stays the artefact the plan started from; make_plan compares against it)

    # 7b validators the plan asks for
    obs = {o.id: o for o in target.obligations}
    wanted = sorted({(obs[p["obligation_id"]].validator, obs[p["obligation_id"]].required_design,
                      obs[p["obligation_id"]].model) for p in plan if p["action"] == RE_EVALUATE},
                    key=str)
    new = []
    if wanted:
        access = evidence_builder.access_for(target, root)
        for v, d, m in wanted:
            new.append(evidence_store.add(evidence_builder.run_validator(target, snap, run_dir, root, v, d, m, access)))
            cost["validator_runs"] += 1

    # 9-10 decision
    acceptance = decide(target, snap, evidence_store.all(), root, sources)

    # 8 transactional activation
    activation = None
    if state_dir is not None:
        activation = str(commit_activation(state_dir, {
            "contract_id": target.contract_id, "version": target.version, "snapshot_id": snap["snapshot_id"],
            "migration_id": mig["migration_id"], "run": run_dir.resolve().relative_to(root.resolve()).as_posix(),
            "closure": sorted(closure), "plan": plan, "new_evidence": [e["evidence_id"] for e in new],
            "decision": acceptance["decision"]}))

    return {"decision": acceptance["decision"], "migration": mig, "closure_size": len(closure),
            "affected_obligations": sorted(n.split(":", 1)[1] for n in closure if n.startswith("obligation:")),
            "executed": sorted(map(list, to_execute)), "coverage_gap": coverage_gap,
            "plan": plan, "acceptance": acceptance,
            "confirmation": confirmation.to_dict() if confirmation else None,
            "run": run_dir.resolve().relative_to(root.resolve()).as_posix(),
            "cost": cost, "seconds": round(time.time() - started, 2), "activation": activation}
