"""Comparison baselines for incremental validation."""
from __future__ import annotations

import pathlib
import time

from ..capabilities.workflow_t1 import run_t1
from ..contracts.model import Contract
from ..harness import evidence_builder
from ..harness.acceptance import decide
from ..harness.evidence_store import integrity_ok, seal_record
from ..harness.snapshot import file_sha256, make_snapshot


def _needed_tasks(contract: Contract) -> list[tuple[str, str]]:
    return evidence_builder.required_tasks(contract)


def _run(target: Contract, root: pathlib.Path, run_root: pathlib.Path, tasks, force: bool = False):
    # tasks no capability on the platform can produce are skipped; their evidence is then missing (defer)
    runnable, _ = evidence_builder.split_runnable(tasks)
    return run_t1(root, evidence_builder.split_path(target, root), run_root, runnable, force=force,
                  crop=evidence_builder.crop_of(target), only_envs=target.scope["environments"],
                  trait=target.scope["trait"])


def _split_same(target: Contract, root: pathlib.Path) -> bool:
    frozen = evidence_builder.manifests(target, root) / "split_frozen.json"
    return evidence_builder.split_path(target, root).read_bytes() == frozen.read_bytes()


def full_reexecution(target: Contract, root: pathlib.Path, run_root: pathlib.Path) -> dict:
    started = time.time()
    snap = make_snapshot(target, root)
    run_dir, run_cost = _run(target, root, run_root, _needed_tasks(target), force=True)
    evidence = [seal_record(r) for r in evidence_builder.build_full(target, snap, run_dir, root)]
    acc = decide(target, snap, evidence, root)
    return {"decision": acc["decision"], "acceptance": acc,
            "cost": {"validator_runs": len(evidence), "executed_tasks": run_cost["executed_tasks"],
                     "model_folds": run_cost["folds"], "model_seconds": run_cost["seconds"]},
            "seconds": round(time.time() - started, 2)}


def full_recheck(target: Contract, base_run: pathlib.Path, root: pathlib.Path, run_root: pathlib.Path) -> dict:
    import pandas as pd
    started = time.time()
    snap = make_snapshot(target, root)
    have = evidence_builder.run_tasks(base_run, target)
    needed = _needed_tasks(target)
    cost = {"validator_runs": 0, "executed_tasks": 0, "model_folds": 0, "model_seconds": 0.0}
    run_dir = base_run
    if not _split_same(target, root) or not set(needed) <= have:
        run_dir, rc = _run(target, root, run_root, needed)
        cost.update(executed_tasks=rc["executed_tasks"], model_folds=rc["folds"], model_seconds=rc["seconds"])
    evidence = [seal_record(r) for r in evidence_builder.build_full(target, snap, run_dir, root)]
    cost["validator_runs"] = len(evidence)
    acc = decide(target, snap, evidence, root)
    return {"decision": acc["decision"], "acceptance": acc, "cost": cost, "seconds": round(time.time() - started, 2)}


def _reuse_decision(target: Contract, old_evidence: list[dict], keep, root: pathlib.Path,
                    base_run: pathlib.Path, run_root: pathlib.Path) -> dict:
    """Shared machinery: keep(e, ob) says whether a baseline reuses e for obligation ob.
    Reused records are re-bound to the target snapshot (the baseline's belief that they apply);
    everything else is re-run under the target contract."""
    import pandas as pd
    started = time.time()
    snap = make_snapshot(target, root)
    cost = {"validator_runs": 0, "executed_tasks": 0, "model_folds": 0, "model_seconds": 0.0}
    have = evidence_builder.run_tasks(base_run, target)
    evidence, rerun = [], set()
    for ob in target.obligations:
        reused = [e for e in old_evidence if integrity_ok(e) and keep(e, ob)]
        if reused:
            e = dict(reused[0])
            e["bound_to"] = {**e["bound_to"], "snapshot_id": snap["snapshot_id"]}
            e["scope"] = {**e["scope"], "population": target.scope["population"],
                          "environments": sorted(set(e["scope"]["environments"]) | set(target.scope["environments"])),
                          "info_until_year": min(e["scope"].get("info_until_year", 0), target.scope["info_cutoff_year"])}
            evidence.append(seal_record(e))
        else:
            rerun.add((ob.validator, ob.required_design, ob.model))
    run_dir = base_run
    needed = {t for v, d, m in rerun if v in ("heldout_env_eval", "selection_eval") for t in
              ([(d, m), (d, "family_mean")] if evidence_builder.baseline_for(d) == "family_mean" else [(d, m)])}
    if rerun and (not needed <= have or not _split_same(target, root)):
        run_dir, rc = _run(target, root, run_root, sorted(needed or _needed_tasks(target)))
        cost.update(executed_tasks=rc["executed_tasks"], model_folds=rc["folds"], model_seconds=rc["seconds"])
        # A DAG cache keys every rule on the artefact it actually reads: once a new prediction
        # file exists, results computed from the old one are re-run for the new one.
        stale = [e for e in evidence if any(k.endswith("predictions.csv") for k in e["inputs"])]
        for e in stale:
            evidence.remove(e)
            ob = next(o for o in target.obligations if _same(e, o))
            rerun.add((ob.validator, ob.required_design, ob.model))
    if rerun:
        access = evidence_builder.access_for(target, root)
        for v, d, m in sorted(rerun, key=str):
            evidence.append(seal_record(evidence_builder.run_validator(target, snap, run_dir, root, v, d, m, access)))
            cost["validator_runs"] += 1
    try:
        acc = decide(target, snap, evidence, root)
        decision = acc["decision"]
    except KeyError as exc:  # reused evidence lacks a value the target needs
        acc, decision = {"error": f"missing value {exc}"}, "defer"
    return {"decision": decision, "acceptance": acc, "cost": cost, "seconds": round(time.time() - started, 2)}


def _same(e: dict, ob) -> bool:
    return e["producer"]["validator"] == ob.validator and e["evidence_type"] == ob.evidence_type and \
        (ob.required_design is None or e["scope"].get("design") == ob.required_design) and \
        (ob.model is None or e["scope"].get("model") == ob.model)


def hash_cache(target: Contract, old_evidence: list[dict], root, base_run, run_root) -> dict:
    split_rel = target.raw["inputs"]["split_manifest"]

    def keep(e, ob):
        if not _same(e, ob):
            return False
        for rel, digest in e["inputs"].items():
            if not (root / rel).exists() or file_sha256(root / rel) != digest:
                return False
        # declared validator parameters
        if any(rel.endswith(".json") and "split" in rel and rel != split_rel for rel in e["inputs"]):
            return False
        return all(e["scope"].get(k) == target.scope[k] for k in ("crop", "trait", "trait_unit")) and \
            (ob.validator != "heldout_env_eval" or sorted(e["scope"]["population"]) == sorted(target.scope["population"]))
    return _reuse_decision(target, old_evidence, keep, root, base_run, run_root)


def assurance_subset(target: Contract, old_evidence: list[dict], root, base_run, run_root) -> dict:
    def keep(e, ob):
        return _same(e, ob) and set(target.scope["environments"]) <= set(e["scope"]["environments"]) and \
            set(target.scope["population"]) <= set(e["scope"]["population"]) and \
            all((root / rel).exists() and file_sha256(root / rel) == d for rel, d in e["inputs"].items())
    return _reuse_decision(target, old_evidence, keep, root, base_run, run_root)


def assurance_conservative(target: Contract, source: Contract, old_evidence: list[dict], root, base_run,
                           run_root) -> dict:
    changed_scope = any(source.scope[k] != target.scope[k] for k in source.scope)
    changed_obs = {o["id"] for o in target.raw["obligations"]
                   if o != next((s for s in source.raw["obligations"] if s["id"] == o["id"]), None)}

    def keep(e, ob):
        return _same(e, ob) and not changed_scope and ob.id not in changed_obs and \
            all((root / rel).exists() and file_sha256(root / rel) == d for rel, d in e["inputs"].items())
    return _reuse_decision(target, old_evidence, keep, root, base_run, run_root)


def summarize(results: dict) -> dict:
    return {k: {"decision": v["decision"], **v["cost"], "seconds": v["seconds"]} for k, v in results.items()}
