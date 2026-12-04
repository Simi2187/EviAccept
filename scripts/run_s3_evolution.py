"""Controlled contract evolution and evidence migration on the T1 workflow."""
from __future__ import annotations

import copy
import json
import pathlib
import sys

import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_s2_static  # noqa: E402
from breeding_cc.contracts.model import load_contract, validate_contract  # noqa: E402
from breeding_cc.data_manifests import soybean  # noqa: E402
from breeding_cc.evolution import changes as ch  # noqa: E402
from breeding_cc.evolution.authorization import EVALUATION_RESULT, PRE_EVALUATION, ChangeRequest  # noqa: E402
from breeding_cc.evolution.migration import (RE_EVALUATE, RE_EXECUTE, REUSE, UNRECOVERABLE, Coverage,  # noqa: E402
                                              MigrationStore, accepted_sources, plan_revalidation, propose)
from breeding_cc.harness import evidence_builder  # noqa: E402
from breeding_cc.harness.acceptance import decide  # noqa: E402
from breeding_cc.harness.evidence_store import EvidenceStore  # noqa: E402
from breeding_cc.harness.sealed_access import SealedDataAccess  # noqa: E402
from breeding_cc.harness.snapshot import make_snapshot  # noqa: E402
from breeding_cc.verification import validators  # noqa: E402

MANIFESTS = ROOT / "data" / "manifests" / "soybean"
RAW = ROOT / "data" / "raw" / "soybean_soynam"


def request(change_id, cats, trigger=PRE_EVALUATION, why="", **kw) -> ChangeRequest:
    return ChangeRequest(change_id=change_id, authorized_by="reviewer",
                         authorized_categories=tuple(cats), trigger_kind=trigger,
                         trigger_description=why, rationale=why, **kw)


def scenarios(v1: dict) -> list[tuple[str, str, dict, ChangeRequest]]:
    def v2(**edits) -> dict:
        raw = copy.deepcopy(v1)
        raw["version"] = 2
        for fn in edits.values():
            fn(raw)
        return raw

    def set_threshold(oid, value):
        return lambda raw: next(o for o in raw["obligations"] if o["id"] == oid).__setitem__("threshold", value)

    def set_eval_model(model):
        def apply(raw):
            for o in raw["obligations"]:
                if o["evidence_type"] == "environment_evaluation":
                    o["model"] = model
        return apply

    envs_2012 = [e for e in v1["scope"]["environments"] if e.startswith("2012")]
    ten_families = v1["scope"]["population"][:10]
    return [
        ("A1_env_narrowing", "target environments narrowed to the 2012 season",
         v2(e=lambda r: r["scope"].__setitem__("environments", envs_2012)),
         request("A1", [ch.SCOPE], why="breeder restricts the report to the 2012 season")),
        ("A2_env_unavailable", "target switched to 2013_NE, which has no yield data",
         v2(e=lambda r: r["scope"].__setitem__("environments", ["2013_NE"]),
            c=lambda r: r["scope"].__setitem__("info_cutoff_year", 2013)),
         request("A2", [ch.SCOPE], why="breeder asks for Nebraska 2013")),
        ("P1_population_subset", "population narrowed to 10 families",
         v2(p=lambda r: r["scope"].__setitem__("population", ten_families)),
         request("P1", [ch.SCOPE], why="breeder focuses on 10 families")),
        ("B1_threshold_raised_met", "transfer threshold raised 0.30 -> 0.35",
         v2(t=set_threshold("o_transfer", 0.35)),
         request("B1", [ch.STRENGTHENING], why="stricter acceptance requested before evaluation")),
        ("B2_threshold_raised_not_met", "transfer threshold raised 0.30 -> 0.45",
         v2(t=set_threshold("o_transfer", 0.45)),
         request("B2", [ch.STRENGTHENING], why="stricter acceptance requested before evaluation")),
        ("B3_weakened_after_result", "transfer threshold lowered 0.30 -> 0.20 after seeing results",
         v2(t=set_threshold("o_transfer", 0.20)),
         request("B3", [ch.WEAKENING], trigger=EVALUATION_RESULT, why="result looked low")),
        ("C1_model_replaced", "family_plus_ridge retired, replaced by marker-only ridge",
         v2(m=set_eval_model("ridge")),
         request("C1", [ch.IMPLEMENTATION], why="original capability withdrawn")),
        ("D8_wording_only", "description reworded",
         v2(d=lambda r: r.__setitem__("description", r["description"] + " (reworded)")),
         request("D8", [], why="documentation edit")),
    ]


def run_validators(target, snap, run_dir, plan, access) -> list[dict]:
    """Run only the validators the revalidation plan asks for."""
    obs = {o.id: o for o in target.obligations}
    wanted = {(obs[p["obligation_id"]].validator, obs[p["obligation_id"]].required_design,
               obs[p["obligation_id"]].model) for p in plan if p["action"] == RE_EVALUATE}
    return [evidence_builder.run_validator(target, snap, run_dir, ROOT, v, d, m, access)
            for v, d, m in sorted(wanted, key=str)]


def main() -> None:
    run_dir = run_s2_static.latest_s1_run()
    v1 = load_contract(run_s2_static.CONTRACT)
    s1 = make_snapshot(v1, ROOT)
    store = EvidenceStore(ROOT / "evidence" / v1.contract_id)
    base_evidence = [store.add(r) for r in run_s2_static.build_evidence(v1, s1, run_dir)]
    assert decide(v1, s1, base_evidence, ROOT)["decision"] == "accept", "v1 must be accepted first"

    split = json.loads((MANIFESTS / "split_frozen.json").read_text(encoding="utf-8"))
    id_map = pd.read_csv(MANIFESTS / "id_mapping.csv")
    # Registered real cases name environments that can never yield applicable evidence.
    unavailable = {"2013_NE": c["fact"] for c in split["registered_real_cases"]
                   if c["id"] == "soy_R1_unrecoverable_2013_NE_yield"}
    coverage = Coverage.from_run(run_dir, split, id_map, unavailable)
    access = SealedDataAccess(soybean.load(RAW).phenotypes, id_map, split, ROOT / "runs" / "audit_log.jsonl")
    migrations = MigrationStore(ROOT / "migrations" / v1.contract_id)
    out_dir = ROOT / "runs" / "s3"
    out_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "contracts" / "evolution").mkdir(parents=True, exist_ok=True)

    rows = []
    for name, summary, raw, req in scenarios(v1.raw):
        target = validate_contract(raw)
        (ROOT / "contracts" / "evolution" / f"{name}.yaml").write_text(
            yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
        mig = propose(v1, target, req, ROOT)
        migrations.add(mig)
        result = {"scenario": name, "summary": summary, "migration": mig}
        if mig["decision"] == "rejected":
            result["decision"] = "migration_rejected"
            result["note"] = "v1 remains the contract in force; its acceptance is unaffected"
            plan, new_evidence = [], []
        else:
            snap = make_snapshot(target, ROOT)
            sources = accepted_sources(snap["snapshot_id"], migrations.all())
            plan = plan_revalidation(target, snap, store.all(), ROOT, sources, coverage)
            new_evidence = [store.add(r) for r in run_validators(target, snap, run_dir, plan, access)]
            accept = decide(target, snap, store.all(), ROOT, sources)
            result.update({"plan": plan, "new_evidence": [e["evidence_id"] for e in new_evidence],
                           "decision": accept["decision"], "acceptance": accept})
        (out_dir / f"{name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

        actions = [p["action"] for p in plan]
        rows.append({
            "scenario": name,
            "categories": ",".join(mig["categories"]),
            "migration": mig["decision"],
            "reused": actions.count(REUSE),
            "rederived": sum(1 for p in plan if p.get("derivation") == "rederived_from_per_element_values"),
            "re_evaluated": actions.count(RE_EVALUATE),
            "re_executed": actions.count(RE_EXECUTE),
            "unrecoverable": actions.count(UNRECOVERABLE),
            "static_baseline_redo": len(target.obligations) if mig["decision"] == "approved" else 0,
            "decision": result["decision"],
            "why": result.get("acceptance", {}).get("reason", "; ".join(mig["reasons"]))[:90],
        })
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 90)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
