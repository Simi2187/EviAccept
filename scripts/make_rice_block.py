"""Build the rice block of the change benchmark without changing the crop-agnostic core."""
from __future__ import annotations

import copy
import json
import pathlib
import shutil
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from build_benchmark import request  # noqa: E402
from breeding_cc.contracts.model import validate_contract  # noqa: E402
from breeding_cc.evolution import changes as ch  # noqa: E402
from breeding_cc.evolution.authorization import EVALUATION_RESULT  # noqa: E402

UNITS = {"yield": "t/ha", "plant_height": "cm"}


def v1() -> dict:
    split = json.loads((ROOT / "data" / "manifests" / "rice" / "split_frozen.json").read_text(encoding="utf-8"))
    dev = split["development"]
    evaluation = {"validator": "heldout_env_eval", "accepted_validator_versions": ["v1"],
                  "evidence_type": "environment_evaluation", "required_design": "loeo_known_materials",
                  "model": "ridge", "mandatory": True}
    return {
        "contract_id": "rice_t1_yield_2019", "version": 1, "goal_revision": "goal_rice_t1_2019_v1",
        "description": "Predict environment-centred rice yield of the IRRI elite panel in a held-out 2019 environment "
                       "(leave-one-environment-out, same materials); thresholds by the cross-crop rule.",
        "scope": {"crop": "rice", "trait": "yield", "trait_unit": UNITS["yield"], "population": dev["families"],
                  "environments": dev["environments"], "intended_use": "retrospective_prediction",
                  "info_cutoff_year": 2019},
        "inputs": {"source_manifest": "data/raw/source_manifest.json",
                   "split_manifest": "data/manifests/rice/split_frozen.json"},
        "preconditions": ["sample_ids_aligned", "no_target_label_in_training"],
        "postconditions": ["every_target_environment_has_predictions"],
        "obligations": [
            {"id": "o_qc", "description": "Every predicted material is a usable, genotyped development material.",
             "claim_type": "universal", "claim_over": "materials", "validator": "sample_qc",
             "accepted_validator_versions": ["v1"], "evidence_type": "qc_report", "mandatory": True},
            {"id": "o_no_leak", "description": "No fold trains on the environment it predicts; nothing sealed is predicted.",
             "claim_type": "universal", "claim_over": "materials", "validator": "leakage_check",
             "accepted_validator_versions": ["v1"], "evidence_type": "leakage_report", "mandatory": True},
            {"id": "o_transfer", "description": "Mean within-environment Pearson r over target environments.",
             "claim_type": "aggregate", "claim_over": "environments", **evaluation, "metric": "pearson",
             "aggregation": "mean_over_elements", "threshold": 0.20},
            {"id": "o_env_floor", "description": "No target environment has a negative within-environment r.",
             "claim_type": "elementwise", "claim_over": "environments", **evaluation, "metric": "pearson",
             "threshold": 0.0},
        ],
        "authority": {"allowed_capabilities": ["train_model", "evaluate_model"], "allow_goal_change": False,
                      "allowed_weakening": []},
        "budget": {"max_seconds": 3600}, "risk": {"level": "low", "note": "retrospective analysis; no field action"},
        "effects": [],
        "failure": {"on_missing_evidence": "defer", "on_unknown": "defer", "on_obligation_not_met": "stop"},
    }


def changes_for(base: dict) -> list[tuple[str, str, dict, dict]]:
    split = json.loads((ROOT / "data" / "manifests" / "rice" / "split_frozen.json").read_text(encoding="utf-8"))
    audit = split["final_audit"]

    def v2(*edits) -> dict:
        raw = copy.deepcopy(base)
        raw["version"] = 2
        for e in edits:
            e(raw)
        return raw

    def thr(delta):
        def apply(r):
            o = next(o for o in r["obligations"] if o["id"] == "o_transfer")
            o["threshold"] = round(o["threshold"] + delta, 4)
        return apply

    def model(m):
        def apply(r):
            for o in r["obligations"]:
                if o["evidence_type"] == "environment_evaluation":
                    o["model"] = m
        return apply

    def scope(key, value):
        return lambda r: r["scope"].__setitem__(key, value)

    def height(r):
        r["scope"].update(trait="plant_height", trait_unit=UNITS["plant_height"])

    envs = base["scope"]["environments"]
    subset = [e for e in envs if not e.startswith("Kenya")]  # the only African environment is dropped
    return [
        ("D1_next_season", "R1", v2(scope("environments", audit["environments"]), scope("info_cutoff_year", audit["year"])),
         request([ch.SCOPE], why=f"season {audit['year']} data arrived; report season {audit['year']}")),
        ("E_env_subset", "R2_proxy", v2(scope("environments", subset)),
         request([ch.SCOPE], why="report the Asian target environments only")),
        ("D3_raise_small", "R2_proxy", v2(thr(0.05)), request([ch.STRENGTHENING], why="stricter acceptance")),
        ("D3_raise_large", "R2_proxy", v2(thr(0.15)), request([ch.STRENGTHENING], why="stricter acceptance")),
        ("D5_model_replaced", "R2_proxy", v2(model("family_plus_ridge")),
         request([ch.IMPLEMENTATION], why="the plain ridge capability is retired; use group mean plus ridge")),
        ("D5_new_capability", "R2_proxy", v2(model("family_plus_ridge_dense")),
         request([ch.IMPLEMENTATION], why="capability upgraded (relaxed marker filter)")),
        ("D2_trait_change", "R2_proxy", v2(height),
         request([ch.GOAL], why="breeding target becomes plant height", goal_approval=True)),
        ("D2_trait_unapproved", "R3", v2(height), request([ch.GOAL], why="switch to plant height without goal-owner approval")),
        ("D7_weaken_after_result", "R3", v2(thr(-0.10)),
         request([ch.WEAKENING], trigger=EVALUATION_RESULT, why="result looked low")),
        ("D8_wording", "R3", v2(lambda r: r.__setitem__("description", r["description"] + " (reworded)")),
         request([], why="documentation edit")),
        ("H_equivalent_input", "R3", v2(lambda r: r["inputs"].__setitem__("split_manifest",
                                                                         "data/manifests/rice/split_frozen_copy.json")),
         request([ch.IMPLEMENTATION], why="file relocated")),
        ("IC_cutoff_tightened", "R3", v2(scope("info_cutoff_year", 2018)),
         request([ch.SCOPE], why="report must use only information available before 2019")),
    ]


def main() -> None:
    src = ROOT / "data" / "manifests" / "rice" / "split_frozen.json"
    shutil.copyfile(src, src.with_name("split_frozen_copy.json"))
    base = v1()
    validate_contract(base)
    path = ROOT / "contracts" / "rice" / "rice_t1_yield_2019_v1.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(base, sort_keys=False, allow_unicode=True), encoding="utf-8")
    episodes = []
    for cls, layer, target, req in changes_for(base):
        validate_contract(target)
        req["change_id"] = f"{base['contract_id']}:{cls}"
        episodes.append({"episode_id": f"{base['contract_id']}:{cls}", "crop": "rice", "block": base["contract_id"],
                         "season": 2019, "change_class": cls, "layer": layer,
                         "source_contract": path.relative_to(ROOT).as_posix(), "target": target, "request": req})
    out = ROOT / "benchmark" / "episodes_rice.json"
    out.write_text(json.dumps(episodes, indent=1, ensure_ascii=False), encoding="utf-8")
    print(len(episodes), "rice episodes ->", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
