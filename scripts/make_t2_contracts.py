"""Generate the season contracts that are the base blocks of the change benchmark."""
from __future__ import annotations

import json
import pathlib
import sys

import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "contracts" / "t2"
UNITS = {("soybean", "yield"): "kg/ha", ("maize", "yield"): "Mg/ha",
         ("soybean", "plant_height"): "cm", ("maize", "plant_height"): "cm"}
SEASONS = {"soybean": [2012], "maize": list(range(2015, 2023))}
_DEV: dict = {}


def development(crop: str, trait: str) -> pd.DataFrame:
    """Development records of one trait (sealed families, location and audit year removed)."""
    if (crop, trait) not in _DEV:
        from breeding_cc.capabilities.workflow_t1 import crop_data
        from breeding_cc.harness.sealed_access import SealedDataAccess
        mdir = ROOT / "data" / "manifests" / crop
        split = json.loads((mdir / "split_frozen.json").read_text(encoding="utf-8"))
        phenotypes, _ = crop_data(ROOT, crop)
        access = SealedDataAccess(phenotypes, pd.read_csv(mdir / "id_mapping.csv"), split,
                                  audit_log=ROOT / "runs" / "audit_log.jsonl", trait=trait)
        _DEV[(crop, trait)] = access.development()
    return _DEV[(crop, trait)]


def season_scope(crop: str, season: int, trait: str = "yield") -> tuple[list[str], list[str]]:
    """(environments, groups) of one season for one trait on the development path."""
    dev = development(crop, trait)
    d = dev[dev["year"] == season]
    return sorted(d["env_id"].unique()), sorted(d["group"].astype(str).unique())


def season_population(crop: str, envs: list[str], trait: str = "yield") -> list[str]:
    dev = development(crop, trait)
    return sorted(dev.loc[dev["env_id"].isin(envs), "group"].astype(str).unique())


def _common(crop: str, season: int, task: str, intended_use: str, description: str, obligations: list) -> dict:
    envs, groups = season_scope(crop, season)
    return {
        "contract_id": f"{crop}_{task}_{season}",
        "version": 1,
        "goal_revision": f"goal_{crop}_{task.split('_')[0]}_{season}_v1",
        "description": description,
        "scope": {"crop": crop, "trait": "yield", "trait_unit": UNITS[(crop, "yield")],
                  "population": groups, "environments": envs,
                  "intended_use": intended_use, "info_cutoff_year": season},
        "inputs": {"source_manifest": "data/raw/source_manifest.json",
                   "split_manifest": f"data/manifests/{crop}/split_frozen.json"},
        "preconditions": ["sample_ids_aligned", "no_target_label_in_training"],
        "postconditions": ["every_target_environment_has_predictions"],
        "obligations": [
            {"id": "o_qc", "description": "Every predicted material is a usable, genotyped development material.",
             "claim_type": "universal", "claim_over": "materials", "validator": "sample_qc",
             "accepted_validator_versions": ["v1"], "evidence_type": "qc_report", "mandatory": True},
            {"id": "o_no_leak", "description": "No fold trains on its own or a later season; nothing sealed is predicted.",
             "claim_type": "universal", "claim_over": "materials", "validator": "leakage_check",
             "accepted_validator_versions": ["v1"], "evidence_type": "leakage_report", "mandatory": True},
            *obligations,
        ],
        "authority": {"allowed_capabilities": ["train_model", "evaluate_model"], "allow_goal_change": False,
                      "allowed_weakening": []},
        "budget": {"max_seconds": 3600}, "risk": {"level": "low", "note": "retrospective analysis; no field action"},
        "effects": [],
        "failure": {"on_missing_evidence": "defer", "on_unknown": "defer", "on_obligation_not_met": "stop"},
    }


def prediction_obligations() -> list[dict]:
    evaluation = {"validator": "heldout_env_eval", "accepted_validator_versions": ["v1"],
                  "evidence_type": "environment_evaluation", "required_design": "year_forward",
                  "model": "family_plus_ridge", "mandatory": True}
    return [
        {"id": "o_transfer", "description": "Mean within-environment Pearson r over target environments.",
         "claim_type": "aggregate", "claim_over": "environments", **evaluation, "metric": "pearson",
         "aggregation": "mean_over_elements", "threshold": 0.20},
        {"id": "o_env_floor", "description": "No target environment has a negative within-environment r.",
         "claim_type": "elementwise", "claim_over": "environments", **evaluation, "metric": "pearson",
         "threshold": 0.0},
        {"id": "o_beats_baseline", "description": "Not worse than the group-mean baseline on average.",
         "claim_type": "aggregate", "claim_over": "environments", **evaluation,
         "metric": "pearson_minus_family_mean", "aggregation": "mean_over_elements", "threshold": 0.0},
    ]


def selection_obligations() -> list[dict]:
    evaluation = {"validator": "selection_eval", "accepted_validator_versions": ["v1"],
                  "evidence_type": "selection_evaluation", "required_design": "year_forward",
                  "model": "family_plus_ridge", "mandatory": True}
    return [
        {"id": "o_gain", "description": "Mean realised standardised selection differential (top 10% per trial).",
         "claim_type": "aggregate", "claim_over": "environments", **evaluation,
         "metric": "selection_differential", "aggregation": "mean_over_elements", "threshold": 0.25},
        {"id": "o_sel_beats_baseline", "description": "Not worse than selecting on the group mean, on average.",
         "claim_type": "aggregate", "claim_over": "environments", **evaluation,
         "metric": "selection_differential_minus_family_mean", "aggregation": "mean_over_elements",
         "threshold": 0.0},
    ]


def t2(crop: str, season: int) -> dict:
    return _common(crop, season, "t2_yield", "retrospective_prediction",
                   f"Predict environment-centred {crop} yield in season {season} from earlier seasons only "
                   f"(retrospective year-forward); thresholds fixed before any year_forward evaluation.",
                   prediction_obligations())


def t3(crop: str, season: int) -> dict:
    return _common(crop, season, "t3_select", "retrospective_selection",
                   f"Select the top 10% of the {crop} materials tested in each season-{season} trial on yield "
                   f"predicted from earlier seasons only; thresholds fixed before any selection evaluation.",
                   selection_obligations())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    from breeding_cc.contracts.model import validate_contract  # noqa: E402
    for crop, seasons in SEASONS.items():
        for y in seasons:
            for raw in (t2(crop, y), t3(crop, y)):
                validate_contract(raw)
                path = OUT / f"{raw['contract_id']}_v1.yaml"
                path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
                print(raw["contract_id"], "environments:", len(raw["scope"]["environments"]),
                      "groups:", len(raw["scope"]["population"]))


if __name__ == "__main__":
    main()
