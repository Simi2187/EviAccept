"""Builds evidence for a T1/T2-style contract from a run directory, for any registered crop."""
from __future__ import annotations

import json
import pathlib

import pandas as pd

from ..contracts.model import Contract
from ..verification import validators
from .sealed_access import SealedDataAccess

RAW_PHENOTYPE = {
    "soybean": "data/raw/soybean_soynam/SoyNAM_all_familes_phenotype_data.tsv.gz",
    "maize": "data/raw/maize_g2f/Training_data/1_Training_Trait_Data_2014_2023.csv",
    "rice": "data/raw/rice_irri/12284_2023_623_MOESM4_ESM.csv",
}


def crop_of(contract: Contract) -> str:
    return contract.scope["crop"]


def manifests(contract: Contract, root: pathlib.Path) -> pathlib.Path:
    return root / "data" / "manifests" / crop_of(contract)


def split_path(contract: Contract, root: pathlib.Path) -> pathlib.Path:
    return root / contract.raw["inputs"]["split_manifest"]


def read_ids(contract: Contract, root: pathlib.Path) -> pd.DataFrame:
    return pd.read_csv(manifests(contract, root) / "id_mapping.csv", dtype={"material_id": str})


def access_for(contract: Contract, root: pathlib.Path) -> SealedDataAccess:
    from ..capabilities.workflow_t1 import crop_data
    split = json.loads(split_path(contract, root).read_text(encoding="utf-8"))
    phenotypes, _ = crop_data(root, crop_of(contract))
    return SealedDataAccess(phenotypes, read_ids(contract, root), split,
                            audit_log=root / "runs" / "audit_log.jsonl", trait=contract.scope["trait"])


run_trait = validators.run_trait


def split_runnable(tasks) -> tuple[list[tuple[str, str]], set[tuple[str, str]]]:
    """(tasks a capability on the platform can run, tasks none can)."""
    from ..capabilities.workflow_t1 import task_available
    tasks = sorted(set(map(tuple, tasks)))
    return [t for t in tasks if task_available(*t)], {t for t in tasks if not task_available(*t)}


def run_tasks(run_dir: pathlib.Path, contract: Contract) -> set[tuple[str, str]]:
    """(design, model) tasks a run provides FOR THIS CONTRACT: none if it predicts another trait."""
    if run_trait(run_dir) != contract.scope["trait"]:
        return set()
    p = pd.read_csv(run_dir / "predictions.csv", usecols=["design", "model"]).drop_duplicates()
    return set(map(tuple, p.to_numpy()))


def run_validator(contract: Contract, snapshot: dict, run_dir: pathlib.Path, root: pathlib.Path,
                  validator: str, design: str | None = None, model: str | None = None,
                  access: SealedDataAccess | None = None) -> dict:
    sp, id_path = split_path(contract, root), manifests(contract, root) / "id_mapping.csv"
    if validator == "sample_qc":
        return validators.sample_qc(contract, snapshot, run_dir, id_path, root)
    if validator == "leakage_check":
        return validators.leakage_check(contract, snapshot, run_dir, sp, id_path, root)
    if validator == "heldout_env_eval":
        baseline = baseline_for(design)
        label_inputs = [root / RAW_PHENOTYPE[crop_of(contract)], sp, id_path]
        return validators.heldout_env_eval(contract, snapshot, run_dir, access or access_for(contract, root),
                                           design, model, baseline, label_inputs, root)
    if validator == "selection_eval":
        label_inputs = [root / RAW_PHENOTYPE[crop_of(contract)], sp, id_path]
        return validators.selection_eval(contract, snapshot, run_dir, access or access_for(contract, root),
                                         design, model, baseline_for(design), label_inputs, root)
    raise ValueError(f"unknown validator {validator}")


def baseline_for(design: str | None) -> str:
    """Known-group designs compare with the group mean; others with the environment mean."""
    return "family_mean" if design in ("loeo_known_materials", "year_forward") else "env_mean"


def required_validator_runs(contract: Contract) -> list[tuple[str, str | None, str | None]]:
    """Distinct validator invocations needed to cover every obligation of the contract."""
    return sorted({(o.validator, o.required_design, o.model) for o in contract.obligations}, key=str)


def required_tasks(contract: Contract) -> list[tuple[str, str]]:
    """(design, model) prediction tasks the contract's evaluation obligations depend on."""
    tasks = set()
    for o in contract.obligations:
        if o.required_design and o.model:
            tasks.add((o.required_design, o.model))
            if baseline_for(o.required_design) == "family_mean":
                tasks.add((o.required_design, "family_mean"))
    return sorted(tasks)


def build_full(contract: Contract, snapshot: dict, run_dir: pathlib.Path, root: pathlib.Path,
               extra: list[tuple[str, str | None, str | None]] = ()) -> list[dict]:
    access = access_for(contract, root)
    return [run_validator(contract, snapshot, run_dir, root, v, d, m, access)
            for v, d, m in list(required_validator_runs(contract)) + list(extra)]
