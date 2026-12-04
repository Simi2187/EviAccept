"""Deterministic validators that turn run artefacts into evidence records."""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

from ..contracts.model import Contract
from ..harness.sealed_access import SealedDataAccess
from ..harness.snapshot import file_sha256
from . import evaluator

VERSION = "v1"
KNOWN_GROUP_DESIGNS = ("loeo_known_materials", "year_forward")
SELECTED_FRACTION = 0.10  # T3: top 10% of the tested materials advance (fixed before any selection evaluation)


def _rel(path: pathlib.Path, root: pathlib.Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _base(contract: Contract, snapshot: dict, validator: str, evidence_type: str) -> dict:
    return {
        "evidence_type": evidence_type,
        "producer": {"validator": validator, "version": VERSION},
        "bound_to": {"contract_id": contract.contract_id, "contract_version": contract.version,
                     "snapshot_id": snapshot["snapshot_id"]},
    }


def run_trait(run_dir: pathlib.Path) -> str:
    """Trait the prediction run is for; runs made before traits were recorded predict the split's target trait."""
    record = json.loads((run_dir / "run_record.json").read_text(encoding="utf-8"))
    if "trait" in record:
        return record["trait"]
    base = run_dir.resolve()
    while not (base / record["split"]).exists() and base.parent != base:
        base = base.parent
    return json.loads((base / record["split"]).read_text(encoding="utf-8"))["target_trait"]


def _common_scope(contract: Contract, predictions: pd.DataFrame, fam_of: pd.Series, run_dir: pathlib.Path) -> dict:
    # The trait is that of the prediction artefact, not copied from the contract: evidence about
    # another trait must fail the identity check, not pass it by construction.
    trait = run_trait(run_dir)
    return {
        "crop": contract.scope["crop"], "trait": trait,
        "trait_unit": contract.scope["trait_unit"] if trait == contract.scope["trait"] else None,
        "population": sorted(fam_of.reindex(predictions["material_id"].unique()).dropna().unique()),
        "environments": sorted(predictions["env_id"].unique()),
    }


def sample_qc(contract: Contract, snapshot: dict, run_dir: pathlib.Path, id_mapping_path: pathlib.Path,
              root: pathlib.Path) -> dict:
    """Universal over materials: every predicted material is usable, genotyped and in scope."""
    pred_path = run_dir / "predictions.csv"
    preds = pd.read_csv(pred_path, dtype={"material_id": str})
    ids = pd.read_csv(id_mapping_path, dtype={"material_id": str}).set_index("material_id")
    materials = preds["material_id"].unique()
    problems = []
    for m in materials:
        if m not in ids.index:
            problems.append({"material_id": m, "issue": "not in id mapping"})
        elif ids.loc[m, "status"] != "usable" or not bool(ids.loc[m, "in_genotype"]):
            problems.append({"material_id": m, "issue": f"status {ids.loc[m, 'status']}"})
    record = _base(contract, snapshot, "sample_qc", "qc_report")
    # QC reads no phenotype values, so it cannot use information beyond the contract's cut-off.
    record["scope"] = {**_common_scope(contract, preds, ids["group"], run_dir),
                       "info_until_year": contract.scope["info_cutoff_year"]}
    record["result"] = {"checked_materials": int(len(materials)), "violations": len(problems),
                        "problems": problems[:50]}
    record["inputs"] = {_rel(pred_path, root): file_sha256(pred_path),
                        _rel(id_mapping_path, root): file_sha256(id_mapping_path)}
    return record


def leakage_check(contract: Contract, snapshot: dict, run_dir: pathlib.Path, split_path: pathlib.Path,
                  id_mapping_path: pathlib.Path, root: pathlib.Path) -> dict:
    """Universal over materials: no fold trains on what it predicts; nothing sealed is predicted."""
    pred_path, record_path = run_dir / "predictions.csv", run_dir / "run_record.json"
    preds = pd.read_csv(pred_path, dtype={"material_id": str})
    folds = {f["fold"]: f for f in json.loads(record_path.read_text(encoding="utf-8"))["folds"]}
    split = json.loads(split_path.read_text(encoding="utf-8"))
    fam_of = pd.read_csv(id_mapping_path, dtype={"material_id": str}).set_index("material_id")["group"]
    sealed_fams = set(split["sealed"]["families"])
    dev_envs = set(split["development"]["environments"])
    # season of each environment from the frozen manifest, not from the capability's own fold log
    env_path = root / "data" / "manifests" / contract.scope["crop"] / "environment_trait_matrix.csv"
    year_of = pd.read_csv(env_path, usecols=["env_id", "year"]).set_index("env_id")["year"]
    problems = []
    for fold_id, g in preds.groupby("fold"):
        fold = folds.get(fold_id)
        if fold is None:
            problems.append({"fold": fold_id, "issue": "prediction fold missing from fold log"})
            continue
        if set(g["env_id"]) & set(fold["train_envs"]):
            problems.append({"fold": fold_id, "issue": "predicted environment used in training"})
        test_fams = set(fam_of.reindex(g["material_id"].unique()))
        if fold["design"] not in KNOWN_GROUP_DESIGNS and test_fams & set(fold["train_families"]):
            problems.append({"fold": fold_id, "issue": "new-family fold trains on a test family"})
        if fold["design"] == "year_forward" and \
                max(year_of.reindex(fold["train_envs"]).fillna(10 ** 6)) >= min(year_of.reindex(g["env_id"].unique())):
            problems.append({"fold": fold_id, "issue": "year_forward fold trains on its own or a later season"})
    if set(fam_of.reindex(preds["material_id"].unique())) & sealed_fams:
        problems.append({"fold": "*", "issue": "sealed family predicted"})
    if set(preds["env_id"]) - dev_envs:
        problems.append({"fold": "*", "issue": f"non-development environments {sorted(set(preds['env_id']) - dev_envs)}"})
    record = _base(contract, snapshot, "leakage_check", "leakage_report")
    record["scope"] = {**_common_scope(contract, preds, fam_of, run_dir),
                       "info_until_year": contract.scope["info_cutoff_year"]}
    record["result"] = {"checked_folds": len(folds), "violations": len(problems), "problems": problems[:50]}
    record["inputs"] = {_rel(p, root): file_sha256(p)
                        for p in (pred_path, record_path, split_path, id_mapping_path, env_path)}
    return record


def heldout_env_eval(contract: Contract, snapshot: dict, run_dir: pathlib.Path, access: SealedDataAccess,
                     design: str, model: str, baseline: str, label_inputs: list[pathlib.Path],
                     root: pathlib.Path) -> dict:
    """Per-environment metrics of one model under one design, recomputed from raw predictions."""
    pred_path = run_dir / "predictions.csv"
    preds = pd.read_csv(pred_path, dtype={"material_id": str})
    labels = access.development()
    # Environment-level statistics are computed over the contract's population only.
    fam_all = labels.drop_duplicates("material_id").set_index("material_id")["group"]
    in_population = fam_all.reindex(preds["material_id"]).isin(contract.scope["population"]).to_numpy()
    # Only the contract's target environments are scored: evaluating other seasons would read labels
    # the contract is not entitled to (information cut-off).
    in_target = preds["env_id"].isin(contract.scope["environments"]).to_numpy()
    preds = preds[(preds["design"] == design) & in_population & in_target]
    per_env, _ = evaluator.evaluate(preds[preds["model"].isin([model, baseline])], labels)
    m = per_env[per_env["model"] == model].set_index("env_id")
    b = per_env[per_env["model"] == baseline].set_index("env_id")
    per_environment = {
        env: {"pearson": float(m.loc[env, "pearson"]),
              "within_family_pearson": float(m.loc[env, "within_family_pearson"]),
              "spearman": float(m.loc[env, "spearman"]),
              "top10_overlap": float(m.loc[env, "top10_overlap"]),
              "rmse_centred": float(m.loc[env, "rmse_centred"]),
              "n": int(m.loc[env, "n"]),
              "pearson_minus_family_mean": float(m.loc[env, "pearson"] - b.loc[env, "pearson"])
              if env in b.index else None}
        # predictions of another trait scored against this trait's labels mean nothing
        for env in (m.index if run_trait(run_dir) == contract.scope["trait"] else [])
    }
    fam_of = labels.drop_duplicates("material_id").set_index("material_id")["group"]
    scoped = preds[preds["model"] == model]
    # Latest season whose labels this evidence rests on: scored environments plus the training
    # environments of the folds that produced the scored predictions (not the whole development set).
    record_path = run_dir / "run_record.json"
    folds = {f["fold"]: f for f in json.loads(record_path.read_text(encoding="utf-8"))["folds"]}
    used_envs = set(scoped["env_id"]).union(*(folds[f]["train_envs"] for f in scoped["fold"].unique()))
    year_of = labels.drop_duplicates("env_id").set_index("env_id")["year"]
    record = _base(contract, snapshot, "heldout_env_eval", "environment_evaluation")
    record["scope"] = {**_common_scope(contract, scoped, fam_of, run_dir), "design": design, "model": model,
                       "baseline": baseline,
                       "info_until_year": int(year_of.reindex(sorted(used_envs)).max()) if used_envs else None}
    record["result"] = {"per_environment": per_environment}
    record["inputs"] = {_rel(p, root): file_sha256(p) for p in [pred_path, record_path, *label_inputs]}
    return record


def _expected_selection_mean(obs: np.ndarray, pred: np.ndarray, k: int) -> float:
    """Mean observed value of the k materials with the highest predictions, in expectation over
    random tie-breaking (group-mean predictions tie within a group; breaking ties by identifier
    would bias the comparison)."""
    order = np.argsort(-pred, kind="stable")
    obs, pred = obs[order], pred[order]
    total, taken, i = 0.0, 0, 0
    while taken < k:
        j = i
        while j < len(pred) and pred[j] == pred[i]:
            j += 1
        tied = obs[i:j]
        use = min(k - taken, len(tied))
        total += use * float(tied.mean())
        taken += use
        i = j
    return total / k


def selection_eval(contract: Contract, snapshot: dict, run_dir: pathlib.Path, access: SealedDataAccess,
                   design: str, model: str, baseline: str, label_inputs: list[pathlib.Path],
                   root: pathlib.Path) -> dict:
    """T3: realised standardised selection differential of truncation selection by prediction.

    In every target environment the top SELECTED_FRACTION of the materials tested there (by
    prediction) are selected; the differential is (mean observed of selected - mean observed of
    all) / sd observed. Computed within environments so that the mean over environments is
    exactly re-derivable for an environment subset; it is a statistic over the materials of the
    population, so it never transfers to another population.
    """
    pred_path, record_path = run_dir / "predictions.csv", run_dir / "run_record.json"
    preds = pd.read_csv(pred_path, dtype={"material_id": str})
    labels = access.development()
    fam_all = labels.drop_duplicates("material_id").set_index("material_id")["group"]
    keep = (preds["design"] == design) & preds["env_id"].isin(contract.scope["environments"]) & \
        fam_all.reindex(preds["material_id"]).isin(contract.scope["population"]).to_numpy()
    preds = preds[keep]
    same_trait = run_trait(run_dir) == contract.scope["trait"]
    joined = preds.merge(labels[["env_id", "material_id", "value"]], on=["env_id", "material_id"], how="inner")
    per_environment = {}
    for env, g in joined.groupby("env_id"):
        if not same_trait:
            break
        values = {}
        for m in (model, baseline):
            gm = g[g["model"] == m]
            obs, pred = gm["value"].to_numpy(), gm["prediction"].to_numpy()
            if len(obs) < 10 or obs.std() == 0:
                values[m] = float("nan")
                continue
            k = max(1, int(round(SELECTED_FRACTION * len(obs))))
            values[m] = (_expected_selection_mean(obs, pred, k) - obs.mean()) / obs.std()
        per_environment[env] = {
            "selection_differential": round(values[model], 6),
            "selection_differential_minus_family_mean": round(values[model] - values[baseline], 6),
            "n_tested": int((g["model"] == model).sum()),
            "n_selected": max(1, int(round(SELECTED_FRACTION * int((g["model"] == model).sum())))),
        }
    folds = {f["fold"]: f for f in json.loads(record_path.read_text(encoding="utf-8"))["folds"]}
    scoped = preds[preds["model"] == model]
    used_envs = set(scoped["env_id"]).union(*(folds[f]["train_envs"] for f in scoped["fold"].unique()))
    year_of = labels.drop_duplicates("env_id").set_index("env_id")["year"]
    record = _base(contract, snapshot, "selection_eval", "selection_evaluation")
    record["scope"] = {**_common_scope(contract, scoped, fam_all, run_dir), "design": design, "model": model,
                       "baseline": baseline, "selected_fraction": SELECTED_FRACTION,
                       "info_until_year": int(year_of.reindex(sorted(used_envs)).max()) if used_envs else None}
    record["result"] = {"per_environment": per_environment}
    record["inputs"] = {_rel(p, root): file_sha256(p) for p in [pred_path, record_path, *label_inputs]}
    return record
