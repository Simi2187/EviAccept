"""Crop-agnostic data inventory."""
from __future__ import annotations

import json
import pathlib
from datetime import date

import pandas as pd

from .schema import CropData

# At least three usable real environments are needed for cross-environment work.
MIN_ENVIRONMENTS = 3
# An environment counts as usable for a trait only with enough genotyped, observed materials.
MIN_MATERIALS_PER_ENV = 50


def _id_mapping(data: CropData) -> pd.DataFrame:
    obs = data.phenotypes.dropna(subset=["value"])
    per_material = (
        data.phenotypes.groupby("material_id")
        .agg(group=("group", lambda s: ";".join(sorted(set(s)))),
             n_records=("record_id", "nunique"),
             n_envs=("env_id", "nunique"))
        .reset_index()
    )
    observed = obs.groupby("material_id")["trait"].nunique().rename("n_traits_observed")
    per_material = per_material.merge(observed, on="material_id", how="left").fillna({"n_traits_observed": 0})
    per_material["n_traits_observed"] = per_material["n_traits_observed"].astype(int)
    per_material["in_genotype"] = per_material["material_id"].isin(data.genotype_ids)
    per_material["multiple_groups"] = per_material["group"].str.contains(";")

    def status(row) -> tuple[str, str]:
        # Checked first: materials grown across groups are checks or parents, not group members.
        if row.multiple_groups:
            return "excluded", "identifier appears in more than one group (check or parent); not merged automatically"
        if not row.in_genotype:
            return "excluded", "no genotype record under this identifier"
        if row.n_traits_observed == 0:
            return "excluded", "no observed trait value"
        return "usable", ""

    per_material[["status", "exclusion_reason"]] = per_material.apply(
        lambda r: pd.Series(status(r)), axis=1)
    return per_material.sort_values("material_id").reset_index(drop=True)


def _usable_phenotypes(data: CropData, id_map: pd.DataFrame) -> pd.DataFrame:
    usable = set(id_map.loc[id_map["status"] == "usable", "material_id"])
    return data.phenotypes[data.phenotypes["material_id"].isin(usable)]


def _environment_trait_matrix(pheno: pd.DataFrame) -> pd.DataFrame:
    obs = pheno.dropna(subset=["value"])
    matrix = (obs.groupby(["env_id", "trait"])["material_id"].nunique()
              .unstack("trait", fill_value=0))
    env_info = (pheno.groupby("env_id")
                .agg(location=("location", "first"), year=("year", "first"), season=("season", "first")))
    return env_info.join(matrix).reset_index().sort_values(["year", "env_id"])


def _missingness(data: CropData) -> pd.DataFrame:
    p = data.phenotypes
    report = (p.assign(missing=p["value"].isna())
              .groupby(["env_id", "trait"])
              .agg(records=("record_id", "size"), missing=("missing", "sum")))
    report["missing_rate"] = (report["missing"] / report["records"]).round(4)
    return report.reset_index()


def _trait_dictionary(data: CropData) -> pd.DataFrame:
    return pd.DataFrame([{
        "trait": t.name, "source_column": t.source_column, "unit": t.unit,
        "scale": t.scale, "description": t.description,
        "unit_cross_check": (f"{t.source_column} == {t.check_column} * {t.check_factor}"
                             if t.check_column else ""),
    } for t in data.traits])


def _split_manifest(data: CropData, env_matrix: pd.DataFrame, target_trait: str) -> dict:
    """Feasibility of the split designs. The proposal is a draft: it must be
    confirmed (with a domain expert) and frozen before any model is fitted."""
    if target_trait not in env_matrix.columns:
        return {"target_trait": target_trait, "feasible": False, "reason": "trait not present"}
    usable_envs = env_matrix.loc[env_matrix[target_trait] >= MIN_MATERIALS_PER_ENV]
    envs = usable_envs["env_id"].tolist()
    years = sorted(usable_envs["year"].unique().tolist())
    manifest = {
        "status": "draft_requires_confirmation",
        "target_trait": target_trait,
        "min_materials_per_env": MIN_MATERIALS_PER_ENV,
        "usable_environments": envs,
        "n_usable_environments": len(envs),
        "years": years,
        "feasible": len(envs) >= MIN_ENVIRONMENTS,
        "designs": {
            "new_material_known_env": {"unit": "material grouped by group (family/population)"},
            "unseen_environment": {"unit": "whole environment held out",
                                   "folds": [{"held_out_env": e} for e in envs]},
        },
    }
    if len(years) >= 2:
        last = years[-1]
        manifest["designs"]["year_forward"] = {
            "train_dev_years": years[:-1],
            "final_audit_year": last,
            "final_audit_envs": usable_envs.loc[usable_envs["year"] == last, "env_id"].tolist(),
            "note": "proposed: latest year reserved as frozen final audit; development uses "
                    "leave-environment-out within earlier years only",
        }
    return manifest


def write_inventory(data: CropData, out_dir: pathlib.Path, target_trait: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    id_map = _id_mapping(data)
    usable_pheno = _usable_phenotypes(data, id_map)
    env_matrix = _environment_trait_matrix(usable_pheno)

    id_map.to_csv(out_dir / "id_mapping.csv", index=False)
    env_matrix.to_csv(out_dir / "environment_trait_matrix.csv", index=False)
    _missingness(data).to_csv(out_dir / "missingness_report.csv", index=False)
    _trait_dictionary(data).to_csv(out_dir / "trait_dictionary.csv", index=False)
    split = _split_manifest(data, env_matrix, target_trait)
    (out_dir / "split_manifest.json").write_text(json.dumps(split, indent=2), encoding="utf-8")

    replicated = (usable_pheno.dropna(subset=["value"])
                  .groupby(["env_id", "material_id", "trait"]).size())
    qc = {
        "crop": data.crop,
        "generated": date.today().isoformat(),
        "phenotype_records": int(data.phenotypes["record_id"].nunique()),
        "environments": int(data.phenotypes["env_id"].nunique()),
        "materials_total": int(len(id_map)),
        "materials_usable": int((id_map["status"] == "usable").sum()),
        "materials_excluded_by_reason": id_map.loc[id_map["status"] == "excluded", "exclusion_reason"]
        .value_counts().to_dict(),
        "replicated_env_material_trait": int((replicated > 1).sum()),
        "unit_checks": data.unit_checks,
        "genotype": data.genotype_summary,
        "notes": data.notes,
    }
    (out_dir / "qc_report.json").write_text(json.dumps(qc, indent=2, ensure_ascii=False), encoding="utf-8")
    return qc
