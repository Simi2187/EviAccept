"""G2F 2024 competition release adapter: raw files -> common long phenotype table."""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

from .schema import CropData, PHENOTYPE_COLUMNS, TraitSpec

TRAIT_FILE = "Training_data/1_Training_Trait_Data_2014_2023.csv"
GENOTYPE_FILE = "Training_data/5_Genotype_Data_All_2014_2025_Hybrids.vcf"
GT_CODE = {"0/0": 0.0, "0/1": 1.0, "1/0": 1.0, "1/1": 2.0, "0|0": 0.0, "0|1": 1.0, "1|0": 1.0, "1|1": 2.0}

TRAITS = [
    TraitSpec("yield", "Yield_Mg_ha", "Mg/ha", "continuous", "Grain yield adjusted to standard moisture"),
    TraitSpec("plant_height", "Plant_Height_cm", "cm", "continuous", "Plant height"),
    TraitSpec("ear_height", "Ear_Height_cm", "cm", "continuous", "Ear height"),
    TraitSpec("days_to_pollen", "Pollen_DAP_days", "days", "continuous", "Days after planting to pollen shed"),
    TraitSpec("days_to_silk", "Silk_DAP_days", "days", "continuous", "Days after planting to silking"),
    TraitSpec("grain_moisture", "Grain_Moisture", "%", "continuous", "Grain moisture at harvest"),
]
NOTES = [
    "Group is the tester parent (Hybrid_Parent2); hybrids sharing a tester are evaluated as one group.",
    "Genotypes read from the VCF; GT 0/0, 0/1 (or 1/0), 1/1 coded 0, 1, 2; ./. missing.",
    "The numerical genotype text file of the release could not be downloaded; it carries the same data.",
]


def _vcf(raw_dir: pathlib.Path) -> tuple[list[str], list[str], np.ndarray]:
    samples, markers, rows = [], [], []
    with (raw_dir / GENOTYPE_FILE).open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                samples = [s.strip() for s in line.rstrip("\n").split("\t")[9:]]
                continue
            parts = line.rstrip("\n").split("\t")
            markers.append(parts[2] if parts[2] != "." else f"{parts[0]}_{parts[1]}")
            rows.append([GT_CODE.get(x.split(":")[0], np.nan) for x in parts[9:]])
    return samples, markers, np.array(rows, dtype=float)


def load_genotype_matrix(raw_dir: pathlib.Path) -> pd.DataFrame:
    samples, markers, calls = _vcf(raw_dir)
    m = pd.DataFrame(calls.T, index=samples, columns=markers)
    m.index.name = "material_id"
    return m


def load(raw_dir: pathlib.Path) -> CropData:
    raw = pd.read_csv(raw_dir / TRAIT_FILE, low_memory=False)
    raw["record_id"] = "g2f_row_" + raw.index.astype(str)
    notes = list(NOTES)
    no_key = raw["Env"].isna() | raw["Hybrid"].isna()
    if no_key.any():
        notes.append(f"{int(no_key.sum())} rows without Env or Hybrid excluded")
    raw = raw.loc[~no_key]
    base = pd.DataFrame({
        "crop": "maize", "env_id": raw["Env"].str.strip(), "location": raw["Field_Location"].str.strip(),
        "year": raw["Year"].astype(int), "season": "", "material_id": raw["Hybrid"].str.strip(),
        "group": raw["Hybrid_Parent2"].fillna("unknown").str.strip(), "record_id": raw["record_id"],
    })
    parts = []
    for spec in TRAITS:
        part = base.copy()
        part["trait"] = spec.name
        part["value"] = pd.to_numeric(raw[spec.source_column], errors="coerce").to_numpy()
        parts.append(part)
    phenotypes = pd.concat(parts, ignore_index=True)[PHENOTYPE_COLUMNS]

    samples, markers, calls = _vcf(raw_dir)
    missing = np.isnan(calls)
    summary = {"file": GENOTYPE_FILE, "markers": len(markers), "samples": len(samples),
               "missing_rate_overall": float(missing.mean()),
               "samples_missing_rate_gt_0.5": int((missing.mean(axis=0) > 0.5).sum()),
               "markers_missing_rate_gt_0.5": int((missing.mean(axis=1) > 0.5).sum())}
    return CropData(crop="maize", phenotypes=phenotypes, genotype_ids=set(samples), genotype_summary=summary,
                    traits=TRAITS, unit_checks=[], notes=notes)
