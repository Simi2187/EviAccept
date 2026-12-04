"""IRRI elite-line multi-environment adapter (Nguyen et al. 2023, Rice 16:7)."""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

from .schema import CropData, PHENOTYPE_COLUMNS, TraitSpec

PHENOTYPE_FILE = "12284_2023_623_MOESM4_ESM.csv"
GENOTYPE_FILE = "12284_2023_623_MOESM3_ESM.txt"
HAPMAP_META = 11

TRAITS = [
    TraitSpec("yield", "YLD", "t/ha (BLUP)", "continuous", "Grain yield, per-environment BLUP"),
    TraitSpec("plant_height", "HT", "cm (BLUP)", "continuous", "Plant height, per-environment BLUP"),
    TraitSpec("days_to_flowering", "DTF", "days (BLUP)", "continuous", "Days to flowering, per-environment BLUP"),
]
NOTES = [
    "Values are per-environment BLUPs published by the authors, not plot records; replicate structure is not available.",
    "Environment = location x year x season; the source gives no families, all lines are in one group.",
]


def load_genotype_matrix(raw_dir: pathlib.Path) -> pd.DataFrame:
    h = pd.read_csv(raw_dir / GENOTYPE_FILE, sep="\t", dtype=str)
    alleles = h["alleles"].str.split("/", expand=True)
    calls = h.iloc[:, HAPMAP_META:]
    ref, alt = alleles[0].to_numpy()[:, None], alleles[1].to_numpy()[:, None]
    values = calls.to_numpy()
    coded = np.where(values == ref + ref, 0.0, np.where(values == alt + alt, 2.0, np.nan))
    single = np.vectorize(lambda v: isinstance(v, str) and len(v) == 1)(values)
    coded = np.where(single & (values == ref), 0.0, coded)
    coded = np.where(single & (values == alt), 2.0, coded)
    het = np.vectorize(lambda v: isinstance(v, str) and len(v) == 2 and v[0] != v[1])(values)
    coded = np.where(het, 1.0, coded)
    m = pd.DataFrame(coded.T, index=[c.strip() for c in calls.columns], columns=h["rs#"])
    m.index.name = "material_id"
    return m


def load(raw_dir: pathlib.Path) -> CropData:
    raw = pd.read_csv(raw_dir / PHENOTYPE_FILE)
    raw["record_id"] = "irri_row_" + raw.index.astype(str)
    raw["env_id"] = raw["Country"].str.strip() + "_" + raw["Location"].str.strip().str.replace(" ", "") + "_" + \
        raw["Year"].astype(str) + "_" + raw["Season"].str.strip()
    spec_by_code = {t.source_column: t for t in TRAITS}
    raw = raw[raw["Trait"].isin(spec_by_code)]
    notes = list(NOTES)
    # A GID with two different values in the same environment and trait cannot be one line:
    # its identity is ambiguous, so it is excluded rather than averaged.
    keys = ["GID", "env_id", "Trait"]
    conflict = raw[raw.duplicated(keys, keep=False)].groupby(keys)["BLUPs"].nunique()
    ambiguous = sorted({str(g) for (g, _, _), n in conflict.items() if n > 1})
    if ambiguous:
        notes.append(f"GID(s) {ambiguous} carry conflicting duplicate values in the same environment and trait; "
                     f"excluded as ambiguous identity ({int(raw['GID'].astype(str).isin(ambiguous).sum())} rows)")
        raw = raw[~raw["GID"].astype(str).isin(ambiguous)]
    phenotypes = pd.DataFrame({
        "crop": "rice", "env_id": raw["env_id"], "location": raw["Country"] + "/" + raw["Location"],
        "year": raw["Year"].astype(int), "season": raw["Season"], "material_id": raw["GID"].astype(str),
        "group": "IRRI_elite", "record_id": raw["record_id"],
        "trait": raw["Trait"].map(lambda c: spec_by_code[c].name), "value": pd.to_numeric(raw["BLUPs"], errors="coerce"),
    })[PHENOTYPE_COLUMNS]
    geno = load_genotype_matrix(raw_dir)
    summary = {"file": GENOTYPE_FILE, "markers": int(geno.shape[1]), "samples": int(geno.shape[0]),
               "missing_rate_overall": float(geno.isna().to_numpy().mean())}
    return CropData(crop="rice", phenotypes=phenotypes, genotype_ids=set(geno.index), genotype_summary=summary,
                    traits=TRAITS, unit_checks=[], notes=notes)
