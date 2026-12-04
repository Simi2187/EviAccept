"""SoyNAM adapter: raw SoyBase files -> common long phenotype table (schema.PHENOTYPE_COLUMNS)."""
from __future__ import annotations

import pathlib

import pandas as pd

from .schema import CropData, PHENOTYPE_COLUMNS, TraitSpec

PHENOTYPE_FILE = "SoyNAM_all_familes_phenotype_data.tsv.gz"
GENOTYPE_FILE = "SoyNAM_parents_and_progeny_4312_SNP_genotypes_Wm82.a2.tsv.gz"
GENOTYPE_META_COLUMNS = 4  # dbSNP_ID, deprecated id, chromosome, position

# Source missing codes: '.' for not measured, '#VALUE!' is a spreadsheet error left in the release.
MISSING_CODES = [".", "#VALUE!"]

# bu/a -> kg/ha for soybean (60 lb bushel): 67.25. in -> cm: 2.54.
TRAITS = [
    TraitSpec("yield", "Yld (kg/ha)", "kg/ha", "continuous", "Grain yield",
              check_column="Yld (bu/a)", check_factor=67.25),
    TraitSpec("plant_height", "Ht (cm)", "cm", "continuous", "Plant height at maturity",
              check_column="Ht (in)", check_factor=2.54),
    TraitSpec("days_to_maturity", "Days to Mat", "days", "continuous", "Days from planting to maturity"),
    TraitSpec("lodging", "Lod", "score 1-5", "ordinal", "Lodging score"),
    TraitSpec("protein", "Protein", "%", "continuous", "Seed protein content"),
    TraitSpec("oil", "Oil", "%", "continuous", "Seed oil content"),
    TraitSpec("fiber", "Fiber", "%", "continuous", "Seed fiber content"),
    TraitSpec("seed_weight", "100 sdwt (g)", "g per 100 seeds", "continuous", "Hundred-seed weight"),
]

# Not exposed: 'Mat' and 'R1' are month-day date codes (e.g. 924 = 24 Sep), superseded by
# 'Days to Mat'; 'Moisture' is a harvest condition, not a breeding target.
NOTES = [
    "Mat and R1 are month-day date codes; Days to Mat is used instead.",
    "Moisture is a harvest condition and is not exposed as a trait.",
    "Genotype codes: A and B are homozygous for the common-parent (IA3023) or founder allele, "
    "H heterozygous, '-' missing.",
]


GENOTYPE_ENCODING = {"A": 0.0, "H": 1.0, "B": 2.0}  # '-' -> NaN


def load_genotype_matrix(raw_dir: pathlib.Path) -> pd.DataFrame:
    """Materials x markers, coded 0/1/2 by the B-allele count; missing calls are NaN."""
    geno = pd.read_csv(raw_dir / GENOTYPE_FILE, sep="\t", dtype=str)
    calls = geno.iloc[:, GENOTYPE_META_COLUMNS:]
    coded = calls.apply(lambda col: col.map(GENOTYPE_ENCODING)).astype(float)
    coded.index = geno["dbSNP_ID"]
    matrix = coded.T
    matrix.index = matrix.index.str.strip()
    matrix.index.name = "material_id"
    return matrix


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.replace(MISSING_CODES, None), errors="coerce")


def _unit_checks(raw: pd.DataFrame) -> list[dict]:
    results = []
    for spec in TRAITS:
        if spec.check_column is None:
            continue
        primary, other = _numeric(raw[spec.source_column]), _numeric(raw[spec.check_column])
        both = primary.notna() & other.notna()
        expected = other[both] * spec.check_factor
        rel_err = (primary[both] - expected).abs() / expected.abs()
        results.append({
            "trait": spec.name,
            "rule": f"{spec.source_column} == {spec.check_column} * {spec.check_factor}",
            "pairs": int(both.sum()),
            "violations": int((rel_err > spec.check_tolerance).sum()),
            "max_relative_error": float(rel_err.max()) if both.any() else None,
            "one_side_missing": int((primary.notna() ^ other.notna()).sum()),
        })
    return results


def load(raw_dir: pathlib.Path) -> CropData:
    raw = pd.read_csv(raw_dir / PHENOTYPE_FILE, sep="\t", dtype=str, low_memory=False)
    raw = raw.loc[:, ~raw.columns.str.startswith("Unnamed")]
    raw["record_id"] = "soynam_row_" + raw.index.astype(str)

    no_env = raw["Env"].isna() | raw["Year"].isna() | raw["Loc"].isna()
    notes = list(NOTES)
    if no_env.any():
        notes.append(f"{int(no_env.sum())} source row(s) without Env/Year/Loc excluded: "
                     f"{raw.loc[no_env, 'record_id'].tolist()}")
    raw = raw.loc[~no_env]

    base = pd.DataFrame({
        "crop": "soybean",
        "env_id": raw["Env"].str.strip(),
        "location": raw["Loc"].str.strip(),
        "year": raw["Year"].astype(float).astype(int),
        "season": "",
        "material_id": raw["Corrected Strain"].str.strip(),
        "group": raw["Family"].str.strip(),
        "record_id": raw["record_id"],
    })
    parts = []
    for spec in TRAITS:
        part = base.copy()
        part["trait"] = spec.name
        part["value"] = _numeric(raw[spec.source_column]).to_numpy()
        parts.append(part)
    phenotypes = pd.concat(parts, ignore_index=True)[PHENOTYPE_COLUMNS]

    geno = pd.read_csv(raw_dir / GENOTYPE_FILE, sep="\t", dtype=str)
    geno_header = geno.columns
    calls = pd.Series(geno.iloc[:, GENOTYPE_META_COLUMNS:].to_numpy().ravel())
    counts = calls.value_counts().to_dict()
    sample_missing = (geno.iloc[:, GENOTYPE_META_COLUMNS:] == "-").mean()
    marker_missing = (geno.iloc[:, GENOTYPE_META_COLUMNS:] == "-").mean(axis=1)
    genotype_summary = {
        "file": GENOTYPE_FILE,
        "markers": int(len(geno)),
        "samples": int(len(geno_header) - GENOTYPE_META_COLUMNS),
        "call_counts": {k: int(v) for k, v in counts.items()},
        "missing_rate_overall": float(counts.get("-", 0) / len(calls)),
        "samples_missing_rate_gt_0.5": int((sample_missing > 0.5).sum()),
        "markers_missing_rate_gt_0.5": int((marker_missing > 0.5).sum()),
    }

    return CropData(
        crop="soybean",
        phenotypes=phenotypes,
        genotype_ids={c.strip() for c in geno_header[GENOTYPE_META_COLUMNS:]},
        genotype_summary=genotype_summary,
        traits=TRAITS,
        unit_checks=_unit_checks(raw),
        notes=notes,
    )
