"""Common data model shared by all crop adapters."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

PHENOTYPE_COLUMNS = [
    "crop",
    "env_id",      # one real location-year(-season) combination
    "location",
    "year",
    "season",      # empty when the source has a single season per year
    "material_id",  # identifier used to join with genotypes
    "group",       # family / population / panel the material belongs to
    "record_id",   # plot or source row identifier, for traceability
    "trait",       # canonical trait name from the adapter's TraitSpec
    "value",
]


@dataclass(frozen=True)
class TraitSpec:
    """One trait as exposed to the rest of the system."""

    name: str
    source_column: str
    unit: str
    scale: str  # "continuous" or "ordinal"
    description: str
    # Optional cross-check against a second source column in another unit:
    # value == check_column * check_factor (within check_tolerance, relative).
    check_column: str | None = None
    check_factor: float | None = None
    check_tolerance: float = 0.01


@dataclass
class CropData:
    """What an adapter hands to the inventory core."""

    crop: str
    phenotypes: pd.DataFrame          # PHENOTYPE_COLUMNS
    genotype_ids: set[str]            # material ids present in the genotype file
    genotype_summary: dict            # marker / sample counts and coding, adapter-defined
    traits: list[TraitSpec]
    unit_checks: list[dict] = field(default_factory=list)  # results of TraitSpec cross-checks
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        missing = set(PHENOTYPE_COLUMNS) - set(self.phenotypes.columns)
        if missing:
            raise ValueError(f"{self.crop}: phenotype table lacks columns {sorted(missing)}")
