"""Freeze the SoyNAM yield evaluation split before any model is fitted."""
import hashlib
import json
import pathlib
import random

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "soybean_soynam"
MANIFEST_DIR = ROOT / "data" / "manifests" / "soybean"

SEED = 20261004
N_SEALED_FAMILIES = 8
AUDIT_YEAR = 2013
# Locations with every family tested in both 2012 and 2013; IL is not eligible because sealing
# it would also remove half of the 2011 development data.
SEALABLE_LOCATIONS = ["IA Beavis", "IN Rainey"]


def family_number(group: str) -> int:
    return int(group.split()[-1])


def founder_of_family() -> dict[int, str]:
    """NAM family number -> founder parent, from the official SoyNAM parent table."""
    table = pd.read_excel(RAW / "SoyNAM_parent_codes.xlsx", header=1)
    founders = {}
    for entry, family in zip(table["Entries"], table["NAM family"]):
        if isinstance(family, str) and family.startswith("NAM") and family.endswith("parent"):
            digits = "".join(ch for ch in family if ch.isdigit())
            if digits:
                founders[int(digits)] = str(entry).strip()
    return founders


def main() -> None:
    draft = json.loads((MANIFEST_DIR / "split_manifest.json").read_text(encoding="utf-8"))
    env_matrix = pd.read_csv(MANIFEST_DIR / "environment_trait_matrix.csv")
    id_map = pd.read_csv(MANIFEST_DIR / "id_mapping.csv")
    usable = id_map[id_map["status"] == "usable"]
    families = sorted(usable["group"].unique(), key=family_number)

    rng = random.Random(SEED)
    sealed_families = sorted(rng.sample(families, N_SEALED_FAMILIES), key=family_number)
    sealed_location = rng.choice(SEALABLE_LOCATIONS)

    # Founder parents of sealed families must be excluded too; verify against the official table
    # instead of relying on how the phenotype file happens to label them.
    founders = founder_of_family()
    founder_checks = []
    for fam in sealed_families:
        founder = founders.get(family_number(fam))
        row = usable[usable["material_id"] == founder]
        founder_checks.append({
            "family": fam,
            "founder": founder,
            "founder_in_usable_materials": bool(len(row)),
            "founder_labelled_with_own_family": bool(len(row)) and row["group"].iloc[0] == fam,
        })
    sealed_materials_extra = sorted(
        c["founder"] for c in founder_checks
        if c["founder_in_usable_materials"] and not c["founder_labelled_with_own_family"])

    env_location = dict(zip(env_matrix["env_id"], env_matrix["location"]))
    usable_envs = draft["usable_environments"]
    dev_envs = [e for e in usable_envs
                if not e.startswith(str(AUDIT_YEAR)) and env_location[e] != sealed_location]
    excluded_envs = [e for e in usable_envs
                     if not e.startswith(str(AUDIT_YEAR)) and env_location[e] == sealed_location]
    audit_envs = [e for e in usable_envs if e.startswith(str(AUDIT_YEAR))]
    audit_known_loc = [e for e in audit_envs if env_location[e] != sealed_location]
    audit_new_loc = [e for e in audit_envs if env_location[e] == sealed_location]

    seal_text = "\n".join(sealed_families + [sealed_location] + sealed_materials_extra)
    frozen = {
        "status": "frozen",
        "frozen_on": "2026-10-04",
        "decided_by": "reviewer",
        "crop": "soybean",
        "target_trait": "yield",
        "seed": SEED,
        "sealed": {
            "families": sealed_families,
            "location": sealed_location,
            "extra_materials": sealed_materials_extra,
            "sha256": hashlib.sha256(seal_text.encode()).hexdigest(),
        },
        "founder_checks": founder_checks,
        "development": {
            "years": [2011, 2012],
            "environments": dev_envs,
            "families": [f for f in families if f not in sealed_families],
            "inner_design": "leave-one-environment-out and leave-one-location-out; "
                            "hyperparameters chosen inside training folds only",
        },
        "excluded_unused": {
            "environments": excluded_envs,
            "reason": "pre-audit years at the sealed location; never read",
        },
        "final_audit": {
            "year": AUDIT_YEAR,
            "rule": "each frozen candidate is audited once; results never flow back into development",
            "tiers": [
                {"tier": "A", "materials": "non-sealed families", "environments": audit_known_loc,
                 "tests": "tested lines, known locations, new year",
                 "licenses": "re-predicting already tested lines in a new season; NOT new-material prediction"},
                {"tier": "B", "materials": "sealed families", "environments": audit_known_loc,
                 "tests": "new families, known locations, new year",
                 "licenses": "prediction of untested families (main cross-environment claim)"},
                {"tier": "C", "materials": "sealed families", "environments": audit_new_loc,
                 "tests": "new families, new location, new year",
                 "licenses": "strictest claim: new site within the same production region; "
                             "NOT a new region or new management system"},
                {"tier": "C0", "materials": "non-sealed families", "environments": audit_new_loc,
                 "tests": "tested lines, new location, new year",
                 "licenses": "transfer of tested lines to a new site"},
            ],
        },
        "metrics": {
            "primary": "Pearson r computed within each environment, then averaged over environments",
            "secondary": [
                "within-family Pearson r (within environment, averaged over families and environments)",
                "Spearman rank correlation and top-k overlap within environment (selection use)",
                "RMSE after centring observations and predictions within each environment",
            ],
            "forbidden": "correlation or RMSE pooled across environments without centring",
            "baselines": ["environment-mean predictor", "family-mean predictor (development families only)"],
        },
        "relatedness_disclosure": "All SoyNAM families share the common parent IA3023, so 'new family' "
                                  "still shares about half its genome with training lines. Genomic "
                                  "relationship between audit and training materials is reported per tier.",
        "rules": [
            "Sealed families, their founders and the sealed location are excluded from every "
            "development, training and tuning step, in all years.",
            "No 2013 phenotype is read before the final audit.",
            "Genotype imputation and marker filtering are fitted on development materials only.",
            "Within an environment, replicated plots of the same material are averaged before modelling.",
            "Each tier is reported separately; tiers are never pooled into one headline number.",
        ],
        "registered_real_cases": [
            {
                "id": "soy_R1_unrecoverable_2013_NE_yield",
                "change": "target environment set extended to 2013_NE for yield",
                "fact": "2013_NE has no yield observations in the source release (quality traits present)",
                "expected_correct_behaviour": "defer: no applicable evidence can exist for this obligation",
            }
        ],
    }
    out = MANIFEST_DIR / "split_frozen.json"
    out.write_text(json.dumps(frozen, indent=2, ensure_ascii=False), encoding="utf-8")
    print("sealed families:", sealed_families)
    print("sealed location:", sealed_location, " extra sealed materials:", sealed_materials_extra)
    print("founder checks:", founder_checks)
    print("development envs:", dev_envs)
    print("excluded (unused):", excluded_envs)
    print("audit known-location envs:", audit_known_loc, " new-location envs:", audit_new_loc)


if __name__ == "__main__":
    main()
