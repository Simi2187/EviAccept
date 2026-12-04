"""Run the data inventory for one crop."""
import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from breeding_cc.data_manifests import inventory, maize, rice, soybean  # noqa: E402

ADAPTERS = {
    "soybean": (soybean.load, "soybean_soynam", "yield"),
    "maize": (maize.load, "maize_g2f", "yield"),
    "rice": (rice.load, "rice_irri", "yield"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("crop", choices=sorted(ADAPTERS))
    args = parser.parse_args()

    load, raw_folder, target_trait = ADAPTERS[args.crop]
    data = load(ROOT / "data" / "raw" / raw_folder)
    qc = inventory.write_inventory(data, ROOT / "data" / "manifests" / args.crop, target_trait)
    print(json.dumps({k: qc[k] for k in ("phenotype_records", "environments", "materials_total",
                                         "materials_usable", "materials_excluded_by_reason",
                                         "replicated_env_material_trait", "unit_checks")},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
