"""Write data/raw/source_manifest.json: provenance, sha256 and size for every raw file."""
import hashlib
import json
import pathlib
from datetime import date

RAW = pathlib.Path(__file__).parent / "raw"

SOURCES = {
    "soybean_soynam": {
        "dataset": "SoyNAM (Soybean Nested Association Mapping)",
        "origin": "https://data.soybase.org/annex/Glycine/max/projects/SoyNAM/",
        "citation": "Diers et al. 2018, G3; SoyBase SoyNAM project",
        "role": "main experiments (all RQs)",
    },
    "rice_irri": {
        "dataset": "IRRI elite breeding lines, multi-environment trials 2018-2020",
        "origin": "Europe PMC supplementary files of PMC9908796",
        "citation": "Nguyen et al. 2023, Rice 16:7, doi:10.1186/s12284-023-00623-6",
        "role": "RQ5 cross-crop reuse check",
    },
    "maize_g2f": {
        "dataset": "Genomes to Fields 2024 Maize GxE Prediction Competition",
        "origin": "https://doi.org/10.25739/78mn-4394 (CyVerse Data Commons, manual download)",
        "citation": "Genomes to Fields 2025, CyVerse Data Commons; license PDDL",
        "role": "extension experiments",
    },
}


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    manifest = {"generated": date.today().isoformat(), "sources": {}}
    for folder, meta in SOURCES.items():
        files = sorted(
            p for p in (RAW / folder).rglob("*") if p.is_file() and "_excluded" not in p.parts
        )
        manifest["sources"][folder] = {
            **meta,
            "files": [
                {"path": p.relative_to(RAW).as_posix(), "bytes": p.stat().st_size, "sha256": sha256(p)}
                for p in files
            ],
        }
    out = RAW / "source_manifest.json"
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    for folder, entry in manifest["sources"].items():
        print(f"{folder}: {len(entry['files'])} files")


if __name__ == "__main__":
    main()
