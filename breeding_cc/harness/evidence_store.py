"""Content-addressed, append-only evidence records."""
from __future__ import annotations

import json
import pathlib
from datetime import datetime, timezone

from ..contracts.model import canonical_sha256

REQUIRED_FIELDS = ["evidence_type", "producer", "bound_to", "scope", "result", "inputs"]


def seal_record(record: dict) -> dict:
    body = {k: v for k, v in record.items() if k != "evidence_id"}
    body.setdefault("created", datetime.now(timezone.utc).isoformat())
    return {**body, "evidence_id": canonical_sha256(body)}


def integrity_ok(record: dict) -> bool:
    body = {k: v for k, v in record.items() if k != "evidence_id"}
    return record.get("evidence_id") == canonical_sha256(body)


class EvidenceStore:
    def __init__(self, directory: pathlib.Path):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)

    def add(self, record: dict) -> dict:
        missing = [f for f in REQUIRED_FIELDS if f not in record]
        if missing:
            raise ValueError(f"evidence record lacks {missing}")
        sealed = seal_record(record)
        path = self.directory / f"{sealed['evidence_id']}.json"
        if not path.exists():
            path.write_text(json.dumps(sealed, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        return sealed

    def all(self) -> list[dict]:
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(self.directory.glob("*.json"))]
