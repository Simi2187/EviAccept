"""Snapshots bind a contract version to the exact data and split it is evaluated against."""
from __future__ import annotations

import hashlib
import pathlib

from ..contracts.model import Contract, canonical_sha256


def file_sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_snapshot(contract: Contract, root: pathlib.Path) -> dict:
    """Fingerprint of everything a completion decision depends on, apart from evidence itself."""
    inputs = {name: file_sha256(root / rel) for name, rel in sorted(contract.raw["inputs"].items())}
    body = {
        "contract_id": contract.contract_id,
        "contract_version": contract.version,
        "contract_sha256": contract.sha256,
        "inputs": inputs,
    }
    return {**body, "snapshot_id": canonical_sha256(body)}
