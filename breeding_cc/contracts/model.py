"""Load, structurally validate and fingerprint contracts."""
from __future__ import annotations

import hashlib
import json
import pathlib
from dataclasses import dataclass

import jsonschema
import yaml

SCHEMA = json.loads((pathlib.Path(__file__).parent / "cc_schema.json").read_text(encoding="utf-8"))


class ContractError(ValueError):
    pass


@dataclass(frozen=True)
class Obligation:
    id: str
    claim_type: str
    claim_over: str
    validator: str
    evidence_type: str
    mandatory: bool
    accepted_validator_versions: tuple[str, ...] = ()
    required_design: str | None = None
    model: str | None = None
    metric: str | None = None
    threshold: float | None = None
    # How an aggregate is formed; only a mean over stored per-element values can be re-derived
    # for a different element set. Conservative default: pooled.
    aggregation: str = "pooled"
    description: str = ""


@dataclass(frozen=True)
class Contract:
    raw: dict
    sha256: str

    @property
    def contract_id(self) -> str:
        return self.raw["contract_id"]

    @property
    def version(self) -> int:
        return self.raw["version"]

    @property
    def scope(self) -> dict:
        return self.raw["scope"]

    @property
    def obligations(self) -> list[Obligation]:
        return [Obligation(**{**o, "accepted_validator_versions": tuple(o.get("accepted_validator_versions", ()))})
                for o in self.raw["obligations"]]

    @property
    def failure(self) -> dict:
        return self.raw["failure"]


def canonical_sha256(obj: dict) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def load_contract(path: pathlib.Path) -> Contract:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return validate_contract(raw)


def validate_contract(raw: dict) -> Contract:
    """Structural check plus internal consistency of obligations."""
    try:
        jsonschema.validate(raw, SCHEMA)
    except jsonschema.ValidationError as exc:
        raise ContractError(f"schema: {exc.message} at {list(exc.absolute_path)}") from exc
    ids = [o["id"] for o in raw["obligations"]]
    if len(ids) != len(set(ids)):
        raise ContractError("duplicate obligation ids")
    for o in raw["obligations"]:
        if o["claim_type"] in ("aggregate", "elementwise") and o.get("threshold") is None:
            raise ContractError(f"{o['id']}: quantitative claim needs a threshold")
        if o["evidence_type"] in ("environment_evaluation", "selection_evaluation") and not o.get("required_design"):
            raise ContractError(f"{o['id']}: evaluation obligation must state its required design")
    return Contract(raw=raw, sha256=canonical_sha256(raw))
