"""Restricted patch language for contract candidates."""
from __future__ import annotations

import copy
import re

SCOPE_FIELDS = {"crop", "trait", "trait_unit", "population", "environments", "intended_use", "info_cutoff_year"}
INPUT_FIELDS = {"source_manifest", "split_manifest"}
OBLIGATION_FIELDS = {"threshold", "model", "required_design", "metric", "mandatory", "aggregation",
                     "accepted_validator_versions"}
_OB_PATH = re.compile(r"^obligations\[([a-z0-9_]+)\](?:\.([a-z_]+))?$")


class PatchError(ValueError):
    pass


def normalize_path(path: str, obligation_ids: list[str]) -> str:
    """Accept RFC 6902 JSON-Pointer paths ("/obligations/o_transfer/threshold") as well as the
    dotted form; positional indices are refused because their base (0 or 1) is ambiguous."""
    if not path.startswith("/"):
        return path
    parts = [p for p in path.split("/") if p != ""]
    if not parts:
        return path
    if parts[0] == "obligations":
        if len(parts) >= 2 and parts[1].isdigit():
            raise PatchError(f"path {path!r} uses a position; refer to obligations by id, one of {obligation_ids}")
        if len(parts) == 2:
            return f"obligations[{parts[1]}]"
        if len(parts) == 3:
            return f"obligations[{parts[1]}].{parts[2]}"
        return path
    return ".".join(parts)


def apply_patch(contract_raw: dict, edits: list) -> dict:
    if not isinstance(edits, list) or not edits:
        raise PatchError("patch must be a non-empty list of edits")
    raw = copy.deepcopy(contract_raw)
    ids = [o["id"] for o in contract_raw["obligations"]]
    for i, e in enumerate(edits):
        if not isinstance(e, dict):
            raise PatchError(f"edit {i} is not an object")
        op, path = e.get("op"), e.get("path")
        if op not in ("replace", "add", "remove"):
            raise PatchError(f"edit {i}: op must be replace, add or remove")
        if not isinstance(path, str):
            raise PatchError(f"edit {i}: path must be a string")
        path = normalize_path(path, ids)
        if re.match(r"^obligations\[\d+\]", path):
            raise PatchError(f"edit {i}: path {path!r} uses a position; refer to obligations by id, "
                             f"one of {ids}, e.g. obligations[o_transfer].threshold")
        if op != "remove" and "value" not in e:
            raise PatchError(f"edit {i}: {op} needs a value")
        value = e.get("value")
        if path == "description":
            if op != "replace":
                raise PatchError(f"edit {i}: description can only be replaced")
            raw["description"] = value
        elif path.startswith("scope."):
            field = path.split(".", 1)[1]
            if field not in SCOPE_FIELDS or op != "replace":
                raise PatchError(f"edit {i}: only replace of scope.{sorted(SCOPE_FIELDS)} is allowed")
            raw["scope"][field] = value
        elif path.startswith("inputs."):
            field = path.split(".", 1)[1]
            if field not in INPUT_FIELDS or op != "replace":
                raise PatchError(f"edit {i}: only replace of inputs.{sorted(INPUT_FIELDS)} is allowed")
            raw["inputs"][field] = value
        else:
            m = _OB_PATH.match(path)
            if not m:
                raise PatchError(f"edit {i}: path {path!r} is not allowed; allowed forms are description, "
                                 f"scope.<field>, inputs.<field>, obligations[<id>].<field>, obligations[<id>]")
            oid, field = m.group(1), m.group(2)
            obs = raw["obligations"]
            idx = next((k for k, o in enumerate(obs) if o["id"] == oid), None)
            if field is None:
                if op == "remove":
                    if idx is None:
                        raise PatchError(f"edit {i}: no obligation {oid} to remove")
                    obs.pop(idx)
                elif op == "add":
                    if idx is not None:
                        raise PatchError(f"edit {i}: obligation {oid} already exists")
                    if not isinstance(value, dict) or value.get("id") != oid:
                        raise PatchError(f"edit {i}: added obligation must be an object with id {oid}")
                    obs.append(value)
                else:
                    raise PatchError(f"edit {i}: replace a field of obligations[{oid}], not the whole obligation")
            else:
                if idx is None:
                    raise PatchError(f"edit {i}: no obligation {oid}; valid ids are {ids}")
                if field not in OBLIGATION_FIELDS or op != "replace":
                    raise PatchError(f"edit {i}: only replace of obligations[id].{sorted(OBLIGATION_FIELDS)}")
                obs[idx][field] = value
    raw["version"] = contract_raw["version"] + 1
    return raw
