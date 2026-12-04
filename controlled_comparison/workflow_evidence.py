"""Serialize the actual warm evidence used by the Iowa episode."""
import hashlib
from pathlib import Path

from read_evidence import audit, digest


def environment_keys(rows):
    by_env = {}
    for row in rows:
        by_env.setdefault(row[0], []).append(row)
    return {env: digest(records) for env, records in by_env.items()}


def validator_source():
    return hashlib.sha256(Path(__file__).with_name("run.py").read_bytes()).hexdigest()


def source_files():
    root = Path(__file__).resolve().parents[1]
    raw = root / "data/raw/soybean_soynam"
    files = [root / "data/manifests/soybean/split_frozen.json",
             root / "data/manifests/soybean/id_mapping.csv",
             next(raw.glob("*progeny*.tsv.gz")), next(raw.glob("*phenotype*.tsv.gz"))]
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def scope_fields(scope):
    return {"environments": list(scope.envs), "families": list(scope.families)}


def iowa_checkpoint(base, target, out, env_keys):
    source_scope = scope_fields(base.scope)
    target_scope = scope_fields(target)
    inputs = {"model_key": list(base.model_key), "whole_rows": base.evidence_key[1],
              "environment_rows": env_keys, "validators": base.evidence_key[2],
              "qc_key": base.evidence_key[3], "validation_source_sha256": validator_source(),
              "source_scope": source_scope, "files_sha256": source_files()}
    prediction_id = base.evidence_key[0]
    bindings = {"inputs_id": digest(inputs), "prediction_id": prediction_id}
    records = {}
    def store(fields):
        record = {**bindings, **fields}
        key = digest(record)
        records[key] = record
        return key
    parents = [store({"operation": "within_environment_pearson", "environment": env,
                      "families_id": digest(target_scope["families"]),
                      "observations_id": env_keys[env], "value": base.records["mean_r"].pieces[env]})
               for env in target.envs]
    mean = store({"operation": "arithmetic_mean", "scope": target_scope,
                  "parents": parents, "value": out["values"]["mean_r"]})
    old_qc = store({"operation": "fresh_qc", "scope": source_scope,
                    "validator_key": base.records["universal"].validator_key,
                    "value": base.records["universal"].value})
    qc = store({"operation": "restrict_passing_qc", "scope": target_scope, "parent": old_qc,
                "validator_key": out["restriction_basis"], "value": out["values"]["universal"]})
    pooled = store({"operation": "fresh_pooled", "scope": target_scope, "value": out["values"]["pooled_r"]})
    manifest = {**bindings, "target": target_scope, "threshold": 0.0,
                "roots": {"universal": qc, "mean_r": mean, "pooled_r": pooled}}
    checkpoint = {"schema": "evi-handoff-1", "manifest_id": digest(manifest), "manifest": manifest,
                  "input_state": inputs, "predictions": base.predictions, "records": records}
    audit(checkpoint)
    return checkpoint
