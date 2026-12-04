"""Inspect exported evidence using only this file, Python's standard library and the JSON artifact."""
import argparse
import hashlib
import json
from pathlib import Path
from fractions import Fraction


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(checkpoint):
    require(checkpoint["schema"] == "evi-handoff-1", "Unknown checkpoint schema")
    records = checkpoint["records"]
    for key, record in records.items():
        require(digest(record) == key, "Evidence identifier mismatch")
    manifest = checkpoint["manifest"]
    require(digest(manifest) == checkpoint["manifest_id"], "Manifest identifier mismatch")
    require(digest(checkpoint["predictions"]) == manifest["prediction_id"], "Prediction artifact mismatch")
    require(digest(checkpoint["input_state"]) == manifest["inputs_id"], "Source inputs mismatch")
    roots = manifest["roots"]
    source = checkpoint["input_state"]
    mean = records[roots["mean_r"]]
    require(mean["operation"] == "arithmetic_mean", "Unsupported aggregate")
    scope = manifest["target"]
    require(mean["scope"] == scope, "Aggregate scope mismatch")
    retained = scope["environments"]
    require(len(retained) > 0 and len(set(retained)) == len(retained), "Invalid target environments")
    require(len(mean["parents"]) == len(retained), "Missing or extra mean inputs")
    family_id = digest(scope["families"])
    pieces = {}
    require(set(source["source_scope"]["families"]) == set(scope["families"]), "Population changed in derivation")
    for parent_id in mean["parents"]:
        parent = records[parent_id]
        env = parent["environment"]
        require(env not in pieces, "Duplicate environment")
        require(parent["operation"] == "within_environment_pearson", "Wrong component statistic")
        require(parent["families_id"] == family_id, "Component population mismatch")
        require(parent["inputs_id"] == manifest["inputs_id"], "Component source mismatch")
        require(parent["observations_id"] == source["environment_rows"][env], "Observation binding mismatch")
        require(parent["prediction_id"] == manifest["prediction_id"], "Component prediction mismatch")
        pieces[env] = parent["value"]
    require(set(pieces) == set(retained), "Component scope mismatch")
    values = [pieces[e] for e in retained]
    expected = None if None in values else float(sum(map(Fraction.from_float, values)) / len(values))
    require(mean["value"] == expected, "Derived mean mismatch")
    qc, pooled = records[roots["universal"]], records[roots["pooled_r"]]
    require(qc["scope"] == pooled["scope"] == scope, "Checkpoint scope mismatch")
    require(qc["operation"] == "restrict_passing_qc" and pooled["operation"] == "fresh_pooled",
            "Unexpected checkpoint outputs")
    require(qc["value"] == 1 and qc["validator_key"] == source["qc_key"], "QC binding mismatch")
    prior = records[qc["parent"]]
    require(prior["operation"] == "fresh_qc" and prior["value"] == 1, "Missing passing QC parent")
    require(prior["scope"]["families"] == scope["families"] and
            set(retained) <= set(prior["scope"]["environments"]), "QC scope is not a restriction")
    require(prior["scope"] == source["source_scope"], "Prior QC scope differs from input manifest")
    require(prior["validator_key"] == qc["validator_key"], "QC validator changed")
    for obj in (prior, qc, pooled, mean):
        require(obj["inputs_id"] == manifest["inputs_id"] and obj["prediction_id"] == manifest["prediction_id"],
                "Inconsistent artifact binding")
    return pieces


def load(path):
    document = json.loads(path.read_text())
    if "iowa_checkpoint" in document:
        checkpoint = document["iowa_checkpoint"]
        iowa = next(e for e in document["episodes"] if e["class"] == "environment" and e["change"] == "2012_IA")
        published = iowa["outcomes"]["rules"]
        require(published["mean_record_id"] == checkpoint["manifest"]["roots"]["mean_r"],
                "Published episode points to another mean")
        require(published["values"]["mean_r"] == checkpoint["records"][published["mean_record_id"]]["value"],
                "Published episode value differs from its evidence")
    else:
        checkpoint = document
    audit(checkpoint)
    return checkpoint


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--export", type=Path, help="Write the restartable checkpoint")
    args = parser.parse_args()
    checkpoint = load(args.input)
    records = checkpoint["records"]
    mean_id = checkpoint["manifest"]["roots"]["mean_r"]
    for key in records[mean_id]["parents"]:
        print(records[key]["environment"], key, repr(records[key]["value"]))
    print("arithmetic_mean", mean_id, repr(records[mean_id]["value"]))
    if args.export:
        args.export.write_text(json.dumps(checkpoint, indent=2, allow_nan=False) + "\n")
