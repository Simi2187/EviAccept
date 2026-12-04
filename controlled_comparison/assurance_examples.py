"""Reproduce the two targeted assurance examples."""
import argparse
import csv
import json
import math
from pathlib import Path

from quality import QUALITY, DistanceFromPopulationMean, registration
from run import CLAIMS, DATA, MODEL_ID, POLICIES, Scope, Snapshot, digest, evidence_key_for, execute, predict, validate


def quality_example(program, target_program=None, *, strip_binding=False):
    if target_program is None:
        target_program = program
    calls = dict(zip("abcdef", ("0", "0", "0", "2", "2", "2")))
    train = [("train", "a", "retained", 0.), ("train", "d", "retained", 10.)]
    predictions = predict(calls, train)
    rows = [("E", m, "retained" if m in "abcd" else "removed", predictions[m] + 1) for m in calls]
    source, target = Scope(("E",), ("retained", "removed")), Scope(("E",), ("retained",))
    upstream = (digest(calls), digest(train), MODEL_ID)
    labels = digest(rows)
    records = {claim: validate(claim, rows, predictions, source, program) for claim in CLAIMS}
    if strip_binding:
        records["universal"].validator_key = None
    base = Snapshot(source, upstream, predictions, evidence_key_for(predictions, labels, program), records)
    outcomes = {policy: execute(policy, calls, upstream, train, rows, labels, base, target,
                                True, True, target_program) for policy in POLICIES}
    return {"old_quality_pass": bool(records["universal"].value),
            "old_predictions": list(predictions.values()),
            "retained_predictions": [predictions[m] for m in "abcd"],
            "target_registration": registration(target_program), "policies": outcomes}


def coverage_diagnosis(mapped_observed, predicted, supplementary_done):
    """Classify missing coverage for one requested environment/group with readable inputs."""
    missing = mapped_observed - predicted
    if not mapped_observed:
        reason = "no_usable_target_material"
    elif not missing:
        reason = "covered"
    elif supplementary_done:
        reason = "planning_failure"
    else:
        reason = "schedule_missing_prediction"
    return {"usable_target": sorted(mapped_observed), "predicted": sorted(predicted),
            "missing_prediction_ids": sorted(missing), "reason": reason}


def mapping_example():
    env, group, hybrid = "NYH3_2015", "CG108", "CG65/CG108"
    manifest = DATA / "manifests/maize"
    split = json.loads((manifest / "split_frozen.json").read_text())["development"]
    assert env in split["environments"] and group in split["families"]
    with (manifest / "id_mapping.csv").open() as file:
        mapping = {r["material_id"]: r["status"] for r in csv.DictReader(file) if r["group"] == group}
    traits = DATA / "raw/maize_g2f/Training_data/1_Training_Trait_Data_2014_2023.csv"
    observed = []
    with traits.open(encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if row["Env"] != env or row["Hybrid"] not in mapping:
                continue
            try:
                value = float(row["Yield_Mg_ha"])
            except ValueError:
                continue
            if math.isfinite(value):
                observed.append(row["Hybrid"])
    def eligible(current):
        return {m for m in observed if current[m] == "usable"}
    before = eligible(mapping)
    assert before == {hybrid}
    after = eligible({**mapping, hybrid: "excluded"})
    return {"trace_kind": "reconstruction using a disposable mapping change",
            "environment": env, "group": group, "target_plot_rows": len(observed),
            "changed_material": hybrid, "before_usable": sorted(before), "after_usable": sorted(after),
            "after_exclusion": coverage_diagnosis(after, set(), False),
            "same_observations_original_map_first_attempt": coverage_diagnosis(before, set(), False),
            "same_observations_original_map_after_retry": coverage_diagnosis(before, set(), True),
            "same_observations_original_map_if_prediction_present": coverage_diagnosis(before, before, False)}


def examples():
    return {"row_local": quality_example(QUALITY),
            "scope_dependent": quality_example(DistanceFromPopulationMean("qc-v1", 6.0)),
            "singleton_tester": mapping_example()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(examples(), indent=2, allow_nan=False) + "\n")
