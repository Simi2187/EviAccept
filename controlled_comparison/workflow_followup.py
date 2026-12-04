"""Resume the published checkpoint, or compare whole-table and environment observation digests."""
import argparse
import json
from pathlib import Path

from quality import QUALITY, registration
from read_evidence import audit, load, require
from run import CLAIMS, MODEL_ID, Record, Scope, Snapshot, digest, evidence_key_for, execute, judge, predict, read_panel, validate
from workflow_evidence import environment_keys, scope_fields, validator_source


def inputs():
    calls, train, rows = read_panel()
    return calls, train, rows, (digest(calls), digest(train), MODEL_ID)


def restore(checkpoint):
    pieces = audit(checkpoint)
    manifest = checkpoint["manifest"]
    source = checkpoint["input_state"]
    require(source["validation_source_sha256"] == validator_source(), "Validator implementation changed")
    require(source["qc_key"] == registration(QUALITY)["key"], "Quality evaluator changed")
    scope = manifest["target"]
    prior = Scope(tuple(scope["environments"]), tuple(scope["families"]))
    roots = {claim: checkpoint["records"][key] for claim, key in manifest["roots"].items()}
    predictions = checkpoint["predictions"]
    key = evidence_key_for(predictions, source["whole_rows"])
    require(key[2] == source["validators"], "Validator version changed")
    records = {"mean_r": Record(roots["mean_r"]["value"], pieces),
               "universal": Record(roots["universal"]["value"], {}, roots["universal"]["validator_key"]),
               "pooled_r": Record(roots["pooled_r"]["value"], {})}
    return Snapshot(prior, tuple(source["model_key"]), predictions, key, records, source["environment_rows"])


def compare(actual, reference):
    for field in ("decision", "statuses", "values", "prediction_digest"):
        require(actual[field] == reference[field], "Disagreement with clean execution: " + field)


def resume(checkpoint, family):
    base = restore(checkpoint)
    require(family in base.scope.families, "Family absent from incoming checkpoint")
    target = Scope(base.scope.envs, tuple(g for g in base.scope.families if g != family))
    calls, train, rows, upstream = inputs()
    args = (calls, upstream, train, rows, digest(rows), base, target, True, True)
    actual = execute("rules", *args)
    reference = execute("full", *args)
    compare(actual, reference)
    roots = checkpoint["manifest"]["roots"]
    lineage = {}
    for claim, action in actual["actions"].items():
        lineage[claim] = {"prior_record_examined": roots[claim], "action": action,
                          "evidence_parents": [roots[claim]] if action == "reuse" else []}
    return {"incoming_checkpoint_id": checkpoint["manifest_id"], "removed_family": family,
            "target": scope_fields(target), "record_use": lineage,
            "incremental": actual, "clean": reference, "decision_at_002": judge(actual["values"], .02)[1]}


def granularity():
    calls, train, rows, upstream = inputs()
    envs = tuple(sorted({r[0] for r in rows}))
    families = tuple(sorted({r[2] for r in rows}))
    original = Scope(envs, families)
    target = Scope(tuple(e for e in envs if e != "2012_IA"), families)
    predictions = predict(calls, train)
    base = Snapshot(original, upstream, predictions, evidence_key_for(predictions, digest(rows)),
                    {k: validate(k, rows, predictions, original) for k in CLAIMS}, environment_keys(rows))
    trials = {}
    for name, changed_env in (("restriction", None), ("excluded_yield", "2012_IA"),
                              ("retained_yield", target.envs[0])):
        revised = list(rows)
        change = None
        if changed_env is not None:
            i = next(i for i, r in enumerate(rows) if r[0] == changed_env)
            env, material, family, old = rows[i]
            revised[i] = (env, material, family, old + 1.)
            change = {"environment": env, "material": material, "family": family,
                      "old_kg_per_ha": old, "new_kg_per_ha": old + 1.}
        keys = environment_keys(revised)
        args = (calls, upstream, train, revised, digest(revised), base, target, True, True)
        whole = execute("rules", *args)
        scoped = execute("rules", *args, current_env_keys=keys)
        reference = execute("full", *args)
        compare(whole, reference)
        compare(scoped, reference)
        trials[name] = {"change": change, "whole": whole, "environment": scoped, "clean": reference,
                        "changed_environment_keys": [env for env in envs if keys[env] != base.environment_rows[env]]}
    return trials


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    handoff = commands.add_parser("resume")
    handoff.add_argument("checkpoint", type=Path)
    handoff.add_argument("--family", default="NAM 10")
    for command in (handoff, commands.add_parser("granularity")):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = resume(load(args.checkpoint), args.family) if args.operation == "resume" else granularity()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
