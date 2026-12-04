"""Matched-policy experiment on the frozen SoyNAM development split."""
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from statistics import fmean

from quality import QUALITY, evaluate, registration
from read_evidence import digest
from workflow_evidence import environment_keys, iowa_checkpoint

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
CLAIMS = ("universal", "mean_r", "pooled_r")
POLICIES = ("key", "components", "rules", "full")
MODEL_ID = "mean-dosage-OLS-v2"
DIGITS = {"A": "0", "H": "1", "B": "2", "-": "-"}


def read_panel():
    manifest = DATA / "manifests/soybean"
    split = json.loads((manifest / "split_frozen.json").read_text())["development"]
    with (manifest / "id_mapping.csv").open() as f:
        family = {r["material_id"]: r["group"] for r in csv.DictReader(f)
                  if r["status"] == "usable" and r["group"] in split["families"]}
    raw = DATA / "raw/soybean_soynam"
    with gzip.open(next(raw.glob("*progeny*.tsv.gz")), "rt") as f:
        reader = csv.reader(f, delimiter="\t")
        cols = [(i, name) for i, name in enumerate(next(reader)) if name in family]
        calls = {name: [] for _, name in cols}
        for row in islice(reader, 32):
            for i, name in cols:
                calls[name].append(DIGITS[row[i]])
    plots = defaultdict(list)
    with gzip.open(next(raw.glob("*phenotype*.tsv.gz")), "rt") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            env, name = r["Env"], r["Corrected Strain"]
            if env not in split["environments"] or name not in calls:
                continue
            if not set(calls[name]) - {"-"} or r["Yld (kg/ha)"] in ("", "."):
                continue
            plots[env, name].append(float(r["Yld (kg/ha)"]))
    rows = [(e, n, family[n], fmean(y)) for (e,n), y in sorted(plots.items())]
    active = {n for _,n,_,_ in rows}
    return ({n: "".join(calls[n]) for n in sorted(active)},
            [r for r in rows if r[0].startswith("2011_")],
            [r for r in rows if r[0].startswith("2012_")])


def predict(calls, train):
    score = {n: fmean(int(a) for a in alleles if a != "-") for n, alleles in calls.items()}
    x = [score[n] for _,n,_,_ in train]
    y = [v for _,_,_,v in train]
    mx, my = fmean(x), fmean(y)
    sum_squares = math.fsum((a-mx)**2 for a in x)
    # A constant training covariate yields an intercept-only fit.
    slope = math.fsum((a-mx)*(b-my) for a,b in zip(x,y)) / sum_squares if sum_squares else 0.0
    return {n: my + slope*(v-mx) for n,v in score.items()}


@dataclass(frozen=True)
class Scope:
    envs: tuple
    families: tuple


@dataclass
class Record:
    value: float | None
    pieces: dict[str, float | None]
    validator_key: str | None = None


def corr_terms(pairs):
    x, y = zip(*pairs)
    a, b = fmean(x), fmean(y)
    return (math.fsum((u-a)*(v-b) for u,v in pairs),
            math.fsum((u-a)**2 for u in x), math.fsum((v-b)**2 for v in y))


def correlation(cross, xx, yy):
    return cross/math.sqrt(xx*yy) if xx > 0 and yy > 0 else None


def mean_record(pieces):
    if not pieces or None in pieces.values():
        return Record(None, pieces)
    return Record(fmean(pieces.values()), pieces)


def validate(claim, rows, predictions, scope, quality=QUALITY):
    groups = {e: [] for e in scope.envs}
    for e,n,g,y in rows:
        if e in groups and g in scope.families:
            groups[e].append((predictions[n],y))
    if claim == "universal":
        values = (x for pairs in groups.values() for x, _ in pairs)
        return Record(float(evaluate(quality, values)), {}, registration(quality)["key"])
    terms = {e: corr_terms(pairs) for e, pairs in groups.items() if len(pairs) >= 3}
    if claim == "mean_r":
        pieces = {e: correlation(*terms[e]) if e in terms else None for e in groups}
        return mean_record(pieces)
    if claim != "pooled_r":
        raise ValueError(claim)
    # Each requested environment must meet the validator's admissibility rule.
    if not groups or len(terms) != len(groups) or any(xx <= 0 or yy <= 0 for _, xx, yy in terms.values()):
        return Record(None, {})
    return Record(correlation(*(math.fsum(z) for z in zip(*terms.values()))), {})


def combine_components(prior, target_envs):
    pieces = {e: prior.pieces[e] for e in target_envs}
    return mean_record(pieces)


def derived(claim, prior, source, target, quality=QUALITY):
    if not (set(target.envs) <= set(source.envs) and set(target.families) <= set(source.families)):
        return None
    if claim == "universal":
        spec = registration(quality)
        if spec["row_local"] and prior.validator_key == spec["key"] and prior.value == 1:
            return prior
        return None
    if claim == "mean_r" and target.families == source.families:
        return combine_components(prior, target.envs)
    return None


def failed_universal_checks(predictions, rows, scope):
    """Check both possible outcomes when restricting a failed universal claim."""
    _, material, family, _ = rows[0]
    other_family = next(group for group in scope.families if group != family)
    corrupted = dict(predictions)
    corrupted[material] = -1.0
    prior = validate("universal", rows, corrupted, scope)
    assert prior.value == 0
    checks = []
    for removed in (family, other_family):
        target = Scope(scope.envs, tuple(group for group in scope.families if group != removed))
        assert derived("universal", prior, scope, target) is None
        refreshed = validate("universal", rows, corrupted, target).value
        assert refreshed == (removed == family)
        checks.append({"removed_family": removed, "failed_material_retained": removed != family,
                       "action": "validate", "pass": bool(refreshed)})
    return {"material": material, "family": family, "warm_pass": False, "checks": checks}


@dataclass
class Snapshot:
    scope: Scope
    model_key: tuple
    predictions: dict
    evidence_key: tuple
    records: dict
    environment_rows: dict | None = None


def evidence_key_for(predictions, observations, quality=QUALITY):
    return (digest(predictions), observations, "validators-v3", registration(quality)["key"])


def judge(values, correlation_threshold=0.0):
    statuses = {
        claim: value is not None and value >= (1 if claim == "universal" else correlation_threshold)
        for claim, value in values.items()
    }
    return statuses, "accept" if all(statuses.values()) else "stop"


def execute(policy, calls, upstream, train, rows, labels_key, base, target, approved, readable, quality=QUALITY, *, current_env_keys=None):
    events, judgments = {}, {}
    if not approved or not readable:
        return {"decision": "rejected" if not approved else "defer", "builds": 0,
                "actions": {}, "values": {}, "statuses": {}}
    rebuild = policy == "full" or upstream != base.model_key
    predictions = predict(calls, train) if rebuild else base.predictions
    evidence_key = evidence_key_for(predictions, labels_key, quality)
    inputs_match = evidence_key == base.evidence_key
    if not inputs_match and current_env_keys is not None and base.environment_rows is not None:
        same_builder = upstream == base.model_key and evidence_key[0] == base.evidence_key[0]
        same_validators = evidence_key[2:] == base.evidence_key[2:]
        covered_scope = set(target.envs) <= set(base.scope.envs) and set(target.families) <= set(base.scope.families)
        inputs_match = same_builder and same_validators and covered_scope and all(
            env in current_env_keys and env in base.environment_rows
            and current_env_keys[env] == base.environment_rows[env] for env in target.envs)
    for claim in CLAIMS:
        rec = None
        action = "validate"
        if policy != "full" and inputs_match:
            if target == base.scope and (claim != "universal" or base.records[claim].validator_key == evidence_key[-1]):
                action, rec = "key-hit", base.records[claim]
            elif (policy == "components" and claim == "mean_r"
                  and target.families == base.scope.families
                  and all(e in base.records[claim].pieces for e in target.envs)):
                action, rec = "component-hits", combine_components(base.records[claim], target.envs)
            elif policy == "rules" and target != base.scope:
                rec = derived(claim, base.records[claim], base.scope, target, quality)
                if rec is not None:
                    action = "derive" if claim == "mean_r" else "reuse"
        if rec is None:
            rec = validate(claim, rows, predictions, target, quality)
        events[claim], judgments[claim] = action, rec.value
    statuses, decision = judge(judgments)
    result = {"decision": decision,
            "builds": int(rebuild), "prediction_digest": evidence_key[0],
            "actions": events, "values": judgments, "statuses": statuses}
    if events["universal"] == "reuse":
        result["restriction_basis"] = base.records["universal"].validator_key
    return result


def run():
    calls, train, rows = read_panel()
    envs = tuple(sorted({r[0] for r in rows}))
    families = tuple(sorted({r[2] for r in rows}))
    scope = Scope(envs, families)
    fit_inputs = digest(train)
    labels = digest(rows)
    def upstream(c):
        return (digest(c), fit_inputs, MODEL_ID)
    preds = predict(calls, train)
    base = Snapshot(scope, upstream(calls), preds, evidence_key_for(preds,labels),
                    {k: validate(k,rows,preds,scope) for k in CLAIMS})
    sub = Scope(envs[:-1], families)
    assert derived("universal", Record(0, {}), scope, sub) is None
    assert derived("universal", Record(1, {}), sub, scope) is None
    assert derived("pooled_r", base.records["pooled_r"], scope, sub) is None
    episodes = []
    checkpoint = None
    def measure(kind, change, target=scope, state=calls, approved=True, readable=True):
        nonlocal checkpoint
        key = upstream(state)
        runs = {p: execute(p,state,key,train,rows,labels,base,target,approved,readable)
                for p in POLICIES}
        ref = runs["full"]
        for p in ("key","components","rules"):
            v = runs[p]
            assert v["decision"] == ref["decision"] and v["statuses"] == ref["statuses"]
            assert v.get("prediction_digest") == ref.get("prediction_digest")
            for claim, observed in v["values"].items():
                expected = ref["values"][claim]
                if observed is None or expected is None:
                    assert observed is expected
                else:
                    assert math.isclose(observed, expected, abs_tol=1e-12, rel_tol=0)
        # Retrospective threshold sensitivity. Apply to the numerical results already returned.
        if ref["values"]:
            for res in runs.values():
                _, res["decision_at_002"] = judge(res["values"], 0.02)
            assert all(res["decision_at_002"] == ref["decision_at_002"] for res in runs.values())
        if kind == "genotype":
            assert ref["prediction_digest"] != base.evidence_key[0]
        if kind == "environment":
            assert runs["rules"]["actions"] == {"universal": "reuse", "mean_r": "derive", "pooled_r": "validate"}
            assert runs["components"]["actions"]["mean_r"] == "component-hits"
        if kind == "environment" and change == "2012_IA":
            checkpoint = iowa_checkpoint(base, target, runs["rules"], environment_keys(rows))
            runs["rules"]["mean_record_id"] = checkpoint["manifest"]["roots"]["mean_r"]
        episodes.append({"class":kind,"change":change,"outcomes":runs})
    for env in envs:
        measure("environment", env, Scope(tuple(e for e in envs if e!=env),families))
    for group in families:
        measure("population",group,Scope(envs,tuple(g for g in families if g!=group)))
        # One synthetic correction per family, on a disposable copy of real development data.
        name = min(n for _,n,g,_ in rows if g==group and set(calls[n]) & {"0","2"})
        alleles = calls[name]
        i = next(i for i,a in enumerate(alleles) if a in ("0","2"))
        changed = dict(calls)
        changed[name] = alleles[:i]+("2" if alleles[i]=="0" else "0")+alleles[i+1:]
        measure("genotype", [group,name,i+1],state=changed)
    measure("identity","unchanged")
    measure("unavailable","label access withdrawn",readable=False)
    measure("unauthorized","change denied",approved=False)
    totals = {}
    for e in episodes:
        group = totals.setdefault(e["class"],Counter())
        group["episodes"] += 1
        for p, res in e["outcomes"].items():
            group[p+"_builds"] += res["builds"]
            group[p+"_validations"] += sum(a=="validate" for a in res["actions"].values())
    return {"iowa_checkpoint": checkpoint, "quality_registration":registration(QUALITY), "train_env_materials":len(train),"eval_env_materials":len(rows),
            "environments":envs,"families":families,"original_values":{k:r.value for k,r in base.records.items()},
            "summary":totals,"episodes":episodes,
            "failed_universal_guard":failed_universal_checks(preds, rows, scope)}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run()
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result["summary"],indent=2))
