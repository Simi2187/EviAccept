"""Incremental revalidation compared with the baselines, with the soundness check."""
from __future__ import annotations

import copy
import json
import pathlib
import shutil
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_s2_static  # noqa: E402
import run_s3_evolution  # noqa: E402
from breeding_cc.contracts.model import load_contract, validate_contract  # noqa: E402
from breeding_cc.dependency import baselines as bl  # noqa: E402
from breeding_cc.dependency.incremental import revalidate  # noqa: E402
from breeding_cc.evolution import changes as ch  # noqa: E402
from breeding_cc.evolution.migration import MigrationStore  # noqa: E402
from breeding_cc.harness.acceptance import decide  # noqa: E402
from breeding_cc.harness.evidence_store import EvidenceStore  # noqa: E402
from breeding_cc.harness.snapshot import make_snapshot  # noqa: E402

MANIFESTS = ROOT / "data" / "manifests" / "soybean"
OUT = ROOT / "runs" / "s4"


def split_variants() -> dict[str, str]:
    """Development-data variants used by D4 and H1 (seal unchanged)."""
    base = json.loads((MANIFESTS / "split_frozen.json").read_text(encoding="utf-8"))
    no_mi = copy.deepcopy(base)
    no_mi["development"]["environments"] = [e for e in base["development"]["environments"] if e != "2012_MI"]
    no_mi["development"]["note"] = "2012_MI flagged as unreliable by curation and removed from development"
    (MANIFESTS / "split_dev_noMI.json").write_text(json.dumps(no_mi, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.copyfile(MANIFESTS / "split_frozen.json", MANIFESTS / "split_frozen_copy.json")
    return {"noMI": "data/manifests/soybean/split_dev_noMI.json",
            "copy": "data/manifests/soybean/split_frozen_copy.json"}


def extra_scenarios(v1: dict, splits: dict) -> list:
    def v2(*fns) -> dict:
        raw = copy.deepcopy(v1)
        raw["version"] = 2
        for fn in fns:
            fn(raw)
        return raw

    def eval_model(model):
        def apply(raw):
            for o in raw["obligations"]:
                if o["evidence_type"] == "environment_evaluation":
                    o["model"] = model
        return apply

    req = run_s3_evolution.request
    return [
        ("C2_model_new_capability", "replaced by family_plus_ridge_dense (new capability version, never run)",
         v2(eval_model("family_plus_ridge_dense")),
         req("C2", [ch.IMPLEMENTATION], why="capability upgraded; looser marker filter")),
        ("D4_development_data_changed", "2012_MI removed from development data by curation",
         v2(lambda r: r["inputs"].__setitem__("split_manifest", splits["noMI"]),
            lambda r: r["scope"].__setitem__("environments", [e for e in r["scope"]["environments"] if e != "2012_MI"])),
         req("D4", [ch.IMPLEMENTATION, ch.SCOPE], why="curation flagged 2012_MI")),
        ("H1_equivalent_input", "split re-pointed to a byte-identical copy",
         v2(lambda r: r["inputs"].__setitem__("split_manifest", splits["copy"])),
         req("H1", [ch.IMPLEMENTATION], why="file relocated")),
        ("IC1_cutoff_tightened", "information cut-off moved from 2012 to 2011",
         v2(lambda r: r["scope"].__setitem__("info_cutoff_year", 2011)),
         req("IC1", [ch.SCOPE], why="report must use only information available before 2012")),
    ]


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    splits = split_variants()
    base_run = run_s2_static.latest_s1_run()
    v1 = load_contract(run_s2_static.CONTRACT)
    s1 = make_snapshot(v1, ROOT)
    base_store = EvidenceStore(OUT / "_base_evidence")
    base_evidence = [base_store.add(r) for r in run_s2_static.build_evidence(v1, s1, base_run)]
    assert decide(v1, s1, base_evidence, ROOT)["decision"] == "accept"
    split = json.loads((MANIFESTS / "split_frozen.json").read_text(encoding="utf-8"))
    unavailable = {"2013_NE": c["fact"] for c in split["registered_real_cases"]}

    scenarios = [(n, s, r, q) for n, s, r, q in run_s3_evolution.scenarios(v1.raw)] + extra_scenarios(v1.raw, splits)
    rows = []
    for name, summary, raw, request in scenarios:
        print(f"== {name}: {summary}", flush=True)
        target = validate_contract(raw)
        work = OUT / name
        store = EvidenceStore(work / "evidence")
        for p in (OUT / "_base_evidence").glob("*.json"):
            shutil.copy(p, store.directory / p.name)
        results = {"M": revalidate(v1, target, request, base_run, ROOT, store, MigrationStore(work / "migrations"),
                                   unavailable, work / "runs_M", state_dir=work / "state")}
        legal = results["M"]["decision"] != "migration_rejected"
        old = list(base_evidence)
        results["B3b"] = bl.full_reexecution(target, ROOT, work / "runs_B3b")
        results["B3a"] = bl.full_recheck(target, base_run, ROOT, work / "runs_B3a")
        results["B4"] = bl.hash_cache(target, old, ROOT, base_run, work / "runs_B4")
        results["B6a"] = bl.assurance_subset(target, old, ROOT, base_run, work / "runs_B6a")
        results["B6b"] = bl.assurance_conservative(target, v1, old, ROOT, base_run, work / "runs_B6b")
        truth = results["B3b"]["decision"] if legal else "must_not_accept"
        (work / "result.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str),
                                          encoding="utf-8")
        for method, res in results.items():
            decision = res["decision"]
            rows.append({
                "scenario": name, "method": method, "decision": decision, "truth": truth,
                "correct": (decision == truth) or (truth == "must_not_accept" and decision != "accept"),
                "false_accept": decision == "accept" and truth != "accept",
                "false_non_accept": decision != "accept" and truth == "accept",
                **res["cost"], "seconds": res["seconds"],
            })
        m = results["M"]
        print(f"   M: {m['decision']}  executed={m.get('executed')}  cost={m['cost']}", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    pivot = table.pivot(index="scenario", columns="method", values="decision")
    print("\nDecisions (truth = B3b, or must_not_accept for illegal migrations)")
    print(pivot.assign(truth=table.drop_duplicates("scenario").set_index("scenario")["truth"]).to_string())
    agg = table.groupby("method").agg(correct=("correct", "sum"), false_accept=("false_accept", "sum"),
                                      false_non_accept=("false_non_accept", "sum"),
                                      validator_runs=("validator_runs", "sum"), model_folds=("model_folds", "sum"),
                                      model_seconds=("model_seconds", "sum"), seconds=("seconds", "sum"))
    print("\nTotals over", table["scenario"].nunique(), "scenarios")
    print(agg.round(1).to_string())


if __name__ == "__main__":
    main()
