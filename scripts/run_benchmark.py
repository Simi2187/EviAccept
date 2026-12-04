"""Run the change benchmark: incremental method (M) vs B3b (truth), B3a, B4, B6a, B6b per episode."""
from __future__ import annotations

import json
import pathlib
import shutil
import sys
import time

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_t2_base  # noqa: E402
from breeding_cc.contracts.model import load_contract, validate_contract  # noqa: E402
from breeding_cc.dependency import baselines as bl  # noqa: E402
from breeding_cc.dependency.incremental import revalidate  # noqa: E402
from breeding_cc.evolution.authorization import ChangeRequest  # noqa: E402
from breeding_cc.evolution.migration import MigrationStore  # noqa: E402
from breeding_cc.harness import evidence_builder  # noqa: E402
from breeding_cc.harness.evidence_store import EvidenceStore  # noqa: E402
from breeding_cc.harness.snapshot import make_snapshot  # noqa: E402

OUT = ROOT / "runs" / "benchmark"
METHODS = ("M", "B3b", "B3a", "B4", "B6a", "B6b")


def unavailable_for(crop: str) -> dict[str, str]:
    split = json.loads((ROOT / "data" / "manifests" / crop / "split_frozen.json").read_text(encoding="utf-8"))
    out = {}
    for c in split.get("registered_real_cases", []):
        if c["id"] == "soy_R1_unrecoverable_2013_NE_yield":
            out["2013_NE"] = c["fact"]
    return out


def base_evidence(block: str, v1, base_run: pathlib.Path) -> pathlib.Path:
    d = OUT / "_base" / block
    if not d.exists():
        store = EvidenceStore(d)
        for r in evidence_builder.build_full(v1, make_snapshot(v1, ROOT), base_run, ROOT):
            store.add(r)
    return d


def run_episode(ep: dict) -> dict:
    v1 = load_contract(ROOT / ep["source_contract"])
    target = validate_contract(ep["target"])
    request = ChangeRequest(**{k: (tuple(v) if k == "authorized_categories" else v) for k, v in ep["request"].items()})
    base_run = run_t2_base.base_run(ep["crop"])
    base_dir = base_evidence(ep["block"], v1, base_run)
    work = OUT / ep["episode_id"].replace(":", "__")
    if work.exists():
        shutil.rmtree(work)
    store = EvidenceStore(work / "evidence")
    for p in base_dir.glob("*.json"):
        shutil.copy(p, store.directory / p.name)
    old = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(base_dir.glob("*.json"))]
    results = {"M": revalidate(v1, target, request, base_run, ROOT, store, MigrationStore(work / "migrations"),
                               unavailable_for(ep["crop"]), work / "runs_M", state_dir=work / "state")}
    results["B3b"] = bl.full_reexecution(target, ROOT, work / "runs_B3b")
    results["B3a"] = bl.full_recheck(target, base_run, ROOT, work / "runs_B3a")
    results["B4"] = bl.hash_cache(target, old, ROOT, base_run, work / "runs_B4")
    results["B6a"] = bl.assurance_subset(target, old, ROOT, base_run, work / "runs_B6a")
    results["B6b"] = bl.assurance_conservative(target, v1, old, ROOT, base_run, work / "runs_B6b")
    for sub in work.glob("runs_*"):
        shutil.rmtree(sub, ignore_errors=True)  # prediction caches are large; results keep their hashes
    legal = results["M"]["decision"] != "migration_rejected"
    truth = results["B3b"]["decision"] if legal else "must_not_accept"
    record = {"episode": {k: ep[k] for k in ("episode_id", "crop", "block", "season", "change_class", "layer")},
              "truth": truth, "results": results}
    (work / "result.json").write_text(json.dumps(record, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return record


def summarize() -> pd.DataFrame:
    rows = []
    for f in sorted(OUT.glob("*/result.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        t = rec["truth"]
        for m in METHODS:
            r = rec["results"][m]
            d = r["decision"]
            rows.append({**rec["episode"], "method": m, "decision": d, "truth": t,
                         "correct": d == t or (t == "must_not_accept" and d != "accept"),
                         "false_accept": d == "accept" and t != "accept",
                         "false_non_accept": d != "accept" and t == "accept",
                         **r["cost"], "seconds": r["seconds"]})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "summary.csv", index=False)
    return table


def main() -> None:
    """Options: --crop C, --limit N, --episodes FILE (default benchmark/episodes.json),
    --out DIR (default runs/benchmark; e.g. runs/benchmark_rice for the RQ5 block)."""
    global OUT
    args = sys.argv[1:]
    crop = args[args.index("--crop") + 1] if "--crop" in args else None
    limit = int(args[args.index("--limit") + 1]) if "--limit" in args else None
    episodes_file = ROOT / (args[args.index("--episodes") + 1] if "--episodes" in args else "benchmark/episodes.json")
    if "--out" in args:
        OUT = ROOT / args[args.index("--out") + 1]
        OUT.mkdir(parents=True, exist_ok=True)
    episodes = json.loads(episodes_file.read_text(encoding="utf-8"))
    if crop:
        episodes = [e for e in episodes if e["crop"] == crop]
    done = 0
    for ep in episodes:
        if (OUT / ep["episode_id"].replace(":", "__") / "result.json").exists():
            continue
        if limit is not None and done >= limit:
            break
        started = time.time()
        rec = run_episode(ep)
        done += 1
        print(f"{ep['episode_id']:45s} truth={rec['truth']:16s} M={rec['results']['M']['decision']:22s} "
              f"{round(time.time() - started)} s", flush=True)
    table = summarize()
    if not table.empty:
        agg = table.groupby("method").agg(episodes=("episode_id", "nunique"), correct=("correct", "sum"),
                                          false_accept=("false_accept", "sum"),
                                          false_non_accept=("false_non_accept", "sum"),
                                          validator_runs=("validator_runs", "sum"), model_folds=("model_folds", "sum"),
                                          model_seconds=("model_seconds", "sum"))
        print(agg.round(1).to_string())


if __name__ == "__main__":
    main()
