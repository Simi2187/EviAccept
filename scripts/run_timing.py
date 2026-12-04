"""Repeated runtime measurement of the five strategies."""
from __future__ import annotations

import collections
import json
import pathlib
import platform
import random
import shutil
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402

import run_t2_base  # noqa: E402
from run_benchmark import unavailable_for  # noqa: E402
from run_full_key_cache import full_key_cache  # noqa: E402
from breeding_cc.contracts.model import load_contract, validate_contract  # noqa: E402
from breeding_cc.dependency import baselines as bl  # noqa: E402
from breeding_cc.dependency import graph as dg  # noqa: E402
from breeding_cc.dependency import incremental  # noqa: E402
from breeding_cc.evolution import migration  # noqa: E402
from breeding_cc.evolution.authorization import ChangeRequest  # noqa: E402
from breeding_cc.evolution.migration import MigrationStore, propose  # noqa: E402
from breeding_cc.harness import evidence_builder  # noqa: E402
from breeding_cc.harness.evidence_store import EvidenceStore  # noqa: E402

OUT = ROOT / "runs" / "timing"
WORK = OUT / "_work"
STAGES = collections.Counter()
ACTIVE = {"on": False}


def timed(stage, fn):
    def wrapper(*a, **kw):
        if not ACTIVE["on"]:
            return fn(*a, **kw)
        t = time.perf_counter()
        try:
            return fn(*a, **kw)
        finally:
            STAGES[stage] += time.perf_counter() - t
    return wrapper


# stage wrappers for EviAccept (names as looked up inside incremental.revalidate)
incremental.propose = timed("authorization", incremental.propose)
incremental.make_snapshot = timed("snapshot", incremental.make_snapshot)
for name in ("changed_nodes", "build", "affected"):
    setattr(dg, name, timed("change set and closure", getattr(dg, name)))
incremental.plan_revalidation = timed("applicability and planning", incremental.plan_revalidation)
incremental.Coverage.from_run = classmethod(timed("applicability and planning", incremental.Coverage.from_run.__func__))
incremental.run_t1 = timed("prediction tasks", incremental.run_t1)
evidence_builder.run_validator = timed("validation", evidence_builder.run_validator)
incremental.decide = timed("decision", incremental.decide)
incremental.commit_activation = timed("persistence", incremental.commit_activation)


def fresh(ep, name):
    work = WORK / name.replace("*", "star").replace("+", "_plus_")
    if work.exists():
        shutil.rmtree(work)
    store = EvidenceStore(work / "evidence")
    base = ROOT / "runs" / "benchmark" / "_base" / ep["block"]
    for p in base.glob("*.json"):
        shutil.copy(p, store.directory / p.name)
    old = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(base.glob("*.json"))]
    return work, store, old, {p.name for p in base.glob("*.json")}


def dir_bytes(d: pathlib.Path, skip: set[str] = frozenset()) -> int:
    return sum(p.stat().st_size for p in d.rglob("*") if p.is_file() and p.name not in skip) if d.exists() else 0


def run_method(method, ep, v1, target, req, base_run):
    work, store, old, base_names = fresh(ep, method)
    extra = {}
    t = time.perf_counter()
    if method == "M":
        STAGES.clear()
        ACTIVE["on"] = True
        try:
            r = incremental.revalidate(v1, target, req, base_run, ROOT, store, MigrationStore(work / "migrations"),
                                       unavailable_for(ep["crop"]), work / "runs", state_dir=work / "state")
        finally:
            ACTIVE["on"] = False
        extra = {"stages": dict(STAGES),
                 "bytes_evidence": dir_bytes(work / "evidence", base_names),
                 "bytes_records": dir_bytes(work / "migrations") + dir_bytes(work / "state")}
    elif method == "B3b":
        r = bl.full_reexecution(target, ROOT, work / "runs")
    else:
        mig = propose(v1, target, req, ROOT)
        if mig["decision"] == "rejected":
            r = {"decision": "migration_rejected", "cost": {"validator_runs": 0, "model_folds": 0}}
        elif method == "B2":
            r = bl.full_recheck(target, base_run, ROOT, work / "runs")
        elif method == "B6b+A":
            r = bl.assurance_conservative(target, v1, old, ROOT, base_run, work / "runs")
        elif method == "B4*+A":
            r = full_key_cache(v1, target, old, base_run, work / "runs")
    seconds = time.perf_counter() - t
    shutil.rmtree(work, ignore_errors=True)
    return seconds, r, extra


def main() -> None:
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "machine.json").write_text(json.dumps({"python": platform.python_version(), "platform": platform.platform(),
                                                  "processor": platform.processor()}, indent=1), encoding="utf-8")
    episodes = json.loads((ROOT / "benchmark" / "episodes.json").read_text(encoding="utf-8"))
    methods = ["M", "B2", "B6b+A", "B4*+A", "B3b"]
    rows, stages = [], []
    done = set()
    if (OUT / "runs.csv").exists():
        prev = pd.read_csv(OUT / "runs.csv")
        rows = prev.to_dict("records")
        done = set(zip(prev["rep"], prev["episode_id"], prev["method"]))
        if (OUT / "stages.csv").exists():
            stages = pd.read_csv(OUT / "stages.csv").to_dict("records")
    for rep in range(1, reps + 1):
        rng = random.Random(20261013 + rep)
        for ep in episodes:
            v1 = load_contract(ROOT / ep["source_contract"])
            target = validate_contract(ep["target"])
            req = ChangeRequest(**{k: (tuple(v) if k == "authorized_categories" else v)
                                   for k, v in ep["request"].items()})
            base_run = run_t2_base.base_run(ep["crop"])
            order = methods[:]
            rng.shuffle(order)
            for m in order:
                if (rep, ep["episode_id"], m) in done:
                    continue
                seconds, r, extra = run_method(m, ep, v1, target, req, base_run)
                rows.append({"rep": rep, "episode_id": ep["episode_id"], "change_class": ep["change_class"],
                             "method": m, "decision": r["decision"], "seconds": seconds,
                             "validator_runs": r["cost"]["validator_runs"], "model_fits": r["cost"]["model_folds"],
                             **{k: v for k, v in extra.items() if k != "stages"}})
                if "stages" in extra:
                    stages.append({"rep": rep, "episode_id": ep["episode_id"], "total": seconds, **extra["stages"]})
            pd.DataFrame(rows).to_csv(OUT / "runs.csv", index=False)
            pd.DataFrame(stages).to_csv(OUT / "stages.csv", index=False)
        print(f"rep {rep} done", flush=True)
    t = pd.DataFrame(rows)
    tot = t.groupby(["method", "rep"])["seconds"].sum().unstack()
    print(tot.round(1).to_string())
    print("median over repetitions:", tot.median(axis=1).round(1).to_dict())
    s = pd.DataFrame(stages).fillna(0)
    per_rep = s.groupby("rep").sum(numeric_only=True)
    print(per_rep.drop(columns=["episode_id"], errors="ignore").round(1).to_string())


if __name__ == "__main__":
    main()
