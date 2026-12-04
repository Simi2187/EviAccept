"""Multistep contract-migration chains."""
from __future__ import annotations

import copy
import json
import pathlib
import random
import shutil
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402

import run_t2_base  # noqa: E402
from build_benchmark import PRIMARY, EVALUATION_TYPES, request, season_envs  # noqa: E402
from evidence_level_errors import compare  # noqa: E402
from make_t2_contracts import season_population  # noqa: E402
from run_benchmark import unavailable_for  # noqa: E402
from breeding_cc.contracts.model import load_contract, validate_contract  # noqa: E402
from breeding_cc.dependency import baselines as bl  # noqa: E402
from breeding_cc.dependency import incremental  # noqa: E402
from breeding_cc.evolution import changes as ch  # noqa: E402
from breeding_cc.evolution.authorization import EVALUATION_RESULT, ChangeRequest  # noqa: E402
from breeding_cc.evolution.migration import MigrationStore  # noqa: E402
from breeding_cc.harness import evidence_builder  # noqa: E402
from breeding_cc.harness.evidence_store import EvidenceStore  # noqa: E402
from breeding_cc.harness.snapshot import make_snapshot  # noqa: E402

OUT = ROOT / "runs" / "chains"
SEED = 20261013


def steps_for(v1: dict):
    crop, y = v1["scope"]["crop"], v1["scope"]["info_cutoff_year"]
    nxt = season_envs(crop, y + 1)
    nxt_pop = season_population(crop, nxt) or v1["scope"]["population"]
    primary = PRIMARY[v1["scope"]["intended_use"]]
    rng = random.Random(SEED + y + (0 if crop == "maize" else 10000) + (0 if "t2" in v1["contract_id"] else 500))

    def accumulate(r):
        r["scope"]["environments"] = r["scope"]["environments"] + nxt
        r["scope"]["population"] = sorted(set(r["scope"]["population"]) | set(nxt_pop))
        r["scope"]["info_cutoff_year"] = y + 1

    def restrict(r):
        pop = r["scope"]["population"]
        r["scope"]["population"] = sorted(rng.sample(pop, max(2, round(0.3 * len(pop)))))

    def upgrade(r):
        for o in r["obligations"]:
            if o["evidence_type"] in EVALUATION_TYPES:
                o["model"] = "family_plus_ridge_dense"

    def thr(delta):
        def apply(r):
            o = next(o for o in r["obligations"] if o["id"] == primary)
            o["threshold"] = round(o["threshold"] + delta, 4)
        return apply

    def cutoff(year):
        return lambda r: r["scope"].__setitem__("info_cutoff_year", year)

    return [
        ("1_accumulate", accumulate, request([ch.SCOPE], why=f"season {y + 1} arrived; report {y} and {y + 1}"), True),
        ("2_restrict", restrict, request([ch.SCOPE], why="focus on a subset of groups"), True),
        ("3_upgrade", upgrade, request([ch.IMPLEMENTATION], why="capability upgraded"), True),
        ("4_raise", thr(0.05), request([ch.STRENGTHENING], why="stricter acceptance"), True),
        ("5_weaken", thr(-0.10), request([ch.WEAKENING], trigger=EVALUATION_RESULT, why="result looked low"), False),
        ("6_tighten", cutoff(y), request([ch.SCOPE], why=f"use only information available up to {y}"), True),
        ("7_restore", cutoff(y + 1), request([ch.SCOPE], why=f"information up to {y + 1} admissible again"), True),
    ]


def active_state(state_dir: pathlib.Path, cid: str) -> dict | None:
    p = state_dir / f"active_{cid}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


class InjectedFailure(RuntimeError):
    pass


def run_chain(v1_path: pathlib.Path) -> list[dict]:
    v1 = load_contract(v1_path)
    block = v1.contract_id
    work = OUT / block
    if work.exists():
        shutil.rmtree(work)
    store = EvidenceStore(work / "evidence")
    for p in (ROOT / "runs" / "benchmark" / "_base" / block).glob("*.json"):
        shutil.copy(p, store.directory / p.name)
    migrations = MigrationStore(work / "migrations")
    state = work / "state"
    unavailable = unavailable_for(v1.scope["crop"])
    run_dir = run_t2_base.base_run(v1.scope["crop"])
    current = v1
    approved_snapshots = {make_snapshot(v1, ROOT)["snapshot_id"]}
    rows = []
    previous_m = None
    for k, (name, edit, req_raw, expect_auth) in enumerate(steps_for(copy.deepcopy(v1.raw)), start=1):
        raw = copy.deepcopy(current.raw)
        raw["version"] = current.version + 1
        edit(raw)
        target = validate_contract(raw)
        req_raw = {**req_raw, "change_id": f"{block}:chain:{name}"}
        req = ChangeRequest(**{a: (tuple(b) if a == "authorized_categories" else b) for a, b in req_raw.items()})
        before = active_state(state, block)

        failure = None
        if name == "2_restrict":  # failure injection: the first validator call of the attempt fails
            original, calls = evidence_builder.run_validator, {"n": 0}

            def flaky(*a, **kw):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise InjectedFailure("injected validator failure")
                return original(*a, **kw)
            evidence_builder.run_validator = flaky
            try:
                incremental.revalidate(current, target, req, run_dir, ROOT, store, migrations, unavailable,
                                       work / "runs_M", state_dir=state)
                failure = "no failure raised"
            except InjectedFailure:
                failure = "unchanged" if active_state(state, block) == before else "PARTIAL ACTIVATION"
            finally:
                evidence_builder.run_validator = original

        started = time.time()
        m = incremental.revalidate(current, target, req, run_dir, ROOT, store, migrations, unavailable,
                                   work / "runs_M", state_dir=state)
        m_seconds = time.time() - started
        after = active_state(state, block)
        authorized = m["decision"] != "migration_rejected"
        row = {"block": block, "crop": v1.scope["crop"], "step": name, "version": target.version,
               "authorized": authorized, "authorization_as_expected": authorized == expect_auth,
               "M_decision": m["decision"], "M_validator_runs": m["cost"]["validator_runs"],
               "M_model_fits": m["cost"]["model_folds"], "M_seconds": round(m_seconds, 2),
               "failure_injection": failure}
        if not authorized:
            row["activation_ok"] = after == before
            rows.append(row)
            print(f"{block:24s} {name:13s} rejected; state unchanged={row['activation_ok']}", flush=True)
            continue
        f = bl.full_reexecution(target, ROOT, work / "runs_F" / name)
        shutil.rmtree(work / "runs_F" / name, ignore_errors=True)
        ev = compare(m["acceptance"], f["acceptance"])
        snap = make_snapshot(target, ROOT)["snapshot_id"]
        by_id = {e["evidence_id"]: e for e in store.all()}
        used = [o for o in m["acceptance"]["obligations"] if o.get("evidence_id")]
        bound_ok = all(by_id[o["evidence_id"]]["bound_to"]["snapshot_id"] in approved_snapshots | {snap} for o in used)
        new_run = ROOT / after["run"]
        artefact = (new_run / "predictions.csv").resolve().relative_to(ROOT.resolve()).as_posix()
        arts = {k2 for o in used for k2 in by_id[o["evidence_id"]]["inputs"] if k2.endswith("predictions.csv")}
        row.update({
            "F_decision": f["decision"], "decision_agree": m["decision"] == f["decision"],
            "obligations": len(ev), "obligations_agree": sum(c["kind"] == "agrees" for c in ev),
            "activation_ok": after is not None and after["version"] == target.version
            and after["decision"] == m["decision"],
            "cross_version_ok": bound_ok, "one_artefact_ok": len(arts) <= 1,
            "decision_on_active_artefact": arts <= {artefact},
            "artefact_changed": new_run.resolve() != run_dir.resolve(),
            "reused": sum(o["reused_from_earlier_snapshot"] for o in used),
            "F_validator_runs": f["cost"]["validator_runs"], "F_model_fits": f["cost"]["model_folds"],
            "recovered_after_defer": (m["decision"] == f["decision"]) if previous_m == "defer" else None,
        })
        rows.append(row)
        print(f"{block:24s} {name:13s} M={m['decision']:7s} F={f['decision']:7s} "
              f"ob {row['obligations_agree']}/{row['obligations']} val {row['M_validator_runs']}/{row['F_validator_runs']} "
              f"fits {row['M_model_fits']}/{row['F_model_fits']} act={row['activation_ok']} xver={bound_ok} "
              f"art={row['one_artefact_ok']} fail={failure}", flush=True)
        current, run_dir, previous_m = target, new_run, m["decision"]
        approved_snapshots.add(snap)
    shutil.rmtree(work / "runs_M", ignore_errors=True)
    return rows


def main() -> None:
    blocks = sorted((ROOT / "contracts" / "t2").glob("*_v1.yaml"))
    if len(sys.argv) > 1:
        blocks = [b for b in blocks if any(s in b.name for s in sys.argv[1:])]
    rows = []
    for b in blocks:
        rows += run_chain(b)
        pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    t = pd.DataFrame(rows)
    auth = t[t["authorized"]]
    print("\nchains:", t["block"].nunique(), "steps:", len(t), "authorized:", len(auth))
    for c in ("authorization_as_expected", "activation_ok"):
        print(c, int(t[c].sum()), "/", len(t))
    for c in ("decision_agree", "cross_version_ok", "one_artefact_ok"):
        print(c, int(auth[c].sum()), "/", len(auth))
    print("obligations agree", int(auth["obligations_agree"].sum()), "/", int(auth["obligations"].sum()))
    rec = auth[auth["recovered_after_defer"].notna()]
    print("recovered after defer", int(rec["recovered_after_defer"].sum()), "/", len(rec))
    print("failure injection", t["failure_injection"].dropna().value_counts().to_dict())
    print("validator runs M/F", int(auth["M_validator_runs"].sum()), int(auth["F_validator_runs"].sum()),
          "fits M/F", int(auth["M_model_fits"].sum()), int(auth["F_model_fits"].sum()))
    print(t.groupby("step")[["M_decision"]].agg(lambda s: s.value_counts().to_dict()).to_string())


if __name__ == "__main__":
    main()
