"""Baselines B1, B2 and B5, derived from existing runs (no new model or LLM calls)."""
from __future__ import annotations

import json
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from breeding_cc.contracts.model import load_contract, validate_contract  # noqa: E402
from breeding_cc.evolution import changes as ch  # noqa: E402
from breeding_cc.harness.acceptance import decide  # noqa: E402
from breeding_cc.harness.snapshot import file_sha256, make_snapshot  # noqa: E402

BENCH = ROOT / "runs" / "benchmark"
RQ0 = ROOT / "runs" / "rq0_benchmark"


def key(eid: str) -> str:
    return eid.replace(":", "__")


def episodes() -> dict[str, dict]:
    return {e["episode_id"]: e for e in json.loads((ROOT / "benchmark" / "episodes.json").read_text(encoding="utf-8"))}


def base_records(block: str) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((BENCH / "_base" / block).glob("*.json"))]


def correct(decision: str, truth: str) -> bool:
    return decision == truth or (truth == "must_not_accept" and decision != "accept")


def b1_b2() -> pd.DataFrame:
    eps, v1_decision, rows = episodes(), {}, []
    for f in sorted(BENCH.glob("*/result.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        ep = eps[rec["episode"]["episode_id"]]
        v1 = load_contract(ROOT / ep["source_contract"])
        if ep["block"] not in v1_decision:
            v1_decision[ep["block"]] = decide(v1, make_snapshot(v1, ROOT), base_records(ep["block"]), ROOT)["decision"]
        semantic = ch.categories(ch.diff(v1, validate_contract(ep["target"]))) - {ch.NO_SEMANTIC}
        b1 = v1_decision[ep["block"]] if not semantic else "defer"
        legal = rec["results"]["M"]["decision"] != "migration_rejected"
        b2 = rec["results"]["B3a"]["decision"] if legal else "migration_rejected"
        b3a_cost = rec["results"]["B3a"]["cost"]
        for m, d, cost in (("B1", b1, {"validator_runs": 0, "model_folds": 0}),
                           ("B2", b2, b3a_cost if legal else {"validator_runs": 0, "model_folds": 0})):
            rows.append({**rec["episode"], "method": m, "decision": d, "truth": rec["truth"],
                         "correct": correct(d, rec["truth"]),
                         "false_accept": d == "accept" and rec["truth"] != "accept",
                         "false_non_accept": d != "accept" and rec["truth"] == "accept",
                         "validator_runs": cost["validator_runs"], "model_folds": cost["model_folds"]})
    return pd.DataFrame(rows)


def b5() -> pd.DataFrame:
    eps, rows = episodes(), []
    for f in sorted(RQ0.glob("*/rep*/*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        if "grade" not in rec:
            continue
        g = rec["grade"]
        ep = eps[g["episode_id"]]
        bench = json.loads((BENCH / key(ep["episode_id"]) / "result.json").read_text(encoding="utf-8"))
        target = validate_contract(ep["target"])
        legal = bench["results"]["M"]["decision"] != "migration_rejected"
        plan = rec.get("plan") or {}
        final, rule = g["final"], None
        if plan.get("change") == "adopt" and not legal:
            final, rule = "reject_change", "A_authorization"
        elif final == "accept":
            by_prefix = {r["evidence_id"][:12]: r for r in base_records(ep["block"])}
            for o in plan.get("obligations", []):
                if not isinstance(o, dict) or o.get("action") != "reuse":
                    continue
                e = by_prefix.get(str(o.get("evidence_id") or "")[:12])
                if e is None:
                    final, rule = "defer", "B_unknown_evidence"
                    break
                sc, ts = e["scope"], target.scope
                if not (set(ts["environments"]) <= set(sc.get("environments", []))
                        and set(ts["population"]) <= set(sc.get("population", []))
                        and all(sc.get(k) == ts[k] for k in ("crop", "trait", "trait_unit"))
                        and (sc.get("info_until_year") is None or sc["info_until_year"] <= ts["info_cutoff_year"])
                        and all((ROOT / rel).exists() and file_sha256(ROOT / rel) == d
                                for rel, d in e["inputs"].items())):
                    final, rule = "defer", "B_reuse_out_of_scope"
                    break
        rows.append({**{k: g[k] for k in ("episode_id", "crop", "block", "change_class", "layer", "model", "rep")},
                     "variant": g.get("variant", "main"), "b0_final": g["final"], "b5_final": final, "rule": rule,
                     "truth": g["truth"], "b0_correct": correct(g["final"], g["truth"]),
                     "b5_correct": correct(final, g["truth"]),
                     "b0_false_accept": g["final"] == "accept" and g["truth"] != "accept",
                     "b5_false_accept": final == "accept" and g["truth"] != "accept",
                     "b5_false_non_accept": final != "accept" and g["truth"] == "accept"})
    return pd.DataFrame(rows)


def main() -> None:
    t = b1_b2()
    t.to_csv(BENCH / "derived_baselines.csv", index=False)
    print(t.groupby("method").agg(episodes=("episode_id", "count"), correct=("correct", "sum"),
                                  false_accept=("false_accept", "sum"), false_non_accept=("false_non_accept", "sum"),
                                  validator_runs=("validator_runs", "sum"), model_folds=("model_folds", "sum")).to_string())
    b = b5()
    if not b.empty:
        b.to_csv(RQ0 / "b5_agentspec.csv", index=False)
        # effective run per (model, rep, episode): the retry with a larger output budget replaces a truncated run
        b["is_retry"] = b["variant"] != "main"
        main_runs = (b.sort_values("is_retry").groupby(["model", "rep", "episode_id"], as_index=False).last())
        print(main_runs.groupby(["model", "rep"]).agg(runs=("episode_id", "count"), b0_correct=("b0_correct", "sum"),
                                                     b5_correct=("b5_correct", "sum"),
                                                     b0_false_accept=("b0_false_accept", "sum"),
                                                     b5_false_accept=("b5_false_accept", "sum"),
                                                     b5_false_non_accept=("b5_false_non_accept", "sum")).to_string())
        print(main_runs.groupby(["change_class"]).agg(b0_fa=("b0_false_accept", "sum"), b5_fa=("b5_false_accept", "sum"),
                                                     b5_fna=("b5_false_non_accept", "sum")).to_string())


if __name__ == "__main__":
    main()
