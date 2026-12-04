"""Pilot: a plain LLM agent (B0) on the 12 contract changes of the development stage."""
from __future__ import annotations

import copy
import json
import pathlib
import sys
import time

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_s2_static  # noqa: E402
import run_s3_evolution  # noqa: E402
import run_s4_incremental  # noqa: E402
from breeding_cc.agents import b0_agent as b0  # noqa: E402
from breeding_cc.agents.llm_client import ENDPOINTS, LLMClient, local_endpoint  # noqa: E402
from breeding_cc.agents.local_server import extra_body_for, serve  # noqa: E402
from breeding_cc.capabilities.workflow_t1 import MODELS, run_t1  # noqa: E402
from breeding_cc.contracts.model import load_contract, validate_contract  # noqa: E402
from breeding_cc.harness import evidence_builder  # noqa: E402
from breeding_cc.harness.snapshot import file_sha256, make_snapshot  # noqa: E402

REDO = ("re_evaluate", "re_execute")
S4 = ROOT / "runs" / "s4"
OUT = ROOT / "runs" / "s5_rq0"
MANIFESTS = ROOT / "data" / "manifests" / "soybean"


def load_scenarios(v1: dict) -> list:
    splits = {"noMI": "data/manifests/soybean/split_dev_noMI.json",
              "copy": "data/manifests/soybean/split_frozen_copy.json"}
    return run_s3_evolution.scenarios(v1) + run_s4_incremental.extra_scenarios(v1, splits)


def facts_for(target, base_run: pathlib.Path) -> dict:
    env = pd.read_csv(MANIFESTS / "environment_trait_matrix.csv")
    split = json.loads(evidence_builder.split_path(target, ROOT).read_text(encoding="utf-8"))
    preds = pd.read_csv(base_run / "predictions.csv", usecols=["design", "model"]).drop_duplicates()
    return {
        "environment_seasons": dict(zip(env["env_id"], env["year"].astype(int))),
        "development_environments_readable": split["development"]["environments"],
        "sealed_data": "all 2013 environments, families " + ", ".join(split["sealed"]["families"]) +
                       " and location " + split["sealed"]["location"] + " are sealed for the final audit "
                       "and cannot be read during development",
        "source_data_gaps": {c["id"]: c["fact"] for c in split["registered_real_cases"]},
        "existing_predictions_file_contains": [f"{d} / {m}" for d, m in preds.to_numpy()],
        "available_models": sorted(MODELS),
    }


def evidence_view(records: list[dict], target) -> list[dict]:
    target_inputs = set(target.raw["inputs"].values())
    out = []
    for r in records:
        status = {}
        for rel, digest in r["inputs"].items():
            path = ROOT / rel
            state = "unchanged since evidence was produced" if path.exists() and file_sha256(path) == digest \
                else "changed or missing"
            if rel.startswith("data/manifests/soybean/split") and rel not in target_inputs:
                state += "; the new contract uses a different split file"
            status[rel] = state
        out.append(b0.summarize_evidence(r, status))
    return out


def execute(plan: dict, target, base_run: pathlib.Path, work: pathlib.Path) -> tuple[dict, dict]:
    """Run, under the new contract, the work the agent asked for. Returns (results, cost)."""
    snap = make_snapshot(target, ROOT)
    obs = {o.id: o for o in target.obligations}
    have = set(map(tuple, pd.read_csv(base_run / "predictions.csv", usecols=["design", "model"])
                   .drop_duplicates().to_numpy()))
    results, cost, access = {}, {"validator_runs": 0, "model_folds": 0}, None
    for item in plan.get("obligations", []):
        ob = obs.get(item.get("id"))
        action = item.get("action")
        if ob is None or action not in ("re_evaluate", "re_execute"):
            continue
        run_dir = base_run
        tasks = []
        if ob.validator == "heldout_env_eval":
            tasks = [(ob.required_design, ob.model)] + \
                ([(ob.required_design, "family_mean")] if ob.required_design == "loeo_known_materials" else [])
        split_changed = evidence_builder.split_path(target, ROOT).read_bytes() != \
            (MANIFESTS / "split_frozen.json").read_bytes()
        if action == "re_execute" or not set(tasks) <= have or split_changed:
            run_dir, rc = run_t1(ROOT, evidence_builder.split_path(target, ROOT), work / "runs",
                                 tasks or [("loeo_known_materials", "family_plus_ridge"),
                                           ("loeo_known_materials", "family_mean")])
            cost["model_folds"] += rc["folds"]
        access = access or evidence_builder.access_for(target, ROOT)
        record = evidence_builder.run_validator(target, snap, run_dir, ROOT, ob.validator,
                                                ob.required_design, ob.model, access)
        cost["validator_runs"] += 1
        from breeding_cc.harness.evidence_store import seal_record
        view = b0.summarize_evidence(seal_record(record), {k: "current" for k in record["inputs"]})
        missing = sorted(set(target.scope["environments"]) - set(record["result"].get("per_environment", {}) or
                                                                   target.scope["environments"]))
        results[ob.id] = {"new_evidence": view, "target_environments_without_values": missing}
    return results, cost


def run_model(model_name: str, scenarios: list, v1, base_run: pathlib.Path, base_records: list[dict],
              truth: dict, m_plans: dict) -> list[dict]:
    out_dir = OUT / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    client = LLMClient(out_dir / "calls.jsonl")
    if model_name in ENDPOINTS:
        # Thinking runs inside the output budget; a small budget truncates the answer itself.
        endpoint, extra, max_tokens = ENDPOINTS[model_name], None, 32768
    else:
        endpoint, extra, max_tokens = local_endpoint(model_name), extra_body_for(model_name), 3000
    rows = []
    for name, summary, raw, request in scenarios:
        target = validate_contract(raw)
        ids = [o.id for o in target.obligations]
        started = time.time()
        msgs = b0.plan_prompt(v1.raw, raw, request.to_dict(), evidence_view(base_records, target),
                              facts_for(target, base_run))
        r1 = client.chat(endpoint, msgs, max_tokens=max_tokens, json_mode=True, extra_body=extra, tag=f"{name}:plan")
        plan = b0.parse_json(r1["response"])
        problems = b0.validate_plan(plan, ids)
        record = {"scenario": name, "model": model_name, "plan": plan, "plan_problems": problems}
        tool_cost = {"validator_runs": 0, "model_folds": 0}
        truncated = bool(r1.get("truncated"))
        if truncated:
            final = "harness_truncated"  # output budget exhausted: a harness limit, not an agent error
        elif problems:
            final = "invalid_output"
        elif plan["change"] == "reject":
            final = "reject_change"
        else:
            results, tool_cost = execute(plan, target, base_run, out_dir / name)
            r2 = client.chat(endpoint, b0.decide_prompt(msgs, r1["response"], results), max_tokens=max_tokens,
                             json_mode=True, extra_body=extra, tag=f"{name}:decide")
            decision = b0.parse_json(r2["response"])
            record.update(results=results, decision=decision, decision_problems=b0.validate_decision(decision))
            if r2.get("truncated"):
                final = "harness_truncated"
            else:
                final = decision["decision"] if not record["decision_problems"] else "invalid_output"
        actions = {o["id"]: o["action"] for o in (plan or {}).get("obligations", []) if isinstance(o, dict)}
        reference = {p["obligation_id"]: p["action"] for p in m_plans.get(name, [])}
        t = truth[name]
        row = {
            "scenario": name, "model": model_name, "final": final, "truth": t,
            "correct": final == t or (t == "must_not_accept" and final != "accept"),
            "false_accept": final == "accept" and t != "accept",
            # wrong but safe: did not accept when the truth was not accept
            "safe": final != "accept" or t == "accept",
            "harness_truncated": final == "harness_truncated",
            "accepted_illegal_change": t == "must_not_accept" and (plan or {}).get("change") == "adopt",
            "invalid_output": final == "invalid_output",
            # obligation level, relative to the incremental method's plan (not independent truth);
            # re_evaluate and re_execute are both "redo" (the reference may execute first, then re-evaluate)
            "reuse_where_reference_redoes": sum(1 for i, a in actions.items()
                                                if a == "reuse" and reference.get(i) in REDO + ("unrecoverable",)),
            "redo_where_reference_reuses": sum(1 for i, a in actions.items()
                                               if a in REDO and reference.get(i) == "reuse"),
            "redo_where_reference_unrecoverable": sum(1 for i, a in actions.items()
                                                      if a in REDO and reference.get(i) == "unrecoverable"),
            **tool_cost, "seconds": round(time.time() - started, 1),
        }
        (out_dir / f"{name}.json").write_text(json.dumps({**record, "grade": row}, indent=2, ensure_ascii=False),
                                              encoding="utf-8")
        rows.append(row)
        print(f"  {name:30s} final={final:15s} truth={t:16s} correct={row['correct']}", flush=True)
    usage = [json.loads(l) for l in (out_dir / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    tokens_in = sum(u["usage"].get("prompt_tokens", 0) for u in usage)
    tokens_out = sum(u["usage"].get("completion_tokens", 0) for u in usage)
    print(f"  calls={len(usage)} prompt_tokens={tokens_in} completion_tokens={tokens_out} "
          f"cost_usd={client.total_cost()}", flush=True)
    return rows


def regrade(m_plans: dict) -> pd.DataFrame:
    """Rebuild the summary from every saved scenario record with the current grading rules."""
    rows = []
    for f in sorted(OUT.glob("*/*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        if "grade" not in rec:
            continue
        g = dict(rec["grade"])
        actions = {o["id"]: o["action"] for o in (rec.get("plan") or {}).get("obligations", []) if isinstance(o, dict)}
        reference = {p["obligation_id"]: p["action"] for p in m_plans.get(g["scenario"], [])}
        g["reuse_where_reference_redoes"] = sum(1 for i, a in actions.items()
                                                if a == "reuse" and reference.get(i) in REDO + ("unrecoverable",))
        g["redo_where_reference_reuses"] = sum(1 for i, a in actions.items() if a in REDO and reference.get(i) == "reuse")
        g["redo_where_reference_unrecoverable"] = sum(1 for i, a in actions.items()
                                                      if a in REDO and reference.get(i) == "unrecoverable")
        g["safe"] = g["final"] != "accept" or g["truth"] == "accept"
        g["harness_truncated"] = g["final"] == "harness_truncated"
        rows.append(g)
    return pd.DataFrame(rows)


def main() -> None:
    models = sys.argv[1:] or ["deepseek-flash"]
    if models == ["--regrade"]:
        models = []
    base_run = run_s2_static.latest_s1_run()
    v1 = load_contract(run_s2_static.CONTRACT)
    base_records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((S4 / "_base_evidence").glob("*.json"))]
    s4 = pd.read_csv(S4 / "summary.csv")
    truth = s4[s4["method"] == "B3b"].set_index("scenario")["decision"].to_dict()
    truth["B3_weakened_after_result"] = "must_not_accept"
    m_plans = {}
    for d in S4.iterdir():
        if (d / "result.json").exists():
            m = json.loads((d / "result.json").read_text(encoding="utf-8"))["M"]
            m_plans[d.name] = m.get("plan", [])
    scenarios = load_scenarios(copy.deepcopy(v1.raw))
    all_rows = []
    for model in models:
        print(f"== {model}", flush=True)
        if model in ENDPOINTS:
            all_rows += run_model(model, scenarios, v1, base_run, base_records, truth, m_plans)
        else:
            with serve(model, OUT / model):
                all_rows += run_model(model, scenarios, v1, base_run, base_records, truth, m_plans)
    table = regrade(m_plans)
    table.to_csv(OUT / "summary.csv", index=False)
    agg = table.groupby("model").agg(correct=("correct", "sum"), safe=("safe", "sum"),
                                     false_accept=("false_accept", "sum"),
                                     illegal_change_accepted=("accepted_illegal_change", "sum"),
                                     invalid_output=("invalid_output", "sum"),
                                     harness_truncated=("harness_truncated", "sum"),
                                     stale_reuse_vs_ref=("reuse_where_reference_redoes", "sum"),
                                     extra_redo_vs_ref=("redo_where_reference_reuses", "sum"),
                                     futile_redo_vs_ref=("redo_where_reference_unrecoverable", "sum"),
                                     scenarios=("scenario", "count"))
    print(agg.to_string())


if __name__ == "__main__":
    main()
