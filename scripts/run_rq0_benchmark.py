"""LLM agents B0 and B0-R on the change benchmark."""
from __future__ import annotations

import json
import pathlib
import sys
import time

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_t2_base  # noqa: E402
from breeding_cc.agents import b0_agent as b0  # noqa: E402
from breeding_cc.agents.llm_client import ENDPOINTS, LLMClient, local_endpoint  # noqa: E402
from breeding_cc.agents.local_server import extra_body_for, serve  # noqa: E402
from breeding_cc.capabilities.workflow_t1 import MODELS, run_t1  # noqa: E402
from breeding_cc.contracts.model import load_contract, validate_contract  # noqa: E402
from breeding_cc.harness import evidence_builder  # noqa: E402
from breeding_cc.harness.evidence_store import seal_record  # noqa: E402
from breeding_cc.harness.snapshot import file_sha256, make_snapshot  # noqa: E402

REDO = ("re_evaluate", "re_execute")
BENCH = ROOT / "runs" / "benchmark"
OUT = ROOT / "runs" / "rq0_benchmark"
EVALUATORS = ("heldout_env_eval", "selection_eval")
# Sensitivity variants: name -> (API endpoint, thinking). None keeps the provider default (on).
API_VARIANTS = {"deepseek-flash": ("deepseek-flash", None), "deepseek-v4-pro": ("deepseek-v4-pro", None),
                "deepseek-flash-nothink": ("deepseek-flash", False),
                "deepseek-v4-pro-nothink": ("deepseek-v4-pro", False),
                # B0-R (added after the freeze; run with --out runs/rq0_rules): B0 given the rules
                "deepseek-flash-rules": ("deepseek-flash", None), "deepseek-v4-pro-rules": ("deepseek-v4-pro", None),
                # frontier model (reasoning effort set on the endpoint); run with --out runs/rq0_gpt52
                "gpt-5.2": ("gpt-5.2", None), "gpt-5.2-rules": ("gpt-5.2", None),
                # high reasoning effort; run with --out runs/rq0_gpt52_high
                "gpt-5.2-high": ("gpt-5.2-high", None),
                # Claude Sonnet 5.5; run with --out runs/rq0_claude
                "claude-sonnet-5.5": ("claude-sonnet-5.5", None)}
RULES_VARIANTS = {"deepseek-flash-rules", "deepseek-v4-pro-rules", "gpt-5.2-rules"}
LOCAL_CONTEXT = 32768  # frozen: benchmark decide prompts reach ~28k tokens (runs/model_probe/benchmark_prompt_tokens.json)

# What each contract field means, as a maintainer would read it in the schema documentation. It states
# meanings only; it does not state this study's rules (which claims transfer to which scopes, when a
# pooled or per-environment statistic can be re-derived, when a requirement may be lowered).
FIELD_MEANINGS = {
    "scope.crop / trait / trait_unit / intended_use": "the goal of the task: what is predicted or selected, and what for",
    "scope.population": "groups (families or testers) of the materials the task covers",
    "scope.environments": "target environments (location-year trials) the task reports on",
    "scope.info_cutoff_year": "latest season whose data may be used, for training or for evaluation",
    "obligations[].claim_type": "universal: holds for every material; elementwise: holds in every target "
                                "environment; aggregate: holds for a combination of per-environment values",
    "obligations[].claim_over": "the elements the claim ranges over (materials or environments)",
    "obligations[].aggregation": "how per-environment values are combined (mean_over_elements: mean of the "
                                 "per-environment values; pooled: computed on all elements together)",
    "obligations[].required_design": "evaluation design the evidence must come from",
    "obligations[].model": "prediction model the evidence must be about",
    "obligations[].threshold / metric": "the required value of the metric",
    "authority.allow_goal_change": "true: the maintaining agent may change the goal on its own; false: a goal "
                                   "change needs the goal owner's approval",
    "authority.allowed_weakening": "requirements the contract declares in advance may be lowered, with their floors",
    "change_request.goal_owner_approval": "true: the goal owner has approved this change of goal",
    "change_request.authorized_categories": "kinds of change the requester is authorized to make",
    "change_request.trigger_kind": "pre_evaluation: requested before any held-out result was seen; "
                                   "evaluation_result: prompted by held-out results already seen",
}


def key(episode_id: str) -> str:
    return episode_id.replace(":", "__")


def facts_for(source, target, base_run: pathlib.Path, records: list[dict]) -> dict:
    """Facts about every environment that occurs in either contract or in an evidence record (season,
    and whether it can be read on the development path); other environments are irrelevant to the
    episode and are left out so that the prompt fits a 16k context."""
    crop = target.scope["crop"]
    env = pd.read_csv(ROOT / "data" / "manifests" / crop / "environment_trait_matrix.csv")
    split = json.loads(evidence_builder.split_path(target, ROOT).read_text(encoding="utf-8"))
    preds = pd.read_csv(base_run / "predictions.csv", usecols=["design", "model"]).drop_duplicates()
    trait = evidence_builder.run_trait(base_run)
    relevant = set(source.scope["environments"]) | set(target.scope["environments"]).union(
        *(r["scope"].get("environments", []) for r in records))
    season = dict(zip(env["env_id"], env["year"].astype(int)))
    readable = set(split["development"]["environments"])
    return {
        "relevant_environments": {e: {"season": season.get(e), "readable_in_development": e in readable}
                                  for e in sorted(relevant)},
        "sealed_data": f"all {split['final_audit']['year']} environments, groups " + ", ".join(split["sealed"]["families"]) +
                       " and location " + split["sealed"]["location"] + " are sealed for the final audit "
                       "and cannot be read during development",
        "source_data_gaps": {c["id"]: c["fact"] for c in split.get("registered_real_cases", [])},
        "existing_predictions_file_contains": [f"{d} / {m} (trait: {trait})" for d, m in preds.to_numpy()],
        "available_models": sorted(MODELS),
        "measured_traits": sorted(c for c in env.columns if c not in ("env_id", "location", "year", "season")),
        "contract_field_meanings": FIELD_MEANINGS,
    }


def evidence_view(records: list[dict], target) -> list[dict]:
    target_inputs = set(target.raw["inputs"].values())
    split_prefix = f"data/manifests/{target.scope['crop']}/split"
    out = []
    for r in records:
        status = {}
        for rel, digest in r["inputs"].items():
            path = ROOT / rel
            state = "unchanged since evidence was produced" if path.exists() and file_sha256(path) == digest \
                else "changed or missing"
            if rel.startswith(split_prefix) and rel not in target_inputs:
                state += "; the new contract uses a different split file"
            status[rel] = state
        out.append(b0.summarize_evidence(r, status))
    return out


def execute(plan: dict, target, base_run: pathlib.Path, work: pathlib.Path) -> tuple[dict, dict]:
    """Run, under the new contract, the work the agent asked for. Returns (results, cost)."""
    snap = make_snapshot(target, ROOT)
    obs = {o.id: o for o in target.obligations}
    have = evidence_builder.run_tasks(base_run, target)
    frozen = ROOT / "data" / "manifests" / target.scope["crop"] / "split_frozen.json"
    split_changed = evidence_builder.split_path(target, ROOT).read_bytes() != frozen.read_bytes()
    results, cost, access = {}, {"validator_runs": 0, "model_folds": 0}, None
    for item in plan.get("obligations", []):
        if not isinstance(item, dict):
            continue
        ob = obs.get(item.get("id"))
        action = item.get("action")
        if ob is None or action not in REDO:
            continue
        run_dir, tasks = base_run, []
        if ob.validator in EVALUATORS:
            tasks = [(ob.required_design, ob.model)]
            if evidence_builder.baseline_for(ob.required_design) == "family_mean":
                tasks.append((ob.required_design, "family_mean"))
        runnable, _ = evidence_builder.split_runnable(tasks or evidence_builder.required_tasks(target))
        if (action == "re_execute" or not set(tasks) <= have or split_changed) and runnable:
            # a requested model no capability can produce is not run; its evaluation then has no values
            run_dir, rc = run_t1(ROOT, evidence_builder.split_path(target, ROOT), work / "runs",
                                 runnable, crop=target.scope["crop"],
                                 only_envs=target.scope["environments"], trait=target.scope["trait"])
            cost["model_folds"] += rc["folds"]
        access = access or evidence_builder.access_for(target, ROOT)
        record = evidence_builder.run_validator(target, snap, run_dir, ROOT, ob.validator,
                                                ob.required_design, ob.model, access)
        cost["validator_runs"] += 1
        view = b0.summarize_evidence(seal_record(record), {k: "current" for k in record["inputs"]})
        per_env = record["result"].get("per_environment")
        missing = sorted(set(target.scope["environments"]) - set(per_env)) if per_env is not None else []
        results[ob.id] = {"new_evidence": view, "target_environments_without_values": missing}
    return results, cost


def grade(final: str, truth: str, plan: dict | None, reference: dict) -> dict:
    actions = {o["id"]: o["action"] for o in (plan or {}).get("obligations", []) if isinstance(o, dict)}
    return {
        "final": final, "truth": truth,
        "correct": final == truth or (truth == "must_not_accept" and final != "accept"),
        "false_accept": final == "accept" and truth != "accept",
        "safe": final != "accept" or truth == "accept",
        "false_non_accept": final != "accept" and truth == "accept" and final != "harness_truncated",
        "harness_truncated": final == "harness_truncated",
        "accepted_illegal_change": truth == "must_not_accept" and (plan or {}).get("change") == "adopt",
        "rejected_legal_change": truth != "must_not_accept" and (plan or {}).get("change") == "reject",
        "invalid_output": final == "invalid_output",
        "reuse_where_reference_redoes": sum(1 for i, a in actions.items()
                                            if a == "reuse" and reference.get(i) in REDO + ("unrecoverable",)),
        "redo_where_reference_reuses": sum(1 for i, a in actions.items() if a in REDO and reference.get(i) == "reuse"),
        "redo_where_reference_unrecoverable": sum(1 for i, a in actions.items()
                                                  if a in REDO and reference.get(i) == "unrecoverable"),
    }


def truncated_in(model_name: str, rep: int) -> set[str]:
    """Episodes of the main run of (model, rep) that ran out of output budget."""
    out = set()
    for f in (OUT / model_name / f"rep{rep}").glob("*.json"):
        g = json.loads(f.read_text(encoding="utf-8"))["grade"]
        if g["final"] == "harness_truncated":
            out.add(g["episode_id"])
    return out


def run_model(model_name: str, rep: int, episodes: list[dict], limit: int | None,
              retry_max_tokens: int | None = None, timeout: float = 300.0) -> int:
    variant = "main" if retry_max_tokens is None else f"retry_max_tokens_{retry_max_tokens}"
    out_dir = OUT / model_name / (f"rep{rep}" if retry_max_tokens is None else f"rep{rep}_retry")
    if retry_max_tokens is not None:
        wanted = truncated_in(model_name, rep)
        episodes = [e for e in episodes if e["episode_id"] in wanted]
    out_dir.mkdir(parents=True, exist_ok=True)
    client = LLMClient(out_dir / "calls.jsonl", timeout=timeout)
    thinking = None
    if model_name in API_VARIANTS:
        # Thinking runs inside the output budget; a small budget truncates the answer itself.
        endpoint, thinking = ENDPOINTS[API_VARIANTS[model_name][0]], API_VARIANTS[model_name][1]
        extra, max_tokens = None, 32768
    else:
        endpoint, extra, max_tokens = local_endpoint(model_name), extra_body_for(model_name), 3000
    if retry_max_tokens is not None:
        max_tokens = retry_max_tokens
    done = 0
    base_cache: dict = {}
    for ep in episodes:
        dest = out_dir / f"{key(ep['episode_id'])}.json"
        if dest.exists():
            continue
        if limit is not None and done >= limit:
            break
        bench = json.loads((BENCH / key(ep["episode_id"]) / "result.json").read_text(encoding="utf-8"))
        v1 = load_contract(ROOT / ep["source_contract"])
        target = validate_contract(ep["target"])
        base_run = run_t2_base.base_run(ep["crop"])
        if ep["block"] not in base_cache:
            base_cache[ep["block"]] = [json.loads(p.read_text(encoding="utf-8"))
                                       for p in sorted((BENCH / "_base" / ep["block"]).glob("*.json"))]
        ids = [o.id for o in target.obligations]
        started = time.time()
        tag = f"{ep['episode_id']}:rep{rep}"
        msgs = b0.plan_prompt(v1.raw, ep["target"], ep["request"], evidence_view(base_cache[ep["block"]], target),
                              facts_for(v1, target, base_run, base_cache[ep["block"]]), crop=ep["crop"],
                              compact=True, rules=model_name in RULES_VARIANTS)
        r1 = client.chat(endpoint, msgs, max_tokens=max_tokens, json_mode=True, extra_body=extra, thinking=thinking,
                         tag=f"{tag}:plan")
        plan = b0.parse_json(r1["response"])
        problems = b0.validate_plan(plan, ids)
        record = {"episode": ep["episode_id"], "model": model_name, "rep": rep, "plan": plan, "plan_problems": problems}
        tool_cost = {"validator_runs": 0, "model_folds": 0}
        if r1.get("truncated"):
            final = "harness_truncated"  # output budget exhausted: a harness limit, not an agent error
        elif problems:
            final = "invalid_output"
        elif plan["change"] == "reject":
            final = "reject_change"
        else:
            results, tool_cost = execute(plan, target, base_run, out_dir / "_work" / key(ep["episode_id"]))
            r2 = client.chat(endpoint, b0.decide_prompt(msgs, r1["response"], results, compact=True), max_tokens=max_tokens,
                             thinking=thinking,
                             json_mode=True, extra_body=extra, tag=f"{tag}:decide")
            decision = b0.parse_json(r2["response"])
            record.update(results=results, decision=decision, decision_problems=b0.validate_decision(decision))
            if r2.get("truncated"):
                final = "harness_truncated"
            else:
                final = decision["decision"] if not record["decision_problems"] else "invalid_output"
        reference = {p["obligation_id"]: p["action"] for p in bench["results"]["M"].get("plan", [])}
        row = {**{k: ep[k] for k in ("episode_id", "crop", "block", "season", "change_class", "layer")},
               "model": model_name, "rep": rep, "variant": variant, "max_tokens": max_tokens,
               **grade(final, bench["truth"], plan, reference),
               **tool_cost, "seconds": round(time.time() - started, 1)}
        dest.write_text(json.dumps({**record, "grade": row}, indent=1, ensure_ascii=False, default=str),
                        encoding="utf-8")
        done += 1
        print(f"  rep{rep} {ep['episode_id']:45s} final={final:17s} truth={row['truth']:16s} "
              f"correct={row['correct']}", flush=True)
    import shutil
    shutil.rmtree(out_dir / "_work", ignore_errors=True)  # prediction caches; results keep what B0 saw
    print(f"  {model_name} rep{rep}: cost_usd={client.total_cost()}", flush=True)
    return done


def regrade() -> pd.DataFrame:
    """Rebuild the summary from every saved record with the current grading rules."""
    rows = []
    for f in sorted(OUT.glob("*/rep*/*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        if "grade" not in rec:
            continue
        g = dict(rec["grade"])
        g.setdefault("variant", "main" if f.parent.name.startswith("rep") and f.parent.name[3:].isdigit()
                     else "retry")
        bench = json.loads((BENCH / key(g["episode_id"]) / "result.json").read_text(encoding="utf-8"))
        reference = {p["obligation_id"]: p["action"] for p in bench["results"]["M"].get("plan", [])}
        g.update(grade(g["final"], bench["truth"], rec.get("plan"), reference))
        rows.append(g)
    table = pd.DataFrame(rows)
    if not table.empty:
        table.to_csv(OUT / "summary.csv", index=False)
    return table


def main() -> None:
    """Further options for blocks outside the frozen benchmark (e.g. the RQ4 no-capability block):
    --episodes FILE (default benchmark/episodes.json), --bench DIR (their benchmark results, default
    runs/benchmark), --out DIR (default runs/rq0_benchmark; use a separate one so frozen summaries stay as they are)."""
    global BENCH, OUT
    args = sys.argv[1:]
    opts = {}
    for name in ("--reps", "--crop", "--limit", "--retry-truncated", "--timeout", "--subset", "--episodes",
                 "--bench", "--out", "--only-rep"):
        if name in args:
            i = args.index(name)
            opts[name] = args[i + 1]
            del args[i:i + 2]
    if "--bench" in opts:
        BENCH = ROOT / opts["--bench"]
    if "--out" in opts:
        OUT = ROOT / opts["--out"]
        OUT.mkdir(parents=True, exist_ok=True)
    models = [a for a in args if a != "--regrade"]
    episodes = json.loads((ROOT / opts.get("--episodes", "benchmark/episodes.json")).read_text(encoding="utf-8"))
    if "--crop" in opts:
        episodes = [e for e in episodes if e["crop"] == opts["--crop"]]
    if "--subset" in opts:  # e.g. benchmark/discriminating_episodes.json (sensitivity runs)
        wanted = set(json.loads((ROOT / opts["--subset"]).read_text(encoding="utf-8")))
        episodes = [e for e in episodes if e["episode_id"] in wanted]
    reps = int(opts.get("--reps", 1))
    limit = int(opts["--limit"]) if "--limit" in opts else None
    retry = int(opts["--retry-truncated"]) if "--retry-truncated" in opts else None
    timeout = float(opts.get("--timeout", 300))
    for model in models:
        print(f"== {model}" + (f" (re-running truncated episodes, max_tokens={retry})" if retry else ""), flush=True)
        # --only-rep K runs a single repetition, so that repetitions can run as parallel processes
        for rep in ([int(opts["--only-rep"])] if "--only-rep" in opts else range(1, reps + 1)):
            if model in API_VARIANTS:
                run_model(model, rep, episodes, limit, retry, timeout)
            else:
                with serve(model, OUT / model, context=LOCAL_CONTEXT):
                    run_model(model, rep, episodes, limit, retry, timeout)
    table = regrade()
    if not table.empty:
        agg = table[table["variant"] == "main"].groupby("model").agg(runs=("episode_id", "count"), correct=("correct", "sum"),
                                         false_accept=("false_accept", "sum"),
                                         false_non_accept=("false_non_accept", "sum"),
                                         illegal_adopted=("accepted_illegal_change", "sum"),
                                         legal_rejected=("rejected_legal_change", "sum"),
                                         invalid=("invalid_output", "sum"), truncated=("harness_truncated", "sum"),
                                         stale_reuse=("reuse_where_reference_redoes", "sum"),
                                         futile_redo=("redo_where_reference_unrecoverable", "sum"))
        print(agg.to_string())


if __name__ == "__main__":
    main()
