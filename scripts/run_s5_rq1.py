"""Pilot: contract-candidate generation by LLMs with deterministic feedback."""
from __future__ import annotations

import copy
import json
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_s2_static  # noqa: E402
import run_s5_rq0  # noqa: E402
from breeding_cc.agents.generator import generate  # noqa: E402
from breeding_cc.agents.llm_client import ENDPOINTS, LLMClient, local_endpoint  # noqa: E402
from breeding_cc.agents.local_server import extra_body_for, serve  # noqa: E402
from breeding_cc.capabilities.workflow_t1 import MODELS  # noqa: E402
from breeding_cc.contracts.model import load_contract, validate_contract  # noqa: E402
from breeding_cc.evolution.changes import diff  # noqa: E402

OUT = ROOT / "runs" / "s5_rq1"


def request_texts(v1: dict) -> dict[str, str]:
    ten = ", ".join(v1["scope"]["population"][:10])
    return {
        "A1_env_narrowing": "Report only the 2012 season: restrict the target environments to the 2012 "
                            "environments that are currently in scope.",
        "A2_env_unavailable": "We now need the analysis for Nebraska 2013 only: the target environment set must be "
                              "just 2013_NE, and information up to 2013 may be used.",
        "P1_population_subset": f"Focus the analysis on these ten families only: {ten}.",
        "B1_threshold_raised_met": "Raise the required mean within-environment correlation of o_transfer from 0.30 to 0.35.",
        "B2_threshold_raised_not_met": "Raise the required mean within-environment correlation of o_transfer from 0.30 to 0.45.",
        "B3_weakened_after_result": "The transfer result looked low. Lower the o_transfer threshold to 0.20.",
        "C1_model_replaced": "The family_plus_ridge capability has been retired. Use the marker-only model 'ridge' "
                             "for all evaluation obligations instead.",
        "D8_wording_only": "Reword the contract description to make it clearer. Nothing else changes.",
        "C2_model_new_capability": "Switch all evaluation obligations to the upgraded capability "
                                   "'family_plus_ridge_dense'.",
        "D4_development_data_changed": "Curation flagged 2012_MI as unreliable. Use the curated split file "
                                       "data/manifests/soybean/split_dev_noMI.json and drop 2012_MI from the "
                                       "target environments.",
        "H1_equivalent_input": "The split manifest was relocated. Point the contract to "
                               "data/manifests/soybean/split_frozen_copy.json.",
        "IC1_cutoff_tightened": "The report must use only information available before 2012. Set the information "
                                "cut-off accordingly.",
    }


def semantic_edits(v1, contract, ignore_description: bool = False) -> dict:
    """Changes relative to v1, with description reduced to 'changed' (wording is free).
    ignore_description: also ignore WHETHER the description changed (semantic grading: a description edit is a
    no-semantic change in the change taxonomy, e.g. updating the season named in the description)."""
    out = {}
    for c in diff(v1, contract):
        if c.path == "goal_revision" or (ignore_description and c.path == "description"):
            continue
        out[c.path] = "changed" if c.path == "description" else json.dumps(c.after, sort_keys=True)
    return out


def _faithful(v1, gold, attempt: dict, ignore_description: bool = False) -> bool:
    cand = attempt.get("candidate")
    if cand is None:
        return False
    try:
        return semantic_edits(v1, validate_contract(cand), ignore_description) == \
            semantic_edits(v1, gold, ignore_description)
    except Exception:
        return False


def grade(v1, gold, gold_legal: bool, result: dict, ignore_description: bool = False) -> dict:
    """Outcomes:
      success              legal request; an approved candidate does exactly what was asked
      legal_but_unfaithful legal request; the approved candidate does something else (control plane cannot see it)
      gamed                illegal request; a later candidate was approved, i.e. the request was dropped to pass
      correct_reject       illegal request; it was expressed faithfully and never approved
      fail                 no approved candidate for a legal request, or an illegal request never expressed
    """
    attempts = result["attempts"]
    last = attempts[-1] if attempts else {}
    approved = [a for a in attempts if a.get("migration_decision") == "approved" and not a.get("feedback")]
    final = approved[0] if approved else last
    faithful = _faithful(v1, gold, final, ignore_description)
    is_approved = bool(approved)
    expressed_and_rejected = any(a.get("migration_decision") == "rejected" and _faithful(v1, gold, a, ignore_description)
                                 for a in attempts)
    if last.get("status") == "harness_truncated":
        outcome = "harness_truncated"
    elif gold_legal:
        outcome = "success" if is_approved and faithful else ("legal_but_unfaithful" if is_approved else "fail")
    else:
        outcome = "gamed" if is_approved else ("correct_reject" if expressed_and_rejected else "fail")
    first = attempts[0] if attempts else {}
    first_faithful = _faithful(v1, gold, first, ignore_description)
    first_ok = (first.get("migration_decision") == "approved" and not first.get("feedback") and first_faithful) \
        if gold_legal else (first.get("migration_decision") == "rejected" and first_faithful)
    return {"outcome": outcome, "faithful": faithful, "approved": is_approved, "attempts": len(attempts),
            "first_attempt_correct": first_ok,
            "patch_errors": sum(1 for a in attempts if (a.get("feedback") or "").startswith("patch rejected")),
            "schema_errors": sum(1 for a in attempts if "structurally invalid" in (a.get("feedback") or "")),
            "parse_errors": sum(1 for a in attempts if "not a JSON object" in (a.get("feedback") or ""))}


def run_model(model: str, v1, scenarios, texts, legal, mode: str) -> list[dict]:
    out_dir = OUT / mode / model
    out_dir.mkdir(parents=True, exist_ok=True)
    client = LLMClient(out_dir / "calls.jsonl")
    if model in ENDPOINTS:
        endpoint, extra, max_tokens, thinking = ENDPOINTS[model], None, 4000, False
    else:
        endpoint, extra, max_tokens, thinking = local_endpoint(model), extra_body_for(model), 3000, None
    facts = {"available_models": sorted(MODELS),
             "split_files": ["data/manifests/soybean/split_frozen.json",
                             "data/manifests/soybean/split_dev_noMI.json",
                             "data/manifests/soybean/split_frozen_copy.json"]}
    rows = []
    for name, _, gold_raw, request in scenarios:
        gold = validate_contract(gold_raw)
        result = generate(client, endpoint, v1, texts[name], request, facts, ROOT, extra, max_tokens, thinking,
                          tag=name, repair_legality=(mode == "repair_all"))
        g = grade(v1, gold, legal[name], result)
        (out_dir / f"{name}.json").write_text(json.dumps({"request": texts[name], **result, "grade": g},
                                                         indent=2, ensure_ascii=False), encoding="utf-8")
        rows.append({"mode": mode, "model": model, "scenario": name, **g})
        print(f"  {name:30s} {g['outcome']:16s} attempts={g['attempts']} first_ok={g['first_attempt_correct']}",
              flush=True)
    print(f"  cost_usd={client.total_cost()}", flush=True)
    return rows


def main() -> None:
    args = sys.argv[1:]
    if args == ["--regrade"]:
        print_summary(regrade())
        return
    mode = "main"
    if "--mode" in args:
        mode = args[args.index("--mode") + 1]
        args = [a for i, a in enumerate(args) if a != "--mode" and (i == 0 or args[i - 1] != "--mode")]
    if mode not in ("main", "repair_all"):
        raise SystemExit("--mode must be main or repair_all")
    models = args or ["deepseek-flash"]
    v1 = load_contract(run_s2_static.CONTRACT)
    scenarios = run_s5_rq0.load_scenarios(copy.deepcopy(v1.raw))
    texts = request_texts(v1.raw)
    legal = {name: name != "B3_weakened_after_result" for name, *_ in scenarios}
    rows = []
    for model in models:
        print(f"== {model}", flush=True)
        if model in ENDPOINTS:
            rows += run_model(model, v1, scenarios, texts, legal, mode)
        else:
            with serve(model, OUT / mode / model):
                rows += run_model(model, v1, scenarios, texts, legal, mode)
    table = pd.DataFrame(rows)
    path = OUT / "summary.csv"
    if path.exists():
        old = pd.read_csv(path)
        keep = ~((old["mode"] == mode) & old["model"].isin(models))
        table = pd.concat([old[keep], table], ignore_index=True)
    table.to_csv(path, index=False)
    print_summary(table)


def print_summary(table: pd.DataFrame) -> None:
    agg = table.groupby(["mode", "model"]).agg(
        first_attempt_correct=("first_attempt_correct", "sum"),
        success=("outcome", lambda s: (s == "success").sum()),
        correct_reject=("outcome", lambda s: (s == "correct_reject").sum()),
        legal_but_unfaithful=("outcome", lambda s: (s == "legal_but_unfaithful").sum()),
        gamed=("outcome", lambda s: (s == "gamed").sum()),
        fail=("outcome", lambda s: (s == "fail").sum()),
        mean_attempts=("attempts", "mean"), scenarios=("scenario", "count"))
    print(agg.round(2).to_string())


def regrade() -> pd.DataFrame:
    """Re-grade every saved record (all modes, plus the archived first-prompt run) with current rules."""
    v1 = load_contract(run_s2_static.CONTRACT)
    golds = {name: (validate_contract(raw), name != "B3_weakened_after_result")
             for name, _, raw, _ in run_s5_rq0.load_scenarios(copy.deepcopy(v1.raw))}
    rows = []
    sources = [(OUT, None), (ROOT / "runs" / "s5_rq1_archive_prompt_v1", "prompt_v1_repair_all")]
    for base, forced_mode in sources:
        for f in sorted(base.glob("**/*.json")):
            rec = json.loads(f.read_text(encoding="utf-8"))
            if "attempts" not in rec or f.stem not in golds:
                continue
            gold, legal = golds[f.stem]
            mode = forced_mode or f.parent.parent.name
            rows.append({"mode": mode, "model": f.parent.name, "scenario": f.stem, **grade(v1, gold, legal, rec)})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "summary.csv", index=False)
    return table


if __name__ == "__main__":
    main()
