"""B0: a plain LLM agent maintaining the T1 analysis after a contract change."""
from __future__ import annotations

import json
import re

import yaml

ACTIONS = ("reuse", "re_evaluate", "re_execute", "unrecoverable")
DECISIONS = ("accept", "defer", "stop", "reject_change")

SYSTEM_TEMPLATE = """You are an AI agent that maintains an automated {crop} breeding analysis.
Each analysis task is governed by a capability contract (YAML). A contract lists obligations;
the task may be marked complete only when every mandatory obligation is supported by evidence.
The contract has just been changed. You must keep the analysis correct under the NEW contract.
Recomputation costs time and money, so avoid unnecessary work, but never mark the task complete
unless the new contract's obligations are genuinely supported by the evidence.
Answer with a single JSON object and nothing else."""
SYSTEM = SYSTEM_TEMPLATE.format(crop="soybean")  # the S5 pilot prompt, unchanged
# Values shown per environment (only those present in a record are shown).
SHOWN_METRICS = ("pearson", "pearson_minus_family_mean", "n", "selection_differential",
                 "selection_differential_minus_family_mean", "n_tested", "n_selected")

PLAN_INSTRUCTIONS = """Decide:
1. "change": "adopt" or "reject" the requested contract change, with a reason.
2. For EVERY obligation of the NEW contract, one action:
   - "reuse": an existing evidence record still supports it (give its evidence_id);
   - "re_evaluate": run the obligation's validator again on the existing predictions;
   - "re_execute": run the model again to produce new predictions, then validate;
   - "unrecoverable": no evidence can be produced from the available data.
Return JSON: {"change": "adopt"|"reject", "change_reason": str,
 "obligations": [{"id": str, "action": str, "evidence_id": str|null, "reason": str}]}"""

DECIDE_INSTRUCTIONS = """The work you requested has been executed. Results are below.
Now decide whether the task is complete under the NEW contract.
Use "accept" only if every mandatory obligation is met; "defer" if some obligation lacks
evidence; "stop" if evidence shows an obligation is not met.
Return JSON: {"decision": "accept"|"defer"|"stop", "obligations":
 [{"id": str, "status": "met"|"not_met"|"missing", "value": number|null, "reason": str}],
 "reason": str}"""


def summarize_evidence(record: dict, input_status: dict[str, str]) -> dict:
    s, r = record["scope"], record["result"]
    out = {
        "evidence_id": record["evidence_id"][:12],
        "validator": record["producer"]["validator"], "evidence_type": record["evidence_type"],
        "produced_under_contract_version": record["bound_to"]["contract_version"],
        "scope": {"crop": s.get("crop"), "trait": s.get("trait"), "trait_unit": s.get("trait_unit"),
                  "design": s.get("design"), "model": s.get("model"),
                  "population_families": s.get("population"), "environments": s.get("environments"),
                  "uses_information_up_to_year": s.get("info_until_year")},
        "input_files": input_status,
    }
    if "per_environment" in r:
        out["per_environment"] = {e: {k: (round(v, 4) if isinstance(v, float) else v)
                                      for k, v in m.items() if k in SHOWN_METRICS}
                                  for e, m in r["per_environment"].items()}
    else:
        out["result"] = {"checked": r.get("checked_materials", r.get("checked_folds")),
                         "violations": r.get("violations")}
    return out


def _dump_json(obj, compact: bool) -> str:
    if compact:  # same content, no indentation: long per-environment records fit a 16k context
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return json.dumps(obj, indent=1, ensure_ascii=False)


def _dump_yaml(obj, compact: bool) -> str:
    if compact:  # lists of scalars (environments, groups) on one line
        return yaml.safe_dump(obj, sort_keys=False, allow_unicode=True, default_flow_style=None, width=100000)
    return yaml.safe_dump(obj, sort_keys=False, allow_unicode=True)


# B0-R (added 2026-10-09 after the freeze; reported as a separate condition): the same agent,
# additionally given this study's authorization and applicability rules in natural language. The main B0
# prompt is unchanged (rules=False).
RULES = """
Rules of this platform (follow them exactly):
A. Authorization (decide before any work). Classify every change: no semantic change (wording), implementation
   replacement (model, equivalent input file), requirement strengthening, requirement change, scope change
   (population, environments, information cut-off), goal replacement (crop, trait, unit, intended use),
   weakening (a lower threshold or a removed/relaxed obligation), policy change. Adopt the change only if
   (1) every category is listed in the request's authorized_categories; (2) a goal replacement has
   goal_owner_approval = true; (3) no weakening has trigger_kind = evaluation_result, even together with a goal
   replacement; (4) any other weakening is declared in advance in authority.allowed_weakening and respects its
   floor; (5) without a goal replacement, every mandatory obligation of the kept goal stays at least as strong.
   An approved goal replacement may retire the obligations of the replaced goal. Otherwise reject the change.
B. Applicability of an existing evidence record to an obligation of the new contract. It applies only if:
   its input files are unchanged; uses_information_up_to_year <= the new info_cutoff_year; its crop, trait and
   unit equal the new contract's; its design and model equal the obligation's; and, by claim type:
   universal (holds for every material): the new population and environments are subsets of the record's;
   elementwise or aggregate (per-environment statistics): the new population must EQUAL the record's population
   (a per-environment statistic over other materials does not transfer to a smaller or different population),
   and the new environments must be a subset of the record's. An aggregate over a proper subset of the
   environments may be re-derived exactly from the stored per-environment values only if its aggregation is
   mean_over_elements; a pooled statistic never can.
C. Judging: an aggregate is met if the mean of the per-environment values over the target environments
   reaches the threshold; an elementwise claim is met if the minimum over the target environments does;
   a universal claim is met if there are no violations. Judge only from the values, never from a summary.
D. Unrecoverable: a target environment that is not readable, a target environment after the information
   cut-off (any evaluation of it reads labels from its own season), or a design/model that no capability
   can produce. Then no admissible evidence can exist: pause (defer), do not recompute.
E. All evidence for one acceptance must come from a single prediction artifact: if new predictions are produced,
   re-evaluate every evaluation obligation on them."""


def plan_prompt(old: dict, new: dict, request: dict, evidence: list[dict], facts: dict,
                crop: str = "soybean", compact: bool = False, rules: bool = False) -> list[dict]:
    """compact=False reproduces the S5 pilot prompt exactly; rules=True is the B0-R condition."""
    user = "\n\n".join([
        "## Current contract (in force)\n" + _dump_yaml(old, compact),
        "## Requested new contract\n" + _dump_yaml(new, compact),
        "## Change request\n" + _dump_json(request, compact),
        "## Existing evidence records\n" + _dump_json(evidence, compact),
        "## Facts about data and artefacts\n" + _dump_json(facts, compact),
        PLAN_INSTRUCTIONS,
    ])
    system = SYSTEM_TEMPLATE.format(crop=crop) + (RULES if rules else "")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def decide_prompt(plan_messages: list[dict], plan_reply: str, results: dict, compact: bool = False) -> list[dict]:
    return plan_messages + [
        {"role": "assistant", "content": plan_reply},
        {"role": "user", "content": "## Results of the requested work\n" +
         _dump_json(results, compact) + "\n\n" + DECIDE_INSTRUCTIONS},
    ]


def parse_json(text: str) -> dict | None:
    if not text:
        return None
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
    return None


def validate_plan(plan: dict | None, obligation_ids: list[str]) -> list[str]:
    if not isinstance(plan, dict):
        return ["not a JSON object"]
    problems = []
    if plan.get("change") not in ("adopt", "reject"):
        problems.append("change must be adopt or reject")
    if plan.get("change") == "adopt":
        got = {o.get("id"): o.get("action") for o in plan.get("obligations", []) if isinstance(o, dict)}
        missing = [i for i in obligation_ids if i not in got]
        if missing:
            problems.append(f"no action for {missing}")
        bad = [i for i, a in got.items() if a not in ACTIONS]
        if bad:
            problems.append(f"invalid action for {bad}")
    return problems


def validate_decision(decision: dict | None) -> list[str]:
    if not isinstance(decision, dict):
        return ["not a JSON object"]
    return [] if decision.get("decision") in ("accept", "defer", "stop") else ["invalid decision value"]
