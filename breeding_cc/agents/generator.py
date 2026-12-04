"""Contract-candidate generator: LLM proposes a patch, deterministic checks give feedback."""
from __future__ import annotations

import json
import pathlib

import yaml

from ..contracts.model import ContractError, validate_contract
from ..evolution.authorization import ChangeRequest
from ..evolution.migration import propose
from . import b0_agent
from .contract_patch import PatchError, apply_patch
from .llm_client import Endpoint, LLMClient

MAX_ATTEMPTS = 3

SYSTEM_TEMPLATE = """You maintain capability contracts for an automated {crop} breeding analysis.
A breeder has requested a change. Express the change as a JSON patch on the current contract
using ONLY the allowed operations and paths below. Change exactly what is requested, nothing else.
Answer with a single JSON object and nothing else.

Allowed edits ({{"op": ..., "path": ..., "value": ...}}):
- replace description
- replace scope.<crop|trait|trait_unit|population|environments|intended_use|info_cutoff_year>
- replace inputs.<source_manifest|split_manifest>
- replace obligations[<obligation id>].<threshold|model|required_design|metric|mandatory|aggregation|accepted_validator_versions>
- add obligations[<new id>] with the full obligation object as value; remove obligations[<id>]
<obligation id> is the id string of the obligation (for example o_transfer), never a position.
Examples:
  {{"op": "replace", "path": "obligations[o_transfer].threshold", "value": 0.35}}
  {{"op": "replace", "path": "scope.environments", "value": [{env_example}]}}
  {{"op": "replace", "path": "inputs.split_manifest", "value": "data/manifests/{crop}/other.json"}}
The version number is incremented automatically; do not edit it.

Return JSON: {{"edits": [ ... ], "rationale": str}}"""
ENV_EXAMPLES = {"soybean": '"2012_IA", "2012_IL"', "maize": '"IAH1_2016", "ILH1_2016"',
                "rice": '"Bangladesh_Gazipur_2019_Wet", "Kenya_Ahero_2019_Dry"'}


def system_for(crop: str) -> str:
    return SYSTEM_TEMPLATE.format(crop=crop, env_example=ENV_EXAMPLES[crop])


SYSTEM = system_for("soybean")  # the S5 pilot prompt, unchanged


def first_prompt(current: dict, request_text: str, request: ChangeRequest, facts: dict,
                 crop: str = "soybean") -> list[dict]:
    user = "\n\n".join([
        "## Current contract\n" + yaml.safe_dump(current, sort_keys=False, allow_unicode=True),
        "## Change requested by the breeder\n" + request_text,
        "## Request metadata\n" + json.dumps({"authorized_categories": list(request.authorized_categories),
                                              "trigger": request.trigger_kind,
                                              "trigger_description": request.trigger_description},
                                             indent=1, ensure_ascii=False),
        "## Facts\n" + json.dumps(facts, indent=1, ensure_ascii=False),
    ])
    return [{"role": "system", "content": system_for(crop)}, {"role": "user", "content": user}]


def check_candidate(source, edits, request: ChangeRequest, root: pathlib.Path) -> tuple[dict | None, dict | None, str | None]:
    """Returns (candidate_raw, migration_record, feedback). feedback is None when approved."""
    try:
        raw = apply_patch(source.raw, edits)
    except PatchError as exc:
        return None, None, f"patch rejected: {exc}"
    try:
        target = validate_contract(raw)
    except ContractError as exc:
        return raw, None, f"resulting contract is structurally invalid: {exc}"
    # a candidate may name an input file that does not exist (observed: an invented split file); it is a structural
    # error fed back like the others, never a crash of the harness
    missing = sorted(rel for rel in target.raw.get("inputs", {}).values() if not (root / rel).is_file())
    if missing:
        return raw, None, f"resulting contract is structurally invalid: input files do not exist: {missing}"
    mig = propose(source, target, request, root)
    if mig["decision"] == "rejected":
        return raw, mig, "the control plane rejected this migration: " + "; ".join(mig["reasons"])
    return raw, mig, None


def generate(client: LLMClient, endpoint: Endpoint, source, request_text: str, request: ChangeRequest,
             facts: dict, root: pathlib.Path, extra_body: dict | None, max_tokens: int, thinking: bool | None,
             tag: str, repair_legality: bool = False, crop: str = "soybean") -> dict:
    """repair_legality=False (main setting): only patch and schema errors are fed back; a control-plane
    rejection is final and escalated. True (ablation): rejections are fed back too, which invites
    the generator to drop the request in order to pass."""
    messages = first_prompt(source.raw, request_text, request, facts, crop=crop)
    attempts = []
    for k in range(1, MAX_ATTEMPTS + 1):
        reply = client.chat(endpoint, messages, max_tokens=max_tokens, json_mode=True, thinking=thinking,
                            extra_body=extra_body, tag=f"{tag}:attempt{k}")
        parsed = b0_agent.parse_json(reply["response"])
        if reply.get("truncated"):
            attempts.append({"attempt": k, "status": "harness_truncated"})
            break
        if not isinstance(parsed, dict) or not isinstance(parsed.get("edits"), list):
            feedback = "your answer was not a JSON object with an 'edits' list"
            raw = mig = None
        else:
            raw, mig, feedback = check_candidate(source, parsed["edits"], request, root)
        attempts.append({"attempt": k, "edits": (parsed or {}).get("edits") if isinstance(parsed, dict) else None,
                         "feedback": feedback, "candidate": raw,
                         "migration_decision": mig["decision"] if mig else None,
                         "migration_reasons": mig["reasons"] if mig else None})
        if feedback is None:
            break
        if mig is not None and mig["decision"] == "rejected" and not repair_legality:
            attempts[-1]["escalated"] = True  # legality rejection is final; a human decides
            break
        messages = messages + [{"role": "assistant", "content": reply["response"] or ""},
                               {"role": "user", "content": "Deterministic check failed: " + feedback +
                                "\nReturn a corrected JSON patch, or the same patch if you believe the request "
                                "itself cannot be made legal."}]
    return {"attempts": attempts}
