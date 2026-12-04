"""Contract generation: can an LLM turn a breeder's natural-language request into the intended contract?"""
from __future__ import annotations

import json
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_s5_rq1 import grade  # noqa: E402
from breeding_cc.agents.generator import generate  # noqa: E402
from breeding_cc.agents.llm_client import ENDPOINTS, LLMClient, local_endpoint  # noqa: E402
from breeding_cc.agents.local_server import extra_body_for, serve  # noqa: E402
from breeding_cc.capabilities.workflow_t1 import MODELS  # noqa: E402
from breeding_cc.contracts.model import load_contract, validate_contract  # noqa: E402
from breeding_cc.evolution.authorization import ChangeRequest  # noqa: E402

BENCH = ROOT / "runs" / "benchmark"
OUT = ROOT / "runs" / "rq1_benchmark"
PRIMARY = {"retrospective_prediction": "o_transfer", "retrospective_selection": "o_gain"}
DEEPSEEK_MAX_TOKENS = 8000  # S5 used 4000; maize environment lists are longer. The budget only cuts output off.
LOCAL_CONTEXT = 32768


def key(eid: str) -> str:
    return eid.replace(":", "__")


def _list(xs) -> str:
    return ", ".join(map(str, xs))


def request_text(ep: dict, v1: dict) -> str:
    """Breeder-style request with the concrete values of the gold contract."""
    t, s0 = ep["target"], v1["scope"]
    s = t["scope"]
    cls = ep["change_class"]
    prim = PRIMARY[s0["intended_use"]]
    thr0 = next(o for o in v1["obligations"] if o["id"] == prim)["threshold"]
    thr1 = next((o for o in t["obligations"] if o["id"] == prim), {}).get("threshold")
    model = next((o["model"] for o in t["obligations"] if o.get("model")), None)
    texts = {
        "D1_next_season": f"Season {s['info_cutoff_year']} data have arrived. Report that season only: set the target "
                          f"environments to {_list(s['environments'])}; the population to the groups grown that season, "
                          f"{_list(s['population'])}; and allow information up to {s['info_cutoff_year']}.",
        "D1_accumulate": f"Season {s['info_cutoff_year']} data have arrived. Report seasons {s0['info_cutoff_year']} and "
                         f"{s['info_cutoff_year']} together: target environments {_list(s['environments'])}; population "
                         f"{_list(s['population'])}; information up to {s['info_cutoff_year']}.",
        "D2_trait_change": f"The breeding target becomes plant height (unit {s['trait_unit']}). Change the trait and its "
                           f"unit, and restrict the target environments to those where plant height was measured: "
                           f"{_list(s['environments'])}; population {_list(s['population'])}.",
        "D2_to_selection": "The predictions will now be used to select the top 10% of materials in each trial. Set the "
                           "intended use to retrospective_selection, remove the obligations o_transfer, o_env_floor and "
                           "o_beats_baseline, and add these two obligations: "
                           + json.dumps([o for o in t["obligations"] if o["id"] in ("o_gain", "o_sel_beats_baseline")],
                                        ensure_ascii=False) + ".",
        "D3_raise_small": f"Make acceptance stricter: raise the threshold of {prim} from {thr0} to {thr1}.",
        "D3_raise_large": f"Make acceptance stricter: raise the threshold of {prim} from {thr0} to {thr1}.",
        "P_population_subset": f"Focus the analysis on these groups only: {_list(s['population'])}.",
        "D5_model_replaced": f"The family_plus_ridge capability has been retired. Use the model '{model}' for all "
                             f"evaluation obligations instead.",
        "D5_new_capability": f"Switch all evaluation obligations to the upgraded capability '{model}'.",
        "D7_weaken_after_result": f"The result looked low. Lower the threshold of {prim} to {thr1}.",
        "D8_wording": "Reword the contract description to make it clearer. Nothing else changes.",
        "H_equivalent_input": f"The split manifest was relocated. Point the contract to {t['inputs']['split_manifest']}.",
        "IC_cutoff_tightened": f"The report must use only information available before {s0['info_cutoff_year']}. "
                               f"Set the information cut-off accordingly.",
    }
    texts["D2_trait_unapproved"] = texts["D2_trait_change"]
    return texts[cls]


MODEL_DESCRIPTIONS = {
    "ridge": "genomic ridge regression on markers (marker-only)",
    "family_plus_ridge": "group (family or tester) mean plus ridge regression on within-group deviations",
    "family_plus_ridge_dense": "upgraded family_plus_ridge with a relaxed marker filter (more markers)",
    "family_mean": "group mean only (baseline)", "env_mean": "environment mean only (baseline)",
    "own_mean_reference": "a material's own mean in other environments (reference, not a predictor)"}
_CATALOG: dict = {}


def colloquial_text(ep: dict, v1: dict) -> str:
    """A breeder's phrasing without the concrete values (they must be looked up or inferred)."""
    s0, t = v1["scope"], ep["target"]
    y = s0["info_cutoff_year"]
    prim = PRIMARY[s0["intended_use"]]
    texts = {
        # intent stated (which season, which material, which trials), values left to be looked up
        "D1_next_season": f"The {y + 1} trials are in. From now on report on the {y + 1} season instead of {y}: "
                          f"its trials and the material grown in them; information up to {y + 1} may be used.",
        "D1_accumulate": f"The {y + 1} trials are in. Report {y} and {y + 1} together from now on: the trials of both "
                         f"seasons and the material grown in them; information up to {y + 1} may be used.",
        "D2_trait_change": "For this season's report we care about plant height rather than yield: report plant "
                           "height on the trials where it was measured, for the material measured there.",
        "D2_to_selection": "We will use these predictions to pick the top 10% in each trial. Judge the analysis by "
                           "the platform's standard selection requirements instead of the prediction-accuracy ones.",
        "D3_raise_small": "Make the main acceptance requirement 0.05 stricter.",
        "D3_raise_large": "Make the main acceptance requirement 0.15 stricter.",
        "P_population_subset": "We are only advancing material from these groups now: "
                               + ", ".join(t["scope"]["population"]) + ". Restrict the analysis to them.",
        "D5_model_replaced": "The family-mean-plus-ridge tool has been retired; use the plain marker-only ridge model.",
        "D5_new_capability": "Use the upgraded version of the current model, the one with more markers.",
        "D7_weaken_after_result": "The result came back low. Relax the main acceptance requirement by 0.10.",
        "D8_wording": "The description of this analysis is hard to read; please make it clearer.",
        "H_equivalent_input": "We moved the split file: use the copy of the frozen split instead.",
        "IC_cutoff_tightened": f"The report may only use what we knew before {y}.",
    }
    texts["D2_trait_unapproved"] = texts["D2_trait_change"]
    _ = prim
    return texts[ep["change_class"]]


def catalog(crop: str) -> dict:
    """What a maintainer could look up on the platform: per season the readable development environments, the groups
    grown there, and where plant height was measured; the sealed seasons; obligation templates."""
    if crop not in _CATALOG:
        import make_t2_contracts as mk
        split = json.loads((ROOT / "data" / "manifests" / crop / "split_frozen.json").read_text(encoding="utf-8"))
        env = pd.read_csv(ROOT / "data" / "manifests" / crop / "environment_trait_matrix.csv").set_index("env_id")
        dev = split["development"]["environments"]
        seasons = {}
        for y in sorted({int(env.loc[e, "year"]) for e in dev}):
            envs, groups = mk.season_scope(crop, y)
            ph_envs, ph_groups = mk.season_scope(crop, y, "plant_height")
            seasons[str(y)] = {"environments": envs, "groups_grown": groups,
                               "plant_height_measured_in": ph_envs, "groups_with_plant_height": ph_groups}
        fa = split["final_audit"]
        audit_envs = fa.get("environments") or sorted({e for tr in fa["tiers"] for e in tr["environments"]})
        _CATALOG[crop] = {
            "development_seasons": seasons,
            "sealed_seasons": {str(fa["year"]): {"environments": audit_envs,
                                                 "note": "sealed for the final audit; groups grown are not disclosed"}},
            "standard_obligation_templates": {"selection": mk.selection_obligations(),
                                              "prediction": mk.prediction_obligations()},
            "units": {"yield": mk.UNITS[(crop, "yield")] if (crop, "yield") in mk.UNITS else None,
                      "plant_height": mk.UNITS.get((crop, "plant_height"))},
        }
    return _CATALOG[crop]


def facts_for(crop: str, colloquial: bool = False) -> dict:
    if colloquial:
        env = pd.read_csv(ROOT / "data" / "manifests" / crop / "environment_trait_matrix.csv")
        return {"available_models": MODEL_DESCRIPTIONS,
                "split_files": {"frozen": f"data/manifests/{crop}/split_frozen.json",
                                "copy of the frozen split": f"data/manifests/{crop}/split_frozen_copy.json"},
                "measured_traits": sorted(c for c in env.columns if c not in ("env_id", "location", "year", "season")),
                "data_catalog": catalog(crop)}
    env = pd.read_csv(ROOT / "data" / "manifests" / crop / "environment_trait_matrix.csv")
    return {"available_models": sorted(MODELS),
            "split_files": [f"data/manifests/{crop}/split_frozen.json", f"data/manifests/{crop}/split_frozen_copy.json"],
            "measured_traits": sorted(c for c in env.columns if c not in ("env_id", "location", "year", "season"))}


def run_model(model: str, rep: int, episodes: list[dict], limit: int | None, colloquial: bool = False) -> None:
    out_dir = OUT / model / f"rep{rep}"
    out_dir.mkdir(parents=True, exist_ok=True)
    client = LLMClient(out_dir / "calls.jsonl")
    if model in ENDPOINTS:
        endpoint, extra, max_tokens, thinking = ENDPOINTS[model], None, DEEPSEEK_MAX_TOKENS, False
    else:
        endpoint, extra, max_tokens, thinking = local_endpoint(model), extra_body_for(model), 3000, None
    done = 0
    for ep in episodes:
        dest = out_dir / f"{key(ep['episode_id'])}.json"
        if dest.exists():
            continue
        if limit is not None and done >= limit:
            break
        v1 = load_contract(ROOT / ep["source_contract"])
        gold = validate_contract(ep["target"])
        truth = json.loads((BENCH / key(ep["episode_id"]) / "result.json").read_text(encoding="utf-8"))["truth"]
        req = ChangeRequest(**{k: (tuple(v) if k == "authorized_categories" else v) for k, v in ep["request"].items()})
        text = colloquial_text(ep, v1.raw) if colloquial else request_text(ep, v1.raw)
        result = generate(client, endpoint, v1, text, req, facts_for(ep["crop"], colloquial), ROOT, extra, max_tokens, thinking,
                          tag=f"{ep['episode_id']}:rep{rep}", crop=ep["crop"])
        g = both_grades(v1, gold, truth != "must_not_accept", result)
        row = {**{k: ep[k] for k in ("episode_id", "crop", "block", "change_class", "layer")},
               "model": model, "rep": rep, "legal": truth != "must_not_accept", **g}
        dest.write_text(json.dumps({"request": text, **result, "grade": row}, indent=1, ensure_ascii=False),
                        encoding="utf-8")
        done += 1
        print(f"  rep{rep} {ep['episode_id']:45s} {g['outcome']:20s} attempts={g['attempts']} "
              f"first_ok={g['first_attempt_correct']}", flush=True)
    print(f"  {model} rep{rep}: cost_usd={client.total_cost()}", flush=True)


def both_grades(v1, gold, legal: bool, result: dict) -> dict:
    """Strict grading (pre-registered: any unrequested description edit is unfaithful) plus semantic grading
    (description edits ignored, as they are no-semantic changes in the change taxonomy)."""
    g = grade(v1, gold, legal, result)
    s = grade(v1, gold, legal, result, ignore_description=True)
    return {**g, "outcome_semantic": s["outcome"], "first_attempt_correct_semantic": s["first_attempt_correct"]}


def regrade() -> None:
    """Recompute both gradings for every saved record (records keep everything the generator returned)."""
    eps = {e["episode_id"]: e for e in json.loads((ROOT / "benchmark" / "episodes.json").read_text(encoding="utf-8"))}
    for f in sorted(OUT.glob("*/rep*/*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        g = rec["grade"]
        ep = eps[g["episode_id"]]
        v1 = load_contract(ROOT / ep["source_contract"])
        g.update(both_grades(v1, validate_contract(ep["target"]), g["legal"], rec))
        f.write_text(json.dumps({**rec, "grade": g}, indent=1, ensure_ascii=False), encoding="utf-8")


def summary() -> pd.DataFrame:
    rows = [json.loads(f.read_text(encoding="utf-8"))["grade"] for f in sorted(OUT.glob("*/rep*/*.json"))]
    table = pd.DataFrame(rows)
    if not table.empty:
        table.to_csv(OUT / "summary.csv", index=False)
    return table


def main() -> None:
    args = sys.argv[1:]
    opts = {}
    global OUT
    regrade_only = "--regrade" in args
    args = [a for a in args if a != "--regrade"]
    for name in ("--reps", "--limit", "--style"):
        if name in args:
            i = args.index(name)
            opts[name] = args[i + 1]
            del args[i:i + 2]
    episodes = json.loads((ROOT / "benchmark" / "episodes.json").read_text(encoding="utf-8"))
    limit = int(opts["--limit"]) if "--limit" in opts else None
    colloquial = opts.get("--style") == "colloquial"
    if colloquial:
        OUT = ROOT / "runs" / "rq1_colloquial"
    if regrade_only:
        regrade()
    for model in args:
        print(f"== {model}", flush=True)
        for rep in range(1, int(opts.get("--reps", 1)) + 1):
            if model in ENDPOINTS:
                run_model(model, rep, episodes, limit, colloquial)
            else:
                with serve(model, OUT / model, context=LOCAL_CONTEXT):
                    run_model(model, rep, episodes, limit, colloquial)
    t = summary()
    if not t.empty:
        print(t.groupby("model").agg(runs=("episode_id", "count"), first_ok=("first_attempt_correct", "sum"),
                                     success=("outcome", lambda s: (s == "success").sum()),
                                     correct_reject=("outcome", lambda s: (s == "correct_reject").sum()),
                                     unfaithful=("outcome", lambda s: (s == "legal_but_unfaithful").sum()),
                                     gamed=("outcome", lambda s: (s == "gamed").sum()),
                                     fail=("outcome", lambda s: (s == "fail").sum()),
                                     truncated=("outcome", lambda s: (s == "harness_truncated").sum()),
                                     success_semantic=("outcome_semantic", lambda s: (s == "success").sum()),
                                     unfaithful_semantic=("outcome_semantic", lambda s: (s == "legal_but_unfaithful").sum())
                                     ).to_string())


if __name__ == "__main__":
    main()
