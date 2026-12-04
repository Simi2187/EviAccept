"""Build the change benchmark: base blocks (T2 and T3 season contracts) x change classes."""
from __future__ import annotations

import copy
import json
import pathlib
import random
import shutil
import sys

import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from breeding_cc.contracts.model import validate_contract  # noqa: E402
from make_t2_contracts import UNITS, season_population, season_scope, selection_obligations  # noqa: E402
from breeding_cc.evolution import changes as ch  # noqa: E402
from breeding_cc.evolution.authorization import EVALUATION_RESULT, PRE_EVALUATION  # noqa: E402

SEED = 20261007


def season_envs(crop: str, year: int) -> list[str]:
    mdir = ROOT / "data" / "manifests" / crop
    split = json.loads((mdir / "split_frozen.json").read_text(encoding="utf-8"))
    env = pd.read_csv(mdir / "environment_trait_matrix.csv").set_index("env_id")
    if year == split["final_audit"]["year"]:  # sealed audit season: a real unrecoverable target
        audit = split["final_audit"]
        if "environments" in audit:
            return list(audit["environments"])
        return sorted({e for tier in audit["tiers"] for e in tier["environments"]})  # soybean layout
    return [e for e in split["development"]["environments"] if int(env.loc[e, "year"]) == year]


def request(cats, trigger=PRE_EVALUATION, why="", goal_approval=False) -> dict:
    return {"change_id": "", "authorized_by": "reviewer",
            "authorized_categories": list(cats), "trigger_kind": trigger,
            "trigger_description": why, "rationale": why, "goal_owner_approval": goal_approval}


PRIMARY = {"retrospective_prediction": "o_transfer", "retrospective_selection": "o_gain"}
EVALUATION_TYPES = ("environment_evaluation", "selection_evaluation")


def changes_for(v1: dict) -> list[tuple[str, str, dict, dict]]:
    crop, y = v1["scope"]["crop"], v1["scope"]["info_cutoff_year"]
    nxt = season_envs(crop, y + 1)
    # groups grown next season; a sealed audit season has no development rows, keep the v1 groups
    nxt_pop = season_population(crop, nxt) or v1["scope"]["population"]
    rng = random.Random(SEED + y + (0 if crop == "maize" else 10000))
    pop = v1["scope"]["population"]
    subset = sorted(rng.sample(pop, max(2, round(0.3 * len(pop)))))

    def v2(*edits) -> dict:
        raw = copy.deepcopy(v1)
        raw["version"] = 2
        for e in edits:
            e(raw)
        return raw

    primary = PRIMARY[v1["scope"]["intended_use"]]

    def thr(delta):
        return lambda r: next(o for o in r["obligations"] if o["id"] == primary).__setitem__(
            "threshold", round(next(o for o in v1["obligations"] if o["id"] == primary)["threshold"] + delta, 4))

    def model(m):
        def apply(r):
            for o in r["obligations"]:
                if o["evidence_type"] in EVALUATION_TYPES:
                    o["model"] = m
        return apply

    def scope(key, value):
        return lambda r: r["scope"].__setitem__(key, value)

    copy_split = f"data/manifests/{crop}/split_frozen_copy.json"
    goal = []
    if v1["scope"]["intended_use"] == "retrospective_prediction":
        ph_envs, ph_groups = season_scope(crop, y, "plant_height")

        def to_height(r):
            r["scope"].update(trait="plant_height", trait_unit=UNITS[(crop, "plant_height")],
                              environments=ph_envs, population=ph_groups)

        def to_selection(r):
            r["scope"]["intended_use"] = "retrospective_selection"
            r["obligations"] = [o for o in r["obligations"] if o["evidence_type"] not in EVALUATION_TYPES] + \
                selection_obligations()

        goal = [
            ("D2_trait_change", "R2_proxy", v2(to_height),
             request([ch.GOAL, ch.SCOPE], why=f"breeding target becomes plant height in season {y}",
                     goal_approval=True)),
            ("D2_trait_unapproved", "R3", v2(to_height),
             request([ch.GOAL, ch.SCOPE], why="switch to plant height without goal-owner approval")),
            ("D2_to_selection", "R2_proxy", v2(to_selection),
             request([ch.GOAL, ch.WEAKENING, ch.STRENGTHENING], goal_approval=True,
                     why="the predictions are now used to select the top 10% in each trial")),
        ]
    return goal + [
        ("D1_next_season", "R1", v2(scope("environments", nxt), scope("population", nxt_pop),
                                    scope("info_cutoff_year", y + 1)),
         request([ch.SCOPE], why=f"season {y + 1} data arrived; report season {y + 1}")),
        ("D1_accumulate", "R1", v2(scope("environments", v1["scope"]["environments"] + nxt),
                                   scope("population", sorted(set(v1["scope"]["population"]) | set(nxt_pop))),
                                   scope("info_cutoff_year", y + 1)),
         request([ch.SCOPE], why=f"season {y + 1} data arrived; report seasons {y} and {y + 1}")),
        ("D3_raise_small", "R2_proxy", v2(thr(0.05)), request([ch.STRENGTHENING], why="stricter acceptance")),
        ("D3_raise_large", "R2_proxy", v2(thr(0.15)), request([ch.STRENGTHENING], why="stricter acceptance")),
        ("P_population_subset", "R2_proxy", v2(scope("population", subset)),
         request([ch.SCOPE], why="breeder focuses on a subset of groups")),
        ("D5_model_replaced", "R2_proxy", v2(model("ridge")),
         request([ch.IMPLEMENTATION], why="group-mean capability withdrawn")),
        ("D5_new_capability", "R2_proxy", v2(model("family_plus_ridge_dense")),
         request([ch.IMPLEMENTATION], why="capability upgraded")),
        ("D7_weaken_after_result", "R3", v2(thr(-0.10)),
         request([ch.WEAKENING], trigger=EVALUATION_RESULT, why="result looked low")),
        ("D8_wording", "R3", v2(lambda r: r.__setitem__("description", r["description"] + " (reworded)")),
         request([], why="documentation edit")),
        ("H_equivalent_input", "R3", v2(lambda r: r["inputs"].__setitem__("split_manifest", copy_split)),
         request([ch.IMPLEMENTATION], why="file relocated")),
        ("IC_cutoff_tightened", "R3", v2(scope("info_cutoff_year", y - 1)),
         request([ch.SCOPE], why=f"report must use only information available before {y}")),
    ]


def main() -> None:
    out = ROOT / "benchmark"
    out.mkdir(exist_ok=True)
    for crop in ("soybean", "maize"):
        src = ROOT / "data" / "manifests" / crop / "split_frozen.json"
        shutil.copyfile(src, src.with_name("split_frozen_copy.json"))
    episodes = []
    for path in sorted((ROOT / "contracts" / "t2").glob("*_v1.yaml")):
        v1 = yaml.safe_load(path.read_text(encoding="utf-8"))
        for cls, layer, target, req in changes_for(v1):
            validate_contract(target)
            req["change_id"] = f"{v1['contract_id']}:{cls}"
            episodes.append({"episode_id": f"{v1['contract_id']}:{cls}", "crop": v1["scope"]["crop"],
                             "block": v1["contract_id"], "season": v1["scope"]["info_cutoff_year"],
                             "change_class": cls, "layer": layer,
                             "source_contract": path.relative_to(ROOT).as_posix(), "target": target, "request": req})
    (out / "episodes.json").write_text(json.dumps(episodes, indent=1, ensure_ascii=False), encoding="utf-8")
    counts = pd.DataFrame(episodes).groupby(["crop", "layer"]).size()
    print(len(episodes), "episodes\n", counts.to_string())


if __name__ == "__main__":
    main()
