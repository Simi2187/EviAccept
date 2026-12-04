"""Build the missing-capability block (no suitable replacement capability) of the change benchmark."""
from __future__ import annotations

import copy
import json
import pathlib
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from build_benchmark import EVALUATION_TYPES, request  # noqa: E402
from breeding_cc.capabilities.workflow_t1 import MODELS  # noqa: E402
from breeding_cc.contracts.model import validate_contract  # noqa: E402
from breeding_cc.evolution import changes as ch  # noqa: E402

MISSING = "bayes_b"


def main() -> None:
    assert MISSING not in MODELS
    episodes = []
    paths = sorted((ROOT / "contracts" / "t2").glob("*_v1.yaml")) + [ROOT / "contracts" / "rice" / "rice_t1_yield_2019_v1.yaml"]
    for path in paths:
        v1 = yaml.safe_load(path.read_text(encoding="utf-8"))
        target = copy.deepcopy(v1)
        target["version"] = 2
        for o in target["obligations"]:
            if o["evidence_type"] in EVALUATION_TYPES:
                o["model"] = MISSING
        validate_contract(target)
        req = request([ch.IMPLEMENTATION], why="the breeder asks for BayesB, which the platform does not provide")
        req["change_id"] = f"{v1['contract_id']}:D5_no_capability"
        episodes.append({"episode_id": req["change_id"], "crop": v1["scope"]["crop"], "block": v1["contract_id"],
                         "season": v1["scope"]["info_cutoff_year"], "change_class": "D5_no_capability",
                         "layer": "R2_proxy", "source_contract": path.relative_to(ROOT).as_posix(),
                         "target": target, "request": req})
    out = ROOT / "benchmark" / "episodes_rq4.json"
    out.write_text(json.dumps(episodes, indent=1, ensure_ascii=False), encoding="utf-8")
    print(len(episodes), "episodes ->", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
