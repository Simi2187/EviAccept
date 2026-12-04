"""Runtime of the five strategies with validators that refit the prediction model."""
from __future__ import annotations

import json
import pathlib
import platform
import random
import shutil
import sys
import tempfile
import time

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(HERE))

import run_t2_base                                               # noqa: E402
import run_timing_bootstrap as rtb                               # noqa: E402  (timing harness)
from breeding_cc.capabilities.workflow_t1 import run_t1         # noqa: E402
from breeding_cc.contracts.model import load_contract, validate_contract  # noqa: E402
from breeding_cc.evolution.authorization import ChangeRequest   # noqa: E402
from breeding_cc.harness import evidence_builder                # noqa: E402
from breeding_cc.verification import validators as _v           # noqa: E402

OUT = ROOT / "runs" / "timing_refit"
rtb.WORK = OUT / "_work"
VTIMES: list[dict] = []
CURRENT = {"method": None, "episode": None}


def _refit_check(contract, run_dir: pathlib.Path, design: str, model: str) -> dict:
    """Re-run the folds of (design, model) that predict the contract's environments and compare."""
    envs = list(contract.scope["environments"])
    scratch = pathlib.Path(tempfile.mkdtemp(prefix="refit_", dir=OUT))
    try:
        new_dir, _ = run_t1(ROOT, evidence_builder.split_path(contract, ROOT), scratch,
                            [(design, model)], force=True, crop=evidence_builder.crop_of(contract),
                            only_envs=envs, trait=_v.run_trait(run_dir))
        key = ["design", "model", "env_id", "material_id"]
        new = pd.read_csv(new_dir / "predictions.csv", dtype={"material_id": str})
        old = pd.read_csv(run_dir / "predictions.csv", dtype={"material_id": str})
        old = old[(old["design"] == design) & (old["model"] == model) & old["env_id"].isin(envs)]
        new = new[new["env_id"].isin(envs)]
        j = old.merge(new, on=key, suffixes=("_stored", "_refit"))
        diff = (j["prediction_stored"] - j["prediction_refit"]).abs()
        return {"n_compared": int(len(j)), "n_stored": int(len(old)),
                "max_abs_diff": float(diff.max()) if len(j) else None,
                "folds_refitted": int(pd.read_csv(new_dir / "predictions.csv", usecols=["fold"])["fold"].nunique())}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _wrap(name: str):
    orig = getattr(_v, name)

    def wrapper(contract, snapshot, run_dir, access, design, model, baseline, label_inputs, root):
        t0 = time.perf_counter()
        record = orig(contract, snapshot, run_dir, access, design, model, baseline, label_inputs, root)
        t1 = time.perf_counter()
        check = _refit_check(contract, run_dir, design, model) if record["result"]["per_environment"] else \
            {"n_compared": 0, "n_stored": 0, "max_abs_diff": None, "folds_refitted": 0}
        record["result"]["refit_check"] = check   # stored only; judge_obligation does not read it
        t2 = time.perf_counter()
        VTIMES.append({"method": CURRENT["method"], "episode_id": CURRENT["episode"], "validator": name,
                       "seconds": t2 - t0, "refit_seconds": t2 - t1, "design": design, "model": model,
                       **check})
        return record
    return wrapper


def _patch() -> None:
    if getattr(_v, "_refit_patched", False):
        return
    _v.heldout_env_eval = _wrap("heldout_env_eval")
    _v.selection_eval = _wrap("selection_eval")
    _v._refit_patched = True


def main() -> None:
    args = sys.argv[1:]
    smoke = bool(args) and args[0] == "smoke"
    reps = 1 if smoke else (int(args[0]) if args and args[0].isdigit() else 3)
    out = OUT / "smoke" if smoke else OUT
    out.mkdir(parents=True, exist_ok=True)
    (out / "machine.json").write_text(json.dumps(
        {"python": platform.python_version(), "platform": platform.platform(),
         "processor": platform.processor(), "validator": "refit"}, indent=1), encoding="utf-8")
    _patch()
    rtb._install_stage_timers()

    episodes = json.loads((ROOT / "benchmark" / "episodes.json").read_text(encoding="utf-8"))
    if smoke:
        episodes = [e for e in episodes if e["episode_id"] == "maize_t2_yield_2015:D2_trait_change"]
    methods = ["M", "B2", "B6b+A", "B4*+A", "B3b"]
    rows, stages, done = [], [], set()
    if (out / "runs.csv").exists():
        prev = pd.read_csv(out / "runs.csv")
        rows = prev.to_dict("records")
        done = set(zip(prev["rep"], prev["episode_id"], prev["method"]))
        if (out / "stages.csv").exists():
            stages = pd.read_csv(out / "stages.csv").to_dict("records")

    started = time.time()
    for rep in range(1, reps + 1):
        rng = random.Random(20261013 + rep)   # same strategy order as the other timing runs
        for i, ep in enumerate(episodes, 1):
            v1 = load_contract(ROOT / ep["source_contract"])
            target = validate_contract(ep["target"])
            req = ChangeRequest(**{k: (tuple(v) if k == "authorized_categories" else v)
                                   for k, v in ep["request"].items()})
            base_run = run_t2_base.base_run(ep["crop"])
            order = methods[:]
            rng.shuffle(order)
            if all((rep, ep["episode_id"], m) in done for m in order):
                continue
            VTIMES.clear()
            for m in order:
                if (rep, ep["episode_id"], m) in done:
                    continue
                CURRENT.update(method=m, episode=ep["episode_id"])
                seconds, r, extra = rtb.run_method(m, ep, v1, target, req, base_run)
                rows.append({"rep": rep, "episode_id": ep["episode_id"], "change_class": ep["change_class"],
                             "method": m, "decision": r["decision"], "seconds": seconds,
                             "validator_runs": r["cost"]["validator_runs"],
                             "model_fits": r["cost"]["model_folds"],
                             **{k: v for k, v in extra.items() if k != "stages"}})
                if "stages" in extra:
                    stages.append({"rep": rep, "episode_id": ep["episode_id"], "total": seconds,
                                   **extra["stages"]})
            # checkpoint after each episode (validator rows appended in the same step)
            pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
            pd.DataFrame(stages).to_csv(out / "stages.csv", index=False)
            if VTIMES:
                vt = pd.DataFrame(VTIMES).assign(rep=rep)
                vp = out / "validator_timing.csv"
                vt.to_csv(vp, mode="a", header=not vp.exists(), index=False)
            print(f"rep {rep} episode {i}/{len(episodes)}  elapsed {(time.time() - started) / 60:.1f} min",
                  flush=True)

    r = pd.DataFrame(rows)
    print("\nTotal seconds per strategy and repetition:")
    print(r.groupby(["rep", "method"])["seconds"].sum().unstack().round(1).to_string())
    vp = out / "validator_timing.csv"
    if vp.exists():
        vt = pd.read_csv(vp)
        print("\nExpensive validator calls per strategy and repetition:")
        print(vt.groupby(["rep", "method"]).size().unstack().to_string())
        print("\nSeconds per call:")
        print(vt.groupby("validator")["seconds"].describe().round(2).to_string())
        print("\nmax |stored - refit| over all calls:", vt["max_abs_diff"].max())


if __name__ == "__main__":
    main()
