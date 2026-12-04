"""Runtime of the five strategies with bootstrap-interval validators."""
from __future__ import annotations

import collections
import json
import pathlib
import platform
import random
import shutil
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd                                              # noqa: E402
import run_t2_base                                               # noqa: E402
from run_benchmark import unavailable_for                        # noqa: E402
from run_full_key_cache import full_key_cache                    # noqa: E402
from breeding_cc.contracts.model import (                       # noqa: E402
    load_contract, validate_contract,
)
from breeding_cc.dependency import baselines as bl              # noqa: E402
from breeding_cc.dependency import graph as dg                  # noqa: E402
from breeding_cc.dependency import incremental                  # noqa: E402
from breeding_cc.evolution.authorization import ChangeRequest   # noqa: E402
from breeding_cc.evolution.migration import MigrationStore, propose  # noqa: E402
from breeding_cc.harness import evidence_builder                # noqa: E402
from breeding_cc.harness.evidence_store import EvidenceStore    # noqa: E402
from breeding_cc.verification import validators as _orig_v      # noqa: E402

OUT = ROOT / "runs" / "timing_bootstrap"
WORK = OUT / "_work"
B_REPS = 1000       # bootstrap replicates
BS_SEED = 20261005  # fixed seed – same as the main benchmark

# Accumulates per-call validator timings (reset at start of each rep)
_VTIMES: list[dict] = []

# ─── Bootstrap helpers ────────────────────────────────────────────────────────

def _bs_pearson(obs: np.ndarray, pred: np.ndarray,
                rng: np.random.Generator) -> float:
    """2.5th-percentile Pearson r over B_REPS material resamples."""
    n = len(obs)
    if n < 3:
        return float("nan")
    boot = np.empty(B_REPS)
    for i in range(B_REPS):
        idx = rng.integers(0, n, size=n)
        o_, p_ = obs[idx], pred[idx]
        if np.std(o_) == 0 or np.std(p_) == 0:
            boot[i] = float("nan")
        else:
            boot[i] = float(np.corrcoef(o_, p_)[0, 1])
    valid = boot[~np.isnan(boot)]
    return float(np.percentile(valid, 2.5)) if len(valid) > 0 else float("nan")


def _bs_pearson_diff(obs_m: np.ndarray, pred_m: np.ndarray,
                     obs_b: np.ndarray | None, pred_b: np.ndarray | None,
                     rng: np.random.Generator) -> float:
    """2.5th-percentile of (Pearson_model - Pearson_baseline)."""
    n_m = len(obs_m)
    boot = np.empty(B_REPS)
    for i in range(B_REPS):
        idx = rng.integers(0, n_m, size=n_m)
        o_, p_ = obs_m[idx], pred_m[idx]
        r_m = (float(np.corrcoef(o_, p_)[0, 1])
               if np.std(o_) > 0 and np.std(p_) > 0 else float("nan"))
        if obs_b is not None and len(obs_b) >= 3:
            idx_b = rng.integers(0, len(obs_b), size=len(obs_b))
            o_b, p_b = obs_b[idx_b], pred_b[idx_b]
            r_b = (float(np.corrcoef(o_b, p_b)[0, 1])
                   if np.std(o_b) > 0 and np.std(p_b) > 0 else float("nan"))
        else:
            r_b = float("nan")
        boot[i] = r_m - r_b
    valid = boot[~np.isnan(boot)]
    return float(np.percentile(valid, 2.5)) if len(valid) > 0 else float("nan")


def _bs_sel_diff(obs: np.ndarray, pred: np.ndarray,
                 k: int, rng: np.random.Generator) -> float:
    """2.5th-percentile selection differential over B_REPS resamples."""
    n = len(obs)
    if n < 10:
        return float("nan")
    boot = np.empty(B_REPS)
    for i in range(B_REPS):
        idx = rng.integers(0, n, size=n)
        o_, p_ = obs[idx], pred[idx]
        sd = float(o_.std())
        if sd == 0:
            boot[i] = float("nan")
            continue
        top_idx = np.argpartition(-p_, min(k, n - 1))[:k]
        boot[i] = (o_[top_idx].mean() - o_.mean()) / sd
    valid = boot[~np.isnan(boot)]
    return float(np.percentile(valid, 2.5)) if len(valid) > 0 else float("nan")


# ─── Bootstrap validator drop-ins ────────────────────────────────────────────

def _join_env(preds: pd.DataFrame, labels: pd.DataFrame,
              design: str, env: str) -> pd.DataFrame:
    g = preds[(preds["design"] == design) & (preds["env_id"] == env)].copy()
    g["material_id"] = g["material_id"].astype(str)
    return g.merge(labels[["env_id", "material_id", "value"]],
                   on=["env_id", "material_id"], how="inner")


def heldout_env_eval_bootstrap(
        contract, snapshot, run_dir, access, design, model, baseline,
        label_inputs, root):
    """heldout_env_eval with pearson_ci_lower and pearson_minus_family_mean_ci_lower
    added to each per-environment dict."""
    t0 = time.perf_counter()
    # call the ORIGINAL function stored before patching to avoid recursion
    import breeding_cc.verification.validators as _vlive
    _orig_fn = _vlive._orig_heldout_env_eval
    record = _orig_fn(
        contract, snapshot, run_dir, access, design, model, baseline,
        label_inputs, root)
    preds = pd.read_csv(run_dir / "predictions.csv", dtype={"material_id": str})
    labels = access.development().assign(
        material_id=lambda df: df["material_id"].astype(str))
    rng = np.random.default_rng(BS_SEED)
    pe = record["result"]["per_environment"]
    for env in contract.scope["environments"]:
        if env not in pe:
            continue
        joined = _join_env(preds, labels, design, env)
        gm = joined[joined["model"] == model]
        gb = joined[joined["model"] == baseline]
        if len(gm) < 3:
            continue
        obs_m, pred_m = gm["value"].to_numpy(), gm["prediction"].to_numpy()
        obs_b = gb["value"].to_numpy() if len(gb) >= 3 else None
        pred_b = gb["prediction"].to_numpy() if len(gb) >= 3 else None
        pe[env]["pearson_ci_lower"] = round(_bs_pearson(obs_m, pred_m, rng), 6)
        pe[env]["pearson_minus_family_mean_ci_lower"] = round(
            _bs_pearson_diff(obs_m, pred_m, obs_b, pred_b, rng), 6)
    elapsed = time.perf_counter() - t0
    _VTIMES.append({"validator": "heldout_env_eval", "seconds": elapsed,
                    "n_envs": len(contract.scope["environments"]),
                    "design": design, "model": model})
    return record


def selection_eval_bootstrap(
        contract, snapshot, run_dir, access, design, model, baseline,
        label_inputs, root):
    """selection_eval with selection_differential_ci_lower and
    selection_differential_minus_family_mean_ci_lower per environment."""
    t0 = time.perf_counter()
    import breeding_cc.verification.validators as _vlive
    _orig_fn = _vlive._orig_selection_eval
    record = _orig_fn(
        contract, snapshot, run_dir, access, design, model, baseline,
        label_inputs, root)
    preds = pd.read_csv(run_dir / "predictions.csv", dtype={"material_id": str})
    labels = access.development().assign(
        material_id=lambda df: df["material_id"].astype(str))
    rng = np.random.default_rng(BS_SEED)
    pe = record["result"]["per_environment"]
    FRAC = _vlive.SELECTED_FRACTION
    for env in contract.scope["environments"]:
        if env not in pe:
            continue
        n_tested = pe[env]["n_tested"]
        k = max(1, int(round(FRAC * n_tested)))
        joined = _join_env(preds, labels, design, env)
        gm = joined[joined["model"] == model]
        gb = joined[joined["model"] == baseline]
        if len(gm) < 10:
            continue
        obs_m, pred_m = gm["value"].to_numpy(), gm["prediction"].to_numpy()
        ci_sd_m = _bs_sel_diff(obs_m, pred_m, k, rng)
        # CI on (SD_model - SD_baseline): conservative lower = CI_lower(model) - point(baseline)
        sd_b_pt = (pe[env]["selection_differential"]
                   - pe[env]["selection_differential_minus_family_mean"])
        pe[env]["selection_differential_ci_lower"] = round(ci_sd_m, 6)
        pe[env]["selection_differential_minus_family_mean_ci_lower"] = round(
            ci_sd_m - sd_b_pt, 6)
    elapsed = time.perf_counter() - t0
    _VTIMES.append({"validator": "selection_eval", "seconds": elapsed,
                    "n_envs": len(contract.scope["environments"]),
                    "design": design, "model": model})
    return record


# ─── Monkey-patch evidence_builder to use bootstrap validators ───────────────

def _patch_evidence_builder() -> None:
    """Replace the two quantitative validators in evidence_builder with bootstrap versions.

    evidence_builder.run_validator dispatches by name and calls validators.<name>.
    We patch the module-level names in validators so all call sites pick up the bootstrap
    version automatically.  We keep a reference to the ORIGINAL functions before patching
    so our bootstrap wrappers can call the originals without recursion.
    """
    import breeding_cc.verification.validators as _v
    # Guard: don't double-patch if main() is called twice
    if getattr(_v, "_bootstrap_patched", False):
        return
    # Store originals under private names so our wrappers can reach them
    _v._orig_heldout_env_eval = _v.heldout_env_eval
    _v._orig_selection_eval   = _v.selection_eval
    _v.heldout_env_eval = heldout_env_eval_bootstrap   # type: ignore[attr-defined]
    _v.selection_eval   = selection_eval_bootstrap     # type: ignore[attr-defined]
    _v._bootstrap_patched = True                       # type: ignore[attr-defined]


# ─── Timing harness (mirrors run_timing.py structure) ────────────────────────

STAGES = collections.Counter()
ACTIVE = {"on": False}


def timed(stage, fn):
    def wrapper(*a, **kw):
        if not ACTIVE["on"]:
            return fn(*a, **kw)
        t = time.perf_counter()
        try:
            return fn(*a, **kw)
        finally:
            STAGES[stage] += time.perf_counter() - t
    return wrapper


def _install_stage_timers() -> None:
    incremental.propose = timed("authorization", incremental.propose)
    incremental.make_snapshot = timed("snapshot", incremental.make_snapshot)
    for name in ("changed_nodes", "build", "affected"):
        setattr(dg, name, timed("change set and closure", getattr(dg, name)))
    incremental.plan_revalidation = timed(
        "applicability and planning", incremental.plan_revalidation)
    incremental.Coverage.from_run = classmethod(
        timed("applicability and planning", incremental.Coverage.from_run.__func__))
    incremental.run_t1 = timed("prediction tasks", incremental.run_t1)
    evidence_builder.run_validator = timed("validation", evidence_builder.run_validator)
    incremental.decide = timed("decision", incremental.decide)
    incremental.commit_activation = timed("persistence", incremental.commit_activation)


def fresh(ep: dict, name: str):
    work = WORK / name.replace("*", "star").replace("+", "_plus_")
    if work.exists():
        shutil.rmtree(work)
    store = EvidenceStore(work / "evidence")
    base = ROOT / "runs" / "benchmark" / "_base" / ep["block"]
    for p in base.glob("*.json"):
        shutil.copy(p, store.directory / p.name)
    old = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(base.glob("*.json"))]
    return work, store, old, {p.name for p in base.glob("*.json")}


def dir_bytes(d: pathlib.Path, skip: frozenset[str] = frozenset()) -> int:
    return (sum(p.stat().st_size for p in d.rglob("*")
                if p.is_file() and p.name not in skip)
            if d.exists() else 0)


def run_method(method: str, ep: dict, v1, target, req, base_run) -> tuple:
    work, store, old, base_names = fresh(ep, method)
    extra: dict = {}
    t = time.perf_counter()
    if method == "M":
        STAGES.clear()
        ACTIVE["on"] = True
        try:
            r = incremental.revalidate(
                v1, target, req, base_run, ROOT, store,
                MigrationStore(work / "migrations"),
                unavailable_for(ep["crop"]), work / "runs",
                state_dir=work / "state")
        finally:
            ACTIVE["on"] = False
        extra = {"stages": dict(STAGES),
                 "bytes_evidence": dir_bytes(work / "evidence", base_names),
                 "bytes_records": dir_bytes(work / "migrations") + dir_bytes(work / "state")}
    elif method == "B3b":
        r = bl.full_reexecution(target, ROOT, work / "runs")
    else:
        mig = propose(v1, target, req, ROOT)
        if mig["decision"] == "rejected":
            r = {"decision": "migration_rejected", "cost": {"validator_runs": 0, "model_folds": 0}}
        elif method == "B2":
            r = bl.full_recheck(target, base_run, ROOT, work / "runs")
        elif method == "B6b+A":
            r = bl.assurance_conservative(target, v1, old, ROOT, base_run, work / "runs")
        elif method == "B4*+A":
            r = full_key_cache(v1, target, old, base_run, work / "runs")
    seconds = time.perf_counter() - t
    shutil.rmtree(work, ignore_errors=True)
    return seconds, r, extra


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    reps = 3
    args = sys.argv[1:]
    if args and args[0].isdigit():
        reps = int(args[0])

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "machine.json").write_text(
        json.dumps({"python": platform.python_version(),
                    "platform": platform.platform(),
                    "processor": platform.processor(),
                    "bootstrap_reps": B_REPS,
                    "bootstrap_seed": BS_SEED}, indent=1),
        encoding="utf-8")

    _patch_evidence_builder()
    _install_stage_timers()

    episodes = json.loads(
        (ROOT / "benchmark" / "episodes.json").read_text(encoding="utf-8"))
    methods = ["M", "B2", "B6b+A", "B4*+A", "B3b"]

    rows: list[dict] = []
    stages: list[dict] = []
    done: set = set()
    if (OUT / "runs.csv").exists():
        prev = pd.read_csv(OUT / "runs.csv")
        rows = prev.to_dict("records")
        done = set(zip(prev["rep"], prev["episode_id"], prev["method"]))
        if (OUT / "stages.csv").exists():
            stages = pd.read_csv(OUT / "stages.csv").to_dict("records")

    for rep in range(1, reps + 1):
        rng = random.Random(20261013 + rep)
        _VTIMES.clear()
        for ep in episodes:
            v1 = load_contract(ROOT / ep["source_contract"])
            target = validate_contract(ep["target"])
            req = ChangeRequest(**{
                k: (tuple(v) if k == "authorized_categories" else v)
                for k, v in ep["request"].items()})
            base_run = run_t2_base.base_run(ep["crop"])
            order = methods[:]
            rng.shuffle(order)
            for m in order:
                if (rep, ep["episode_id"], m) in done:
                    continue
                seconds, r, extra = run_method(m, ep, v1, target, req, base_run)
                rows.append({
                    "rep": rep, "episode_id": ep["episode_id"],
                    "change_class": ep["change_class"], "method": m,
                    "decision": r["decision"], "seconds": seconds,
                    "validator_runs": r["cost"]["validator_runs"],
                    "model_fits": r["cost"]["model_folds"],
                    **{k: v for k, v in extra.items() if k != "stages"},
                })
                if "stages" in extra:
                    stages.append({"rep": rep, "episode_id": ep["episode_id"],
                                   "total": seconds, **extra["stages"]})
            # checkpoint after each episode
            pd.DataFrame(rows).to_csv(OUT / "runs.csv", index=False)
            pd.DataFrame(stages).to_csv(OUT / "stages.csv", index=False)

        # save validator timings for this rep
        if _VTIMES:
            vt = pd.DataFrame(_VTIMES)
            vt["rep"] = rep
            vt_path = OUT / "validator_timing.csv"
            if vt_path.exists():
                vt = pd.concat([pd.read_csv(vt_path), vt], ignore_index=True)
            vt.to_csv(vt_path, index=False)

        print(f"rep {rep} done", flush=True)

    # ── Summary ──
    t = pd.DataFrame(rows)
    tot = t.groupby(["method", "rep"])["seconds"].sum().unstack()
    print("\nTotal seconds per method per rep:")
    print(tot.round(1).to_string())
    print("\nMedian over reps:", tot.median(axis=1).round(1).to_dict())

    if (OUT / "validator_timing.csv").exists():
        vt = pd.read_csv(OUT / "validator_timing.csv")
        print("\nValidator timing (seconds per call):")
        print(vt.groupby("validator")["seconds"].describe().round(3).to_string())

    s = pd.DataFrame(stages).fillna(0)
    if not s.empty:
        per_rep = s.groupby("rep").sum(numeric_only=True)
        print("\nEviAccept stage totals (s):")
        print(per_rep.drop(columns=["episode_id"], errors="ignore").round(1).to_string())


if __name__ == "__main__":
    main()
