"""Final audit on the sealed data: pre-registration, dry run and one release per crop."""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from breeding_cc.capabilities.audit_prediction import predict_audit  # noqa: E402
from breeding_cc.verification import evaluator  # noqa: E402

PLAN = ROOT / "benchmark" / "audit_plan.json"
OUT = ROOT / "runs" / "final_audit"
AUDIT_LOG = ROOT / "runs" / "audit_log.jsonl"
APPROVAL = OUT / "APPROVAL.txt"
KNOWN = {"mean_r": 0.20, "min_env_r": 0.0, "minus_group_mean": 0.0}   # cross-crop rule (T2 contracts)
NEW = {"mean_r": 0.05}  # new groups: development evidence 0.09-0.17; claim only "better than an uninformed order"
N_BOOT, BOOT_SEED = 2000, 20261008
SYSTEM_EPISODES = ["maize_t2_yield_2022:D1_next_season", "maize_t3_select_2022:D1_next_season",
                   "soybean_t2_yield_2012:D1_next_season", "soybean_t3_select_2012:D1_next_season"]


def sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_sha() -> str:
    h = hashlib.sha256()
    for p in sorted((ROOT / "breeding_cc").rglob("*.py")):
        h.update(p.relative_to(ROOT).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def released_any() -> bool:
    return AUDIT_LOG.exists() and AUDIT_LOG.read_text(encoding="utf-8").strip() != ""


# ---------------------------------------------------------------- pre-registration
def build_plan() -> dict:
    def split(crop):
        return json.loads((ROOT / "data" / "manifests" / crop / "split_frozen.json").read_text(encoding="utf-8"))

    soy = split("soybean")["final_audit"]
    tiers_soy = []
    for t in soy["tiers"]:
        known = t["materials"].startswith("non-sealed")
        tiers_soy.append({"tier": t["tier"], "materials": "non_sealed" if known else "sealed",
                          "environments": t["environments"], "tests": t["tests"], "licenses": t["licenses"],
                          "claims": KNOWN if known else NEW})
    mz = split("maize")
    loc = mz["sealed"]["location"]
    envs = mz["final_audit"]["environments"]
    at_loc = [e for e in envs if e.startswith(loc + "_")]
    elsewhere = [e for e in envs if e not in at_loc]
    tiers_mz = [
        {"tier": "A", "materials": "non_sealed", "environments": elsewhere, "tests": "tested testers, known locations, new year",
         "licenses": "re-predicting hybrids of tested testers in a new season", "claims": KNOWN},
        {"tier": "B", "materials": "sealed", "environments": elsewhere, "tests": "new testers, known locations, new year",
         "licenses": "prediction for hybrids of untested testers (main claim)", "claims": NEW},
        {"tier": "C", "materials": "sealed", "environments": at_loc, "tests": "new testers, sealed location, new year",
         "licenses": "strictest claim: new testers at a location never used in development", "claims": NEW},
        {"tier": "C0", "materials": "non_sealed", "environments": at_loc, "tests": "tested testers, sealed location, new year",
         "licenses": "transfer of tested testers to a new location", "claims": KNOWN},
    ]
    rice = split("rice")["final_audit"]
    tiers_rice = [{"tier": "A", "materials": "all", "environments": rice["environments"],
                   "tests": "same panel, new season and new sites (east Africa)", "licenses": "re-predicting the panel",
                   "claims": {"mean_r": 0.20, "min_env_r": 0.0}}]
    return {
        "written_at": datetime.now(timezone.utc).isoformat(),
        "rule": "each crop's frozen candidate is audited once; results never flow back into development",
        "metrics": "within-environment Pearson r averaged over environments (primary); within-family r, Spearman, "
                   "top-10% overlap and centred RMSE reported; no pooled cross-environment metric",
        "claims_rationale": {
            "known materials": "cross-crop rule of the T2 contracts: mean r >= 0.20, every environment r >= 0, "
                               "not below the group-mean baseline",
            "new groups": "development evidence for new families/testers was 0.09-0.17 (S1); the pre-registered "
                          "claim is only 'better than an uninformed order' (mean r >= 0.05); the group-mean baseline "
                          "is undefined for groups never seen",
            "rice": "single panel: no group baseline; cross-crop rule otherwise"},
        "reporting": {
            "uncertainty": "95% interval of the tier's mean within-environment r: bootstrap over environments when the "
                           "tier has 3 or more environments, otherwise over materials within the environment(s); "
                           f"{N_BOOT} resamples, seed {BOOT_SEED}. Claims are judged on the point estimate against the "
                           "pre-registered thresholds; the interval is reported, not used to judge",
            "relatedness": "per predicted material, correlation of standardised marker codes with every training "
                           "material (marker filter of the frozen predictor); reported per tier over the materials "
                           "actually tested there: share already in training, median of the maximum similarity, "
                           "median of the mean top-10 similarity (all NAM families share IA3023)",
        },
        "system_episodes": {
            "rule": "benchmark episodes whose target is the sealed audit season were correctly unrecoverable during "
                    "development; with the same release, their target contract is judged with the development rules "
                    "(environment-level metrics restricted to the contract's population, mean over environments, "
                    "minimum over environments, difference to the group-mean baseline; for selection contracts the "
                    "realised standardised selection differential of the top 10% per trial). The audit predictor is "
                    "the year-forward predictor for the audit season (trained on all earlier development seasons).",
            "episodes": SYSTEM_EPISODES,
        },
        "crops": {
            "soybean": {"model": "family_plus_ridge", "baseline": "family_mean", "primary_tier": "B", "tiers": tiers_soy},
            "maize": {"model": "family_plus_ridge", "baseline": "family_mean", "primary_tier": "B", "tiers": tiers_mz},
            "rice": {"model": "ridge", "baseline": None, "primary_tier": "A", "tiers": tiers_rice},
        },
    }


def write_plan() -> None:
    if released_any():
        raise SystemExit("audit labels have already been released; the plan can no longer be changed")
    PLAN.write_text(json.dumps(build_plan(), indent=1, ensure_ascii=False), encoding="utf-8")
    print("plan written:", PLAN.relative_to(ROOT), sha(PLAN)[:12])


# ---------------------------------------------------------------- dry run
def dry_run(crops: list[str]) -> None:
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    for crop in crops:
        c = plan["crops"][crop]
        models = [c["model"]] + ([c["baseline"]] if c["baseline"] else [])
        split_path = ROOT / "data" / "manifests" / crop / "split_frozen.json"
        preds, meta = predict_audit(ROOT, crop, split_path, models)
        d = OUT / crop
        d.mkdir(parents=True, exist_ok=True)
        preds.to_csv(d / "predictions.csv", index=False)
        meta.pop("relatedness").to_csv(d / "relatedness.csv", index=False)
        candidate = {"candidate_id": f"{crop}:{c['model']}:final_audit", "crop": crop,
                     "plan_sha256": sha(PLAN), "predictions_sha256": sha(d / "predictions.csv"),
                     "relatedness_sha256": sha(d / "relatedness.csv"),
                     "code_sha256": code_sha(), "created_at": datetime.now(timezone.utc).isoformat(), **meta}
        (d / "candidate.json").write_text(json.dumps(candidate, indent=1, ensure_ascii=False, default=str),
                                          encoding="utf-8")
        print(f"{crop}: candidate {candidate['candidate_id']} | {meta['n_predicted_materials']} materials x "
              f"{len(meta['audit_environments'])} audit environments | trained on {len(meta['train_environments'])} "
              f"development environments up to {meta['max_train_year']} | no audit label read")


# ---------------------------------------------------------------- evaluation (after release)
def mean_r_interval(p: pd.DataFrame, lab: pd.DataFrame, model: str) -> tuple[float, float]:
    """Pre-registered 95% interval of the mean within-environment r (see plan 'reporting')."""
    rng = np.random.default_rng(BOOT_SEED)
    j = p[p["model"] == model].merge(lab[["env_id", "material_id", "value"]], on=["env_id", "material_id"])
    envs = sorted(j["env_id"].unique())
    if not envs:
        return float("nan"), float("nan")
    by_env = {e: g[["prediction", "value"]].to_numpy() for e, g in j.groupby("env_id")}

    def r(a):
        return float(np.corrcoef(a[:, 0], a[:, 1])[0, 1]) if len(a) > 2 and a[:, 0].std() > 0 and a[:, 1].std() > 0 else np.nan
    stats = []
    if len(envs) >= 3:
        per = np.array([r(by_env[e]) for e in envs])
        for _ in range(N_BOOT):
            stats.append(np.nanmean(per[rng.integers(0, len(per), len(per))]))
    else:
        for _ in range(N_BOOT):
            stats.append(np.nanmean([r(a[rng.integers(0, len(a), len(a))]) for a in by_env.values()]))
    return float(np.nanquantile(stats, 0.025)), float(np.nanquantile(stats, 0.975))


def relatedness_summary(rel: pd.DataFrame | None, materials: set) -> dict:
    if rel is None:
        return {}
    r = rel[rel["material_id"].isin(materials)]
    if r.empty:
        return {}
    top = [c for c in r.columns if c.startswith("mean_top")][0]
    return {"n": int(len(r)), "share_in_training": round(float(r["in_training"].mean()), 3),
            "median_max_similarity": round(float(r["max_similarity_to_training"].median()), 3),
            f"median_{top}": round(float(r[top].median()), 3)}


def evaluate_tier(preds: pd.DataFrame, labels: pd.DataFrame, tier: dict, crop_plan: dict, sealed_groups: set,
                  rel: pd.DataFrame | None = None) -> dict:
    lab = labels[labels["env_id"].isin(tier["environments"])]
    if tier["materials"] == "sealed":
        lab = lab[lab["group"].isin(sealed_groups)]
    elif tier["materials"] == "non_sealed":
        lab = lab[~lab["group"].isin(sealed_groups)]
    p = preds[preds["env_id"].isin(tier["environments"]) & preds["material_id"].isin(set(lab["material_id"]))]
    per_env, _ = evaluator.evaluate(p, lab)
    model, base = crop_plan["model"], crop_plan["baseline"]
    m = per_env[per_env["model"] == model].set_index("env_id")
    b = per_env[per_env["model"] == base].set_index("env_id") if base else None
    values = {"mean_r": float(m["pearson"].mean()) if len(m) else float("nan"),
              "min_env_r": float(m["pearson"].min()) if len(m) else float("nan")}
    if b is not None and tier["materials"] != "sealed" and len(b):
        values["minus_group_mean"] = float((m["pearson"] - b["pearson"].reindex(m.index)).mean())
    claims = {k: {"threshold": thr, "value": round(values.get(k, float("nan")), 4),
                  "holds": bool(values.get(k) is not None and not np.isnan(values.get(k, np.nan)) and values[k] >= thr)}
              for k, thr in tier["claims"].items()}
    lo, hi = mean_r_interval(p, lab, model)
    if "mean_r" in claims:
        claims["mean_r"]["interval_95"] = [round(lo, 4), round(hi, 4)]
    return {"tier": tier["tier"], "tests": tier["tests"], "licenses": tier["licenses"],
            "n_environments": int(len(m)), "n_materials": int(lab["material_id"].nunique()),
            "relatedness_to_training": relatedness_summary(rel, set(lab["material_id"])),
            "claims": claims, "all_claims_hold": all(c["holds"] for c in claims.values()),
            "per_environment": m.reset_index()[["env_id", "n", "pearson", "within_family_pearson", "spearman",
                                                "top10_overlap", "rmse_centred"]].round(4).to_dict("records")}


def release(crop: str) -> None:
    from breeding_cc.capabilities.workflow_t1 import crop_data
    from breeding_cc.harness.sealed_access import SealedDataAccess
    if not APPROVAL.exists() or "APPROVED" not in APPROVAL.read_text(encoding="utf-8"):
        raise SystemExit(f"no approval: a person must write {APPROVAL} containing 'APPROVED', "
                         f"the approver and the date before any audit label is released")
    d = OUT / crop
    cand = json.loads((d / "candidate.json").read_text(encoding="utf-8"))
    for key, now in (("plan_sha256", sha(PLAN)), ("predictions_sha256", sha(d / "predictions.csv")),
                     ("relatedness_sha256", sha(d / "relatedness.csv")), ("code_sha256", code_sha())):
        if cand[key] != now:
            raise SystemExit(f"{key} changed since the dry run; re-run the dry run before releasing")
    plan = json.loads(PLAN.read_text(encoding="utf-8"))["crops"][crop]
    split = json.loads((ROOT / "data" / "manifests" / crop / "split_frozen.json").read_text(encoding="utf-8"))
    ids = pd.read_csv(ROOT / "data" / "manifests" / crop / "id_mapping.csv", dtype={"material_id": str})
    phenotypes, _ = crop_data(ROOT, crop)
    access = SealedDataAccess(phenotypes, ids, split, audit_log=AUDIT_LOG)
    # the one and only release for this candidate (a second call raises SealViolation)
    labels = access.release_audit_labels(cand["candidate_id"], cand["predictions_sha256"])
    preds = pd.read_csv(d / "predictions.csv", dtype={"material_id": str})
    sealed = set(split["sealed"]["families"])
    rel = pd.read_csv(d / "relatedness.csv", dtype={"material_id": str})
    tiers = [evaluate_tier(preds, labels, t, plan, sealed, rel) for t in plan["tiers"]]
    episodes = [system_episode(eid, preds, labels, plan) for eid in
                json.loads(PLAN.read_text(encoding="utf-8"))["system_episodes"]["episodes"] if eid.startswith(crop + "_")]
    report = {"candidate": cand["candidate_id"], "released_at": datetime.now(timezone.utc).isoformat(),
              "approval": APPROVAL.read_text(encoding="utf-8").strip(), "primary_tier": plan["primary_tier"],
              "tiers": tiers, "system_episodes": episodes}
    (d / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    lines = [f"# Final audit: {cand['candidate_id']}", "", f"Primary tier: {plan['primary_tier']}", ""]
    for t in tiers:
        lines.append(f"## Tier {t['tier']} ({t['tests']}): {t['n_environments']} environments, {t['n_materials']} materials")
        lines += [f"- {k}: {c['value']} (threshold {c['threshold']}"
                  + (f"; 95% interval {c['interval_95']}" if "interval_95" in c else "")
                  + f") -> {'holds' if c['holds'] else 'does NOT hold'}" for k, c in t["claims"].items()]
        lines.append(f"- relatedness to training: {t['relatedness_to_training']}")
        lines.append("")
    for e in episodes:
        lines.append(f"## System episode {e['episode_id']}: development decision {e['development_decision']} -> "
                     f"audit decision {e['audit_decision']}")
        lines += [f"- {k}: {v}" for k, v in e["obligations"].items()]
        lines.append("")
    (d / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def system_episode(episode_id: str, preds: pd.DataFrame, labels: pd.DataFrame, crop_plan: dict) -> dict:
    """Judge a benchmark target contract on the audit season with the development rules (plan 'system_episodes')."""
    from breeding_cc.contracts.model import validate_contract
    from breeding_cc.verification.applicability import judge_obligation
    from breeding_cc.verification.validators import SELECTED_FRACTION, _expected_selection_mean
    ep = next(e for e in json.loads((ROOT / "benchmark" / "episodes.json").read_text(encoding="utf-8"))
              if e["episode_id"] == episode_id)
    bench = json.loads((ROOT / "runs" / "benchmark" / episode_id.replace(":", "__") / "result.json").read_text(encoding="utf-8"))
    target = validate_contract(ep["target"])
    envs, pop = target.scope["environments"], set(target.scope["population"])
    lab = labels[labels["env_id"].isin(envs) & labels["group"].isin(pop)]
    p = preds[preds["env_id"].isin(envs) & preds["material_id"].isin(set(lab["material_id"]))]
    model, base = crop_plan["model"], crop_plan["baseline"]
    per_env_eval, _ = evaluator.evaluate(p, lab)
    per_environment = {}
    for env in envs:
        e_m = per_env_eval[(per_env_eval["model"] == model) & (per_env_eval["env_id"] == env)]
        e_b = per_env_eval[(per_env_eval["model"] == base) & (per_env_eval["env_id"] == env)]
        row = {}
        if len(e_m):
            row["pearson"] = float(e_m["pearson"].iloc[0])
            row["pearson_minus_family_mean"] = float(e_m["pearson"].iloc[0] - e_b["pearson"].iloc[0]) if len(e_b) else None
        j = p[p["env_id"] == env].merge(lab[["env_id", "material_id", "value"]], on=["env_id", "material_id"])
        diffs = {}
        for mm in (model, base):
            g = j[j["model"] == mm]
            obs, pr = g["value"].to_numpy(), g["prediction"].to_numpy()
            if len(obs) >= 10 and obs.std() > 0:
                k = max(1, int(round(SELECTED_FRACTION * len(obs))))
                diffs[mm] = (_expected_selection_mean(obs, pr, k) - obs.mean()) / obs.std()
        if model in diffs:
            row["selection_differential"] = diffs[model]
            row["selection_differential_minus_family_mean"] = diffs[model] - diffs.get(base, np.nan)
        if row:
            per_environment[env] = row
    evidence = {"result": {"per_environment": per_environment}}
    obligations, met = {}, True
    for ob in target.obligations:
        if ob.claim_type == "universal":
            ok = True  # predictions come from development data only (max training year < audit year) and are
            obligations[ob.id] = "met (by construction of the audit candidate)"  # restricted to the contract population
            continue
        if set(envs) - set(per_environment):
            ok, detail = False, {"reason": f"no values for {sorted(set(envs) - set(per_environment))}"}
        else:
            ok, detail = judge_obligation(evidence, ob, target)
        met &= ok
        obligations[ob.id] = {"met": bool(ok), **{k: v for k, v in detail.items() if k != "failing_environments"},
                              **({"failing_environments": len(detail["failing_environments"])}
                                 if "failing_environments" in detail else {})}
    return {"episode_id": episode_id, "development_decision": bench["results"]["M"]["decision"],
            "development_reason": "target environments are in the sealed audit season (unrecoverable during development)",
            "audit_decision": "accept" if met else "stop", "obligations": obligations,
            "n_environments_with_values": len(per_environment), "n_materials": int(lab["material_id"].nunique())}


def main() -> None:
    args = sys.argv[1:]
    if "--write-plan" in args:
        write_plan()
        return
    if "--release" in args:
        release(args[args.index("--crop") + 1])
        return
    crops = [args[args.index("--crop") + 1]] if "--crop" in args else ["soybean", "maize", "rice"]
    dry_run(crops)


if __name__ == "__main__":
    main()
