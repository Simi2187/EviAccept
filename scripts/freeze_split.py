"""Freeze the yield evaluation split for maize or rice (soybean has its own frozen script)."""
from __future__ import annotations

import hashlib
import json
import pathlib
import random
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
SEED = 20261006

CONFIG = {
    "maize": {"audit_year": 2023, "seal_location": True, "seal_groups": True,
              "sealed_share": (0.08, 0.15), "min_earlier_seasons": 6},
    "rice": {"audit_year": 2020, "seal_location": False, "seal_groups": False},
}


def main() -> None:
    crop = sys.argv[1]
    cfg = CONFIG[crop]
    mdir = ROOT / "data" / "manifests" / crop
    draft = json.loads((mdir / "split_manifest.json").read_text(encoding="utf-8"))
    env = pd.read_csv(mdir / "environment_trait_matrix.csv").set_index("env_id")
    ids = pd.read_csv(mdir / "id_mapping.csv")
    usable = ids[ids["status"] == "usable"]
    usable_envs = draft["usable_environments"]
    rng = random.Random(SEED)

    sealed_location = None
    if cfg["seal_location"]:
        ys = env.loc[usable_envs].groupby("location")["year"].agg(lambda s: set(s))
        eligible = sorted(loc for loc, years in ys.items()
                          if cfg["audit_year"] in years and len([y for y in years if y < cfg["audit_year"]])
                          >= cfg["min_earlier_seasons"])
        sealed_location = rng.choice(eligible)

    sealed_groups, draws = [], 0
    if cfg["seal_groups"]:
        sizes = usable.groupby("group")["material_id"].count()
        groups = sorted(sizes.index)
        lo, hi = cfg["sealed_share"]
        total = len(usable)
        while True:
            draws += 1
            k = rng.randint(2, max(2, len(groups) // 4))
            pick = sorted(rng.sample(groups, k))
            share = sizes[pick].sum() / total
            if lo <= share <= hi:
                sealed_groups = pick
                break
            if draws > 10000:
                raise RuntimeError("no admissible group seal found")

    audit = cfg["audit_year"]
    dev_envs = [e for e in usable_envs if env.loc[e, "year"] < audit and env.loc[e, "location"] != sealed_location]
    excluded = [e for e in usable_envs if env.loc[e, "year"] < audit and env.loc[e, "location"] == sealed_location]
    audit_envs = [e for e in usable_envs if env.loc[e, "year"] == audit]
    seal_text = "\n".join(sealed_groups + ([sealed_location] if sealed_location else []))
    frozen = {
        "status": "frozen", "frozen_on": "2026-10-06",
        "decided_by": "reviewer",
        "crop": crop, "target_trait": "yield", "seed": SEED,
        "sealed": {"families": sealed_groups, "location": sealed_location or "", "extra_materials": [],
                   "sha256": hashlib.sha256(seal_text.encode()).hexdigest(),
                   "group_share_of_usable_materials": round(float(
                       usable[usable["group"].isin(sealed_groups)].shape[0] / len(usable)), 4),
                   "draws": draws},
        "development": {"years": sorted({int(env.loc[e, "year"]) for e in dev_envs}), "environments": dev_envs,
                        "families": sorted(set(usable["group"]) - set(sealed_groups)),
                        "inner_design": "leave-one-environment-out; hyperparameters chosen inside training folds only"},
        "excluded_unused": {"environments": excluded, "reason": "pre-audit seasons at the sealed location; never read"},
        "final_audit": {"year": audit, "environments": audit_envs,
                        "rule": "each frozen candidate is audited once; results never flow back into development"},
        "metrics": {"primary": "Pearson r computed within each environment, then averaged over environments",
                    "forbidden": "correlation or RMSE pooled across environments without centring"},
        "limitations": ([] if cfg["seal_groups"] else
                        ["single panel without families: new-group prediction cannot be evaluated",
                         "only one development season"]),
        "rules": ["Sealed groups and the sealed location are excluded from every development step, in all years.",
                  f"No {audit} phenotype is read before the final audit.",
                  "Genotype preprocessing is fitted on development materials only.",
                  "Within an environment, replicated plots of the same material are averaged before modelling."],
        "registered_real_cases": [],
    }
    (mdir / "split_frozen.json").write_text(json.dumps(frozen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: frozen[k] for k in ("crop", "sealed")}, indent=1, ensure_ascii=False))
    print("development:", len(dev_envs), "envs, years", frozen["development"]["years"],
          "| excluded:", len(excluded), "| audit:", len(audit_envs))


if __name__ == "__main__":
    main()
