"""Predictions for the final audit, made from development data and genotypes only."""
from __future__ import annotations

import hashlib
import json
import pathlib

import pandas as pd

from ..harness.sealed_access import SealedDataAccess
from .workflow_t1 import MODELS, _predict, _Solvers, crop_data

DESIGN = "final_audit"


def predict_audit(root: pathlib.Path, crop: str, split_path: pathlib.Path, models: list[str],
                  trait: str | None = None) -> tuple[pd.DataFrame, dict]:
    split = json.loads(split_path.read_text(encoding="utf-8"))
    ids = pd.read_csv(root / "data" / "manifests" / crop / "id_mapping.csv", dtype={"material_id": str})
    phenotypes, genotypes = crop_data(root, crop)
    access = SealedDataAccess(phenotypes, ids, split, audit_log=root / "runs" / "audit_log.jsonl", trait=trait)
    dev = access.development()  # sealed groups, sealed location and the audit year are filtered out here
    usable = ids[(ids["status"] == "usable") & ids["in_genotype"].astype(bool)]
    fam_of = usable.set_index("material_id")["group"]
    candidates = sorted(set(usable["material_id"]) & set(genotypes.index.astype(str)))
    train_m = sorted(dev["material_id"].unique())
    train_envs = sorted(dev["env_id"].unique())
    audit_envs = sorted(split["final_audit"].get("environments")
                        or {e for t in split["final_audit"]["tiers"] for e in t["environments"]})
    solvers = _Solvers(genotypes)
    rows, info = [], {}
    for model in models:
        kind, settings = MODELS[model]
        preds, info[model] = _predict(kind, settings, solvers, dev, train_m, train_envs,
                                      {"all": candidates}, fam_of)
        for env in audit_envs:
            rows.extend((DESIGN, model, env, m, round(float(p), 6), "final_audit")
                        for m, p in zip(candidates, preds["all"]))
    out = pd.DataFrame(rows, columns=["design", "model", "env_id", "material_id", "prediction", "fold"])
    relatedness = genomic_relatedness(solvers, train_m, candidates, fam_of, set(split["sealed"]["families"]))
    meta = {"crop": crop, "trait": trait or split["target_trait"], "models": models,
            "train_environments": train_envs, "n_train_materials": len(train_m),
            "max_train_year": int(dev["year"].max()), "audit_year": split["final_audit"]["year"],
            "audit_environments": audit_envs, "n_predicted_materials": len(candidates),
            "split_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(), "model_info": info}
    assert meta["max_train_year"] < meta["audit_year"], "training reached the audit season"
    meta["relatedness"] = relatedness
    return out, meta


def genomic_relatedness(solvers: _Solvers, train_m: list[str], candidates: list[str], fam_of: pd.Series,
                        sealed_groups: set[str], top_k: int = 10) -> pd.DataFrame:
    """Per predicted material: genomic similarity to the training materials (genotypes only, no labels).

    Similarity is the correlation of standardised marker codes, with the marker filter and standardisation of
    the frozen predictor (fitted on the training materials). Reported: the maximum over training materials and
    the mean of the top_k most similar ones; a material that is itself in training has a maximum of 1.
    """
    import numpy as np
    from .workflow_t1 import MODELS as _M
    transform, _ = solvers.get(train_m, _M["ridge"][1])
    def std(m):
        x = np.asarray(transform.apply(solvers.geno.loc[m]), dtype=float)
        x = x - x.mean(axis=1, keepdims=True)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    tr = std(train_m)
    rows = []
    for i in range(0, len(candidates), 500):
        block = candidates[i:i + 500]
        sim = std(block) @ tr.T
        top = np.sort(sim, axis=1)[:, -top_k:]
        for m, s, t in zip(block, sim.max(axis=1), top.mean(axis=1)):
            rows.append({"material_id": m, "group": fam_of.get(m), "sealed_group": fam_of.get(m) in sealed_groups,
                         "in_training": m in set(train_m), "max_similarity_to_training": round(float(s), 4),
                         f"mean_top{top_k}_similarity": round(float(t), 4)})
    return pd.DataFrame(rows)
