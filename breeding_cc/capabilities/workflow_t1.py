"""T1 numeric workflow as a callable capability: predictions for requested (design, model) tasks."""
from __future__ import annotations

import hashlib
import json
import pathlib
import platform
import random
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data_manifests import maize, rice, soybean
from ..harness.sealed_access import SealedDataAccess

# crop -> (phenotype loader, genotype loader, raw-data folder)
CROPS = {
    "soybean": (soybean.load, soybean.load_genotype_matrix, "soybean_soynam"),
    "maize": (maize.load, maize.load_genotype_matrix, "maize_g2f"),
    "rice": (rice.load, rice.load_genotype_matrix, "rice_irri"),
}
_CACHE: dict = {}


def crop_data(root: pathlib.Path, crop: str):
    """Phenotypes and genotypes of a crop, loaded once per process and per version of its raw files
    (amendment 3: a file corrected in place must not be served from the cache)."""
    load, load_geno, folder = CROPS[crop]
    raw = root / "data" / "raw" / folder
    stamp = tuple((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(raw.rglob("*")) if p.is_file())
    if _CACHE.get(crop, (None,))[0] != stamp:
        _CACHE[crop] = (stamp, (load(raw).phenotypes, load_geno(raw)))
    return _CACHE[crop][1]


def input_digests(root: pathlib.Path, crop: str, split_path: pathlib.Path) -> dict[str, str]:
    """SHA-256 of every file a prediction task reads (amendment 3): raw phenotypes, genotypes, identifier
    mapping and split. Recorded next to each run so that in-place changes enter the change set."""
    from ..dependency.graph import TASK_INPUTS
    paths = [root / p for p in TASK_INPUTS[crop]] + [split_path]
    return {p.resolve().relative_to(root.resolve()).as_posix(): _sha(p) for p in paths}
from ..verification import evaluator
from .genomic_prediction import KernelRidge, MarkerTransform, main_effect_targets

N_FAMILY_GROUPS = 5
GROUP_SEED = 20261005
DESIGNS = ("loeo_known_materials", "loeo_new_families", "lolo_new_families", "year_forward")
# Designs whose test materials may belong to groups seen in training (group-mean models defined).
KNOWN_GROUP_DESIGNS = ("loeo_known_materials", "year_forward")
KNOWN_ONLY = {"family_plus_ridge", "family_plus_ridge_dense", "family_mean", "own_mean_reference"}


@dataclass(frozen=True)
class MarkerSettings:
    max_missing: float = 0.5
    min_maf: float = 0.05


DENSE = MarkerSettings(max_missing=0.8, min_maf=0.01)
MODELS: dict[str, tuple[str, MarkerSettings]] = {
    "ridge": ("ridge", MarkerSettings()),
    "family_plus_ridge": ("family_plus", MarkerSettings()),
    "family_plus_ridge_dense": ("family_plus", DENSE),
    "family_mean": ("family_mean", MarkerSettings()),
    "own_mean_reference": ("own_mean", MarkerSettings()),
    "env_mean": ("env_mean", MarkerSettings()),
}


def task_available(design: str, model: str) -> bool:
    """Whether a capability on this platform can produce predictions for (design, model)."""
    return design in DESIGNS and model in MODELS and not (design not in KNOWN_GROUP_DESIGNS and model in KNOWN_ONLY)


def _sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def family_groups(families: list[str]) -> dict[str, int]:
    shuffled = sorted(families)
    random.Random(GROUP_SEED).shuffle(shuffled)
    return {fam: i % N_FAMILY_GROUPS for i, fam in enumerate(shuffled)}


class _Solvers:
    """One eigendecomposition per (training material set, marker settings), reused across folds."""

    def __init__(self, geno: pd.DataFrame):
        self.geno = geno
        self.key = None
        self.value = None

    def get(self, materials: list[str], settings: MarkerSettings):
        key = (tuple(materials), settings)
        if key != self.key:
            transform = MarkerTransform.fit(self.geno.loc[materials], settings.max_missing, settings.min_maf)
            self.key, self.value = key, (transform, KernelRidge(transform.apply(self.geno.loc[materials])))
        return self.value


def _predict(kind: str, settings: MarkerSettings, solvers: _Solvers, dev: pd.DataFrame,
             train_m: list[str], train_envs: list[str], test: dict[str, list[str]],
             fam_of: pd.Series) -> tuple[dict[str, np.ndarray], dict]:
    targets = main_effect_targets(dev[dev["env_id"].isin(train_envs)], train_m)
    if kind == "env_mean":
        return {e: np.zeros(len(m)) for e, m in test.items()}, {}
    if kind == "own_mean":
        return {e: targets.reindex(m).fillna(0.0).to_numpy() for e, m in test.items()}, {}
    fam_mean = targets.groupby(fam_of.reindex(targets.index)).mean()
    if kind == "family_mean":
        return {e: fam_of.reindex(m).map(fam_mean).fillna(0.0).to_numpy() for e, m in test.items()}, {}

    transform, solver = solvers.get(train_m, settings)
    y = targets.reindex(train_m)
    mask = y.notna().to_numpy()
    mask_arg = None if mask.all() else mask
    if kind == "family_plus":
        fam = fam_of.reindex(train_m)
        y = y - fam.map(fam_mean)
    fitted = solver.fit(np.nan_to_num(y.to_numpy()), mask=mask_arg)
    preds = {}
    for e, mats in test.items():
        p = fitted.predict(transform.apply(solvers.geno.loc[mats]))
        if kind == "family_plus":
            p = p + fam_of.reindex(mats).map(fam_mean).fillna(0.0).to_numpy()
        preds[e] = p
    return preds, {"alpha": fitted.alpha, "n_train": int(mask.sum()), "n_markers": len(transform.markers)}


def run_t1(root: pathlib.Path, split_path: pathlib.Path, out_root: pathlib.Path,
           tasks: list[tuple[str, str]], force: bool = False, crop: str = "soybean",
           only_envs: list[str] | None = None, trait: str | None = None) -> tuple[pathlib.Path, dict]:
    """Execute the requested (design, model) tasks for one crop; return (run_dir, cost).
    only_envs: run only folds that predict at least one of these environments.
    trait: trait to predict (default: the split's target trait); recorded in the run record."""
    for design, model in tasks:
        if design not in DESIGNS or model not in MODELS:
            raise ValueError(f"unknown task {(design, model)}")
        if design not in KNOWN_GROUP_DESIGNS and model in KNOWN_ONLY:
            raise ValueError(f"{model} needs known families; not defined for {design}")
    tasks = sorted(set(tasks))
    code = {p.relative_to(root).as_posix(): _sha(p) for p in sorted((root / "breeding_cc").rglob("*.py"))}
    config = {"tasks": tasks, "split_sha256": _sha(split_path), "code": code,
              "n_family_groups": N_FAMILY_GROUPS, "group_seed": GROUP_SEED}
    if crop != "soybean":  # soybean configs keep their original shape
        config["crop"] = crop
    if only_envs is not None:
        config["only_envs"] = sorted(only_envs)
    split = json.loads(split_path.read_text(encoding="utf-8"))
    trait = trait or split["target_trait"]
    if trait != split["target_trait"]:  # target-trait configs keep their original shape
        config["trait"] = trait
    # amendment 3: the data a run reads are part of its identity, so a corrected file never hits the cache
    digests = input_digests(root, crop, split_path)
    config["inputs"] = digests
    run_id = "t1_" + hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:10]
    out = out_root / run_id
    if (out / "run_record.json").exists() and not force:
        return out, {"executed_tasks": 0, "folds": 0, "seconds": 0.0, "cached": True}

    started = time.time()
    manifests = root / "data" / "manifests" / crop
    phenotypes, genotypes = crop_data(root, crop)
    access = SealedDataAccess(phenotypes, pd.read_csv(manifests / "id_mapping.csv"),
                              split, audit_log=root / "runs" / "audit_log.jsonl", trait=trait)
    dev = access.development()
    solvers = _Solvers(genotypes)

    materials = sorted(dev["material_id"].unique())
    fam_of = dev.drop_duplicates("material_id").set_index("material_id")["group"]
    if fam_of.nunique() < N_FAMILY_GROUPS and any(d not in KNOWN_GROUP_DESIGNS for d, _ in tasks):
        raise ValueError(f"{crop}: {fam_of.nunique()} group(s); new-group designs need at least {N_FAMILY_GROUPS}")
    groups = family_groups(sorted(fam_of.unique()))
    envs = sorted(dev["env_id"].unique())
    loc_of = dev.drop_duplicates("env_id").set_index("env_id")["location"]
    planted = dev.groupby("env_id")["material_id"].apply(list).to_dict()

    def families(mats) -> list[str]:
        return sorted({fam_of[m] for m in mats})

    folds = []  # (fold_id, design, train_m, train_envs, test)
    for env in envs:
        folds.append((f"loeo_known:{env}", "loeo_known_materials", materials,
                      [e for e in envs if e != env], {env: list(planted[env])}))
    for g in range(N_FAMILY_GROUPS):
        train_m = [m for m in materials if groups[fam_of[m]] != g]
        test_m = {m for m in materials if groups[fam_of[m]] == g}
        for env in envs:
            folds.append((f"loeo_new:{g}:{env}", "loeo_new_families", train_m,
                          [e for e in envs if e != env], {env: [m for m in planted[env] if m in test_m]}))
        for loc in sorted(loc_of.unique()):
            loc_envs = [e for e in envs if loc_of[e] == loc]
            folds.append((f"lolo_new:{g}:{loc}", "lolo_new_families", train_m,
                          [e for e in envs if loc_of[e] != loc],
                          {e: [m for m in planted[e] if m in test_m] for e in loc_envs}))

    # year_forward: target season y is predicted from earlier seasons only (retrospective T2).
    year_of = dev.drop_duplicates("env_id").set_index("env_id")["year"]
    seasons = sorted(year_of.unique())
    for y in seasons[1:]:
        train_envs = [e for e in envs if year_of[e] < y]
        seen = set(dev.loc[dev["env_id"].isin(train_envs), "material_id"])
        test_envs = [e for e in envs if year_of[e] == y]
        folds.append((f"year_forward:{y}", "year_forward", sorted(seen), train_envs,
                      {e: list(planted[e]) for e in test_envs}))

    wanted = {}
    for design, model in tasks:
        wanted.setdefault(design, []).append(model)
    rows, fold_log, executed = [], [], 0
    # order folds so that folds sharing training materials are adjacent (decomposition reuse)
    for fold_id, design, train_m, train_envs, test in folds:
        if design not in wanted:
            continue
        if only_envs is not None and not set(test) & set(only_envs):
            continue
        info_all = {}
        for model in wanted[design]:
            kind, settings = MODELS[model]
            preds, info = _predict(kind, settings, solvers, dev, train_m, train_envs, test, fam_of)
            executed += 1
            info_all[model] = info
            for e, mats in test.items():
                rows.extend((design, model, e, m, float(p), fold_id) for m, p in zip(mats, preds[e]))
        fold_log.append({"fold": fold_id, "design": design, "held_out_envs": sorted(test),
                         "train_envs": train_envs, "train_families": families(train_m),
                         "test_families": families([m for ms in test.values() for m in ms]),
                         "train_years": sorted({int(year_of[e]) for e in train_envs}),
                         "test_years": sorted({int(year_of[e]) for e in test}),
                         "models": info_all})

    predictions = pd.DataFrame(rows, columns=evaluator.PREDICTION_COLUMNS + ["fold"])
    predictions["prediction"] = predictions["prediction"].round(6)
    predictions = predictions.sort_values(["design", "model", "env_id", "material_id"]).reset_index(drop=True)
    out.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(out / "predictions.csv", index=False)
    per_env, summary = evaluator.evaluate(predictions, dev)
    per_env.to_csv(out / "metrics_per_env.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    seconds = round(time.time() - started, 1)
    record = {"run_id": run_id, "config": config, "trait": trait, "split": split_path.relative_to(root).as_posix(),
              "predictions_sha256": _sha(out / "predictions.csv"),
              "development_environments": envs, "development_materials": len(materials),
              "max_label_year": int(dev["year"].max()), "folds": fold_log,
              "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
              "seconds": seconds}
    (out / "run_record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    # sidecar, not read by any validator (run_record.json is a validator input and keeps its shape)
    (out / "input_digests.json").write_text(json.dumps(digests, indent=2), encoding="utf-8")
    return out, {"executed_tasks": len(tasks), "folds": executed, "seconds": seconds, "cached": False}


ALL_TASKS = [("loeo_known_materials", m) for m in
             ("ridge", "family_plus_ridge", "family_mean", "own_mean_reference", "env_mean")] + \
            [(d, m) for d in ("loeo_new_families", "lolo_new_families") for m in ("ridge", "env_mean")]
