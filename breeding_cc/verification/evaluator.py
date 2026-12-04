"""Independent evaluator for frozen prediction files (metrics frozen in split_frozen.json)."""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_FAMILY_SIZE = 10
TOP_FRACTION = 0.10
PREDICTION_COLUMNS = ["design", "model", "env_id", "material_id", "prediction"]


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _spearman(a: pd.Series, b: pd.Series) -> float:
    return _pearson(a.rank().to_numpy(), b.rank().to_numpy())


def _top_overlap(obs: pd.Series, pred: pd.Series) -> float:
    k = max(1, int(round(TOP_FRACTION * len(obs))))
    if pred.nunique() == 1:
        return float("nan")
    return len(set(obs.nlargest(k).index) & set(pred.nlargest(k).index)) / k


def evaluate(predictions: pd.DataFrame, labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (per-environment metrics, summary averaged over environments)."""
    missing = set(PREDICTION_COLUMNS) - set(predictions.columns)
    if missing:
        raise ValueError(f"prediction file lacks {sorted(missing)}")
    # identifiers compared as strings (numeric ids are read back from CSV as integers)
    predictions = predictions.assign(material_id=predictions["material_id"].astype(str))
    labels = labels.assign(material_id=labels["material_id"].astype(str))
    if predictions.duplicated(["design", "model", "env_id", "material_id"]).any():
        raise ValueError("a material is predicted more than once in the same environment")
    joined = predictions.merge(labels[["env_id", "material_id", "group", "value"]],
                               on=["env_id", "material_id"], how="left", validate="many_to_one")
    unlabelled = int(joined["value"].isna().sum())
    joined = joined.dropna(subset=["value"])

    rows = []
    for (design, model, env), g in joined.groupby(["design", "model", "env_id"]):
        obs = g.set_index("material_id")["value"]
        pred = g.set_index("material_id")["prediction"]
        fam_r = [
            _pearson(f["value"].to_numpy(), f["prediction"].to_numpy())
            for _, f in g.groupby("group") if len(f) >= MIN_FAMILY_SIZE
        ]
        fam_r = [r for r in fam_r if not np.isnan(r)]
        centred_err = (obs - obs.mean()) - (pred - pred.mean())
        rows.append({
            "design": design, "model": model, "env_id": env, "n": len(g),
            "pearson": _pearson(obs.to_numpy(), pred.to_numpy()),
            "within_family_pearson": float(np.mean(fam_r)) if fam_r else float("nan"),
            "n_families": len(fam_r),
            "spearman": _spearman(obs, pred),
            "top10_overlap": _top_overlap(obs, pred),
            "rmse_centred": float(np.sqrt(np.mean(centred_err ** 2))),
        })
    metric_cols = ["pearson", "within_family_pearson", "spearman", "top10_overlap", "rmse_centred"]
    per_env = pd.DataFrame(rows, columns=["design", "model", "env_id", "n", *metric_cols, "n_families"])
    if per_env.empty:  # e.g. every target environment is sealed: nothing can be scored
        return per_env, pd.DataFrame(columns=["design", "model", "n_environments"])
    summary = per_env.groupby(["design", "model"])[metric_cols].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary["n_environments"] = per_env.groupby(["design", "model"]).size()
    summary["unlabelled_predictions_dropped"] = unlabelled
    return per_env, summary.reset_index()
