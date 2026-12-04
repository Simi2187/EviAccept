"""Genomic prediction of a material's main (across-environment) genetic value."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MAX_MARKER_MISSING = 0.5
MIN_MAF = 0.05
ALPHA_GRID = np.logspace(-1, 6, 29)


@dataclass
class MarkerTransform:
    """Marker filter and imputation fitted on training materials."""

    markers: pd.Index
    means: pd.Series

    @classmethod
    def fit(cls, geno_train: pd.DataFrame, max_missing: float = MAX_MARKER_MISSING,
            min_maf: float = MIN_MAF) -> "MarkerTransform":
        missing = geno_train.isna().mean()
        p = geno_train.mean() / 2.0
        maf = np.minimum(p, 1 - p)
        keep = geno_train.columns[(missing <= max_missing) & (maf >= min_maf)]
        return cls(markers=keep, means=geno_train[keep].mean())

    def apply(self, geno: pd.DataFrame) -> np.ndarray:
        x = geno[self.markers].fillna(self.means)
        return (x - self.means).to_numpy()


class KernelRidge:
    """Linear-kernel ridge regression with GCV-selected penalty."""

    def __init__(self, x_train: np.ndarray):
        self.x_train = x_train
        kernel = x_train @ x_train.T
        self.eigval, self.eigvec = np.linalg.eigh(kernel)
        self.eigval = np.clip(self.eigval, 0.0, None)

    def fit(self, y: np.ndarray, mask: np.ndarray | None = None) -> "FittedRidge":
        """Fit to y; mask selects the training materials that have a target (rest ignored)."""
        if mask is not None and not mask.all():
            # Materials without a target in this fold: fall back to a fresh decomposition.
            return KernelRidge(self.x_train[mask]).fit(y[mask])
        mu = float(y.mean())
        uy = self.eigvec.T @ (y - mu)
        n = len(y)
        best = None
        for alpha in ALPHA_GRID:
            shrink = self.eigval / (self.eigval + alpha)
            resid = (y - mu) - self.eigvec @ (shrink * uy)
            dof = shrink.sum()
            gcv = n * float(resid @ resid) / (n - dof) ** 2
            if best is None or gcv < best[0]:
                best = (gcv, alpha)
        alpha = best[1]
        dual = self.eigvec @ (uy / (self.eigval + alpha))
        return FittedRidge(x_train=self.x_train, dual=dual, intercept=mu, alpha=alpha, gcv=best[0])


@dataclass
class FittedRidge:
    x_train: np.ndarray
    dual: np.ndarray
    intercept: float
    alpha: float
    gcv: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.intercept + (x @ self.x_train.T) @ self.dual


def main_effect_targets(env_means: pd.DataFrame, materials: list[str]) -> pd.Series:
    """Per-material mean of environment-centred values over the given records.

    Environment centring uses only the supplied (training) records, so held-out materials
    never influence the environment means.
    """
    rec = env_means[env_means["material_id"].isin(materials)].copy()
    rec["centred"] = rec["value"] - rec.groupby("env_id")["value"].transform("mean")
    return rec.groupby("material_id")["centred"].mean()
