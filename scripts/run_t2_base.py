"""Base run for the benchmark blocks of one crop: the prediction artefact the block's v1 evidence is built on."""
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from breeding_cc.capabilities.workflow_t1 import run_t1  # noqa: E402

TASKS = [("year_forward", m) for m in ("family_plus_ridge", "family_mean", "ridge", "env_mean")]
CROP_TASKS = {"rice": [("loeo_known_materials", m) for m in ("ridge", "family_mean")]}


def base_run(crop: str) -> pathlib.Path:
    runs = sorted((p for p in (ROOT / "runs" / "t2" / crop).iterdir() if (p / "predictions.csv").exists()),
                  key=lambda p: p.stat().st_mtime)
    return runs[-1]


def main() -> None:
    crop = sys.argv[1]
    run_dir, cost = run_t1(ROOT, ROOT / "data" / "manifests" / crop / "split_frozen.json",
                           ROOT / "runs" / "t2" / crop, CROP_TASKS.get(crop, TASKS), crop=crop)
    s = pd.read_csv(run_dir / "summary.csv")
    print(s[["design", "model", "pearson_mean", "within_family_pearson_mean", "n_environments"]].round(3).to_string(index=False))
    print(run_dir, cost)


if __name__ == "__main__":
    main()
