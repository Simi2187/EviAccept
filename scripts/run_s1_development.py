"""Yield prediction (task T1) on development data only, for one crop."""
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from breeding_cc.capabilities.workflow_t1 import ALL_TASKS, run_t1  # noqa: E402

# Rice is a single panel: only designs that keep materials known are defined.
KNOWN_ONLY = [t for t in ALL_TASKS if t[0] == "loeo_known_materials"]


def main() -> None:
    args = sys.argv[1:]
    crop = args[args.index("--crop") + 1] if "--crop" in args else "soybean"
    out_root = ROOT / "runs" / "s1" if crop == "soybean" else ROOT / "runs" / "s1" / crop
    tasks = KNOWN_ONLY if crop == "rice" else ALL_TASKS
    run_dir, cost = run_t1(ROOT, ROOT / "data" / "manifests" / crop / "split_frozen.json",
                           out_root, tasks, force="--force" in args, crop=crop)
    summary = pd.read_csv(run_dir / "summary.csv")
    pd.set_option("display.width", 200)
    print(summary[["design", "model", "pearson_mean", "within_family_pearson_mean", "spearman_mean",
                   "top10_overlap_mean", "rmse_centred_mean", "n_environments"]].round(3).to_string(index=False))
    print(f"\nrun: {run_dir}  {cost}")


if __name__ == "__main__":
    main()
