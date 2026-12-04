"""Baselines with the authorisation step added."""
from __future__ import annotations

import json
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def write_table(df: pd.DataFrame, name: str, title: str) -> None:
    out = ROOT / "runs" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{name}.csv", index=False)
    print(title)
    print(df.to_string(index=False))

BENCH = ROOT / "runs" / "benchmark"


def main() -> None:
    rows = []
    for f in sorted(BENCH.glob("*/result.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        truth, res = rec["truth"], rec["results"]
        illegal = res["M"]["decision"] == "migration_rejected"
        for m in ("M", "B3a", "B4", "B6a", "B6b"):
            r = res[m]
            d = "migration_rejected" if illegal and m != "M" else r["decision"]
            cost = {"validator_runs": 0, "model_folds": 0} if illegal and m != "M" else r["cost"]
            correct = (d != "accept") if truth == "must_not_accept" else (d == truth)
            rows.append({"method": m if m == "M" else m + "+A", "episode": rec["episode"]["episode_id"],
                         "legal": not illegal, "correct": correct,
                         "false_accept": d == "accept" and truth != "accept",
                         "validator_runs": cost.get("validator_runs", 0), "model_folds": cost.get("model_folds", 0)})
    t = pd.DataFrame(rows)
    g = t.groupby("method").agg(correct=("correct", "sum"), false_accept=("false_accept", "sum"),
                                legal_errors=("correct", lambda c: int((~c[t.loc[c.index, "legal"]]).sum())),
                                validator_runs=("validator_runs", "sum"), model_fits=("model_folds", "sum"))
    g = g.reset_index().rename(columns={"method": "method (+A: with the method's authorization step)"})
    write_table(g, "t13_auth_baselines", "Baselines with the authorization step added (225 benchmark episodes)")
    print(g.to_string(index=False))


if __name__ == "__main__":
    main()
