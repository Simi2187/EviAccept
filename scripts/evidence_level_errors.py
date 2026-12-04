"""Obligation-level comparison with full re-execution on the change benchmark."""
from __future__ import annotations

import json
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
BENCH = ROOT / "runs" / "benchmark"
METHODS = ("M", "B3a", "B4", "B6a", "B6b")
TOL = 1e-4


def quantity(ob: dict):
    d = ob.get("detail") or {}
    if ob["status"] == "missing" or not d:
        return None
    if "violations" in d:
        return ("violations", d["violations"])
    if "value" in d:
        return ("value", d["value"])
    if "min" in d:
        return ("min", d["min"], tuple(sorted(d.get("failing_environments", {}))))
    return ("other", json.dumps(d, sort_keys=True))


def same(a, b) -> bool:
    if a[0] != b[0]:
        return False
    if a[0] in ("value", "min"):
        return abs(a[1] - b[1]) <= TOL and a[2:] == b[2:]
    return a == b


def compare(method_acc: dict, truth_acc: dict) -> list[dict]:
    ref = {o["obligation_id"]: o for o in truth_acc.get("obligations", [])}
    rows = []
    for o in method_acc.get("obligations", []):
        t = ref.get(o["obligation_id"])
        if t is None:
            continue
        qm, qt = quantity(o), quantity(t)
        if qm is None and qt is None:
            kind = "agrees"
        elif qm is None:
            kind = "missing"
        elif qt is None:
            kind = "inadmissible"
        else:
            kind = "agrees" if same(qm, qt) and o["status"] == t["status"] else "wrong_value"
        rows.append({"obligation": o["obligation_id"], "kind": kind, "status": o["status"], "truth_status": t["status"],
                     "quantity": None if qm is None else qm[1], "truth_quantity": None if qt is None else qt[1]})
    return rows


def main() -> None:
    import sys
    global BENCH
    if len(sys.argv) > 1:  # e.g. runs/benchmark_rice
        BENCH = ROOT / sys.argv[1]
    rows = []
    for f in sorted(BENCH.glob("*/result.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        if rec["truth"] == "must_not_accept":
            continue
        truth_acc = rec["results"]["B3b"]["acceptance"]
        for m in METHODS:
            r = rec["results"][m]
            acc = r.get("acceptance") or {}
            base = {**rec["episode"], "method": m, "decision": r["decision"], "truth": rec["truth"]}
            if "obligations" not in acc:  # e.g. a baseline that could not judge at all
                rows.append({**base, "obligation": None, "kind": "no_judgement"})
                continue
            rows += [{**base, **c} for c in compare(acc, truth_acc)]
    table = pd.DataFrame(rows)
    table.to_csv(BENCH / "evidence_level.csv", index=False)

    ob = table[table["obligation"].notna()]
    per_method = ob.groupby("method")["kind"].value_counts().unstack(fill_value=0)
    ep = table.groupby(["method", "episode_id"]).agg(wrong=("kind", lambda k: k.isin(["wrong_value", "inadmissible"]).any()),
                                                    decision=("decision", "first"), truth=("truth", "first"))
    ep["decision_correct"] = ep["decision"] == ep["truth"]
    per_method["episodes_on_wrong_evidence"] = ep.groupby("method")["wrong"].sum()
    per_method["right_for_wrong_reason"] = ep[ep["wrong"] & ep["decision_correct"]].groupby("method").size()
    per_method = per_method.fillna(0).astype(int)
    print("legal episodes:", table["episode_id"].nunique())
    print(per_method.to_string())
    wrong = ob[ob["kind"].isin(["wrong_value", "inadmissible", "missing"])]
    if not wrong.empty:
        print("\nnon-agreeing obligations by change class and kind:")
        print(wrong.groupby(["change_class", "kind", "method"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
