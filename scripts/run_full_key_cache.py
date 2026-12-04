"""Full-key cache baselines B4* and B4*+A."""
from __future__ import annotations

import json
import pathlib
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402

from breeding_cc.contracts.model import load_contract, validate_contract  # noqa: E402
from breeding_cc.dependency import baselines as bl  # noqa: E402
from breeding_cc.harness.snapshot import file_sha256  # noqa: E402
import run_t2_base  # noqa: E402
from evidence_level_errors import compare  # noqa: E402

SETS = {"main": ("benchmark/episodes.json", "runs/benchmark"),
        "rice": ("benchmark/episodes_rice.json", "runs/benchmark_rice"),
        "rq4": ("benchmark/episodes_rq4.json", "runs/benchmark_rq4")}
SCOPE_KEY = ("crop", "trait", "trait_unit", "population", "environments", "info_cutoff_year", "intended_use")


def full_key_cache(source, target, old_evidence, base_run, run_root):
    same_scope = all(source.scope.get(k) == target.scope.get(k) for k in SCOPE_KEY)

    def keep(e, ob):
        if not bl._same(e, ob) or not same_scope:
            return False
        if ob.accepted_validator_versions and e["producer"].get("version") not in ob.accepted_validator_versions:
            return False
        return all((ROOT / rel).exists() and file_sha256(ROOT / rel) == d for rel, d in e["inputs"].items())
    return bl._reuse_decision(target, old_evidence, keep, ROOT, base_run, run_root)


def run(which: str) -> list[dict]:
    episodes_file, bench = SETS[which]
    bench = ROOT / bench
    rows = []
    for ep in json.loads((ROOT / episodes_file).read_text(encoding="utf-8")):
        work = bench / ep["episode_id"].replace(":", "__")
        rec = json.loads((work / "result.json").read_text(encoding="utf-8"))
        v1 = load_contract(ROOT / ep["source_contract"])
        target = validate_contract(ep["target"])
        base_run = run_t2_base.base_run(ep["crop"])
        old = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((bench / "_base" / ep["block"]).glob("*.json"))]
        run_root = work / "runs_B4full"
        r = full_key_cache(v1, target, old, base_run, run_root)
        shutil.rmtree(run_root, ignore_errors=True)
        (work / "full_key_cache.json").write_text(json.dumps(r, indent=1, ensure_ascii=False, default=str),
                                                 encoding="utf-8")
        truth = rec["truth"]
        legal = rec["results"]["M"]["decision"] != "migration_rejected"
        d = r["decision"]
        ev = compare(r.get("acceptance") or {}, rec["results"]["B3b"]["acceptance"]) if legal else []
        row = {**rec["episode"], "set": which, "legal": legal, "truth": truth, "decision": d,
               "correct": d == truth if legal else d != "accept",
               "false_accept": d == "accept" and truth != "accept",
               "validator_runs": r["cost"]["validator_runs"], "model_folds": r["cost"]["model_folds"],
               "seconds": r["seconds"],
               "obligations": len(ev), "obligations_agree": sum(c["kind"] == "agrees" for c in ev),
               "M_validator_runs": rec["results"]["M"]["cost"]["validator_runs"],
               "B6b_validator_runs": rec["results"]["B6b"]["cost"]["validator_runs"]}
        rows.append(row)
        print(f"{ep['episode_id']:48s} {d:10s} truth={truth:16s} val={row['validator_runs']} "
              f"(M {row['M_validator_runs']}, B6b {row['B6b_validator_runs']})", flush=True)
    return rows


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    rows = []
    for w in (SETS if which == "all" else [which]):
        rows += run(w)
    out = ROOT / "runs" / "full_key_cache"
    out.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame(rows)
    t.to_csv(out / f"summary_{which}.csv", index=False)
    for w, s in t.groupby("set"):
        legal = s[s["legal"]]
        print(f"\n[{w}] episodes={len(s)} legal correct={int(legal['correct'].sum())}/{len(legal)} "
              f"illegal non-accept={int(s[~s['legal']]['correct'].sum())}/{int((~s['legal']).sum())} "
              f"FA={int(s['false_accept'].sum())} | validator runs: all={int(s['validator_runs'].sum())}, "
              f"legal={int(legal['validator_runs'].sum())} (M {int(legal['M_validator_runs'].sum())}, "
              f"B6b {int(legal['B6b_validator_runs'].sum())}) | fits legal={int(legal['model_folds'].sum())} | "
              f"obligations agree {int(legal['obligations_agree'].sum())}/{int(legal['obligations'].sum())}")
        print(legal.groupby("change_class")[["validator_runs", "M_validator_runs", "B6b_validator_runs"]].sum().to_string())


if __name__ == "__main__":
    main()
