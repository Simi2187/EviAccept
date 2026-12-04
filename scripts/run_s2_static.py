"""Static contract check of the T1 workflow."""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from breeding_cc.contracts.model import load_contract  # noqa: E402
from breeding_cc.harness import evidence_builder  # noqa: E402
from breeding_cc.harness.acceptance import decide  # noqa: E402
from breeding_cc.harness.evidence_store import EvidenceStore  # noqa: E402
from breeding_cc.harness.snapshot import make_snapshot  # noqa: E402

CONTRACT = ROOT / "contracts" / "soybean_t1_yield_v1.yaml"


def latest_s1_run() -> pathlib.Path:
    """Latest soybean S1 run (crop sub-folders such as runs/s1/maize are not run directories)."""
    runs = sorted((p for p in (ROOT / "runs" / "s1").iterdir() if (p / "predictions.csv").exists()),
                  key=lambda p: p.stat().st_mtime)
    return runs[-1]


def build_evidence(contract, snapshot, run_dir: pathlib.Path) -> list[dict]:
    # Also recorded: the new-family evaluation. It is real evidence, but about a different claim;
    # the control plane must not use it for T1's obligations.
    return evidence_builder.build_full(contract, snapshot, run_dir, ROOT,
                                       extra=[("heldout_env_eval", "loeo_new_families", "ridge")])


def main() -> None:
    run_dir = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else latest_s1_run()
    contract = load_contract(CONTRACT)
    snapshot = make_snapshot(contract, ROOT)
    store = EvidenceStore(ROOT / "evidence" / contract.contract_id)
    evidence = [store.add(r) for r in build_evidence(contract, snapshot, run_dir)]
    result = decide(contract, snapshot, evidence, ROOT)

    out = ROOT / "runs" / "s2" / f"acceptance_{snapshot['snapshot_id'][:10]}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"run": run_dir.relative_to(ROOT).as_posix(), "snapshot": snapshot, **result},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"decision: {result['decision']}  ({result['reason']})")
    for o in result["obligations"]:
        print(f"  {o['obligation_id']:18s} {o['status']:8s} {o['detail']}")
    print(f"record: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
