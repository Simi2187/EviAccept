"""Stress episodes for failure modes outside the benchmark."""
from __future__ import annotations

import copy
import csv
import io
import json
import math
import pathlib
import random
import shutil
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import run_t2_base  # noqa: E402
from build_benchmark import PRIMARY, EVALUATION_TYPES, season_envs  # noqa: E402
from evidence_level_errors import compare  # noqa: E402
from make_t2_contracts import season_population  # noqa: E402
from run_benchmark import unavailable_for  # noqa: E402
from run_full_key_cache import full_key_cache  # noqa: E402
from breeding_cc.contracts.model import load_contract, validate_contract  # noqa: E402
from breeding_cc.dependency import baselines as bl  # noqa: E402
from breeding_cc.dependency import incremental  # noqa: E402
from breeding_cc.evolution import changes as ch  # noqa: E402
from breeding_cc.evolution.authorization import PRE_EVALUATION, ChangeRequest  # noqa: E402
from breeding_cc.evolution.migration import MigrationStore  # noqa: E402
from breeding_cc.harness.evidence_store import EvidenceStore, seal_record  # noqa: E402
from breeding_cc.verification import validators  # noqa: E402

OUT = ROOT / "runs" / "stress"
TRAIT_FILE = ROOT / "data/raw/maize_g2f/Training_data/1_Training_Trait_Data_2014_2023.csv"
VCF = ROOT / "data/raw/maize_g2f/Training_data/5_Genotype_Data_All_2014_2025_Hybrids.vcf"
IDMAP = ROOT / "data/manifests/maize/id_mapping.csv"
DATA_BLOCKS = [f"maize_{t}_{y}" for y in (2016, 2018, 2020) for t in ("t2_yield", "t3_select")]


def req(cats, why) -> dict:
    return {"change_id": "", "authorized_by": "reviewer (stress test)", "authorized_categories": list(cats),
            "trigger_kind": PRE_EVALUATION, "trigger_description": why, "rationale": why,
            "goal_owner_approval": False}


def v2(v1: dict, *edits) -> dict:
    raw = copy.deepcopy(v1)
    raw["version"] = 2
    for e in edits:
        e(raw)
    return raw


def wording(r):
    r["description"] = r["description"] + " (re-accepted after a data or record change)"


def primary_of(v1: dict) -> dict:
    return next(o for o in v1["obligations"] if o["id"] == PRIMARY[v1["scope"]["intended_use"]])


def base_records(block: str) -> list[pathlib.Path]:
    return sorted((ROOT / "runs" / "benchmark" / "_base" / block).glob("*.json"))


def record_for(block: str, validator: str) -> tuple[pathlib.Path, dict]:
    for p in base_records(block):
        r = json.loads(p.read_text(encoding="utf-8"))
        if r["producer"]["validator"] == validator:
            return p, r
    raise KeyError(validator)


# ---------------------------------------------------------------- in-place data changes (maize)
class Patch:
    """Replace a file's bytes for one episode and restore them afterwards."""

    def __init__(self, path: pathlib.Path, new_bytes: bytes):
        self.path, self.new = path, new_bytes

    def __enter__(self):
        self.old = self.path.read_bytes()
        self.path.write_bytes(self.new)
        return self

    def __exit__(self, *exc):
        self.path.write_bytes(self.old)


def population_hybrids_in(v1: dict, env: str, n: int) -> list[str]:
    ids = pd.read_csv(IDMAP, dtype={"material_id": str})
    usable = set(ids[(ids["status"] == "usable") & ids["in_genotype"].astype(bool)]["material_id"])
    rows = [r for r in csv.DictReader(io.StringIO(TRAIT_FILE.read_text(encoding="utf-8")))
            if r["Env"] == env and r["Hybrid_Parent2"] in set(v1["scope"]["population"]) and r["Hybrid"] in usable
            and r["Yield_Mg_ha"] not in ("", "NA")]
    return sorted({r["Hybrid"] for r in rows})[:n]


def corrected_labels(v1: dict) -> bytes:
    env = v1["scope"]["environments"][0]
    hybrids = set(population_hybrids_in(v1, env, 5))
    lines = TRAIT_FILE.read_text(encoding="utf-8").splitlines(keepends=True)
    header = next(csv.reader([lines[0]]))
    iy, ie, ih = header.index("Yield_Mg_ha"), header.index("Env"), header.index("Hybrid")
    out = [lines[0]]
    for line in lines[1:]:
        f = next(csv.reader([line]))
        if len(f) > iy and f[ie] == env and f[ih] in hybrids and f[iy] not in ("", "NA"):
            f[iy] = repr(float(f[iy]) * 1.5)
            buf = io.StringIO()
            csv.writer(buf, lineterminator=line[len(line.rstrip("\r\n")):] or "\n").writerow(f)
            line = buf.getvalue()
        out.append(line)
    return "".join(out).encode("utf-8")


def changed_genotypes(v1: dict) -> bytes:
    env = v1["scope"]["environments"][0]
    hybrids = population_hybrids_in(v1, env, 3)
    flip = {"0/0": "1/1", "1/1": "0/0", "0|0": "1|1", "1|1": "0|0"}
    out, cols, changed = [], None, 0
    with VCF.open(encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#CHROM"):
                header = line.rstrip("\n").split("\t")
                cols = [header.index(h) for h in hybrids if h in header]
            elif not line.startswith("#") and changed < 2000:
                f = line.rstrip("\n").split("\t")
                for c in cols:
                    f[c] = flip.get(f[c], f[c])
                line = "\t".join(f) + "\n"
                changed += 1
            out.append(line)
    return "".join(out).encode("utf-8")


def changed_id_mapping(v1: dict) -> bytes:
    env = v1["scope"]["environments"][0]
    target = population_hybrids_in(v1, env, 1)[0]
    ids = pd.read_csv(IDMAP, dtype=str, keep_default_na=False)
    i = ids.index[ids["material_id"] == target][0]
    ids.loc[i, "status"], ids.loc[i, "exclusion_reason"] = "excluded", "identifier revised by the data provider"
    buf = io.StringIO()
    ids.to_csv(buf, index=False, lineterminator="\n")
    return buf.getvalue().encode("utf-8")


# ---------------------------------------------------------------- episode runner
def run_episode(block: str, category: str, target_raw: dict, request: dict, data_patch=None, store_edit=None,
                inject=None, version=None, omit_phenotype_record=False) -> dict:
    v1 = load_contract(ROOT / f"contracts/t2/{block}_v1.yaml")
    target = validate_contract(target_raw)
    work = OUT / f"{block}__{category}{'' if 'tag' not in request else '_' + request['tag']}"
    request = {k: v for k, v in request.items() if k != "tag"}
    if work.exists():
        shutil.rmtree(work)
    store = EvidenceStore(work / "evidence")
    for p in base_records(block):
        shutil.copy(p, store.directory / p.name)
    if store_edit:
        store_edit(store.directory)
    old = store.all()
    base_run = run_t2_base.base_run(v1.scope["crop"])
    sidecar = base_run / "input_digests.json"
    sidecar_bytes = sidecar.read_bytes()
    if omit_phenotype_record:
        d = json.loads(sidecar_bytes)
        sidecar.write_text(json.dumps({k: h for k, h in d.items() if "Trait_Data" not in k}), encoding="utf-8")
    request["change_id"] = f"{block}:stress:{category}"
    cr = ChangeRequest(**{a: (tuple(b) if a == "authorized_categories" else b) for a, b in request.items()})
    patches = [Patch(p, b) for p, b in (data_patch or [])]
    if version:
        validators.VERSION = version
    row = {"block": block, "category": category}
    try:
        for p in patches:
            p.__enter__()
        state = work / "state"
        args = (v1, target, cr, base_run, ROOT, store, MigrationStore(work / "migrations"), unavailable_for("maize"
                if block.startswith("maize") else "soybean"), work / "runs_M")
        if inject == "task":
            original = incremental.run_t1

            def failing(*a, **kw):
                raise RuntimeError("injected prediction-task failure")
            incremental.run_t1 = failing
            try:
                incremental.revalidate(*args, state_dir=state)
                row["failure_injection"] = "no failure raised"
            except RuntimeError:
                row["failure_injection"] = "unchanged" if not (state / f"active_{v1.contract_id}.json").exists() \
                    else "PARTIAL ACTIVATION"
            finally:
                incremental.run_t1 = original
        started = time.time()
        m = incremental.revalidate(*args, state_dir=state)
        row["M_seconds"] = round(time.time() - started, 2)
        f = bl.full_reexecution(target, ROOT, work / "runs_F")
        others = {
            "B4full": full_key_cache(v1, target, old, base_run, work / "runs_B4full"),
            "B6a": bl.assurance_subset(target, old, ROOT, base_run, work / "runs_B6a"),
            "B6b": bl.assurance_conservative(target, v1, old, ROOT, base_run, work / "runs_B6b"),
        }
    finally:
        for p in reversed(patches):
            p.__exit__(None, None, None)
        sidecar.write_bytes(sidecar_bytes)
        validators.VERSION = "v1"
        for sub in work.glob("runs_*"):
            shutil.rmtree(sub, ignore_errors=True)
    ev = compare(m.get("acceptance") or {}, f["acceptance"])
    row.update({
        "M_decision": m["decision"], "F_decision": f["decision"], "decision_agree": m["decision"] == f["decision"],
        "obligations": len(ev), "obligations_agree": sum(c["kind"] == "agrees" for c in ev),
        "M_validator_runs": m["cost"]["validator_runs"], "M_model_fits": m["cost"]["model_folds"],
        "F_validator_runs": f["cost"]["validator_runs"], "F_model_fits": f["cost"]["model_folds"],
        "coverage_gap": ";".join(m.get("coverage_gap") or []),
        "planning_failure": sum(p["action"] == "planning_failure" for p in m.get("plan", [])),
        "actions": ";".join(sorted({p["action"] + ("/" + p["derivation"] if p.get("derivation") else "")
                                   for p in m.get("plan", [])})),
    })
    for k, r in others.items():
        row[f"{k}_decision"] = r["decision"]
        row[f"{k}_agree"] = r["decision"] == f["decision"]
        row[f"{k}_obligations_agree"] = sum(c["kind"] == "agrees" for c in compare(r.get("acceptance") or {},
                                                                                     f["acceptance"]))
    (work / "result.json").write_text(json.dumps({"row": row, "M": m, "F": f}, indent=1, default=str),
                                      encoding="utf-8")
    print(f"{block:24s} {category:20s} M={m['decision']:7s} F={f['decision']:7s} ob {row['obligations_agree']}/"
          f"{row['obligations']} val {row['M_validator_runs']}/{row['F_validator_runs']} fits {row['M_model_fits']}/"
          f"{row['F_model_fits']} gap={row['coverage_gap'] or '-'} B4*={row['B4full_decision']} "
          f"B6a={row['B6a_decision']} B6b={row['B6b_decision']} {row.get('failure_injection', '')}", flush=True)
    return row


def primary_values(block: str, v1: dict, envs: list[str]) -> float:
    ob = primary_of(v1)
    _, rec = record_for(block, ob["validator"])
    per = rec["result"]["per_environment"]
    return float(np.mean([per[e][ob["metric"]] for e in envs]))


def episodes():
    blocks = sorted(p.name[:-8] for p in (ROOT / "contracts" / "t2").glob("*_v1.yaml"))
    for block in blocks:
        v1 = json.loads(json.dumps(load_contract(ROOT / f"contracts/t2/{block}_v1.yaml").raw))
        y, crop = v1["scope"]["info_cutoff_year"], v1["scope"]["crop"]
        pid = PRIMARY[v1["scope"]["intended_use"]]
        rng = random.Random(20261013 + y + (0 if crop == "maize" else 10000) + (0 if "t2" in block else 500))
        if block in DATA_BLOCKS:
            yield block, "label_correction", v2(v1, wording), req([], "labels corrected"), \
                {"data_patch": [(TRAIT_FILE, corrected_labels(v1))]}
            yield block, "genotype_change", v2(v1, wording), req([], "genotypes re-called"), \
                {"data_patch": [(VCF, changed_genotypes(v1))]}
            yield block, "id_mapping_change", v2(v1, wording), req([], "identifier mapping revised"), \
                {"data_patch": [(IDMAP, changed_id_mapping(v1))]}
            yield block, "dependency_omission", v2(v1, wording), req([], "labels corrected"), \
                {"data_patch": [(TRAIT_FILE, corrected_labels(v1))], "omit_phenotype_record": True}

        def versions(r):
            for o in r["obligations"]:
                o["accepted_validator_versions"] = ["v2"]
        yield block, "validator_version", v2(v1, versions), req([ch.IMPLEMENTATION], "validators replaced"), \
            {"version": "v2"}

        nxt = season_envs(crop, y + 1)
        nxt_pop = season_population(crop, nxt) or v1["scope"]["population"]

        def multi(r):
            r["scope"]["environments"] = r["scope"]["environments"] + nxt
            union = sorted(set(r["scope"]["population"]) | set(nxt_pop))
            r["scope"]["population"] = sorted(rng.sample(union, max(2, round(0.3 * len(union)))))
            r["scope"]["info_cutoff_year"] = y + 1
            o = next(o for o in r["obligations"] if o["id"] == pid)
            o["threshold"] = round(o["threshold"] + 0.05, 4)
        yield block, "multi_field", v2(v1, multi), req([ch.SCOPE, ch.STRENGTHENING], "several changes at once"), {}

        def corrupt(d):
            p, r = record_for(block, primary_of(v1)["validator"])
            r = json.loads((d / p.name).read_text(encoding="utf-8"))
            env = sorted(r["result"]["per_environment"])[0]
            r["result"]["per_environment"][env][primary_of(v1)["metric"]] += 0.5  # not re-sealed
            (d / p.name).write_text(json.dumps(r), encoding="utf-8")
        yield block, "corrupted_evidence", v2(v1, wording), req([], "record re-checked"), {"store_edit": corrupt}

        subset = sorted(rng.sample(v1["scope"]["population"], max(2, round(0.3 * len(v1["scope"]["population"])))))

        def failing_qc(d):
            p, r = record_for(block, "sample_qc")
            (d / p.name).unlink()
            r = {k: v for k, v in r.items() if k != "evidence_id"}
            r["result"] = {**r["result"], "violations": 3,
                           "problems": [{"material_id": f"outside_subset_{i}", "issue": "injected"} for i in range(3)]}
            sealed = seal_record(r)
            (d / f"{sealed['evidence_id']}.json").write_text(json.dumps(sealed), encoding="utf-8")
        yield block, "failed_universal", v2(v1, lambda r: r["scope"].__setitem__("population", subset)), \
            req([ch.SCOPE], "focus on a subset of groups"), {"store_edit": failing_qc}

        old_thr = primary_of(v1)["threshold"]
        full = primary_values(block, v1, v1["scope"]["environments"])
        half = v1["scope"]["environments"][: max(1, len(v1["scope"]["environments"]) // 2)]
        sub = primary_values(block, v1, half)
        for tag, value, envs in (("full_equal", full, None), ("full_next", math.nextafter(full, math.inf), None),
                                 ("half_equal", sub, half), ("half_next", math.nextafter(sub, math.inf), half)):
            if value <= old_thr:
                continue  # setting the threshold would weaken the contract

            def set_thr(r, value=value, envs=envs):
                next(o for o in r["obligations"] if o["id"] == pid)["threshold"] = value
                if envs is not None:
                    r["scope"]["environments"] = list(envs)
            cats = [ch.STRENGTHENING] + ([ch.SCOPE] if envs is not None else [])
            yield block, "near_threshold", v2(v1, set_thr), {**req(cats, "threshold at the observed value"),
                                                             "tag": tag}, {}

        def upgrade(r):
            for o in r["obligations"]:
                if o["evidence_type"] in EVALUATION_TYPES:
                    o["model"] = "family_plus_ridge_dense"
        yield block, "task_failure", v2(v1, upgrade), req([ch.IMPLEMENTATION], "capability upgraded"), \
            {"inject": "task"}


def main() -> None:
    if (ROOT / "paper").exists():
        sys.exit("run from a disposable copy of the project: this script edits data files in place")
    only = set(sys.argv[1:])
    rows = []
    OUT.mkdir(parents=True, exist_ok=True)
    for block, category, target, request, opts in episodes():
        if only and category not in only and block not in only:
            continue
        rows.append(run_episode(block, category, target, request, **opts))
        pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    t = pd.DataFrame(rows)
    g = t.groupby("category").agg(n=("block", "count"), M_agree=("decision_agree", "sum"),
                                  ob=("obligations", "sum"), ob_agree=("obligations_agree", "sum"),
                                  gap=("coverage_gap", lambda s: int((s != "").sum())),
                                  planning_failure=("planning_failure", "sum"),
                                  B4full_agree=("B4full_agree", "sum"), B6a_agree=("B6a_agree", "sum"),
                                  B6b_agree=("B6b_agree", "sum"),
                                  M_val=("M_validator_runs", "sum"), F_val=("F_validator_runs", "sum"))
    print(g.to_string())
    print(t["failure_injection"].dropna().value_counts().to_dict() if "failure_injection" in t else "")


if __name__ == "__main__":
    main()
