"""Recreate the SoyNAM validators from the input files using a separate NumPy implementation."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"


def read_inputs():
    manifests = DATA / "manifests/soybean"
    development = json.loads((manifests / "split_frozen.json").read_text())["development"]
    with (manifests / "id_mapping.csv").open() as f:
        groups = {r["material_id"]: r["group"] for r in csv.DictReader(f)
                  if r["status"] == "usable" and r["group"] in development["families"]}
    raw = DATA / "raw/soybean_soynam"
    with gzip.open(next(raw.glob("*progeny*.tsv.gz")), "rt") as f:
        t = csv.reader(f, delimiter="\t")
        selected = [(i, n) for i, n in enumerate(next(t)) if n in groups]
        names = [n for _, n in selected]
        dosage = {"A": 0., "H": 1., "B": 2., "-": float("nan")}
        markers = np.array([[dosage[row[i]] for i, _ in selected] for row in islice(t, 32)]).T
    index = {name: i for i, name in enumerate(names) if np.isfinite(markers[i]).any()}
    reps = defaultdict(list)
    with gzip.open(next(raw.glob("*phenotype*.tsv.gz")), "rt") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            env, material, value = r["Env"], r["Corrected Strain"], r["Yld (kg/ha)"]
            if env in development["environments"] and material in index and value not in ("", "."):
                reps[env, material].append(float(value))
    items = sorted(reps)
    envs = np.array([e for e, n in items])
    families = np.array([groups[n] for e, n in items])
    ids = np.array([index[n] for e, n in items])
    obs = np.array([np.mean(reps[k]) for k in items])
    return index, markers, envs, families, ids, obs


def measures(groups):
    """Independent correlation matrix on rows centred separately within each environment."""
    blocks = [np.asarray(rows, dtype=float).reshape(-1, 2) for rows in groups]
    qc = float(all(np.all(np.isfinite(b[:, 0]) & (b[:, 0] >= 0)) for b in blocks))
    if not blocks or any(len(b) < 3 or np.any(np.ptp(b, axis=0) == 0) for b in blocks):
        return {"universal": qc, "mean_r": None, "pooled_r": None}
    correlations = [np.corrcoef(b.T)[0, 1] for b in blocks]
    centred = np.vstack([b - b.mean(axis=0) for b in blocks])
    return {"universal": qc, "mean_r": float(np.mean(correlations)),
            "pooled_r": float(np.corrcoef(centred.T)[0, 1])}


def audit(result_file):
    index, markers, envs, families, ids, obs = read_inputs()
    train = np.char.startswith(envs, "2011_")
    test = np.char.startswith(envs, "2012_")
    n_called = np.sum(np.isfinite(markers), axis=1)
    dosage = np.divide(np.nansum(markers, axis=1), n_called, where=n_called > 0,
                       out=np.full(len(markers), np.nan))
    archived = json.loads(result_file.read_text())
    traces, n_checked, largest = [], 0, 0.
    for episode in archived["episodes"]:
        kind, change = episode["class"], episode["change"]
        paths = episode["outcomes"]
        if kind in ("unauthorized", "unavailable"):
            expected = "rejected" if kind == "unauthorized" else "defer"
            assert all(p["decision"] == expected and not p["values"] for p in paths.values())
            traces.append({"change": change, "decision": expected})
            continue
        scores = dosage.copy()
        if kind == "genotype":
            _, material, position = change
            ix = index[material]
            original = markers[ix, position - 1]
            assert original in (0., 2.)
            scores[ix] += (2. - 2. * original) / n_called[ix]
        x = scores[ids[train]]
        intercept, slope = np.polynomial.polynomial.polyfit(x, obs[train], 1)
        keep = test.copy()
        if kind == "environment":
            keep &= envs != change
        if kind == "population":
            keep &= families != change
        pred = intercept + slope * scores[ids[keep]]
        joined = np.column_stack([pred, obs[keep]])
        requested_envs = [e for e in np.unique(envs[test]) if kind != "environment" or e != change]
        values = measures([joined[envs[keep] == e] for e in requested_envs])
        statuses = {k: v is not None and v >= int(k == "universal") for k, v in values.items()}
        decision = "accept" if all(statuses.values()) else "stop"
        for policy, outcome in paths.items():
            assert outcome["statuses"] == statuses and outcome["decision"] == decision, (change, policy)
            for key, val in values.items():
                stored = outcome["values"][key]
                if stored is None or val is None:
                    assert stored is val
                else:
                    error = abs(stored - val)
                    assert error <= 1e-12, (change, policy, key, error)
                    largest = max(largest, error)
        n_checked += len(values)
        traces.append({"change": change, "values": values, "statuses": statuses, "decision": decision})
    assert len(traces) == 73 and n_checked == 213
    return {"numpy": np.__version__, "requests": len(traces), "distinct_obligation_comparisons": n_checked,
            "maximum_absolute_difference": largest, "episodes": traces}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.results)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print({k: v for k, v in result.items() if k != "episodes"})
