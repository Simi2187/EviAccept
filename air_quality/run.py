"""Matched component caching and witness-based restriction on recorded daily ozone means."""
import argparse
import csv
import hashlib
import json
import platform
import statistics
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
THRESHOLD = 80
VERSION = "recorded-ozone-strict-gt-v1"
SOURCE_KEY = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@dataclass(frozen=True)
class Component:
    start: int
    stop: int
    observed: int
    witness: tuple | None


def prepare(values, months, bound):
    records = []
    for first, stop in months:
        observed = [(i, values[i]) for i in range(first, stop) if values[i] is not None]
        witness = next(((i, v) for i, v in observed if v > bound), None)
        records.append(Component(first, stop, len(observed), witness))
    return records


def scan(values, start, end, bound):
    known, reads = False, 0
    for i in range(start, end):
        reads += 1
        v = values[i]
        if v is not None:
            known = True
            if v > bound:
                return True, reads
    return (False if known else None), reads


def query(values, window, binding, saved_key, components, use_rules):
    """Return a three-valued decision and counts. Both policies share scope and evidence keys."""
    start, end = window
    bound = binding[-1]
    if binding != saved_key:
        decision, reads = scan(values, start, end, bound)
        return decision, 1, reads, "changed-input"
    pieces = [(m, max(m.start, start), min(m.stop, end)) for m in components
              if m.start < end and m.stop > start]
    known = False
    partial = []
    for m, a, b in pieces:
        if (a, b) == (m.start, m.stop):
            if m.witness is not None:
                return True, 0, 0, "whole-positive"
            known |= m.observed > 0
        else:
            partial.append((m, a, b))
    scans, reads = 0, 0
    reason = "whole"
    for m, a, b in partial:
        if use_rules:
            if m.witness is not None:
                day, reading = m.witness
                if a <= day < b and reading > bound:
                    return True, scans, reads, "retained-witness"
            elif m.observed == 0 or b - a > m.stop - m.start - m.observed:
                known |= m.observed > 0
                reason = "negative-component"
                continue
        value, count = scan(values, a, b, bound)
        scans += 1
        reads += count
        reason = "scan"
        if value is True:
            return True, scans, reads, reason
        known |= value is False
    return (False if known else None), scans, reads, reason


def oracle(values, window, bound):
    measured = [v for v in values[slice(*window)] if v is not None]
    return max(measured) > bound if measured else None


def checks():
    old = (None, 80, 83, 92, None)
    records = prepare(old, [(0, 5)], 80)
    key = ("old", VERSION, SOURCE_KEY, 80)
    for target, expected in [((2, 4), True), ((3, 5), True), ((0, 2), False), ((4, 5), None)]:
        assert oracle(old, target, 80) is expected
        for rules in (False, True):
            assert query(old, target, key, key, records, rules)[0] is expected
    negatives = (None, 80, 60, 40)
    neg_records = prepare(negatives, [(0, 4)], 80)
    neg_key = ("negatives", VERSION, SOURCE_KEY, 80)
    assert query(negatives, (0, 3), neg_key, neg_key, neg_records, True) == (False, 0, 0, "negative-component")
    assert query(negatives, (0, 1), neg_key, neg_key, neg_records, True)[0] is None
    for new_data, bound, new_key in [
        ((None, 80, 70, 72, None), 80, ("new", VERSION, SOURCE_KEY, 80)),
        (old, 95, ("old", VERSION, SOURCE_KEY, 95)),
        (old, 80, ("old", "new-version", SOURCE_KEY, 80))]:
        for use_rules in (False, True):
            result = query(new_data, (1, 4), new_key, key, records, use_rules)
            assert result[0] is oracle(new_data, (1, 4), bound) and result[3] == "changed-input"


def run():
    checks()
    path = HERE / "ozone.csv"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    dates = [date.fromisoformat(r["date"]) for r in rows]
    assert dates == [date(1973, 5, 1) + timedelta(days=i) for i in range(153)]
    values = tuple(int(r["ozone_ppb"]) if r["ozone_ppb"] else None for r in rows)
    starts = [i for i, d in enumerate(dates) if d.day == 1]
    months = list(zip(starts, starts[1:] + [len(rows)]))
    key = (hashlib.sha256(path.read_bytes()).hexdigest(), VERSION, SOURCE_KEY, THRESHOLD)
    windows = [(i, i + 7) for i in range(len(rows) - 6)] + months + [(0, len(rows))]
    records = prepare(values, months, THRESHOLD)

    current_key = tuple(list(key))  # Same immutable input snapshot, separate request binding.

    def execute(window, use_rules):
        return query(values, window, current_key, key, records, use_rules)

    traces = []
    for window in windows:
        expected = oracle(values, window, THRESHOLD)
        plain, rules = execute(window, False), execute(window, True)
        assert plain[0] is expected and rules[0] is expected, window
        traces.append({"from": dates[window[0]].isoformat(), "through": dates[window[1]-1].isoformat(),
                       "decision": expected, "component": plain[1:], "rules": rules[1:]})
    def batch(mode):
        for window in windows:
            execute(window, mode)

    for mode in (False, True):
        batch(mode)
    times = {"component": [], "rules": [], "build": []}
    for trial in range(31):
        for mode in ((False, True) if trial % 2 == 0 else (True, False)):
            start = perf_counter_ns()
            for _ in range(20):
                batch(mode)
            times["rules" if mode else "component"].append((perf_counter_ns() - start) / 20 / 1000)
        start = perf_counter_ns()
        for _ in range(20):
            prepare(values, months, THRESHOLD)
        times["build"].append((perf_counter_ns() - start) / 20 / 1000)
    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        cpu = next((s.partition(":")[2].strip() for s in cpuinfo.read_text().splitlines()
                    if s.startswith("model name")), cpu)
    return {"data_sha256": key[0], "protocol_sha256": hashlib.sha256((HERE/"protocol.md").read_bytes()).hexdigest(),
            "rule_sha256": SOURCE_KEY, "observed_days": sum(v is not None for v in values),
            "windows": traces, "median_microseconds": {k: statistics.median(v) for k, v in times.items()},
            "batch_microseconds": times, "python": sys.version.split()[0], "cpu": cpu, "os": platform.system()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = run()
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(results["median_microseconds"])
