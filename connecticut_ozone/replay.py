"""Replay the dated Connecticut state request and EPA concurrence on 2023 ozone readings."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
METRIC = "4th-highest-dated-daily-maximum/8-hour/ppb/v1"
K = 4


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Prefix:
    binding: tuple
    exclusions: frozenset
    rows: tuple
    unseen_upper: int

    def record_id(self):
        return digest([self.binding, sorted(self.exclusions), self.rows, self.unseen_upper])


def certify(binding, daily, published):
    values = [v for d, v in published]
    if len(published) != 10 or len({d for d, _ in published}) != 10:
        raise ValueError("Expected ten distinct dated entries")
    if values != sorted(daily.values(), reverse=True)[:10]:
        raise ValueError("Published values do not form a leading prefix")
    if any(daily.get(d) != v for d, v in published):
        raise ValueError("Published date or concentration differs from daily data")
    return Prefix(binding, frozenset(), tuple(published), values[-1])


def derive(record, binding, excluded):
    if record.binding != binding or not record.exclusions <= excluded:
        return None
    survivors = tuple((d, v) for d, v in record.rows if d not in excluded)
    if len(survivors) < K or survivors[K-1][1] < record.unseen_upper:
        return None
    return Prefix(binding, excluded, survivors, record.unseen_upper)


def full_value(daily, excluded):
    values = sorted((v for d, v in daily.items() if d not in excluded), reverse=True)
    return values[K-1] if len(values) >= K else None


def cache_value(published, excluded, daily):
    retained = sorted((v for d, v in published if d not in excluded), reverse=True)
    if len(retained) >= K:
        return retained[K-1], False
    return full_value(daily, excluded), True


def load_daily():
    data = defaultdict(dict)
    with (HERE / "daily.csv").open() as f:
        for r in csv.DictReader(f):
            readings = data[r["site_id"]]
            day = r["date"]
            assert day not in readings and r["event_type"] in ("Included", "None")
            readings[day] = int(r["mda8_ppb"])
    return data


def load_annual():
    with (HERE / "annual.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert all(r["complete"] == "Y" for r in rows)
    return {(r["site_id"], r["event_type"]): int(r["fourth_ppb"]) for r in rows}


def year_pair(value, prior):
    return [value, (sum(prior) + value) // 3]


def run():
    protocol = json.loads((HERE / "study_inputs.json").read_text())
    daily_sites, official_annual = load_daily(), load_annual()
    traces, setup = [], []
    for site, spec in protocol["sites"].items():
        site_id = spec["site_id"]
        daily = daily_sites[site_id]
        date_prefix = str(protocol["scope_year"]) + "-"
        table = [(date_prefix + d, v) for d, v in spec["published_top_ten"]]
        binding = (site_id, protocol["scope_year"], METRIC, digest(daily))
        discrepancies = [{"date": day, "published_ppb": value, "airdata_ppb": daily.get(day)}
                         for day, value in table if daily.get(day) != value]
        try:
            original = certify(binding, daily, table)
            rebuilt = False
        except ValueError:
            # Published records are historical. Qualify a fresh prefix against the replay snapshot.
            table = sorted(daily.items(), key=lambda pair: (-pair[1], pair[0]))[:10]
            original = certify(binding, daily, table)
            rebuilt = True
        setup.append({"site": site, "daily_count": len(daily), "published_differences": discrepancies,
                      "rebuilt_from_daily": rebuilt, "original_record_id": original.record_id()})
        prefix = original
        before = year_pair(full_value(daily, set()), spec["prior_year_fourths"])
        assert before == spec["published_before"]
        base_label = "Events Included" if spec["requested"] else "No Events"
        assert before[0] == official_annual[site_id, base_label]
        for scenario in ("requested", "concurred"):
            excluded = frozenset(date_prefix + d for d in spec[scenario])
            assert excluded <= daily.keys()
            latest = prefix
            prefix = derive(latest, binding, excluded)
            parent = latest
            if prefix is None:
                parent = original
                prefix = derive(original, binding, excluded)
            full = full_value(daily, excluded)
            cache, cache_scan = cache_value(table, excluded, daily)
            used_daily = prefix is None
            witness = [] if used_daily else list(prefix.rows[:K])
            value = full_value(daily, excluded) if used_daily else prefix.rows[K-1][1]
            assert value == full == cache
            pair = year_pair(value, spec["prior_year_fourths"])
            if scenario == "requested":
                expected = spec["published_requested"] or spec["published_before"]
            else:
                label = "Concurred Events Excluded" if excluded else "No Events"
                expected = [official_annual[site_id, label], spec["published_concurred_design"]]
            assert pair == expected, (site, scenario, pair, expected)
            traces.append({"site": site, "scenario": scenario, "excluded": sorted(excluded),
                           "original_fourth_and_design_ppb": before, "fourth_and_design_ppb": pair,
                           "reference_agreement": True, "daily_rows_in_full_scan": len(daily),
                           "source_scope": sorted(parent.exclusions), "record_id": parent.record_id(),
                           "original_record_reselected_after_expansion": parent is not latest,
                           "upper_bound_outside_prefix_ppb": parent.unseen_upper, "four_supporting_dates": witness,
                           "evidence_rule_used_daily_scan": used_daily, "rank_cache_used_daily_scan": cache_scan})
            if prefix is None:
                # A fresh daily scan can provide a new leading prefix for the next revision.
                rows = sorted(((d, v) for d, v in daily.items() if d not in excluded),
                              key=lambda x: (-x[1], x[0]))[:10]
                if len(rows) < K:
                    raise ValueError("No fourth-ranked day in this revision")
                prefix = Prefix(binding, excluded, tuple(rows), rows[-1][1])
        # Guard fixtures, outside the agency scenarios.
        assert derive(original, (*binding[:-1], "different snapshot"), frozenset()) is None
        assert derive(original, (site_id, binding[1], "different metric", binding[-1]), frozenset()) is None
        seven = frozenset(d for d, _ in table[:7])
        assert derive(original, binding, seven) is None
        assert cache_value(table, seven, daily) == (full_value(daily, seven), True)
    assert len(traces) == 10 and sum(t["original_record_reselected_after_expansion"] for t in traces) == 1
    assert all(not t["evidence_rule_used_daily_scan"] and not t["rank_cache_used_daily_scan"] for t in traces)
    return {"metric": METRIC, "daily_record_count": sum(map(len, daily_sites.values())), "preparation": setup, "results": traces}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = run()
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    for t in out["results"]:
        print(t["site"], t["scenario"], t["fourth_and_design_ppb"], t["four_supporting_dates"][-1])
