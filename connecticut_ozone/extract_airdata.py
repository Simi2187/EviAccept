"""Extract the Connecticut monitors from EPA's 2023 daily and annual AirData ZIPs."""
import argparse
import csv
import hashlib
import io
import json
from decimal import Decimal
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
SITES = {"09-005-0005": "Cornwall", "09-003-1003": "East Hartford",
         "09-011-0124": "Groton", "09-013-1001": "Stafford", "09-015-9991": "Abington"}


def selected(path, name):
    with ZipFile(path) as archive, archive.open(name) as raw, io.TextIOWrapper(raw) as f:
        for row in csv.DictReader(f):
            site = "-".join(row[k] for k in ("State Code", "County Code", "Site Num"))
            if site not in SITES or row["POC"] != "1" or row["Parameter Code"] != "44201":
                continue
            if row["Pollutant Standard"] != "Ozone 8-hour 2015" or row["Sample Duration"] != "8-HR RUN AVG BEGIN HOUR":
                continue
            assert row["Units of Measure"] == "Parts per million"
            yield site, row


def ppb(row, field):
    number = Decimal(row[field]) * 1000
    assert number == number.to_integral_value()
    return int(number)


def write_csv(path, fields, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(sorted(rows))


def extract(daily, annual, out):
    out.mkdir(parents=True, exist_ok=True)
    days = [(site, r["Date Local"], ppb(r, "1st Max Value"), r["Event Type"])
            for site, r in selected(daily, "daily_44201_2023.csv")
            if r["Event Type"] in ("None", "Included")]
    assert len(days) == len({(site, d) for site, d, _, _ in days})
    fourths = [(site, r["Event Type"], ppb(r, "4th Max Value"), r["Completeness Indicator"])
               for site, r in selected(annual, "annual_conc_by_monitor_2023.csv")
               if r["Event Type"] in ("No Events", "Events Included", "Concurred Events Excluded")]
    write_csv(out / "daily.csv", ["site_id", "date", "mda8_ppb", "event_type"], days)
    write_csv(out / "annual.csv", ["site_id", "event_type", "fourth_ppb", "complete"], fourths)
    sources = {}
    for path, filename in [(daily, "daily_44201_2023.zip"), (annual, "annual_conc_by_monitor_2023.zip")]:
        sources[filename] = {"url": "https://aqs.epa.gov/aqsweb/airdata/" + filename,
                             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (out / "airdata_sources.json").write_text(json.dumps(sources, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("daily_zip", type=Path)
    parser.add_argument("annual_zip", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    extract(args.daily_zip, args.annual_zip, args.out)
