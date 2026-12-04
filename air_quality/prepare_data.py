"""Create ozone.csv from R's built-in airquality data set (New York, May-September 1973)."""
import argparse
import csv
import hashlib
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED_SHA256 = "61b3114e9d1d9ac96de5ac61523949469c1447d11149f496004d7d0b21e1f899"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("airquality_csv", type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "ozone.csv")
    args = parser.parse_args()
    with args.airquality_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    lines = ["date,ozone_ppb"]
    for r in rows:
        ozone = r["Ozone"].strip()
        lines.append(f"{date(1973, int(r['Month']), int(r['Day'])).isoformat()},{'' if ozone in ('NA', '') else ozone}")
    text = "\n".join(lines) + "\n"
    digest = hashlib.sha256(text.encode()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise SystemExit(f"digest {digest} differs from the file used in the paper ({EXPECTED_SHA256})")
    args.out.write_bytes(text.encode())
    print(f"wrote {args.out} ({len(rows)} days, SHA-256 verified)")


if __name__ == "__main__":
    main()
