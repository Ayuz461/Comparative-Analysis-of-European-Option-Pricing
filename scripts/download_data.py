"""Download NSE's daily F&O bhavcopies (free, public) into data/raw.

    python scripts/download_data.py --start 2024-07-08 --end 2026-12-03

The study starts on 8 July 2024 because NSE moved to its current (UDiFF) file
format that day. Existing files are skipped, so the script can be re-run.
Weekends and holidays return 404 and are skipped.
"""
from __future__ import annotations

import argparse
import datetime as dt
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = "https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{:%Y%m%d}_F_0000.csv.zip"
HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "*/*"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-07-08", type=dt.date.fromisoformat)
    ap.add_argument("--end", default="2026-12-03", type=dt.date.fromisoformat)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "raw"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    day, got, failed = args.start, 0, []
    while day <= args.end:
        url = URL.format(day)
        path = out / url.rsplit("/", 1)[1]
        if not path.exists():
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=30) as r:
                        body = r.read()
                    if body[:2] != b"PK":
                        raise ValueError("not a zip file")
                    path.write_bytes(body)
                    got += 1
                    break
                except urllib.error.HTTPError as e:
                    if e.code == 404:         # weekend or holiday
                        break
                    time.sleep(2 * (attempt + 1))
                except (OSError, ValueError):
                    time.sleep(2 * (attempt + 1))
            else:
                failed.append(str(day))
            time.sleep(0.4)
        day += dt.timedelta(days=1)
    print(f"Downloaded {got} new files; {len(list(out.glob('*.zip')))} in {out}.")
    if failed:
        print("Failed, run again to retry:", ", ".join(failed))


if __name__ == "__main__":
    main()
