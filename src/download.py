
"""Download Premier League (E0) results and odds CSVs from football-data.co.uk."""

from pathlib import Path

import requests


RAW = Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)

BASE = "https://www.football-data.co.uk/mmz4281"

# 2026/27 back to 2017/18 (10 seasons)
SEASONS = [
    "2627",
    "2526",
    "2425",
    "2324",
    "2223",
    "2122",
    "2021",
    "1920",
    "1819",
    "1718",
    "1617",
    "1516",
    "1415",
    "1314",
    "1213",
]


for season in SEASONS:
    url = f"{BASE}/{season}/E0.csv"
    output_file = RAW / f"E0_{season}.csv"

    if output_file.exists():
        print(f"Skipping {output_file}")
        continue

    response = requests.get(url, timeout=30)

    if response.status_code != 200 or len(response.content) < 1000:
        print(f"FAILED {url} (status {response.status_code})")
        continue

    output_file.write_bytes(response.content)

    print(f"Saved {output_file} ({len(response.content)} bytes)")
