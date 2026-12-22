"""Daily refresh: pull fresh results, rebuild features, retrain, predict.

Steps:
  1. Force-refresh the current season's raw CSV from football-data.co.uk.
  2. clean.py          -> pl_matches.parquet
  3. features.py       -> pl_features.parquet
  4. predict_fixtures.py -> predictions.parquet + prediction_history.parquet
  5. settle.py         -> settled_predictions.parquet (grades played snapshots)

Dixon-Coles full-history stacking features (dc_all_predictions.parquet) are
only recomputed with --dc (takes ~10 minutes); the most recent week is
covered by the DC probabilities fitted fresh in predict_fixtures.py.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import requests

from fixtures import season_code
from paths import RAW, ROOT

SRC = ROOT / "src"
BASE = "https://www.football-data.co.uk/mmz4281"


def refresh_current_season() -> str:
    """Re-download the in-progress season CSV (download.py skips existing files)."""
    code = season_code(datetime.now())
    url = f"{BASE}/{code}/E0.csv"
    r = requests.get(url, timeout=30, allow_redirects=True)
    if r.status_code != 200 or len(r.content) < 1000:
        print(f"WARN: could not refresh {url} (status {r.status_code})")
        return code
    out = RAW / f"E0_{code}.csv"
    out.write_bytes(r.content)
    print(f"refreshed {out} ({len(r.content)} bytes)")
    return code


def run(script: str, *args: str) -> None:
    cmd = [sys.executable, str(SRC / script), *args]
    print(">", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(ROOT), env=_env())


def _env() -> dict:
    import os

    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dc", action="store_true", help="also recompute full-history DC (~10 min)")
    ap.add_argument("--since", default=None, help="predict fixtures from this date (default today)")
    ap.add_argument("--no-predict", action="store_true", help="only refresh data and settle")
    args = ap.parse_args()

    refresh_current_season()
    run("clean.py")
    run("features.py")
    if args.dc:
        run("dc_all.py")
        run("model.py")
    if not args.no_predict:
        predict_args = ["--since", args.since] if args.since else []
        run("predict_fixtures.py", *predict_args)
    run("settle.py")


if __name__ == "__main__":
    main()
