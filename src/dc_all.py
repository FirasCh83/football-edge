"""Pillar 3: full-history rolling Dixon-Coles predictions for stacking.

Produces out-of-sample DC probabilities for every match from 2012-09-01 on,
using only matches strictly before each date. Cached to parquet so the
stacking model can use DC probabilities as features in train AND test.

Usage:
    python src/dc_all.py                # incremental: only predict missing matches
    python src/dc_all.py --full         # recompute everything from 2012-09-01 (~10 min)
"""

import argparse

import pandas as pd

from dixon_coles import rolling_predict
from paths import DC_ALL, MATCHES

START = "2012-09-01"


def ensure_coverage(matches: pd.DataFrame, full: bool = False) -> pd.DataFrame:
    """Return DC predictions covering every match from START on."""
    target = matches[matches["date"] >= START].reset_index(drop=True)
    if not full and DC_ALL.exists():
        existing = pd.read_parquet(DC_ALL)
        done = set(zip(existing["date"], existing["home"], existing["away"]))
        missing = target[[(d, h, a) not in done for d, h, a in
                          zip(target["date"], target["home"], target["away"])]]
        if missing.empty:
            return existing
        print("predicting", len(missing), "new matches for DC stacking features")
        new = rolling_predict(matches, missing.reset_index(drop=True))
        preds = pd.concat([existing, new], ignore_index=True)
        preds = preds.sort_values(["date", "home", "away"]).reset_index(drop=True)
        preds.to_parquet(DC_ALL, index=False)
        return preds

    print("predicting", len(target), "matches from", START, "(full recompute)")
    preds = rolling_predict(matches, target)
    preds.to_parquet(DC_ALL, index=False)
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="recompute from 2012-09-01 (~10 min)")
    args = ap.parse_args()

    df = pd.read_parquet(MATCHES)
    preds = ensure_coverage(df, full=args.full)
    print("saved", DC_ALL, preds.shape)
    print(preds.tail(3).to_string())


if __name__ == "__main__":
    main()
