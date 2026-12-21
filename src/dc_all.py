"""Pillar 3: full-history rolling Dixon-Coles predictions for stacking.

Produces out-of-sample DC probabilities for every match from 2012-09-01 on,
using only matches strictly before each date. Cached to parquet so the
stacking model can use DC probabilities as features in train AND test.
"""

import pandas as pd

from dixon_coles import rolling_predict

DATA = "data/processed/pl_matches.parquet"
OUT = "data/processed/dc_all_predictions.parquet"


def main():
    df = pd.read_parquet(DATA)
    start = "2012-09-01"
    target = df[df["date"] >= start].reset_index(drop=True)
    print("predicting", len(target), "matches from", start)
    preds = rolling_predict(df, target)
    preds.to_parquet(OUT, index=False)
    print("saved", OUT, preds.shape)
    print(preds.head(3).to_string())


if __name__ == "__main__":
    main()
