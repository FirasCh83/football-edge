"""Pillar 3: stacked LightGBM — Dixon-Coles probabilities as features.

Features = engineered features + opening odds + DC (p_home, p_draw, p_away).
DC predictions come from dc_all_predictions.parquet (rolling, out-of-sample,
produced by dc_all.py with weekly refits).
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

from metrics import score, to_indices
from train_lgbm import BASE, OPEN, PARAMS, TEST_START, VALID_START, FEATURES_PATH

DC_PATH = "data/processed/dc_all_predictions.parquet"
DC_COLS = ["dc_p_home", "dc_p_draw", "dc_p_away"]


def main():
    df_all = pd.read_parquet(FEATURES_PATH)

    dc = pd.read_parquet(DC_PATH).rename(columns={
        "p_home": "dc_p_home", "p_draw": "dc_p_draw", "p_away": "dc_p_away",
    })
    df_all = df_all.merge(dc[["date", "home", "away"] + DC_COLS],
                          on=["date", "home", "away"], how="left",
                          validate="one_to_one")
    print("dc coverage (all rows):", df_all[DC_COLS].notna().all(axis=1).mean().round(4))

    df = df_all[(df_all["n_prior_home"] >= 3) & (df_all["n_prior_away"] >= 3)].reset_index(drop=True)

    cols = OPEN + DC_COLS
    train = df[df["date"] < VALID_START]
    valid = df[(df["date"] >= VALID_START) & (df["date"] < TEST_START)]
    full = df[df["date"] < TEST_START]
    # predict on the full test window (same 1,290 rows as compare.py)
    test = df_all[df_all["date"] >= TEST_START].reset_index(drop=True)
    print("test rows:", len(test), "| missing dc in test:", test[DC_COLS].isna().any(axis=1).sum())

    dtrain = lgb.Dataset(train[cols], label=to_indices(train["result"]))
    dvalid = lgb.Dataset(valid[cols], label=to_indices(valid["result"]), reference=dtrain)
    model = lgb.train(PARAMS, dtrain, num_boost_round=2000,
                      valid_sets=[dvalid],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
    print("best_iteration:", model.best_iteration)

    dfull = lgb.Dataset(full[cols], label=to_indices(full["result"]))
    final = lgb.train(PARAMS, dfull, num_boost_round=model.best_iteration)

    probs = final.predict(test[cols])
    y = to_indices(test["result"])
    print("stacked:", score(y, probs))

    preds = test[["date", "home", "away"]].copy()
    preds["p_home"], preds["p_draw"], preds["p_away"] = probs.T
    preds.to_parquet("data/processed/lgbm_stacked_test_predictions.parquet", index=False)

    imp = pd.Series(final.feature_importance("gain"), index=cols).sort_values(ascending=False)
    print(imp.head(15).round(1).to_string())


if __name__ == "__main__":
    main()
