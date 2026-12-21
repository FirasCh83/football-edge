"""Pillar 3: LightGBM 1X2 model on point-in-time features."""

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from metrics import score, to_indices, calibration_table  # noqa: E402

FEATURES_PATH = "data/processed/pl_features.parquet"
TEST_START = "2023-08-01"
VALID_START = "2022-08-01"

BASE = [
    "elo_home", "elo_away", "elo_diff",
    "gf_5_home", "ga_5_home", "pts_5_home",
    "gf_5_away", "ga_5_away", "pts_5_away",
    "gf_10_home", "ga_10_home", "pts_10_home",
    "gf_10_away", "ga_10_away", "pts_10_away",
    "shots_diff_5_home", "shots_diff_5_away",
    "sot_diff_5_home", "sot_diff_5_away",
    "shots_diff_10_home", "shots_diff_10_away",
    "sot_diff_10_home", "sot_diff_10_away",
    "home_gf_5", "home_ga_5", "home_pts_5",
    "away_gf_5", "away_ga_5", "away_pts_5",
    "rest_days_home", "rest_days_away",
    "congestion_home", "congestion_away",
    "matchday_home", "matchday_away",
    "promoted_home", "promoted_away",
]
OPEN = BASE + ["open_h", "open_d", "open_a", "open_overround"]
CLOSE = OPEN + ["close_h", "close_d", "close_a", "move_h", "move_d", "move_a"]

PARAMS = dict(
    objective="multiclass",
    num_class=3,
    metric="multi_logloss",
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=40,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    verbosity=-1,
    seed=42,
)


def run_variant(df, cols, name, test_all=None):
    train = df[df["date"] < VALID_START]
    valid = df[(df["date"] >= VALID_START) & (df["date"] < TEST_START)]
    full = df[df["date"] < TEST_START]
    test = (test_all if test_all is not None else df)[
        (test_all if test_all is not None else df)["date"] >= TEST_START
    ].reset_index(drop=True)

    dtrain = lgb.Dataset(train[cols], label=to_indices(train["result"]))
    dvalid = lgb.Dataset(valid[cols], label=to_indices(valid["result"]), reference=dtrain)
    model = lgb.train(
        PARAMS, dtrain, num_boost_round=2000,
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    print(f"[{name}] best_iteration={model.best_iteration}")

    dfull = lgb.Dataset(full[cols], label=to_indices(full["result"]))
    final = lgb.train(PARAMS, dfull, num_boost_round=model.best_iteration)

    probs = final.predict(test[cols])
    y = to_indices(test["result"])
    s = score(y, probs)
    print(f"[{name}] {s}")

    preds = test[["date", "home", "away"]].copy()
    preds["p_home"], preds["p_draw"], preds["p_away"] = probs.T
    preds.to_parquet(f"data/processed/lgbm_{name}_test_predictions.parquet", index=False)

    imp = pd.Series(final.feature_importance("gain"), index=cols).sort_values(ascending=False)
    print(f"[{name}] top 15 features (gain):")
    print(imp.head(15).round(1).to_string())
    return s


def main():
    df_all = pd.read_parquet(FEATURES_PATH)
    df = df_all[(df_all["n_prior_home"] >= 3) & (df_all["n_prior_away"] >= 3)].reset_index(drop=True)
    print("rows after history filter:", len(df))

    run_variant(df, BASE, "no_odds", test_all=df_all)
    run_variant(df, OPEN, "open_odds", test_all=df_all)
    run_variant(df, CLOSE, "close_odds", test_all=df_all)


if __name__ == "__main__":
    main()
