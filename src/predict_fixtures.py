"""Pillar 4: match-day prediction for upcoming fixtures.

Builds the same point-in-time features used in training for each fixture in
data/raw/fixtures.csv (E0 rows), fits the stacked LightGBM on all history
strictly before the fixture date, adds Dixon-Coles probabilities, and writes
probabilities + fair odds + market comparison to data/processed/predictions.parquet.

Usage:
    python src/predict_fixtures.py                # fixtures from today on
    python src/predict_fixtures.py --since 2026-12-19   # include past dates
"""

import argparse
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from dixon_coles import DixonColes
from features import build_features, implied
from metrics import score, to_indices
from train_lgbm import OPEN, PARAMS

MATCHES = "data/processed/pl_matches.parquet"
FIXTURES = "data/raw/fixtures.csv"
DC_ALL = "data/processed/dc_all_predictions.parquet"
OUT = "data/processed/predictions.parquet"
DC_COLS = ["dc_p_home", "dc_p_draw", "dc_p_away"]
N_ROUNDS = 75  # best_iteration from stack.py validation


def load_fixtures(since):
    fx = pd.read_csv(FIXTURES, encoding="utf-8-sig")
    fx = fx[fx["Div"] == "E0"].copy()
    fx["date"] = pd.to_datetime(fx["Date"], dayfirst=True, errors="coerce")
    fx = fx.dropna(subset=["date", "HomeTeam", "AwayTeam"])
    fx = fx[fx["date"] >= pd.Timestamp(since)]
    fx = fx.rename(columns={"HomeTeam": "home", "AwayTeam": "away"})
    fx["season"] = "2627"
    fx["result"] = np.nan
    fx["home_goals"] = np.nan
    fx["away_goals"] = np.nan
    fx["HS"] = fx["AS"] = fx["HST"] = fx["AST"] = np.nan
    return fx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default=str(pd.Timestamp.today().date()))
    args = ap.parse_args()

    matches = pd.read_parquet(MATCHES)
    matches["close_h"] = matches["AvgCH"].fillna(matches["PSCH"])
    matches["close_d"] = matches["AvgCD"].fillna(matches["PSCD"])
    matches["close_a"] = matches["AvgCA"].fillna(matches["PSCA"])

    fx = load_fixtures(args.since)
    if fx.empty:
        print("no fixtures from", args.since, "on — feed may lag; try --since YYYY-MM-DD")
        sys.exit(0)
    print(f"fixtures: {len(fx)} from {fx['date'].min().date()} to {fx['date'].max().date()}")

    # features for fixtures: same builder, appended after history
    combined = pd.concat([matches, fx], ignore_index=True)
    feats = build_features(combined)
    fx_feats = feats[feats["result"].isna()].reset_index(drop=True)
    assert len(fx_feats) == len(fx), (len(fx_feats), len(fx))

    # training frame with DC features for all history before the first fixture
    hist = feats[feats["result"].notna()].reset_index(drop=True)
    dc_hist = pd.read_parquet(DC_ALL).rename(columns={
        "p_home": "dc_p_home", "p_draw": "dc_p_draw", "p_away": "dc_p_away",
    })
    hist = hist.merge(dc_hist[["date", "home", "away"] + DC_COLS],
                      on=["date", "home", "away"], how="left", validate="one_to_one")
    first_date = fx_feats["date"].min()
    train = hist[(hist["date"] < first_date) & hist["dc_p_home"].notna()].reset_index(drop=True)
    print("training rows:", len(train))

    # DC probabilities for fixtures (fit once per fixture date on prior matches)
    dc_model = DixonColes()
    dc_rows = []
    for d, day in fx_feats.groupby("date", sort=True):
        m = dc_model.fit(matches[matches["date"] < d], d)
        for r in day.itertuples(index=False):
            p = m.predict_proba(r.home, r.away)
            dc_rows.append({"date": d, "home": r.home, "away": r.away,
                            "dc_p_home": p[0], "dc_p_draw": p[1], "dc_p_away": p[2]})
    fx_feats = fx_feats.merge(pd.DataFrame(dc_rows), on=["date", "home", "away"],
                              how="left", validate="one_to_one")

    cols = OPEN + DC_COLS
    model = lgb.train(PARAMS, lgb.Dataset(train[cols], label=to_indices(train["result"])),
                      num_boost_round=N_ROUNDS)
    probs = model.predict(fx_feats[cols])

    out = fx_feats[["date", "home", "away"]].copy()
    out["p_home"], out["p_draw"], out["p_away"] = probs.T
    out["fair_home"] = 1 / out["p_home"]
    out["fair_draw"] = 1 / out["p_draw"]
    out["fair_away"] = 1 / out["p_away"]
    out["mkt_home"] = fx_feats["open_h"].to_numpy()
    out["mkt_draw"] = fx_feats["open_d"].to_numpy()
    out["mkt_away"] = fx_feats["open_a"].to_numpy()
    out["edge_home"] = out["p_home"] - out["mkt_home"]
    out["edge_draw"] = out["p_draw"] - out["mkt_draw"]
    out["edge_away"] = out["p_away"] - out["mkt_away"]
    out["dc_p_home"] = fx_feats["dc_p_home"].to_numpy()
    out["dc_p_draw"] = fx_feats["dc_p_draw"].to_numpy()
    out["dc_p_away"] = fx_feats["dc_p_away"].to_numpy()
    out.to_parquet(OUT, index=False)

    show = out.copy()
    show["date"] = show["date"].dt.date
    pd.set_option("display.width", 200)
    print(show.round(3).to_string(index=False))
    print("\nmodel vs market log loss on these fixtures:")
    actual = matches[["date", "home", "away", "result"]].dropna(subset=["result"])
    scored = out.merge(actual, on=["date", "home", "away"], how="inner")
    if len(scored):
        y = to_indices(scored["result"])
        print("  model:", score(y, scored[["p_home", "p_draw", "p_away"]].to_numpy()))
        print("  market:", score(y, scored[["mkt_home", "mkt_draw", "mkt_away"]].to_numpy()))
        print("  dc:", score(y, scored[["dc_p_home", "dc_p_draw", "dc_p_away"]].to_numpy()))


if __name__ == "__main__":
    main()
