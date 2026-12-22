"""Settle stored match-day predictions against actual results.

Reads prediction_history.parquet (every pre-kickoff snapshot written by
predict_fixtures.py) and pl_matches.parquet, picks the last snapshot taken
strictly before kickoff for each fixture, and scores it (log loss, accuracy,
market comparison). Writes settled_predictions.parquet.

Usage:
    python src/settle.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from metrics import TO_IDX, log_loss, score
from paths import MATCHES, PREDICTION_HISTORY, PROCESSED

SETTLED = PROCESSED / "settled_predictions.parquet"


def _snapshot_ts(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True).dt.tz_localize(None)


def _kickoff_ts(df: pd.DataFrame) -> pd.Series:
    """Conservative kickoff timestamp: listed UK time minus 1h (covers BST)."""
    t = df["time"].fillna("12:00").astype(str).str.slice(0, 5)
    return pd.to_datetime(df["date"].dt.strftime("%Y-%m-%d") + " " + t) - pd.Timedelta(hours=1)


def latest_pre_kickoff(history: pd.DataFrame) -> pd.DataFrame:
    """Keep the latest snapshot generated before kickoff for each fixture."""
    h = history.copy()
    h["date"] = pd.to_datetime(h["date"])
    h["snapshot_ts"] = _snapshot_ts(h["generated_at"])
    h["kickoff_ts"] = _kickoff_ts(h)
    h = h[h["snapshot_ts"] < h["kickoff_ts"]]
    h = h.sort_values("snapshot_ts")
    return h.drop_duplicates(subset=["date", "home", "away"], keep="last").reset_index(drop=True)


def settle() -> pd.DataFrame:
    matches = pd.read_parquet(MATCHES)
    actual = matches[["date", "home", "away", "result", "home_goals", "away_goals"]].dropna(subset=["result"])

    if not PREDICTION_HISTORY.exists():
        return pd.DataFrame()

    hist = pd.read_parquet(PREDICTION_HISTORY)
    picks = latest_pre_kickoff(hist)
    settled = picks.merge(actual, on=["date", "home", "away"], how="inner", validate="one_to_one")
    if settled.empty:
        return settled

    y = settled["result"].map(TO_IDX).to_numpy()
    probs = settled[["p_home", "p_draw", "p_away"]].to_numpy()
    settled["correct"] = probs.argmax(axis=1) == y
    settled["log_loss"] = -np.log(np.clip(probs[np.arange(len(y)), y], 1e-15, 1.0))
    has_mkt = settled[["mkt_home", "mkt_draw", "mkt_away"]].notna().all(axis=1).to_numpy()
    settled["mkt_log_loss"] = np.nan
    if has_mkt.any():
        mp = settled.loc[has_mkt, ["mkt_home", "mkt_draw", "mkt_away"]].to_numpy()
        settled.loc[has_mkt, "mkt_log_loss"] = -np.log(
            np.clip(mp[np.arange(mp.shape[0]), y[has_mkt]], 1e-15, 1.0)
        )
    settled["over25"] = (settled["home_goals"] + settled["away_goals"]) > 2.5
    settled["btts"] = (settled["home_goals"] > 0) & (settled["away_goals"] > 0)
    return settled.reset_index(drop=True)


def main():
    settled = settle()
    if settled.empty:
        print("nothing settled yet (no played fixtures in prediction_history)")
        return
    settled.to_parquet(SETTLED, index=False)
    y = settled["result"].map(TO_IDX).to_numpy()
    print(f"settled {len(settled)} predictions -> {SETTLED}")
    print("model :", score(y, settled[["p_home", "p_draw", "p_away"]].to_numpy()))
    ok = settled["mkt_log_loss"].notna()
    if ok.any():
        print("market:", score(y[ok.to_numpy()],
                               settled.loc[ok, ["mkt_home", "mkt_draw", "mkt_away"]].to_numpy()))
    print(settled[["date", "home", "away", "result", "correct", "log_loss"]].to_string(index=False))


if __name__ == "__main__":
    main()
