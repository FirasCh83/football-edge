"""Production model: stacked LightGBM (with opening odds) + no-odds fallback.

Two artefacts are stored under models/:
  stacked_lgbm.txt          LightGBM on OPEN + DC probabilities (fixtures with odds)
  stacked_no_odds_lgbm.txt  LightGBM on BASE + DC probabilities (fixtures without odds)
  stacked_meta.json         feature lists, rounds, training window, timestamp

The no-odds path blends the no-odds GBM with Dixon-Coles probabilities
(NO_ODDS_BLEND weight on the GBM), which is more robust than either alone
when the market price is unavailable (e.g. openfootball-only fixtures).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import lightgbm as lgb
import numpy as np
import pandas as pd

from metrics import to_indices
from paths import MODELS, MODEL_META, N_ROUNDS, NO_ODDS_BLEND
from train_lgbm import BASE, OPEN, PARAMS

DC_COLS = ["dc_p_home", "dc_p_draw", "dc_p_away"]
STACK_COLS = OPEN + DC_COLS
NO_ODDS_COLS = BASE + DC_COLS
ODDS_COLS = ["open_h", "open_d", "open_a", "open_overround"]

STACKED_PATH = MODELS / "stacked_lgbm.txt"
NO_ODDS_PATH = MODELS / "stacked_no_odds_lgbm.txt"
NO_ODDS_ROUNDS = 64  # best_iteration from stack.py / validation on 2022/23


def attach_dc(feats: pd.DataFrame, dc: pd.DataFrame) -> pd.DataFrame:
    """Merge DC probabilities (renamed) into a feature frame on date/home/away."""
    dc = dc.rename(columns={
        "p_home": "dc_p_home", "p_draw": "dc_p_draw", "p_away": "dc_p_away",
    })
    return feats.merge(
        dc[["date", "home", "away"] + DC_COLS],
        on=["date", "home", "away"], how="left", validate="one_to_one",
    )


def _training_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[
        (df["n_prior_home"] >= 3)
        & (df["n_prior_away"] >= 3)
        & df[DC_COLS].notna().all(axis=1)
    ].reset_index(drop=True)


def train_stacked(feats: pd.DataFrame, dc: pd.DataFrame):
    """Train both production models on all available history."""
    df = _training_rows(attach_dc(feats, dc))
    if len(df) < 200:
        raise ValueError(f"not enough training rows: {len(df)}")

    y = to_indices(df["result"])
    odds_model = lgb.train(
        PARAMS, lgb.Dataset(df[STACK_COLS], label=y), num_boost_round=N_ROUNDS
    )
    no_odds_model = lgb.train(
        PARAMS, lgb.Dataset(df[NO_ODDS_COLS], label=y), num_boost_round=NO_ODDS_ROUNDS
    )

    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_train": int(len(df)),
        "train_date_min": str(df["date"].min().date()),
        "train_date_max": str(df["date"].max().date()),
        "rounds_stacked": N_ROUNDS,
        "rounds_no_odds": NO_ODDS_ROUNDS,
        "no_odds_blend": NO_ODDS_BLEND,
        "features_stacked": STACK_COLS,
        "features_no_odds": NO_ODDS_COLS,
    }
    odds_model.save_model(str(STACKED_PATH))
    no_odds_model.save_model(str(NO_ODDS_PATH))
    MODEL_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return odds_model, no_odds_model, meta


def load_models():
    """Load saved production models and metadata (None if not trained yet)."""
    if not (STACKED_PATH.exists() and NO_ODDS_PATH.exists() and MODEL_META.exists()):
        return None, None, None
    meta = json.loads(MODEL_META.read_text(encoding="utf-8"))
    odds_model = lgb.Booster(model_file=str(STACKED_PATH))
    no_odds_model = lgb.Booster(model_file=str(NO_ODDS_PATH))
    return odds_model, no_odds_model, meta


def predict_frame(odds_model, no_odds_model, df: pd.DataFrame):
    """Predict 1X2 probabilities for rows of a feature frame.

    Rows with opening odds use the stacked odds model. Rows without odds use
    the no-odds GBM blended with DC probabilities. Returns (probs, model_used).
    """
    probs = np.zeros((len(df), 3))
    used = np.array(["stacked_open_odds"] * len(df), dtype=object)

    odds_ok = df[ODDS_COLS].notna().all(axis=1).to_numpy()
    if odds_ok.any():
        probs[odds_ok] = odds_model.predict(df.loc[odds_ok, STACK_COLS])
    if (~odds_ok).any():
        gbm = no_odds_model.predict(df.loc[~odds_ok, NO_ODDS_COLS])
        dc = df.loc[~odds_ok, DC_COLS].to_numpy()
        probs[~odds_ok] = NO_ODDS_BLEND * gbm + (1.0 - NO_ODDS_BLEND) * dc
        used[~odds_ok] = "no_odds_dc_blend"

    probs = np.clip(probs, 1e-9, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    return probs, used


def main():
    """Train and persist the production models on all available history."""
    from paths import DC_ALL, FEATURES

    feats = pd.read_parquet(FEATURES)
    dc = pd.read_parquet(DC_ALL)
    _, _, meta = train_stacked(feats, dc)
    print("trained production models:", json.dumps(meta, indent=2)[:400])
    print("saved:", STACKED_PATH, NO_ODDS_PATH)


if __name__ == "__main__":
    main()
