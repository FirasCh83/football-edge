
"""One backtest table: all models on the same test window."""

from pathlib import Path

import numpy as np
import pandas as pd

from metrics import score, to_indices
from baselines import load, implied_probs, TEST_START


DC_PREDICTIONS = "data/processed/dc_test_predictions.parquet"


def main():
    """Evaluate and compare all models on the same test dataset."""

    # --- Load and split dataset ---

    df = load()

    train = df[df["date"] < TEST_START]

    test = (
        df[df["date"] >= TEST_START]
        .reset_index(drop=True)
    )

    y = to_indices(test["result"])
    n = len(test)

    # --- Historical base rates ---

    base = (
        train["result"]
        .value_counts(normalize=True)
        .reindex(["H", "D", "A"])
        .to_numpy()
    )

    # --- Evaluate baseline models ---

    rows = []

    # Uniform baseline
    rows.append(
        {
            "model": "uniform",
            **score(y, np.tile([1 / 3] * 3, (n, 1))),
        }
    )

    # Historical base rates
    rows.append(
        {
            "model": "base_rates",
            **score(y, np.tile(base, (n, 1))),
        }
    )

    # Bookmaker opening odds (Bet365)
    opening_probs = implied_probs(
        test["B365H"].to_numpy(),
        test["B365D"].to_numpy(),
        test["B365A"].to_numpy(),
    )

    rows.append(
        {
            "model": "bookmaker_open_B365",
            **score(y, opening_probs),
        }
    )

    # Bookmaker closing odds
    closing_probs = implied_probs(
        test["close_h"].to_numpy(),
        test["close_d"].to_numpy(),
        test["close_a"].to_numpy(),
    )

    rows.append(
        {
            "model": "bookmaker_close",
            **score(y, closing_probs),
        }
    )

    # --- Dixon-Coles predictions ---

    dc = pd.read_parquet(DC_PREDICTIONS)

    merged = test.merge(
        dc,
        on=["date", "home", "away"],
        how="left",
        validate="one_to_one",
    )

    assert len(merged) == len(test), (
        "Prediction alignment broke."
    )

    dc_probs = merged[
        ["p_home", "p_draw", "p_away"]
    ].to_numpy()

    rows.append(
        {
            "model": "dixon_coles",
            **score(y, dc_probs),
        }
    )

    # --- LightGBM variants (aligned on date/home/away) ---

    lgbm_files = {
        "lgbm_no_odds": "data/processed/lgbm_no_odds_test_predictions.parquet",
        "lgbm_open_odds": "data/processed/lgbm_open_odds_test_predictions.parquet",
        "lgbm_close_odds": "data/processed/lgbm_close_odds_test_predictions.parquet",
        "lgbm_stacked": "data/processed/lgbm_stacked_test_predictions.parquet",
    }

    for name, path in lgbm_files.items():
        if not Path(path).exists():
            continue
        preds = pd.read_parquet(path)
        m = test.merge(
            preds, on=["date", "home", "away"], how="left",
            validate="one_to_one",
        )
        if m[["p_home", "p_draw", "p_away"]].isna().any().any():
            print(f"skip {name}: missing predictions")
            continue
        yy = to_indices(m["result"])
        rows.append({
            "model": name,
            **score(yy, m[["p_home", "p_draw", "p_away"]].to_numpy()),
        })

    # --- Final comparison table ---

    table = (
        pd.DataFrame(rows)
        .sort_values("log_loss")
    )

    print("\nModel comparison:")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
