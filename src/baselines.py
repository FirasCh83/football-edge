
"""Pillar 2 baselines: uniform, base rates, and bookmaker odds."""

import numpy as np
import pandas as pd

from metrics import score, to_indices


DATA = "data/processed/pl_matches.parquet"
TEST_START = "2023-08-01"


def load():
    """Load match data and prepare closing bookmaker odds."""
    df = pd.read_parquet(DATA)

    df["close_h"] = df["AvgCH"].fillna(df["PSCH"])
    df["close_d"] = df["AvgCD"].fillna(df["PSCD"])
    df["close_a"] = df["AvgCA"].fillna(df["PSCA"])

    return df


def implied_probs(odds_home, odds_draw, odds_away):
    """Convert decimal odds into vig-free probabilities."""
    inverse_odds = np.column_stack(
        [
            1 / odds_home,
            1 / odds_draw,
            1 / odds_away,
        ]
    )

    return inverse_odds / inverse_odds.sum(
        axis=1,
        keepdims=True,
    )


def main():
    """Evaluate baseline models against the test dataset."""
    df = load()

    # --- Train/test split ---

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

    print("Train base rates H/D/A:", base.round(3))

    # --- Evaluate baseline models ---

    rows = []

    # Uniform baseline
    rows.append(
        {
            "model": "uniform",
            **score(y, np.tile([1 / 3] * 3, (n, 1))),
        }
    )

    # Historical base rates baseline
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

    # --- Results ---

    table = (
        pd.DataFrame(rows)
        .sort_values("log_loss")
    )

    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
