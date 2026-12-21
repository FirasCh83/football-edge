
"""Evaluation metrics for 1X2 probability forecasts."""

import numpy as np


TO_IDX = {
    "H": 0,  # Home win
    "D": 1,  # Draw
    "A": 2,  # Away win
}


def to_indices(series):
    """Convert match result labels into numerical indices."""
    return series.map(TO_IDX).to_numpy()


def log_loss(y, probs):
    """Calculate multiclass logarithmic loss."""
    probs = np.clip(probs, 1e-15, 1.0)

    return float(
        -np.mean(
            np.log(probs[np.arange(len(y)), y])
        )
    )


def brier(y, probs):
    """Calculate the multiclass Brier score."""
    onehot = np.eye(3)[y]

    return float(
        np.mean(
            np.sum((probs - onehot) ** 2, axis=1)
        )
    )


def accuracy(y, probs):
    """Calculate classification accuracy."""
    predictions = probs.argmax(axis=1)

    return float(np.mean(predictions == y))


def calibration_table(y, probs):
    """Compare predicted probabilities with observed frequencies."""
    flat_p = probs.ravel()
    flat_y = np.eye(3)[y].ravel()

    rows = []

    edges = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (flat_p >= lower) & (flat_p < upper)

        if mask.sum() == 0:
            continue

        rows.append(
            {
                "bin": f"{lower:.1f}-{upper:.1f}",
                "n": int(mask.sum()),
                "mean_pred": round(
                    float(flat_p[mask].mean()), 3
                ),
                "freq": round(
                    float(flat_y[mask].mean()), 3
                ),
            }
        )

    return rows


def score(y, probs):
    """Calculate and return all evaluation metrics."""
    return {
        "n": len(y),
        "log_loss": round(log_loss(y, probs), 4),
        "brier": round(brier(y, probs), 4),
        "accuracy": round(accuracy(y, probs), 4),
    }
