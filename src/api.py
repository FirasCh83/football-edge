"""Pillar 5: FastAPI service exposing stored match-day predictions.

Reads data/processed/predictions.parquet (written by predict_fixtures.py).
The API never fits a model on request — predictions are precomputed and
timestamped, so what is served is exactly what was predicted before kickoff.
"""

from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

PREDICTIONS = Path("data/processed/predictions.parquet")
COMPARE_ROWS = [
    ("bookmaker_close", 0.9685, 0.5759, 0.5408),
    ("bookmaker_open_B365", 0.9740, 0.5799, 0.5338),
    ("lgbm_stacked", 0.9804, 0.5829, 0.5346),
    ("lgbm_close_odds", 0.9809, 0.5821, 0.5292),
    ("lgbm_open_odds", 0.9842, 0.5845, 0.5308),
    ("dixon_coles", 0.9886, 0.5881, 0.5215),
    ("lgbm_no_odds", 1.0095, 0.6019, 0.5200),
    ("base_rates", 1.0746, 0.6505, 0.4315),
    ("uniform", 1.0986, 0.6667, 0.4315),
]

app = FastAPI(title="football-edge", version="0.1.0")


def _load():
    if not PREDICTIONS.exists():
        return pd.DataFrame()
    df = pd.read_parquet(PREDICTIONS)
    df["date"] = df["date"].dt.date.astype(str)
    return df


@app.get("/predictions")
def predictions():
    df = _load()
    if df.empty:
        raise HTTPException(status_code=503, detail="no predictions yet — run predict_fixtures.py")
    cols = ["date", "home", "away", "p_home", "p_draw", "p_away",
            "fair_home", "fair_draw", "fair_away",
            "mkt_home", "mkt_draw", "mkt_away",
            "edge_home", "edge_draw", "edge_away"]
    return df[cols].round(4).to_dict(orient="records")


@app.get("/predictions/{home}/{away}")
def prediction(home: str, away: str):
    df = _load()
    hit = df[(df["home"].str.lower() == home.lower())
             & (df["away"].str.lower() == away.lower())]
    if hit.empty:
        raise HTTPException(status_code=404, detail="no prediction for that fixture")
    row = hit.iloc[0]
    return {k: (round(float(v), 4) if isinstance(v, (int, float)) else str(v))
            for k, v in row.items()}


@app.get("/backtest")
def backtest():
    return [{"model": m, "log_loss": ll, "brier": b, "accuracy": a}
            for m, ll, b, a in COMPARE_ROWS if ll is not None]


@app.get("/", response_class=HTMLResponse)
def index():
    df = _load()
    if df.empty:
        body = "<p>No predictions yet. Run <code>python src/predict_fixtures.py</code>.</p>"
    else:
        rows = []
        for r in df.itertuples(index=False):
            rows.append(
                f"<tr><td>{r.date}</td><td>{r.home} v {r.away}</td>"
                f"<td>{r.p_home:.0%} / {r.p_draw:.0%} / {r.p_away:.0%}</td>"
                f"<td>{r.fair_home:.2f} / {r.fair_draw:.2f} / {r.fair_away:.2f}</td>"
                f"<td>{r.mkt_home:.0%} / {r.mkt_draw:.0%} / {r.mkt_away:.0%}</td></tr>"
            )
        body = (
            "<h1>football-edge — Premier League probabilities</h1>"
            "<p>Model probabilities (H/D/A), fair odds (1/p), and bookmaker implied "
            "probabilities (vig-free). Not betting advice.</p>"
            "<table border=1 cellpadding=6 cellspacing=0>"
            "<tr><th>date</th><th>fixture</th><th>model</th><th>fair odds</th><th>market</th></tr>"
            + "".join(rows) + "</table>"
        )
    return f"<html><body style='font-family:sans-serif;margin:2em'>{body}</body></html>"
