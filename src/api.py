"""FastAPI service exposing stored match-day predictions and the backtest.

Reads data/processed/predictions.parquet (written by predict_fixtures.py) and
the other precomputed artefacts. The API never fits a model on request:
what is served is exactly what was predicted before kickoff.

Endpoints:
  GET /                         HTML dashboard
  GET /predictions              upcoming fixtures + probabilities + markets
  GET /predictions/{home}/{away}  one fixture (full row)
  GET /fixtures/{home}/{away}/markets  DC scoreline markets for one fixture
  GET /backtest                 model comparison table
  GET /models                   production model metadata
  GET /settled                  predictions already graded against results
  GET /health                   liveness + artefact status
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow `uvicorn src.api:app` from the repo root without PYTHONPATH.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from paths import (
    MATCHES, MODEL_META, PREDICTION_HISTORY, PREDICTIONS, PROCESSED,
)

SETTLED = PROCESSED / "settled_predictions.parquet"

COMPARE_ROWS = [
    ("bookmaker_close", 0.9685, 0.5759, 0.5408),
    ("bookmaker_open_B365", 0.9740, 0.5799, 0.5338),
    ("lgbm_stacked", 0.9804, 0.5829, 0.5346),
    ("lgbm_close_odds", 0.9809, 0.5821, 0.5292),
    ("lgbm_open_odds", 0.9842, 0.5845, 0.5308),
    ("dixon_coles", 0.9886, 0.5881, 0.5215),
    ("no_odds_blend", 0.9917, 0.5909, 0.5269),
    ("lgbm_no_odds", 1.0095, 0.6019, 0.5200),
    ("base_rates", 1.0746, 0.6505, 0.4315),
    ("uniform", 1.0986, 0.6667, 0.4315),
]

app = FastAPI(title="football-edge", version="0.2.0")


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def _predictions() -> pd.DataFrame:
    df = _read(PREDICTIONS)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    return df


def _round_row(row: dict) -> dict:
    out = {}
    for k, v in row.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = None if pd.isna(v) else round(float(v), 4)
        else:
            out[k] = str(v)
    return out


PRED_COLS = [
    "date", "time", "home", "away",
    "p_home", "p_draw", "p_away",
    "fair_home", "fair_draw", "fair_away",
    "mkt_home", "mkt_draw", "mkt_away",
    "edge_home", "edge_draw", "edge_away",
    "p_over25", "p_under25", "p_btts", "top_score", "top_score_p",
    "dc_p_home", "dc_p_draw", "dc_p_away", "model_used", "source", "generated_at",
]


@app.get("/predictions")
def predictions():
    df = _predictions()
    if df.empty:
        raise HTTPException(status_code=503, detail="no predictions yet — run predict_fixtures.py")
    cols = [c for c in PRED_COLS if c in df.columns]
    return [_round_row(r) for r in df[cols].to_dict(orient="records")]


@app.get("/predictions/{home}/{away}")
def prediction(home: str, away: str):
    df = _predictions()
    hit = df[(df["home"].str.lower() == home.lower())
             & (df["away"].str.lower() == away.lower())]
    if hit.empty:
        raise HTTPException(status_code=404, detail="no prediction for that fixture")
    return _round_row(hit.iloc[0].to_dict())


@app.get("/fixtures/{home}/{away}/markets")
def fixture_markets(home: str, away: str):
    df = _predictions()
    hit = df[(df["home"].str.lower() == home.lower())
             & (df["away"].str.lower() == away.lower())]
    if hit.empty:
        raise HTTPException(status_code=404, detail="no prediction for that fixture")
    r = hit.iloc[0]
    return {
        "fixture": f"{r['home']} v {r['away']}",
        "date": str(r["date"]),
        "p_over25": round(float(r["p_over25"]), 4),
        "p_under25": round(float(r["p_under25"]), 4),
        "fair_over25": round(1.0 / float(r["p_over25"]), 2),
        "fair_under25": round(1.0 / float(r["p_under25"]), 2),
        "p_btts": round(float(r["p_btts"]), 4),
        "fair_btts": round(1.0 / float(r["p_btts"]), 2),
        "fair_no_btts": round(1.0 / (1.0 - float(r["p_btts"])), 2),
        "top_score": str(r["top_score"]),
        "top_score_prob": round(float(r["top_score_p"]), 4),
        "top_score_fair": round(1.0 / float(r["top_score_p"]), 2),
    }


@app.get("/backtest")
def backtest():
    return [{"model": m, "log_loss": ll, "brier": b, "accuracy": a}
            for m, ll, b, a in COMPARE_ROWS if ll is not None]


@app.get("/models")
def models():
    if not MODEL_META.exists():
        raise HTTPException(status_code=503, detail="models not trained — run python src/model.py")
    return json.loads(MODEL_META.read_text(encoding="utf-8"))


@app.get("/settled")
def settled():
    df = _read(SETTLED)
    if df.empty:
        return []
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    cols = [c for c in ["date", "home", "away", "result", "home_goals", "away_goals",
                        "p_home", "p_draw", "p_away", "correct", "log_loss",
                        "mkt_log_loss", "model_used"] if c in df.columns]
    return [_round_row(r) for r in df[cols].to_dict(orient="records")]


@app.get("/health")
def health():
    preds = _predictions()
    return {
        "status": "ok",
        "predictions": int(len(preds)),
        "next_fixture": None if preds.empty else str(preds["date"].min()),
        "model_trained": MODEL_META.exists(),
        "history_snapshots": int(len(_read(PREDICTION_HISTORY))),
        "settled": int(len(_read(SETTLED))),
        "matches": int(len(_read(MATCHES))),
    }


WEB_INDEX = Path(__file__).resolve().parent / "web" / "index.html"


@app.get("/", response_class=HTMLResponse)
def index():
    if WEB_INDEX.exists():
        return WEB_INDEX.read_text(encoding="utf-8")
    df = _predictions()
    if df.empty:
        body = "<p>No predictions yet. Run <code>python src/predict_fixtures.py</code>.</p>"
    else:
        rows = []
        for r in df.itertuples(index=False):
            mkt = "—" if pd.isna(r.mkt_home) else f"{r.mkt_home:.0%} / {r.mkt_draw:.0%} / {r.mkt_away:.0%}"
            rows.append(
                f"<tr><td>{r.date}</td><td>{r.home} v {r.away}</td>"
                f"<td>{r.p_home:.0%} / {r.p_draw:.0%} / {r.p_away:.0%}</td>"
                f"<td>{r.fair_home:.2f} / {r.fair_draw:.2f} / {r.fair_away:.2f}</td>"
                f"<td>{mkt}</td>"
                f"<td>{r.p_over25:.0%}</td><td>{r.top_score}</td></tr>"
            )
        body = (
            "<h1>football-edge — Premier League probabilities</h1>"
            "<p>Model probabilities (H/D/A), fair odds (1/p), and bookmaker implied "
            "probabilities (vig-free). Not betting advice.</p>"
            "<table border=1 cellpadding=6 cellspacing=0>"
            "<tr><th>date</th><th>fixture</th><th>model</th><th>fair odds</th>"
            "<th>market</th><th>over 2.5</th><th>top score</th></tr>"
            + "".join(rows) + "</table>"
        )
    return f"<html><body style='font-family:sans-serif;margin:2em'>{body}</body></html>"
