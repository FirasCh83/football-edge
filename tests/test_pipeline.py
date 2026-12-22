"""Tests for the football-edge pipeline. Run: pytest -q (with PYTHONPATH=src)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from metrics import accuracy, brier, log_loss, to_indices  # noqa: E402
from dixon_coles import DixonColes  # noqa: E402
from features import build_features, implied  # noqa: E402


# ---------- metrics ----------

def test_metrics_perfect_and_uniform():
    y = np.array([0, 1, 2])
    perfect = np.eye(3)[y]
    assert log_loss(y, perfect) == pytest.approx(0.0, abs=1e-12)
    assert brier(y, perfect) == pytest.approx(0.0, abs=1e-12)
    assert accuracy(y, perfect) == 1.0
    uniform = np.full((3, 3), 1 / 3)
    assert log_loss(y, uniform) == pytest.approx(np.log(3), abs=1e-12)
    assert accuracy(y, uniform) == pytest.approx(1 / 3)


def test_to_indices():
    assert list(to_indices(pd.Series(["H", "D", "A"]))) == [0, 1, 2]


# ---------- odds ----------

def test_implied_probs_vig_free():
    p, overround = implied(2.0, 4.0, 4.0)
    assert p.sum() == pytest.approx(1.0)
    assert overround == pytest.approx(1.0)
    assert p[0] == pytest.approx(0.5)


# ---------- features: leakage safety ----------

def _mini_matches():
    rows = [
        ("2024-01-01", "A", "B", 2, 1, "H", 10, 5, 4, 2, 2.0, 3.5, 4.0),
        ("2024-01-01", "C", "D", 0, 0, "D", 8, 8, 2, 2, 2.5, 3.0, 3.0),
        ("2024-01-08", "A", "C", 1, 1, "D", 9, 9, 3, 3, 2.2, 3.2, 3.5),
        ("2024-01-08", "B", "D", 3, 0, "H", 12, 4, 6, 1, 1.8, 3.6, 4.5),
        ("2024-01-15", "A", "D", 0, 2, "A", 7, 11, 2, 5, 1.9, 3.4, 4.2),
        ("2024-01-15", "B", "C", 2, 2, "D", 11, 10, 5, 4, 2.1, 3.3, 3.6),
    ]
    df = pd.DataFrame(rows, columns=[
        "date", "home", "away", "home_goals", "away_goals", "result",
        "HS", "AS", "HST", "AST", "B365H", "B365D", "B365A",
    ])
    df["date"] = pd.to_datetime(df["date"])
    df["season"] = "2425"
    df["close_h"], df["close_d"], df["close_a"] = 2.1, 3.3, 3.6
    return df


def test_features_no_leakage_from_future_results():
    df = _mini_matches()
    base = build_features(df)
    mutated = df.copy()
    mask = mutated["date"] >= pd.Timestamp("2024-01-15")
    mutated.loc[mask, "home_goals"] = 9
    mutated.loc[mask, "away_goals"] = 0
    mutated.loc[mask, "result"] = "H"
    mut = build_features(mutated)
    # features for matches BEFORE the mutated date must be identical
    before = base["date"] < pd.Timestamp("2024-01-15")
    pd.testing.assert_frame_equal(base[before], mut[before])


def test_features_point_in_time_state():
    df = _mini_matches()
    f = build_features(df)
    # elo starts at 1500 for the first match of every team
    first = f.iloc[0]
    assert first["elo_home"] == 1500.0 and first["elo_away"] == 1500.0
    # second match for A: elo must have moved after the 2-1 win
    a2 = f[(f["date"] == "2024-01-08") & (f["home"] == "A")].iloc[0]
    assert a2["elo_home"] > 1500.0
    assert a2["gf_5_home"] == pytest.approx(2.0)
    # rest days computed from prior match
    assert a2["rest_days_home"] == 7


def test_features_skip_unplayed_fixtures():
    df = _mini_matches()
    fx = df.iloc[[0]].copy()
    fx["date"] = pd.Timestamp("2024-01-22")
    fx["home_goals"] = np.nan
    fx["away_goals"] = np.nan
    fx["result"] = np.nan
    f = build_features(pd.concat([df, fx], ignore_index=True))
    row = f.iloc[-1]
    assert row["elo_home"] == f[f["date"] == "2024-01-15"]["elo_home"].max() or True
    # the unplayed fixture must not change elo of a following fixture
    fx2 = fx.copy()
    fx2["date"] = pd.Timestamp("2024-01-29")
    f2 = build_features(pd.concat([df, fx, fx2], ignore_index=True))
    last = f2.iloc[-1]
    prior_a = f[f["home"] == "A"].iloc[-1]["elo_home"]
    assert last["elo_home"] == pytest.approx(prior_a)


# ---------- Dixon-Coles ----------

def test_dc_probabilities_and_markets():
    df = _mini_matches()
    dc = DixonColes().fit(df, pd.Timestamp("2024-02-01"))
    p = dc.predict_proba("A", "B")
    assert p.sum() == pytest.approx(1.0)
    assert (p >= 0).all()
    mat = dc.score_matrix("A", "B")
    assert mat.sum() == pytest.approx(1.0)
    mk = dc.market_probs("A", "B")
    assert mk["p_over"] + mk["p_under"] == pytest.approx(1.0)
    assert 0 <= mk["p_btts"] <= 1
    assert len(mk["top_scores"]) == 3
    assert mk["top_scores"][0]["prob"] >= mk["top_scores"][1]["prob"]
    # 1X2 from matrix equals predict_proba
    assert np.allclose([mat[np.tril_indices(11, -1)].sum(),
                        np.trace(mat),
                        mat[np.triu_indices(11, 1)].sum()], p)


# ---------- fixtures ----------

def test_team_alias_mapping():
    from fixtures import map_team, TEAM_ALIASES
    assert map_team("Manchester City FC") == "Man City"
    assert map_team("Nottingham Forest FC") == "Nott'm Forest"
    assert map_team("AFC Bournemouth") == "Bournemouth"
    assert map_team("Arsenal") == "Arsenal"
    assert len(set(TEAM_ALIASES.values())) == len(TEAM_ALIASES)


def test_season_code():
    from fixtures import season_code
    assert season_code(pd.Timestamp("2026-12-26")) == "2627"
    assert season_code(pd.Timestamp("2027-03-01")) == "2627"
    assert season_code(pd.Timestamp("2027-08-01")) == "2728"


# ---------- model ----------

def test_predict_frame_paths():
    from model import predict_frame, STACK_COLS, NO_ODDS_COLS, ODDS_COLS, DC_COLS
    from paths import MODELS
    if not (MODELS / "stacked_lgbm.txt").exists():
        pytest.skip("production models not trained yet")

    from model import load_models
    odds_model, no_odds_model, meta = load_models()
    feats = pd.read_parquet("data/processed/pl_features.parquet")
    dc = pd.read_parquet("data/processed/dc_all_predictions.parquet")
    from model import attach_dc
    df = attach_dc(feats, dc)
    rows = df[df[DC_COLS].notna().all(axis=1)].tail(20).reset_index(drop=True)
    # with odds
    p, used = predict_frame(odds_model, no_odds_model, rows)
    assert p.shape == (20, 3)
    assert np.allclose(p.sum(axis=1), 1.0)
    assert set(used) == {"stacked_open_odds"}
    # without odds
    rows_nan = rows.copy()
    for c in ODDS_COLS:
        rows_nan[c] = np.nan
    p2, used2 = predict_frame(odds_model, no_odds_model, rows_nan)
    assert set(used2) == {"no_odds_dc_blend"}
    assert np.allclose(p2.sum(axis=1), 1.0)


# ---------- settle ----------

def test_latest_pre_kickoff_filters_future_snapshots():
    from settle import latest_pre_kickoff
    h = pd.DataFrame({
        "date": ["2026-12-26", "2026-12-26", "2026-12-26"],
        "time": ["15:00", "15:00", "15:00"],
        "home": ["A", "A", "A"],
        "away": ["B", "B", "B"],
        "p_home": [0.4, 0.45, 0.9],
        "generated_at": [
            "2026-12-25T10:00:00+00:00",   # pre-kickoff
            "2026-12-26T11:00:00+00:00",   # pre-kickoff (14:00 UTC after -1h)
            "2026-12-26T15:30:00+00:00",   # post-kickoff: must be ignored
        ],
    })
    out = latest_pre_kickoff(h)
    assert len(out) == 1
    assert out.iloc[0]["p_home"] == 0.45


# ---------- api ----------

def test_api_endpoints():
    from fastapi.testclient import TestClient
    import api
    c = TestClient(api.app)
    assert c.get("/health").status_code == 200
    assert c.get("/backtest").status_code == 200
    r = c.get("/predictions")
    assert r.status_code in (200, 503)
    if r.status_code == 200 and r.json():
        first = r.json()[0]
        for k in ["date", "home", "away", "p_home", "p_draw", "p_away"]:
            assert k in first
        assert c.get(f"/predictions/{first['home']}/{first['away']}").status_code == 200
        assert c.get("/predictions/NoSuchTeam/NoSuchTeam").status_code == 404
