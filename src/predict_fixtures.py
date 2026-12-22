"""Match-day predictions for upcoming Premier League fixtures.

Pipeline:
  1. Load results history (pl_matches.parquet) and upcoming fixtures
     (football-data fixtures.csv when fresh, openfootball schedule as fallback).
  2. Build the same point-in-time features used in training for the fixtures.
  3. Fit Dixon-Coles once per fixture date on all prior matches; attach DC
     probabilities and derived markets (O/U 2.5, BTTS, top scorelines).
  4. Train the stacked LightGBM (OPEN + DC) and the no-odds fallback
     (BASE + DC, blended with DC) on all history before the first fixture.
  5. Write predictions.parquet and append unseen fixtures to
     prediction_history.parquet (audit trail: what was predicted and when).

Usage:
    python src/predict_fixtures.py                     # today onward
    python src/predict_fixtures.py --since 2026-12-26  # from a date
    python src/predict_fixtures.py --limit 20          # only next N fixtures
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from dixon_coles import DixonColes
from features import build_features
from fixtures import load_fixtures
from model import predict_frame, train_stacked
from paths import (
    DC_ALL, MATCHES, PREDICTION_HISTORY, PREDICTIONS, PROCESSED,
)


def prepare_matches():
    matches = pd.read_parquet(MATCHES)
    matches["close_h"] = matches["AvgCH"].fillna(matches["PSCH"])
    matches["close_d"] = matches["AvgCD"].fillna(matches["PSCD"])
    matches["close_a"] = matches["AvgCA"].fillna(matches["PSCA"])
    return matches


def prepare_fixtures(fx: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    fx = fx.copy()
    fx["season"] = fx["date"].map(lambda d: _season_code(d))
    fx["result"] = np.nan
    fx["home_goals"] = np.nan
    fx["away_goals"] = np.nan
    fx["HS"] = fx["AS"] = fx["HST"] = fx["AST"] = np.nan
    fx["close_h"] = fx["close_d"] = fx["close_a"] = np.nan
    return fx


def _season_code(d: pd.Timestamp) -> str:
    start = d.year if d.month >= 8 else d.year - 1
    return f"{start % 100:02d}{(start + 1) % 100:02d}"


def dc_for_fixtures(matches: pd.DataFrame, fx: pd.DataFrame) -> pd.DataFrame:
    """Fit DC per fixture date on prior matches; return 1X2 + market probs.

    The fit is cached per distinct history snapshot (prior match count and
    latest prior date), so a run over many future fixtures refits only when
    new results fall between fixture dates.
    """
    dc_model = DixonColes()
    cache = {}
    rows = []
    for d, day in fx.groupby("date", sort=True):
        prior = matches[matches["date"] < d]
        key = (len(prior), prior["date"].max() if len(prior) else None)
        if key not in cache:
            cache[key] = dc_model.fit(prior, d)
        model = cache[key]
        for r in day.itertuples(index=False):
            p = model.predict_proba(r.home, r.away)
            mk = model.market_probs(r.home, r.away)
            top = mk["top_scores"][0]
            rows.append({
                "date": d, "home": r.home, "away": r.away,
                "dc_p_home": p[0], "dc_p_draw": p[1], "dc_p_away": p[2],
                "p_over25": mk["p_over"], "p_under25": mk["p_under"],
                "p_btts": mk["p_btts"],
                "top_score": f"{top['home_goals']}-{top['away_goals']}",
                "top_score_p": top["prob"],
            })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default=str(pd.Timestamp.today().date()))
    ap.add_argument("--limit", type=int, default=0, help="only the next N fixtures")
    args = ap.parse_args()

    matches = prepare_matches()
    fx = load_fixtures(args.since, played=matches)
    if fx.empty:
        print("no upcoming fixtures found from", args.since)
        sys.exit(0)
    if args.limit > 0:
        fx = fx.head(args.limit).reset_index(drop=True)
    print(f"fixtures: {len(fx)} from {fx['date'].min().date()} to {fx['date'].max().date()}"
          f" ({fx['source'].value_counts().to_dict()})")

    # --- point-in-time features for the fixtures ---
    fx_prepared = prepare_fixtures(fx, matches)
    hist_cols = ["date", "home", "away", "season", "result", "home_goals", "away_goals",
                 "HS", "AS", "HST", "AST", "B365H", "B365D", "B365A",
                 "close_h", "close_d", "close_a"]
    combined = pd.concat([matches[hist_cols], fx_prepared[hist_cols]], ignore_index=True)
    feats = build_features(combined)
    fx_feats = feats[feats["result"].isna()].reset_index(drop=True)
    if len(fx_feats) != len(fx):
        print(f"warning: {len(fx_feats)} fixture rows after feature build, expected {len(fx)}")
    fx_feats = fx_feats.merge(fx[["date", "home", "away", "time", "source"]],
                              on=["date", "home", "away"], how="left", validate="one_to_one")

    # --- Dixon-Coles probabilities and markets per fixture date ---
    dc_fx = dc_for_fixtures(matches, fx_feats)
    fx_feats = fx_feats.merge(dc_fx, on=["date", "home", "away"], how="left", validate="one_to_one")

    # --- production models: train on all history before the first fixture ---
    hist = feats[feats["result"].notna()].reset_index(drop=True)
    dc_hist = pd.read_parquet(DC_ALL)
    first_date = fx_feats["date"].min()
    hist = hist[hist["date"] < first_date].reset_index(drop=True)
    odds_model, no_odds_model, meta = train_stacked(hist, dc_hist)
    print(f"models trained on {meta['n_train']} matches through {meta['train_date_max']}")

    probs, used = predict_frame(odds_model, no_odds_model, fx_feats)

    out = fx_feats[["date", "time", "home", "away", "source"]].copy()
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
    out["p_over25"] = fx_feats["p_over25"].to_numpy()
    out["p_under25"] = fx_feats["p_under25"].to_numpy()
    out["p_btts"] = fx_feats["p_btts"].to_numpy()
    out["top_score"] = fx_feats["top_score"].to_numpy()
    out["top_score_p"] = fx_feats["top_score_p"].to_numpy()
    out["model_used"] = used
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out["generated_at"] = generated_at

    out.to_parquet(PREDICTIONS, index=False)
    _append_history(out)

    show = out.copy()
    show["date"] = show["date"].dt.date
    pd.set_option("display.width", 220)
    cols = ["date", "time", "home", "away", "p_home", "p_draw", "p_away",
            "mkt_home", "p_over25", "p_btts", "top_score", "model_used"]
    print(show[cols].head(15).round(3).to_string(index=False))
    print(f"\nsaved {len(out)} predictions -> {PREDICTIONS}")
    _print_recent_accuracy(out)


def _append_history(out: pd.DataFrame):
    """Append every prediction snapshot to the audit log (deduped per run)."""
    rec = out.copy()
    rec["date"] = rec["date"].dt.strftime("%Y-%m-%d")
    if PREDICTION_HISTORY.exists():
        hist = pd.read_parquet(PREDICTION_HISTORY)
        seen = set(zip(hist["date"], hist["home"], hist["away"], hist["generated_at"]))
        rec = rec[[(d, h, a, g) not in seen for d, h, a, g in
                   zip(rec["date"], rec["home"], rec["away"], rec["generated_at"])]]
        if rec.empty:
            return
        pd.concat([hist, rec], ignore_index=True).to_parquet(PREDICTION_HISTORY, index=False)
    else:
        rec.to_parquet(PREDICTION_HISTORY, index=False)


def _print_recent_accuracy(out: pd.DataFrame):
    """If any of these fixtures are already in results, score them."""
    matches = pd.read_parquet(MATCHES)
    actual = matches[["date", "home", "away", "result"]].dropna(subset=["result"])
    scored = out.merge(actual, on=["date", "home", "away"], how="inner")
    if scored.empty:
        return
    from metrics import score, to_indices

    y = to_indices(scored["result"])
    print("\nmodel vs market on fixtures that already have results:")
    print("  model :", score(y, scored[["p_home", "p_draw", "p_away"]].to_numpy()))
    if scored["mkt_home"].notna().all():
        print("  market:", score(y, scored[["mkt_home", "mkt_draw", "mkt_away"]].to_numpy()))
    print("  dc    :", score(y, scored[["dc_p_home", "dc_p_draw", "dc_p_away"]].to_numpy()))


if __name__ == "__main__":
    main()
