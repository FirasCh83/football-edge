"""Pillar 3: leakage-safe, point-in-time feature builder for Premier League 1X2."""

from collections import defaultdict

import numpy as np
import pandas as pd


DATA = "data/processed/pl_matches.parquet"

HOME_ADV = 60.0
ELO_K = 20.0


def implied(oh, od, oa):
    inv = np.array([1.0 / oh, 1.0 / od, 1.0 / oa])
    total = inv.sum()
    return inv / total, float(total)


def _mean(vals):
    return float(np.mean(vals)) if vals else np.nan


def _team_form(history, n):
    recent = history[-n:]
    if not recent:
        return {
            "gf": np.nan, "ga": np.nan, "pts": np.nan,
            "shots_diff": np.nan, "sot_diff": np.nan,
        }
    return {
        "gf": _mean([m["gf"] for m in recent]),
        "ga": _mean([m["ga"] for m in recent]),
        "pts": _mean([m["pts"] for m in recent]),
        "shots_diff": _mean([m["sf"] - m["sa"] for m in recent]),
        "sot_diff": _mean([m["stf"] - m["sta"] for m in recent]),
    }


def _venue_form(history, venue, n=5):
    recent = [m for m in history if m["venue"] == venue][-n:]
    if not recent:
        return {"gf": np.nan, "ga": np.nan, "pts": np.nan}
    return {
        "gf": _mean([m["gf"] for m in recent]),
        "ga": _mean([m["ga"] for m in recent]),
        "pts": _mean([m["pts"] for m in recent]),
    }


def build_features(df):
    df = df.sort_values(["date", "home"]).reset_index(drop=True)

    season_teams = {
        s: set(g["home"]) | set(g["away"])
        for s, g in df.groupby("season")
    }
    seasons = sorted(season_teams)
    prev_teams = {
        s: (season_teams[seasons[i - 1]] if i > 0 else None)
        for i, s in enumerate(seasons)
    }

    elo = defaultdict(lambda: 1500.0)
    team_matches = defaultdict(list)
    rows = []

    for date, day in df.groupby("date", sort=True):
        # --- features for every match on this date, using state before the date ---
        for r in day.itertuples(index=False):
            h, a = r.home, r.away
            hh, ah = team_matches[h], team_matches[a]

            f_h5, f_a5 = _team_form(hh, 5), _team_form(ah, 5)
            f_h10, f_a10 = _team_form(hh, 10), _team_form(ah, 10)
            vh = _venue_form(hh, "home", 5)
            va = _venue_form(ah, "away", 5)

            rest_h = (date - hh[-1]["date"]).days if hh else np.nan
            rest_a = (date - ah[-1]["date"]).days if ah else np.nan
            cong_h = sum(1 for m in hh if 0 < (date - m["date"]).days <= 14)
            cong_a = sum(1 for m in ah if 0 < (date - m["date"]).days <= 14)
            md_h = sum(1 for m in hh if m["season"] == r.season) + 1
            md_a = sum(1 for m in ah if m["season"] == r.season) + 1

            pt = prev_teams[r.season]
            prom_h = int(h not in pt) if pt is not None else 0
            prom_a = int(a not in pt) if pt is not None else 0

            row = {
                "date": date, "home": h, "away": a,
                "season": r.season, "result": r.result,
                "home_goals": r.home_goals, "away_goals": r.away_goals,
                "n_prior_home": len(hh), "n_prior_away": len(ah),
                "elo_home": elo[h], "elo_away": elo[a],
                "elo_diff": elo[h] - elo[a],
                "gf_5_home": f_h5["gf"], "ga_5_home": f_h5["ga"], "pts_5_home": f_h5["pts"],
                "gf_5_away": f_a5["gf"], "ga_5_away": f_a5["ga"], "pts_5_away": f_a5["pts"],
                "gf_10_home": f_h10["gf"], "ga_10_home": f_h10["ga"], "pts_10_home": f_h10["pts"],
                "gf_10_away": f_a10["gf"], "ga_10_away": f_a10["ga"], "pts_10_away": f_a10["pts"],
                "shots_diff_5_home": f_h5["shots_diff"], "shots_diff_5_away": f_a5["shots_diff"],
                "sot_diff_5_home": f_h5["sot_diff"], "sot_diff_5_away": f_a5["sot_diff"],
                "shots_diff_10_home": f_h10["shots_diff"], "shots_diff_10_away": f_a10["shots_diff"],
                "sot_diff_10_home": f_h10["sot_diff"], "sot_diff_10_away": f_a10["sot_diff"],
                "home_gf_5": vh["gf"], "home_ga_5": vh["ga"], "home_pts_5": vh["pts"],
                "away_gf_5": va["gf"], "away_ga_5": va["ga"], "away_pts_5": va["pts"],
                "rest_days_home": rest_h, "rest_days_away": rest_a,
                "congestion_home": cong_h, "congestion_away": cong_a,
                "matchday_home": md_h, "matchday_away": md_a,
                "promoted_home": prom_h, "promoted_away": prom_a,
            }

            if hasattr(r, "B365H") and not pd.isna(r.B365H):
                op, ov = implied(r.B365H, r.B365D, r.B365A)
                row.update({
                    "open_h": op[0], "open_d": op[1], "open_a": op[2],
                    "open_overround": ov,
                })
                if hasattr(r, "close_h") and not pd.isna(r.close_h):
                    cp, _ = implied(r.close_h, r.close_d, r.close_a)
                    row.update({
                        "close_h": cp[0], "close_d": cp[1], "close_a": cp[2],
                        "move_h": cp[0] - op[0], "move_d": cp[1] - op[1], "move_a": cp[2] - op[2],
                    })

            rows.append(row)

        # --- update state after the whole date (no same-day leakage) ---
        for r in day.itertuples(index=False):
            # Upcoming fixtures have no result yet: do not update state.
            if pd.isna(r.home_goals) or pd.isna(r.result):
                continue
            h, a = r.home, r.away
            exp_h = 1.0 / (1.0 + 10.0 ** (-(elo[h] + HOME_ADV - elo[a]) / 400.0))
            act_h = 1.0 if r.result == "H" else (0.5 if r.result == "D" else 0.0)
            elo[h] += ELO_K * (act_h - exp_h)
            elo[a] += ELO_K * ((1.0 - act_h) - (1.0 - exp_h))

            hg, ag = int(r.home_goals), int(r.away_goals)
            if r.result == "H":
                pts_h, pts_a = 3, 0
            elif r.result == "D":
                pts_h, pts_a = 1, 1
            else:
                pts_h, pts_a = 0, 3

            common = dict(date=date, season=r.season, sf=r.HS, sa=r.AS, stf=r.HST, sta=r.AST)
            team_matches[h].append(dict(common, venue="home", gf=hg, ga=ag, pts=pts_h))
            team_matches[a].append(dict(common, venue="away", gf=ag, ga=hg, pts=pts_a))

    return pd.DataFrame(rows)


def main():
    df = pd.read_parquet(DATA)
    df["close_h"] = df["AvgCH"].fillna(df["PSCH"])
    df["close_d"] = df["AvgCD"].fillna(df["PSCD"])
    df["close_a"] = df["AvgCA"].fillna(df["PSCA"])
    feats = build_features(df)
    out = "data/processed/pl_features.parquet"
    feats.to_parquet(out, index=False)
    print("saved", out, feats.shape)
    print("missing by column (first 10):")
    miss = feats.isna().sum()
    print(miss[miss > 0].head(15))
    print(feats.head(3).to_string())


if __name__ == "__main__":
    main()
