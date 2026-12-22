"""Fixture loader with fallback sources.

Primary: football-data.co.uk fixtures.csv (has B365 opening odds when fresh).
Fallback: openfootball/football.json season schedule (always current, no odds).

Both sources are normalised to the football-data team names used in
pl_matches.parquet so the feature builder can match them to history.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import requests

RAW = Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)

FD_FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
OPENFOOTBALL_URL = (
    "https://raw.githubusercontent.com/openfootball/football.json/master/{season}/en.1.json"
)

# openfootball names -> football-data names (all 20 current + recent PL clubs)
TEAM_ALIASES = {
    "AFC Bournemouth": "Bournemouth",
    "Arsenal FC": "Arsenal",
    "Aston Villa FC": "Aston Villa",
    "Brentford FC": "Brentford",
    "Brighton & Hove Albion FC": "Brighton",
    "Burnley FC": "Burnley",
    "Cardiff City FC": "Cardiff",
    "Chelsea FC": "Chelsea",
    "Coventry City FC": "Coventry",
    "Crystal Palace FC": "Crystal Palace",
    "Everton FC": "Everton",
    "Fulham FC": "Fulham",
    "Huddersfield Town AFC": "Huddersfield",
    "Hull City AFC": "Hull",
    "Ipswich Town FC": "Ipswich",
    "Leeds United FC": "Leeds",
    "Leicester City FC": "Leicester",
    "Liverpool FC": "Liverpool",
    "Luton Town FC": "Luton",
    "Manchester City FC": "Man City",
    "Manchester United FC": "Man United",
    "Middlesbrough FC": "Middlesbrough",
    "Newcastle United FC": "Newcastle",
    "Norwich City FC": "Norwich",
    "Nottingham Forest FC": "Nott'm Forest",
    "Queens Park Rangers FC": "QPR",
    "Reading FC": "Reading",
    "Sheffield United FC": "Sheffield United",
    "Southampton FC": "Southampton",
    "Stoke City FC": "Stoke",
    "Sunderland AFC": "Sunderland",
    "Swansea City AFC": "Swansea",
    "Tottenham Hotspur FC": "Tottenham",
    "Watford FC": "Watford",
    "West Bromwich Albion FC": "West Brom",
    "West Ham United FC": "West Ham",
    "Wigan Athletic FC": "Wigan",
    "Wolverhampton Wanderers FC": "Wolves",
}


def map_team(name: str) -> str:
    """Normalise a team name from an external source to football-data style."""
    name = str(name).strip()
    return TEAM_ALIASES.get(name, name)


def season_code(date: pd.Timestamp) -> str:
    """Return the football-data season code ('2627') for a date."""
    y = date.year
    start = y if date.month >= 8 else y - 1
    return f"{start % 100:02d}{(start + 1) % 100:02d}"


def season_url_code(code: str) -> str:
    """'2627' -> '2026-27' for openfootball."""
    return f"20{code[:2]}-{code[2:]}"


def _fetch_bytes(url: str, timeout: int = 30) -> bytes | None:
    try:
        r = requests.get(url, timeout=timeout, allow_redirects=True)
        if r.status_code == 200 and len(r.content) > 100:
            return r.content
    except requests.RequestException:
        pass
    return None


def fetch_football_data(since: pd.Timestamp, cache: Path | None = None) -> pd.DataFrame:
    """E0 rows from football-data fixtures.csv (B365 odds included when present)."""
    raw = _fetch_bytes(FD_FIXTURES_URL)
    if raw is not None and cache is not None:
        cache.write_bytes(raw)
    elif raw is None and cache is not None and cache.exists():
        raw = cache.read_bytes()
    if raw is None:
        return pd.DataFrame()

    fx = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
    fx = fx[fx["Div"] == "E0"].copy()
    fx["date"] = pd.to_datetime(fx["Date"], dayfirst=True, errors="coerce")
    fx = fx.dropna(subset=["date", "HomeTeam", "AwayTeam"])
    fx = fx[fx["date"] >= since]
    fx = fx.rename(columns={"HomeTeam": "home", "AwayTeam": "away"})
    fx["time"] = fx.get("Time", "")
    for c in ["B365H", "B365D", "B365A"]:
        if c not in fx.columns:
            fx[c] = np.nan
    fx["source"] = "football-data"
    return fx[["date", "time", "home", "away", "B365H", "B365D", "B365A", "source"]].reset_index(drop=True)


def fetch_openfootball(season: str, since: pd.Timestamp, cache: Path | None = None) -> pd.DataFrame:
    """Upcoming E0 fixtures from openfootball/football.json (no odds)."""
    url = OPENFOOTBALL_URL.format(season=season_url_code(season))
    raw = _fetch_bytes(url)
    if raw is not None and cache is not None:
        cache.write_bytes(raw)
    elif raw is None and cache is not None and cache.exists():
        raw = cache.read_bytes()
    if raw is None:
        return pd.DataFrame()

    import json

    data = json.loads(raw)
    rows = []
    for m in data.get("matches", []):
        if "score" in m:
            continue
        d = pd.Timestamp(m["date"])
        if d < since:
            continue
        rows.append({
            "date": d,
            "time": m.get("time", ""),
            "home": map_team(m["team1"]),
            "away": map_team(m["team2"]),
            "B365H": np.nan, "B365D": np.nan, "B365A": np.nan,
            "source": "openfootball",
        })
    return pd.DataFrame(rows)


def load_fixtures(since: str | pd.Timestamp, played: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return upcoming E0 fixtures from all sources, deduplicated.

    played: optional DataFrame with date/home/away of matches already in the
    results dataset; those are excluded so stale feed rows never leak in.
    """
    since = pd.Timestamp(since)
    today = pd.Timestamp.today().normalize()
    code = season_code(since)

    fd = fetch_football_data(since, cache=RAW / "fixtures.csv")
    ob = fetch_openfootball(code, since, cache=RAW / f"openfootball_{code}.json")

    frames = [f for f in (fd, ob) if not f.empty]
    if not frames:
        return pd.DataFrame(columns=["date", "time", "home", "away", "B365H", "B365D", "B365A", "source"])

    fx = pd.concat(frames, ignore_index=True)

    if played is not None and not played.empty:
        done = played[["date", "home", "away"]].copy()
        done["date"] = pd.to_datetime(done["date"])
        key_done = set(zip(done["date"], done["home"], done["away"]))
        fx = fx[[(d, h, a) not in key_done for d, h, a in zip(fx["date"], fx["home"], fx["away"])]]

    # Prefer football-data rows (they carry odds) over openfootball duplicates.
    fx["_priority"] = (fx["source"] != "football-data").astype(int)
    fx = fx.sort_values(["date", "home", "_priority"])
    fx = fx.drop_duplicates(subset=["date", "home", "away"], keep="first")
    fx = fx.drop(columns=["_priority"]).sort_values(["date", "home"]).reset_index(drop=True)
    return fx
