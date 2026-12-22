"""Evaluate Dixon-Coles derived markets on the test window.

Weekly-refit DC over 2023-08-01+ produces score matrices -> over/under 2.5,
BTTS and top scoreline probabilities. Compared against closing O/U 2.5
market odds (AvgC) and base rates. Writes dc_markets_test.parquet.
"""

import glob

import numpy as np
import pandas as pd

from dixon_coles import DixonColes, REFIT_DAYS, TEST_START
from paths import MATCHES, PROCESSED, RAW


def closing_ou25():
    frames = []
    for f in sorted(glob.glob(str(RAW / "E0_*.csv"))):
        d = pd.read_csv(f, encoding="latin-1")
        if "AvgC>2.5" not in d.columns:
            continue
        frames.append(d[["Date", "HomeTeam", "AwayTeam", "AvgC>2.5", "AvgC<2.5"]])
    ou = pd.concat(frames, ignore_index=True)
    ou["date"] = pd.to_datetime(ou["Date"], dayfirst=True)
    ou = ou.rename(columns={"HomeTeam": "home", "AwayTeam": "away"})
    ou["p_over_mkt"] = (1 / ou["AvgC>2.5"]) / (
        (1 / ou["AvgC>2.5"]) + (1 / ou["AvgC<2.5"])
    )
    return ou[["date", "home", "away", "p_over_mkt"]]


def bin_log_loss(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def main():
    m = pd.read_parquet(MATCHES)
    test = m[m["date"] >= TEST_START].reset_index(drop=True)

    rows = []
    model = None
    next_fit = None
    for date, day in test.groupby("date", sort=True):
        if model is None or date >= next_fit:
            model = DixonColes().fit(m[m["date"] < date], date)
            next_fit = date + pd.Timedelta(days=REFIT_DAYS)
        for r in day.itertuples(index=False):
            mk = model.market_probs(r.home, r.away)
            rows.append({
                "date": date, "home": r.home, "away": r.away,
                "p_over25": mk["p_over"], "p_btts": mk["p_btts"],
                "top_score": f"{mk['top_scores'][0]['home_goals']}-{mk['top_scores'][0]['away_goals']}",
                "top_score_p": mk["top_scores"][0]["prob"],
            })

    mk = pd.DataFrame(rows)
    mk.to_parquet(PROCESSED / "dc_markets_test.parquet", index=False)

    ev = test.merge(mk, on=["date", "home", "away"], validate="one_to_one")
    ev = ev.merge(closing_ou25(), on=["date", "home", "away"], how="left", validate="one_to_one")
    ev["over25"] = ((ev["home_goals"] + ev["away_goals"]) > 2.5).astype(int)
    ev["btts"] = ((ev["home_goals"] > 0) & (ev["away_goals"] > 0)).astype(int)
    actual = ev["home_goals"].astype(int).astype(str) + "-" + ev["away_goals"].astype(int).astype(str)

    ok = ev[ev["p_over_mkt"].notna()]
    print("n test:", len(ev), "| with market O/U:", len(ok))
    print("O/U 2.5  dc:", round(bin_log_loss(ok["over25"], ok["p_over25"]), 4),
          "| market:", round(bin_log_loss(ok["over25"], ok["p_over_mkt"]), 4))
    print("O/U acc  dc:", round(((ok["p_over25"] > 0.5) == ok["over25"]).mean(), 4),
          "| market:", round(((ok["p_over_mkt"] > 0.5) == ok["over25"]).mean(), 4))
    print("BTTS     dc:", round(bin_log_loss(ev["btts"], ev["p_btts"]), 4),
          "| base:", round(bin_log_loss(ev["btts"], np.full(len(ev), ev["btts"].mean())), 4))
    print("exact top score hit:", round((ev["top_score"] == actual).mean(), 4),
          "| mean top score prob:", round(ev["top_score_p"].mean(), 4))


if __name__ == "__main__":
    main()
