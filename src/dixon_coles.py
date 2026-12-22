
"""Dixon-Coles (1997) with time decay and weekly refitting."""

import numpy as np
import pandas as pd

from scipy.optimize import minimize
from scipy.stats import poisson

from metrics import score, to_indices, calibration_table


DATA = "data/processed/pl_matches.parquet"
OUT = "data/processed/dc_test_predictions.parquet"

TEST_START = "2023-08-01"
XI = 0.0019
L2 = 0.05
MAX_GOALS = 10
REFIT_DAYS = 7


class DixonColes:
    """Dixon-Coles model with time-decayed maximum likelihood estimation."""

    def __init__(self, xi=XI):
        self.xi = xi

    def fit(self, df, as_of):
        """Fit team attack, defense, home advantage, and rho parameters."""
        teams = sorted(set(df["home"]) | set(df["away"]))

        idx = {team: i for i, team in enumerate(teams)}
        n = len(teams)

        h = df["home"].map(idx).to_numpy()
        a = df["away"].map(idx).to_numpy()

        hg = df["home_goals"].to_numpy().astype(int)
        ag = df["away_goals"].to_numpy().astype(int)

        days = (as_of - df["date"]).dt.days.to_numpy()
        w = np.exp(-self.xi * days)

        # Identify low-scoring outcomes for Dixon-Coles correction.
        m00 = (hg == 0) & (ag == 0)
        m01 = (hg == 0) & (ag == 1)
        m10 = (hg == 1) & (ag == 0)
        m11 = (hg == 1) & (ag == 1)

        def nll(params):
            """Calculate weighted negative log-likelihood."""
            att = params[:n] - params[:n].mean()
            dfn = params[n:2 * n] - params[n:2 * n].mean()

            home_adv = params[2 * n]
            rho = params[2 * n + 1]

            lam = np.exp(att[h] + dfn[a] + home_adv)
            mu = np.exp(att[a] + dfn[h])

            # Dixon-Coles tau correction.
            tau = np.ones_like(lam)

            tau[m00] = 1 - lam[m00] * mu[m00] * rho
            tau[m01] = 1 + lam[m01] * rho
            tau[m10] = 1 + mu[m10] * rho
            tau[m11] = 1 - rho

            tau = np.clip(tau, 1e-10, None)

            ll = (
                np.log(tau)
                + hg * np.log(lam)
                - lam
                + ag * np.log(mu)
                - mu
            )

            # L2 penalty keeps ratings finite early in a season when a team
            # has only a handful of matches (otherwise the likelihood is flat).
            penalty = L2 * (np.sum(att ** 2) + np.sum(dfn ** 2))

            return -np.sum(w * ll) + penalty

        # Initial parameter values.
        x0 = np.zeros(2 * n + 2)
        x0[2 * n] = 0.25

        bounds = (
            [(None, None)] * (2 * n)
            + [(None, None), (-0.2, 0.2)]
        )

        # Maximum likelihood optimization.
        res = minimize(
            nll,
            x0,
            method="L-BFGS-B",
            bounds=bounds,
        )

        p = res.x

        att = p[:n] - p[:n].mean()
        dfn = p[n:2 * n] - p[n:2 * n].mean()

        # Store fitted parameters.
        self.att = dict(zip(teams, att))
        self.dfn = dict(zip(teams, dfn))

        self.home_adv = p[2 * n]
        self.rho = p[2 * n + 1]

        return self

    def score_matrix(self, home, away):
        """Return the normalized (MAX_GOALS+1)^2 joint score probability matrix."""
        lam = np.exp(
            self.att.get(home, 0.0)
            + self.dfn.get(away, 0.0)
            + self.home_adv
        )

        mu = np.exp(
            self.att.get(away, 0.0)
            + self.dfn.get(home, 0.0)
        )

        # Generate the joint score probability matrix.
        g = np.arange(MAX_GOALS + 1)

        mat = np.outer(
            poisson.pmf(g, lam),
            poisson.pmf(g, mu),
        )

        # Apply Dixon-Coles correction to low scores.
        mat[0, 0] *= 1 - lam * mu * self.rho
        mat[0, 1] *= 1 + lam * self.rho
        mat[1, 0] *= 1 + mu * self.rho
        mat[1, 1] *= 1 - self.rho

        mat = np.clip(mat, 0, None)
        mat /= mat.sum()
        return mat

    def predict_proba(self, home, away):
        """Predict home win, draw, and away win probabilities."""
        mat = self.score_matrix(home, away)
        return np.array(
            [
                np.tril(mat, -1).sum(),
                np.trace(mat),
                np.triu(mat, 1).sum(),
            ]
        )

    def market_probs(self, home, away, line=2.5, top_n=3):
        """Derived markets from the score matrix: O/U, BTTS, top scorelines."""
        mat = self.score_matrix(home, away)
        g = np.arange(MAX_GOALS + 1)
        gh, ga = np.meshgrid(g, g, indexing="ij")
        over = float(mat[(gh + ga) > line].sum())
        btts = float(mat[(gh > 0) & (ga > 0)].sum())
        flat = mat.ravel()
        order = np.argsort(flat)[::-1][:top_n]
        scores = []
        for idx in order:
            hg, ag = divmod(int(idx), MAX_GOALS + 1)
            scores.append({"home_goals": hg, "away_goals": ag, "prob": float(flat[idx])})
        return {
            "p_over": over,
            "p_under": 1.0 - over,
            "p_btts": btts,
            "top_scores": scores,
        }


def rolling_predict(df, test):
    """Generate predictions using weekly rolling model refitting."""
    out = []

    model = None
    next_fit = None
    n_fits = 0

    for date, day in test.groupby("date", sort=True):

        # Refit the model every REFIT_DAYS.
        if model is None or date >= next_fit:
            model = DixonColes().fit(
                df[df["date"] < date],
                date,
            )

            next_fit = date + pd.Timedelta(days=REFIT_DAYS)
            n_fits += 1

            if n_fits % 20 == 0:
                print(
                    f"Refit {n_fits} at {date.date()} "
                    f"rho={model.rho:.3f}"
                )

        # Generate predictions for matches on this date.
        for row in day.itertuples():
            p = model.predict_proba(
                row.home,
                row.away,
            )

            out.append(
                (
                    row.date,
                    row.home,
                    row.away,
                    p[0],
                    p[1],
                    p[2],
                )
            )

    print("Total refits:", n_fits)

    return pd.DataFrame(
        out,
        columns=[
            "date",
            "home",
            "away",
            "p_home",
            "p_draw",
            "p_away",
        ],
    )


def main():
    """Run rolling Dixon-Coles evaluation on the test dataset."""
    df = pd.read_parquet(DATA)

    test = (
        df[df["date"] >= TEST_START]
        .reset_index(drop=True)
    )

    # Generate rolling predictions.
    preds = rolling_predict(df, test)

    # Save predictions.
    preds.to_parquet(OUT, index=False)

    # Merge actual results with predicted probabilities.
    merged = test.merge(
        preds,
        on=["date", "home", "away"],
    )

    y = to_indices(merged["result"])

    probs = merged[
        ["p_home", "p_draw", "p_away"]
    ].to_numpy()

    # Evaluate model performance.
    print("Dixon-Coles:", score(y, probs))

    print("Calibration:")

    for row in calibration_table(y, probs):
        print(row)


if __name__ == "__main__":
    main()
