"""
Alternative rating systems from historical international results:
  1. Recency-weighted World Football Elo (WFE)
  2. Glicko-2 ratings (rating + RD uncertainty)

Data source: international_results.csv from wc26_predictions repo
Uses data up to 2026-06-10 (day before WC 2026 starts) to avoid leakage.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import json
import math

INT_RESULTS = Path("/tmp/world-cup-predictions/data/international_results.csv")
WC_START = "2026-06-10"  # Cutoff: day before WC 2026 opens

# Team name normalization (predictions repo name → canonical)
PRED_TO_CANON = {
    "United States": "USA",
    "Czech Republic": "Czechia",
    "DR Congo": "Congo DR",
    "Cape Verde": "Cabo Verde",
    "Iran": "IR Iran",
    "Turkey": "Türkiye",
    "Ivory Coast": "Côte d'Ivoire",
    "South Korea": "South Korea",  # same
}

# Map canonical WC names → names used in international_results.csv
CANON_TO_INT = {
    "USA": "United States",
    "Türkiye": "Turkey",
    "IR Iran": "Iran",
    "Czechia": "Czech Republic",
    "Côte d'Ivoire": "Ivory Coast",
    "Cabo Verde": "Cape Verde",
    "Congo DR": "DR Congo",
    "Curaçao": "Curaçao",  # same
}
INT_TO_CANON = {v: k for k, v in CANON_TO_INT.items()}

WC_TEAMS = [
    "Mexico", "South Africa", "South Korea", "Czechia", "Canada",
    "Bosnia and Herzegovina", "Qatar", "Switzerland", "Brazil", "Morocco",
    "Haiti", "Scotland", "USA", "Paraguay", "Australia", "Türkiye",
    "Germany", "Curaçao", "Côte d'Ivoire", "Ecuador", "Netherlands",
    "Japan", "Sweden", "Tunisia", "Belgium", "Egypt", "IR Iran",
    "New Zealand", "Spain", "Cabo Verde", "Saudi Arabia", "Uruguay",
    "France", "Senegal", "Iraq", "Norway", "Argentina", "Algeria",
    "Austria", "Jordan", "Portugal", "Congo DR", "Uzbekistan", "Colombia",
    "England", "Croatia", "Ghana", "Panama",
]


def load_historical(cutoff: str = WC_START) -> pd.DataFrame:
    """Load international results before cutoff, filter competitive matches."""
    df = pd.read_csv(INT_RESULTS, parse_dates=["date"])
    df = df[df["date"] <= cutoff].copy()
    df = df.dropna(subset=["home_score", "away_score"])
    print(f"Historical matches up to {cutoff}: {len(df)}")
    return df.sort_values("date").reset_index(drop=True)


# ─── 1. Recency-weighted World Football Elo ───────────────────────────────────

class WorldFootballElo:
    """
    Simplified World Football Elo with recency decay and competition weighting.
    Reference: eloratings.net methodology.
    """
    COMP_WEIGHTS = {
        "FIFA World Cup": 60, "Confederations Cup": 50,
        "World Cup qualification": 30, "Continental championship": 40,
        "Continental championship qualification": 25, "Friendly": 15,
    }

    def __init__(self, k=40, half_life_days=1825, start_rating=1500):
        self.k = k
        self.half_life = half_life_days
        self.start_rating = start_rating
        self.ratings = {}
        self.last_date = {}
        self.match_count = {}

    def _comp_weight(self, tournament: str) -> float:
        for key, w in self.COMP_WEIGHTS.items():
            if key.lower() in tournament.lower():
                return w / 60.0  # normalized so WC = 1.0
        return 0.25  # default friendly-like

    def _decay(self, team: str, current_date) -> None:
        """Apply time decay to bring rating toward 1500 before update."""
        if team in self.last_date:
            days_elapsed = (current_date - self.last_date[team]).days
            if days_elapsed > 0:
                decay_factor = 0.5 ** (days_elapsed / self.half_life)
                self.ratings[team] = (
                    self.ratings[team] * decay_factor + self.start_rating * (1 - decay_factor)
                )

    def get(self, team: str) -> float:
        return self.ratings.get(team, self.start_rating)

    def update(self, row: pd.Series) -> None:
        home, away = row["home_team"], row["away_team"]
        h_score, a_score = row["home_score"], row["away_score"]
        date = row["date"]
        tournament = row.get("tournament", "Friendly")
        is_neutral = row.get("neutral", False)

        # Decay ratings toward 1500 based on time since last match
        self._decay(home, date)
        self._decay(away, date)

        r_h = self.get(home)
        r_a = self.get(away)

        # Home advantage: 100 Elo points unless neutral
        home_adv = 0 if is_neutral else 100

        # Expected score (home perspective)
        e_h = 1 / (1 + 10 ** (-(r_h + home_adv - r_a) / 400))

        # Actual score
        if h_score > a_score:
            s_h = 1.0
        elif h_score == a_score:
            s_h = 0.5
        else:
            s_h = 0.0

        # Goal difference multiplier (capped)
        goal_diff = abs(h_score - a_score)
        if goal_diff <= 1:
            gd_mult = 1.0
        elif goal_diff == 2:
            gd_mult = 1.5
        else:
            gd_mult = (11 + goal_diff) / 8  # WFE formula

        comp_w = self._comp_weight(tournament)
        k_eff = self.k * comp_w * gd_mult

        delta = k_eff * (s_h - e_h)
        self.ratings[home] = r_h + delta
        self.ratings[away] = r_a - delta
        self.last_date[home] = date
        self.last_date[away] = date
        self.match_count[home] = self.match_count.get(home, 0) + 1
        self.match_count[away] = self.match_count.get(away, 0) + 1


def compute_wfe_ratings(df: pd.DataFrame) -> dict:
    """Compute WFE ratings for all teams up to cutoff."""
    wfe = WorldFootballElo(k=40, half_life_days=1825, start_rating=1500)
    for _, row in df.iterrows():
        wfe.update(row)
    print(f"WFE ratings computed for {len(wfe.ratings)} teams")
    return wfe.ratings


# ─── 2. Glicko-2 ─────────────────────────────────────────────────────────────

class Glicko2:
    """
    Glicko-2 implementation (Glickman 2012).
    Default params: τ=0.5, ε=1e-6.
    Periods: approximate each year as one period.
    """
    TAU = 0.5
    EPS = 1e-6
    MU_0 = 1500       # initial rating
    PHI_0 = 350        # initial RD (high uncertainty for new teams)
    SIGMA_0 = 0.06     # initial volatility

    def __init__(self):
        self.mu = {}     # rating
        self.phi = {}    # rating deviation
        self.sigma = {}  # volatility

    def _to_glicko2(self, r, rd):
        return (r - 1500) / 173.7178, rd / 173.7178

    def _to_glicko1(self, mu, phi):
        return 1500 + 173.7178 * mu, 173.7178 * phi

    def get(self, team: str):
        return (self.mu.get(team, 0), self.phi.get(team, self.PHI_0 / 173.7178),
                self.sigma.get(team, self.SIGMA_0))

    def _e(self, mu, mu_j, phi_j):
        return 1 / (1 + math.exp(-self._g(phi_j) * (mu - mu_j)))

    def _g(self, phi):
        return 1 / math.sqrt(1 + 3 * phi**2 / math.pi**2)

    def _f(self, x, delta, phi, v, a, tau):
        ex = math.exp(x)
        phi2 = phi ** 2
        return (ex * (delta**2 - phi2 - v - ex) / (2 * (phi2 + v + ex)**2)
                - (x - a) / (tau**2))

    def update_period(self, team: str, results: list):
        """Update one team for a rating period given list of (opponent_mu, opponent_phi, score)."""
        mu, phi, sigma = self.get(team)

        if not results:
            # no games this period: increase RD (uncertainty grows)
            phi_new = math.sqrt(phi**2 + sigma**2)
            self.phi[team] = min(phi_new, self.PHI_0 / 173.7178)
            return

        # Step 3: compute v (estimated variance of team's performance)
        v_inv = sum(self._g(phi_j)**2 * self._e(mu, mu_j, phi_j) * (1 - self._e(mu, mu_j, phi_j))
                    for mu_j, phi_j, _ in results)
        v = 1 / v_inv if v_inv > 0 else 1e6

        # Step 4: compute delta (improvement in rating)
        delta = v * sum(self._g(phi_j) * (s - self._e(mu, mu_j, phi_j))
                        for mu_j, phi_j, s in results)

        # Step 5: update volatility σ via Illinois algorithm
        a = math.log(sigma**2)
        tau = self.TAU
        A = a
        if delta**2 > phi**2 + v:
            B = math.log(delta**2 - phi**2 - v)
        else:
            k = 1
            while self._f(a - k * tau, delta, phi, v, a, tau) < 0:
                k += 1
            B = a - k * tau

        fA = self._f(A, delta, phi, v, a, tau)
        fB = self._f(B, delta, phi, v, a, tau)
        while abs(B - A) > self.EPS:
            C = A + (A - B) * fA / (fB - fA)
            fC = self._f(C, delta, phi, v, a, tau)
            if fC * fB <= 0:
                A, fA = B, fB
            else:
                fA /= 2
            B, fB = C, fC
        sigma_new = math.exp(A / 2)

        # Step 6: update RD to pre-rating period value
        phi_star = math.sqrt(phi**2 + sigma_new**2)

        # Step 7: update rating and RD
        phi_new = 1 / math.sqrt(1/phi_star**2 + 1/v)
        mu_new = mu + phi_new**2 * sum(self._g(phi_j) * (s - self._e(mu, mu_j, phi_j))
                                        for mu_j, phi_j, s in results)

        self.mu[team] = mu_new
        self.phi[team] = phi_new
        self.sigma[team] = sigma_new

    def get_rating_rd(self, team: str):
        mu, phi, _ = self.get(team)
        r, rd = self._to_glicko1(mu, phi)
        return r, rd


def compute_glicko2_ratings(df: pd.DataFrame, period_months: int = 3) -> dict:
    """
    Compute Glicko-2 ratings using period-based updates.
    period_months: length of each rating period.
    """
    g2 = Glicko2()
    df = df.copy()
    df["period"] = df["date"].dt.to_period(f"{period_months}M")
    periods = sorted(df["period"].unique())

    # Initialize all teams
    all_teams = set(df["home_team"]) | set(df["away_team"])
    for t in all_teams:
        g2.mu[t] = 0
        g2.phi[t] = Glicko2.PHI_0 / 173.7178
        g2.sigma[t] = Glicko2.SIGMA_0

    print(f"Computing Glicko-2 over {len(periods)} periods ({period_months}-month each)")
    for period in periods:
        period_data = df[df["period"] == period]
        # Collect results for each team this period
        team_results = {}
        for _, row in period_data.iterrows():
            h, a = row["home_team"], row["away_team"]
            h_score, a_score = row["home_score"], row["away_score"]
            if h_score > a_score:
                s_h, s_a = 1.0, 0.0
            elif h_score == a_score:
                s_h, s_a = 0.5, 0.5
            else:
                s_h, s_a = 0.0, 1.0
            # Home advantage: treat neutral differently
            mu_h, phi_h, _ = g2.get(h)
            mu_a, phi_a, _ = g2.get(a)
            if h not in team_results:
                team_results[h] = []
            if a not in team_results:
                team_results[a] = []
            team_results[h].append((mu_a, phi_a, s_h))
            team_results[a].append((mu_h, phi_h, s_a))

        # Update all teams who played
        for team in all_teams:
            g2.update_period(team, team_results.get(team, []))

    print(f"Glicko-2 computed for {len(g2.mu)} teams")
    return g2


def get_wc_ratings(wfe_ratings: dict, g2: "Glicko2"):
    """Extract ratings for all WC teams, normalizing names."""
    rows = []
    for canon in WC_TEAMS:
        int_name = CANON_TO_INT.get(canon, canon)
        wfe_r = wfe_ratings.get(int_name, 1500)
        g2_r, g2_rd = g2.get_rating_rd(int_name)
        rows.append({
            "team": canon,
            "wfe_rating": round(wfe_r, 1),
            "glicko2_rating": round(g2_r, 1),
            "glicko2_rd": round(g2_rd, 1),
        })
    return pd.DataFrame(rows).set_index("team")


if __name__ == "__main__":
    df = load_historical()
    print("\n--- World Football Elo ---")
    wfe_ratings = compute_wfe_ratings(df)
    print("\n--- Glicko-2 ---")
    g2 = compute_glicko2_ratings(df, period_months=3)

    ratings_df = get_wc_ratings(wfe_ratings, g2)
    print("\nRatings for all WC teams:")
    print(ratings_df.sort_values("glicko2_rating", ascending=False).to_string())
    ratings_df.to_csv("/tmp/wc2026_alt_ratings.csv")
